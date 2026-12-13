"""Replay information-sharing review with fixed workload and comparable controls."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.special import logsumexp
from scipy.sparse import csr_matrix

BENCH=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BENCH/'direct_roster'),str(BENCH/'external_replay')]
from quantile_review import Risk, deciles
from replay import OFFSETS, cash_metrics, passes

PROFILES=(.20,.35,.50,.65,.80)
SEEDS=(716,717,718)
CAPS=(5.,8.,40.)
MIP_SECONDS=2.


def true_classes(issue, truth):
    idx=(truth-issue-OFFSETS[0]).astype(int)
    return np.where((idx>=0)&(idx<len(OFFSETS)),idx,-1)


def parts(groups):
    result={}
    for i,g in enumerate(groups.tolist()):
        if g>=0:
            result.setdefault(g,[]).append(i)
    return list(np.asarray(rows,dtype=int) for rows in result.values())


def normalized(prob):
    prob=np.maximum(prob,1e-9)
    return prob/prob.sum(axis=-1,keepdims=True)


class LatentGroup:
    """Likelihoods for background assignment plus an optional shared lag."""

    def __init__(self,q,rho,signal):
        self.q=q
        self.signal=signal
        self.prior=np.r_[1-rho,rho*q.mean(axis=0)]
        self.eye=np.eye(q.shape[1])

    def likelihood(self,index):
        q=self.q[index]
        return np.r_[q[None,:],(1-self.signal)*q+self.signal*self.eye]

    def marginal(self,belief,q=None):
        q=self.q if q is None else q
        return (1-self.signal*(1-belief[0]))*q+self.signal*belief[1:]

    def see(self,belief,index,observed):
        if observed<0:
            return belief
        up=belief*self.likelihood(index)[:,observed]
        return up/up.sum()

    def loglikelihood(self,observed):
        rows=np.flatnonzero(observed>=0)
        if not len(rows):
            return None
        y=observed[rows]
        background=self.q[rows,y]
        log_p=np.log(background).sum()
        log_mix=np.log((1-self.signal)*background[:,None]+self.signal*self.eye[y]).sum(axis=0)
        return float(logsumexp(np.r_[log_p,log_mix],b=self.prior)/len(rows))

    def value_of_information(self,local,amount):
        """Expected peer loss reduction if the first case is resolved."""
        old=self.marginal(self.prior)
        other=np.arange(len(old))!=local
        peer_weight=amount[other]
        prior_peer=peer_weight@old[other].max(axis=1)
        prob=np.einsum('ij,i->j',self.likelihood(local),self.prior)
        risk_after=0.
        for outcome,weight in enumerate(prob):
            if weight>1e-7:
                given=self.see(self.prior,local,outcome)
                risk_after+=weight*(peer_weight@self.marginal(given,self.q[other]).max(axis=1))
        return max(0.,risk_after-prior_peer)


def fit(group,prob,issue,truth):
    index=true_classes(issue,truth)
    roster=parts(group)
    trials=[]
    for rho in (0.,.15,.35,.60,.85):
        for strength in (.30,.60,.90):
            values=[LatentGroup(prob[g],rho,strength).loglikelihood(index[g]) for g in roster]
            obj=np.mean([v for v in values if v is not None]) if values else 0.
            trials.append((float(obj),rho,strength))
    return max(trials,key=lambda a:(a[0],-a[1],-a[2])),trials


def quotas(strata,total):
    n=sum(len(g) for g in strata)
    return np.diff(np.r_[0,np.rint(total*np.cumsum([len(g) for g in strata])/n).astype(int)])


def sequence(scores,tags,strata,needs):
    """First-round candidates with at most one per group when quotas allow."""
    owner=np.empty(len(scores),dtype=int)
    for j,g in enumerate(strata):
        owner[g]=j
    remaining=needs.copy()
    used=set()
    selected=np.zeros(len(scores),dtype=bool)
    for i in np.argsort(-scores,kind='stable'):
        g=owner[i]
        if remaining[g]>0 and tags[i] not in used:
            selected[i]=True
            used.add(tags[i])
            remaining[g]-=1
    for g,k in zip(strata,remaining):
        eligible=g[~selected[g]]
        selected[eligible[np.argsort(-scores[eligible],kind='stable')[:k]]]=True
    return selected


def finish(ranking,value,strata,round_one,counts):
    """An exactly optimal gross roster when simple ordering is feasible."""
    eligible=[g[~round_one[g]] for g in strata]
    remaining=np.array([count-round_one[g].sum() for g,count in zip(strata,counts)])
    if np.any(remaining<0):
        return None,'quota_infeasible'
    chosen=np.zeros(len(value),dtype=bool)
    hot=np.zeros_like(chosen)
    leftover=.60*value.sum()-value[round_one].sum()
    for g,q in zip(eligible,remaining):
        chosen[g[np.argsort(-ranking[g],kind='stable')[:q]]]=True
        hot[g[np.argsort(value[g],kind='stable')[:q]]]=True
    if value[chosen].sum()<=leftover+1e-7:
        return chosen,'optimal'
    if value[hot].sum()>leftover+1e-7:
        return None,'value_infeasible'
    allowed=np.flatnonzero(~round_one)
    # Normalize the monetary scale for tolerances in the numerical solver.
    scale=value.sum()/100
    eq=np.stack([np.isin(allowed,g) for g in eligible]).astype(float)
    constraint=LinearConstraint(csr_matrix(np.vstack([eq,value[allowed]/scale])),
                                np.r_[remaining,-np.inf],np.r_[remaining,leftover/scale])
    opt=milp(-ranking[allowed]/scale,integrality=np.ones(len(allowed)),
             bounds=Bounds(0.,1.),constraints=constraint,
             options={'time_limit':MIP_SECONDS,'mip_rel_gap':0.})
    if opt.x is None:
        return hot,'feasible_unproven'
    chosen[:]=False
    chosen[allowed]=opt.x>.5
    if chosen.sum()!=remaining.sum() or value[chosen].sum()>leftover+1e-7:
        return hot,'feasible_unproven'
    return chosen,'optimal' if opt.success else 'feasible_unproven'


class Close:
    def __init__(self,issue,cents,tags,raw,params):
        self.issue=issue
        self.cents=cents
        self.amount=abs(cents).astype(float)
        self.raw=raw
        self.tags=np.where(tags>=0,tags,-1-np.arange(len(tags)))
        self.strata=deciles(cents)
        self.groups=[(g,LatentGroup(raw[g],*params)) for g in parts(tags)]
        self.prior=raw.copy()
        self.target=issue[:,None]+OFFSETS
        for index,model in self.groups:
            self.prior[index]=model.marginal(model.prior)
        self.gross=self.amount*(1-self.prior.max(axis=1))
        self.info=self.gross.copy()
        for index,model in self.groups:
            # Restrict the costly peer calculation to deterministic proposals:
            # cheapest, greatest direct benefit and greatest entropy.
            mass=self.prior[index]
            entropy=-np.sum(mass*np.log(mass),axis=1)
            candidates={self.amount[index].argmin(),self.gross[index].argmax(),entropy.argmax()}
            for candidate in candidates:
                self.info[index[candidate]]+=model.value_of_information(candidate,self.amount[index])

    def posterior(self,revealed,revealed_truth):
        updated=self.prior.copy()
        y=true_classes(self.issue,revealed_truth)
        for index,model in self.groups:
            local=np.flatnonzero(revealed[index])
            if len(local):
                belief=model.prior.copy()
                for i in local:
                    belief=model.see(belief,i,y[index[i]])
                updated[index]=model.marginal(belief)
        return updated

    def stage_one(self,mode,counts,budget):
        if mode=='static_gross':
            return np.zeros(len(self.issue),dtype=bool)
        n=len(self.issue)
        stage_budget=min(round(.07*n),budget//4)
        first=np.minimum(quotas(self.strata,stage_budget),counts)
        if first.sum()!=stage_budget:
            raise ArithmeticError('First round exceeds some available decile counts.')
        return sequence(self.gross if mode=='adaptive_gross' else self.info,self.tags,self.strata,first)

    def replay(self,truth,probability,mode,share,seed):
        n=len(self.issue)
        budget=round(share*n)
        counts=quotas(self.strata,budget)
        first=self.stage_one(mode,counts,budget)
        exposed=first&(np.random.default_rng(seed).random(n)<probability)
        visible=np.full(n,-100_000,dtype=int)
        visible[exposed]=truth[exposed]
        posterior=self.posterior(exposed,visible) if len(first.nonzero()[0]) else self.prior.copy()
        proposed=self.target[np.arange(n),posterior.argmax(axis=1)]
        proposed[exposed]=visible[exposed]
        score=self.amount*(1-posterior.max(axis=1))
        second,status=finish(score,self.amount,self.strata,first,counts)
        extra=dict(first_round=int(first.sum()),revealed=int(exposed.sum()),reviewed=budget,review_share=share,
                   solution=status,mode=mode,seed=seed,qualified=False,forecast_qualified=False)
        if second is None:
            return extra
        assert (first|second).sum()==budget
        # Treat observed successes as having zero residual for conditional risk.
        # Assign the actual known month to every target for those resolved cases.
        target=self.target.copy()
        target[exposed]=proposed[exposed,None]
        risk=Risk(self.cents,proposed,target,posterior,probability)
        predicted=risk.metrics(second)
        observed=cash_metrics(self.cents,proposed,truth,~second,probability)
        auto=100*self.amount[~(first|second)].sum()/self.amount.sum()
        predicted[2]=observed[2]=auto
        peer_changes=int(np.sum((proposed!=self.target[np.arange(n),self.prior.argmax(axis=1)])&~(first|second)))
        extra.update(net=float(observed[0]),gross=float(observed[1]),value=float(auto),
                     predicted_net=float(predicted[0]),predicted_gross=float(predicted[1]),
                     peer_changes=peer_changes,qualified=bool(passes(observed,*CAPS)),
                     forecast_qualified=bool(passes(predicted,*CAPS)))
        return extra


def load(data,path,site):
    with np.load(path/f'{site}-input.npz') as f:
        return [f[k] for k in ('issue','amount','group','posterior')]


def stage(path,site,stage,parameters=None):
    data=load(None,path,site)
    labels=np.load(path/f'{site}-truth.npy')
    mod=data[0]%12+1
    raw=normalized(data[3])
    if stage=='dev':
        calibration=mod%2==1
        (logcond,rho,strength),profile=fit(data[2][calibration],raw[calibration],
                                        data[0][calibration],labels[calibration])
        specification=dict(site=site,rho=rho,strength=strength,group_loglik=logcond,
                           independent=max(row[0] for row in profile if row[1]==0))
        params=rho,strength
    else:
        params=parameters
        specification=None
    results=[]
    for month in sorted(np.unique(mod)):
        if stage=='dev' and month%2:
            continue
        use=mod==month
        close=Close(*(x[use] for x in data[:3]),raw[use],params)
        for share in PROFILES:
            for label in ('static_gross','adaptive_gross','information'):
                for seed in SEEDS:
                    record=close.replay(labels[use],.9,label,share,seed)
                    results.append(dict(site=site,window=stage,month=month,n=int(use.sum()),**record))
                    if label=='static_gross':
                        results.extend(dict(results[-1],seed=s) for s in SEEDS[1:])
                        break
    return specification,results


def workflow(job):
    root,site=job
    param,development=stage(root/'dev',site,'dev')
    _,outcomes=stage(root/'eval',site,'eval',(param['rho'],param['strength']))
    print(param,len(development),len(outcomes),flush=True)
    return param,development,outcomes


def verify():
    rng=np.random.default_rng(745)
    for rho in (0.,.6,.95):
        group=LatentGroup(rng.dirichlet(np.ones(5),size=9),rho,.7)
        p=group.prior
        estimate=group.marginal(p)
        law=np.zeros_like(estimate)
        for y,mass in enumerate(p@group.likelihood(0)):
            law+=mass*group.marginal(group.see(p,0,y))
        # Formula describes peers conditional on the revealed case.
        assert np.allclose(law[1:],estimate[1:])
        assert group.value_of_information(0,np.ones(9))>=0
    print('Latent posterior and nonnegative pre-review information value verified.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path)
    p.add_argument('--sites',nargs='+')
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--jobs',type=int,default=2)
    args=p.parse_args()
    if args.inputs is None:
        verify()
    else:
        args.out.mkdir(parents=True,exist_ok=True)
        tasks=[(args.inputs,site) for site in args.sites]
        with ProcessPoolExecutor(args.jobs) as pool:
            for param,dev,test in pool.map(workflow,tasks):
                site=param['site']
                pd.DataFrame([param]).to_csv(args.out/f'{site}-latent-model.csv',index=False)
                pd.DataFrame(dev+test).to_csv(args.out/f'{site}-monthly.csv',index=False,float_format='%.8g')
