"""Certified worst dependence probability for crossing a signed net limit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

BENCH=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BENCH/'direct_roster'),str(BENCH/'external_replay')]
from quantile_review import deciles, menu_ranking
from replay import cash_metrics
from panel_inputs import arguments, panel


@dataclass
class Interval:
    lower: float
    upper: float
    iterations: int
    columns: int
    status: str


class Breach:
    """Known errors with binary review failure and an integer threshold."""

    def __init__(self,base,net_changes,counts,probability,target):
        self.base=np.asarray(base,dtype=np.int64)
        self.v=np.asarray(net_changes,dtype=np.int64)
        self.m=np.asarray(counts,dtype=np.int64)
        self.q=np.broadcast_to(probability,self.m.shape).astype(float)
        self.target=int(target)
        b=len(self.base)
        if b>16:
            raise ValueError('This implementation enumerates at most 16 period signs.')
        signatures=np.arange(1<<b)
        signs=2*((signatures[:,None]>>np.arange(b))&1)-1
        self.starts=signs@self.base
        self.pay=signs@self.v.T
        self.reaches=self.starts+np.maximum(self.pay,0)@self.m>=self.target
        self.starts=self.starts[self.reaches]
        self.pay=self.pay[self.reaches]

    def bad(self,pattern):
        return np.abs(self.base+pattern@self.v).sum()>=self.target

    def seed(self):
        """One violating pattern per feasible sign, preferring few failures."""
        patterns=[]
        for row,start in zip(self.pay,self.starts):
            available=np.flatnonzero(row>0)
            ordered=available[np.argsort(-row[available],kind='stable')]
            f=np.zeros(len(self.m),dtype=int)
            remaining=self.target-int(start)
            for i in ordered:
                if remaining<=0:
                    break
                need=(remaining+int(row[i])-1)//int(row[i])
                f[i]=min(self.m[i],need)
                remaining-=int(row[i]*f[i])
            if remaining<=0:
                patterns.append(f)
        if self.bad(self.m):
            patterns.append(self.m.copy())
        return patterns

    def master(self,patterns):
        ratios=np.array(patterns,dtype=float)/self.m
        A=np.r_[np.ones((1,len(ratios))),ratios.T,1.-ratios.T]
        fit=linprog(-np.ones(len(ratios)),A_ub=A,b_ub=np.r_[1.,self.q,1.-self.q],
                    bounds=(0,None),method='highs',
                    options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        if not fit.success:
            raise ArithmeticError(fit.message)
        dual=np.maximum(-fit.ineqlin.marginals,0.)
        return float(-fit.fun),dual

    def price(self,dual,known,remaining):
        """Bound every sign's integer covering price and return improving columns."""
        start=monotonic()
        n=len(self.m)
        price_base=float(dual[0]+dual[n+1:].sum())
        delta=(dual[1:n+1]-dual[n+1:])/self.m
        lowcost=np.where(delta<0,self.m,0)
        final_cost=price_base+float(delta@lowcost)
        gain_vector=np.where(delta<0,-1,1)
        costs=np.abs(delta)
        candidates=[]
        promises=[]
        margin=1e-9
        for j,(a,b) in enumerate(zip(self.pay,self.starts)):
            gap=int(self.target-b-a@lowcost)
            if gap<=0:
                pattern=lowcost.copy()
                if final_cost<1.-1e-8 and pattern.tobytes() not in known:
                    candidates.append((final_cost,pattern))
                promises.append((final_cost,j,None,gap))
                continue
            gain=a*gain_vector
            choices=np.flatnonzero(gain>0)
            if not len(choices):
                continue
            choices=choices[np.argsort(costs[choices]/gain[choices],kind='stable')]
            accum=np.cumsum(self.m[choices]*gain[choices])
            if accum[-1]<gap:
                continue
            pivot=int(np.searchsorted(accum,gap,side='left'))
            ignored=accum[pivot-1] if pivot else 0
            rest=gap-int(ignored)
            pos=choices[pivot]
            pay_already=float(costs[choices[:pivot]]@self.m[choices[:pivot]])
            fraction=final_cost+pay_already+costs[pos]*(rest/int(gain[pos]))
            promises.append((fraction,j,choices,gap))
            greedy=final_cost+pay_already+costs[pos]*((rest+int(gain[pos])-1)//int(gain[pos]))
            if greedy<1.-1e-8:
                pattern=lowcost.copy()
                prefix=choices[:pivot]
                pattern[prefix]+=gain_vector[prefix]*self.m[prefix]
                pattern[pos]+=gain_vector[pos]*((rest+int(gain[pos])-1)//int(gain[pos]))
                if pattern.tobytes() not in known:
                    candidates.append((greedy,pattern))
        if not promises:
            return 1.,[]
        if candidates:
            candidates.sort(key=lambda item:item[0])
            return min(p[0] for p in promises)-margin,[p for _,p in candidates[:16]]
        prices=[]
        for floor,j,choices,gap in sorted(promises,key=lambda item:item[0]):
            if floor>=1.-1e-8 or choices is None:
                prices.append(floor)
                continue
            left=remaining-(monotonic()-start)
            if left<=.005:
                prices.append(floor)
                continue
            gain=(self.pay[j]*gain_vector)[choices].astype(float)
            scale=max(float(gain.max()),float(gap))
            opt=milp(costs[choices],integrality=np.ones(len(choices)),
                     bounds=Bounds(0.,self.m[choices]),
                     constraints=LinearConstraint(gain/scale,gap/scale,np.inf),
                     options={'time_limit':min(1.25,left),'mip_rel_gap':0.})
            lower=getattr(opt,'mip_dual_bound',None)
            if lower is None or not np.isfinite(lower):
                prices.append(floor)
            else:
                prices.append(max(floor,final_cost+float(lower)))
            if opt.x is not None:
                x=np.rint(opt.x).astype(int)
                if float(gain@x)<gap:
                    continue
                pattern=lowcost.copy()
                pattern[choices]+=gain_vector[choices]*x
                price=final_cost+float(costs[choices]@x)
                if price<1.-1e-8 and pattern.tobytes() not in known:
                    candidates.append(pattern)
            if candidates:
                # Remaining signs still have their fractional lower bounds.
                return min(min(prices),min(p[0] for p in promises))-margin,candidates
        return min(prices)-margin,[]

    def exact_tenth(self,dual):
        """Check if breach requires every member of one group to fail."""
        size=len(self.m)
        group=np.flatnonzero(dual[1:size+1]>.99)
        if len(group)!=1:
            return False
        caps=self.m.copy()
        caps[group]-=1
        # Under each sign, maximize over the integer box with that cap.
        return bool(np.all(self.starts+np.maximum(self.pay,0)@caps<self.target))

    def evaluate(self,seconds,initial_upper=1.,iteration_limit=120):
        now=monotonic()
        if not len(self.starts):
            return Interval(0.,0.,0,0,'proved')
        known={}
        for pattern in self.seed():
            assert self.bad(pattern)
            known[pattern.tobytes()]=pattern
        lower,upper=0.,float(initial_upper)
        for step in range(1,iteration_limit+1):
            if not known:
                raise ArithmeticError('Feasible sign without seed pattern.')
            value,dual=self.master(list(known.values()))
            lower=max(lower,value)
            if (abs(value-.1)<1e-8 and np.all(self.q==.1)
                    and self.exact_tenth(dual) and any(self.bad(f) for f in known.values())):
                # One bad pattern can carry mass 1/10. The rational dual gives the converse.
                return Interval(.1,.1,step,len(known),'rational')
            if upper-lower<=2e-7:
                return Interval(lower,max(lower,upper),step,len(known),'proved')
            budget=seconds-(monotonic()-now)
            if budget<=.004:
                break
            margin,more=self.price(dual,known,budget)
            full=float(dual[0]+self.q@dual[1:len(self.m)+1]+(1.-self.q)@dual[len(self.m)+1:])
            upper=min(upper,full+max(0.,1.-margin)+1e-9)
            if upper-lower<=2e-7:
                return Interval(lower,max(lower,upper),step,len(known),'proved')
            if not more:
                break
            for pattern in more:
                assert self.bad(pattern)
                known[pattern.tobytes()]=pattern
        return Interval(lower,max(lower,upper),step,len(known),'bounded')


def from_cases(cents,proposal,reference,review,probability):
    mask=proposal!=reference
    p,t,c,r=proposal[mask],reference[mask],cents[mask],review[mask]
    periods=np.unique(np.r_[p,t])
    first,second=np.searchsorted(periods,p),np.searchsorted(periods,t)
    plus=np.where(c>0,first,second)
    minus=np.where(c>0,second,first)
    base=np.zeros(len(periods),dtype=np.int64)
    np.add.at(base,plus[~r],np.abs(c[~r]))
    np.add.at(base,minus[~r],-np.abs(c[~r]))
    groups,count=np.unique(np.c_[plus[r],minus[r],np.abs(c[r])],axis=0,return_counts=True)
    v=np.zeros((len(groups),len(periods)),dtype=np.int64)
    v[np.arange(len(groups)),groups[:,0]]=groups[:,2]
    v[np.arange(len(groups)),groups[:,1]]=-groups[:,2]
    # A balanced integer vector has even L1 norm, in multiples of twice the gcd.
    unit=max(1,int(np.gcd.reduce(np.abs(c),initial=0)))
    value=int(np.abs(cents).sum())
    target=(value//(40*unit)+1)*2*unit
    return Breach(base,v,count,probability,target)


def exhaustive(base,v,m,q,target):
    expanded=np.repeat(v,m,axis=0)
    probability=np.repeat(q,m)
    states=np.array(list(product((0,1),repeat=len(expanded))))
    bad=(np.abs(base+states@expanded).sum(axis=1)>=target).astype(float)
    fit=linprog(-bad,A_eq=np.r_[np.ones((1,len(states))),states.T],
                b_eq=np.r_[1.,probability],bounds=(0,None),method='highs')
    assert fit.success
    return -fit.fun


def verify():
    rng=np.random.default_rng(72519)
    for _ in range(85):
        c=rng.integers(1,28,8)*rng.choice([-1,1],8)
        p,t=rng.integers(0,4,(2,8))
        review=rng.uniform(size=8)>.25
        model=from_cases(c,p,t,review,.1)
        model.q[:]=rng.uniform(.05,.80,len(model.m))
        expected=exhaustive(model.base,model.v,model.m,model.q,model.target)
        measured=model.evaluate(3.)
        assert measured.lower-1e-7<=expected<=measured.upper+1e-7,(expected,measured)
        assert measured.upper-measured.lower<1e-6,(expected,measured)
    print('85 exact joint-transfer probability comparisons passed.',flush=True)


def collect(previous,only,opts):
    paths={site:path for site,(path,_) in panel(opts).items()}
    rows=previous[previous.auto_value>=40].copy()
    if only:
        rows=rows[(rows.net_expected_bound<=5)&(rows.gross_expected<=8)]
    else:
        rows=rows[(rows.net_expected_bound>5)|(rows.gross_expected>8)]
    for (site,m),table in rows.groupby(['site','month'],sort=False):
        with np.load(paths[site]/f'{site}-choices.npz') as f:
            pick=f['month']==m
            c,p,t,q=[f[z][pick] for z in ('cents','proposal','targets','posterior')]
        confidence=(q*(t==p[:,None])).sum(axis=1)
        n=len(c)
        groups=deciles(c)
        for row in table.to_dict('records'):
            score=confidence if row['ranking']=='confidence' else -np.abs(c)*(1.-confidence)
            review=next(menu_ranking(score,groups,[n-round(n*row['review_share'])]))
            truth=np.load(paths[site]/f'{site}-evaluation.npy')[pick]
            actual=cash_metrics(c,p,truth,~review,.9)
            assert abs(actual[0]-row['net_expected_bound'])<1e-5
            yield row,c,p,truth,review


def run(job):
    row,c,p,t,r,seconds=job
    start=monotonic()
    model=from_cases(c,p,t,r,.1)
    count=int(model.m.sum())
    k=row['first_breach']
    upper_count=(min(1.,.1*count/k) if np.isfinite(k) and k>0 else 1.)
    markov=min(1.,row['net_expected_bound']/5.)
    worst=model.evaluate(seconds,min(markov,upper_count))
    result=row|dict(wrong_reviewed=count,edge_types=len(model.m),markov=markov,failed_count=upper_count,
                    chance_lower=worst.lower,chance_upper=worst.upper,chance_status=worst.status,
                    iterations=worst.iterations,columns=worst.columns,seconds=monotonic()-start)
    print(row['site'],row['month'],row['ranking'],row['review_share'],count,worst,flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument('--baseline',type=Path,default=Path('results/tail.csv'))
    p.add_argument('--group',choices=('pass','remaining'))
    p.add_argument('--seconds',type=float,default=65.)
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--out',type=Path,default=Path('chance.csv'))
    a=p.parse_args()
    if a.group is None:
        verify()
    else:
        previous=pd.read_csv(a.baseline)
        tasks=[(*t,a.seconds) for t in collect(previous,a.group=='pass',a)]
        rows=[]
        with ProcessPoolExecutor(a.jobs) as pool:
            for result in pool.map(run,tasks):
                rows.append(result)
                pd.DataFrame(rows).to_csv(a.out,index=False,float_format='%.10g')
