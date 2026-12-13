"""Ablate the BPI outside option while holding month assignments fixed."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .bpi_close_inputs import FEATURES
from .bpi_listwise import NeuralScorer, panel
from .bpi_close_replay import automation_roster
from .strong_additive import certified_additive


COVERAGES=(.3,.5,.7)


def evidence(frame):
    grouped=frame.groupby("id",sort=True)
    moments=grouped.agg(nearest=("min_lag","min"),farthest=("min_lag","max"),
        options=("month","size"),amount=("amount","first"), evidence=("log_count","sum"))
    return moments.assign(single=moments.options.eq(1))


def probabilities(cache,seed):
    train=pd.read_csv(cache/"train_panel.csv.gz",float_precision="round_trip")
    test=pd.read_csv(cache/"test_panel.csv.gz",float_precision="round_trip").assign(correct=False)
    with np.load(cache/"test_controls.npz") as raw:
        controls=dict(raw)
    scaler=StandardScaler().fit(train[FEATURES])
    x,allowed,labels,_=panel(train,scaler)
    z,pred_mask,_,months=panel(test,scaler)
    absent=labels==x.shape[1]-1
    a_mask=allowed.copy()
    a_mask[:,-1]=False
    b_mask=pred_mask.copy()
    b_mask[:,-1]=False
    picked=months==controls["proposal"][:,None]
    assert (picked.sum(axis=1)==1).all()

    original=NeuralScorer(x.shape[-1],seed)
    original.fit(x,allowed,labels,"binary",12).fit(x,allowed,labels,"list",10)
    logits,_=original.score(z,pred_mask)
    post=softmax(logits,axis=1)
    conditional=softmax(np.where(b_mask,logits,-1e8),axis=1)

    closed=NeuralScorer(x.shape[-1],seed)
    closed.fit(x,a_mask,labels,"binary",12).fit(x,a_mask,labels,"list",10,ignore=absent)
    closed_logits,_=closed.score(z,b_mask)
    closed_post=softmax(closed_logits,axis=1)
    support=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=300))
    support.fit(evidence(train),~absent)
    p_supported=support.predict_proba(evidence(test))[:,1]
    assert np.allclose((conditional*picked).sum(axis=1)*(1-post[:,-1]),(post*picked).sum(axis=1),atol=1e-7)
    return controls,months,{"boosted_confidence":controls["score"],
           "full_option":(post*picked).sum(axis=1),"full_top":post[:,:-1].max(axis=1),
           "removed_at_inference":(conditional*picked).sum(axis=1),
           "closed_fit":(closed_post*picked).sum(axis=1),
           "factorized_support":p_supported*(closed_post*picked).sum(axis=1)}


def rosters(controls,scores,anchor):
    invoice=controls["invoice"]
    values=np.abs(controls["cents"])
    result={}
    for month in np.unique(invoice):
        batch=np.flatnonzero(invoice==month)
        local=values[batch]/values[batch].sum()
        groups=np.array_split(np.argsort(local,kind="stable"),10)
        for q in COVERAGES:
            n=round(q*len(batch))
            start=np.zeros(len(batch),bool)
            start[automation_roster(anchor[batch],n,groups)]=True
            target=local[start].sum()
            for policy,s in scores.items():
                monthly=automation_roster(s[batch],n,None)
                decile=automation_roster(s[batch],n,groups)
                if policy=="full_top":
                    variants={"monthly":monthly,"deciles":decile}
                else:
                    feasible,_=certified_additive(start,groups,1.-s[batch].astype(float),local,
                                                    (target-.005,target))
                    variants={"monthly":monthly,"deciles":decile,"value_matched":np.flatnonzero(feasible)}
                for mode,idx in variants.items():
                    assert len(idx)==n and len(np.unique(idx))==n
                    result.setdefault((q,mode,policy),[]).append(batch[idx])
    return {key:np.concatenate(items) for key,items in result.items()}


def measure(controls,reference,selected,keep):
    proposal,company,cents=(controls[k] for k in ("proposal","company","cents"))
    selected=selected[keep[selected]]
    wrong=selected[reference[selected]!=proposal[selected]]
    amounts=np.abs(cents)
    denominator=amounts[keep].sum()
    diff=pd.DataFrame(dict(company=np.tile(company[wrong],2),
                           month=np.r_[proposal[wrong],reference[wrong]],
                           amount=np.r_[cents[wrong],-cents[wrong]])).groupby(["company","month"]).amount.sum()
    gross=amounts[wrong].sum()
    net=diff.abs().sum()
    assert diff.sum()==0 and net<=2*gross
    return dict(n=int(keep.sum()),automatic=len(selected),wrong=len(wrong),
                net_pct=100*net/denominator,gross_pct=100*gross/denominator,
                value_pct=100*amounts[selected].sum()/denominator)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    controls,months,scores=probabilities(args.cache,args.seed)
    primary_path=args.out.parent/"seed716"/"anchor.npy"
    if args.seed==716:
        np.save(primary_path,scores["full_option"])
    anchor=np.load(primary_path)
    choices=rosters(controls,scores,anchor)
    np.savez_compressed(args.out/"rosters.npz",
                        **{f"{q}_{mode}_{policy}":idx for (q,mode,policy),idx in choices.items()})
    reference=np.load(args.cache/"reference.npy")
    supported=(months==reference[:,None]).any(axis=1)
    singleton=(months!=-99999).sum(axis=1)==1
    full=np.ones(len(reference),bool)
    kinds={"pooled":full,"supported":supported,"absent":~supported,"singleton":singleton}
    rows=[]
    for (q,mode,policy),idx in choices.items():
        for label,scope in kinds.items():
            if q!=.5 and label!="pooled":
                continue
            rows.append(dict(seed=args.seed,coverage=q,matching=mode,policy=policy,scope=label,
                             **measure(controls,reference,idx,scope)))
    report=pd.DataFrame(rows)
    report.to_csv(args.out/"ablation.csv",index=False)
    labels=controls["proposal"]!=reference
    ap=[dict(policy=p,proposal_error_AP=average_precision_score(labels,1-s))
        for p,s in scores.items()]
    pd.DataFrame(ap).to_csv(args.out/"discrimination.csv",index=False)
    print(report.query("coverage==.5 and scope=='pooled' and matching=='value_matched'").round(5)
          .to_string(index=False),flush=True)


if __name__=="__main__":
    main()
