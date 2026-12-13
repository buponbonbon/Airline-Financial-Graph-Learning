"""Compare calendar and supplier-offset posteriors at unchanged review decisions."""

import argparse
from functools import partial
from pathlib import Path
import sys

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
BENCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BENCH / 'external_replay'), str(BENCH / 'direct_roster'),
                str(BENCH / 'exact_workload')]
import replay
from prepare_2026 import normalize, supplier_blend
from prepare_new_sources import kuopio, new_tyreso


def frames(site, roots):
    if site == 'tyreso':
        return new_tyreso(roots.tyreso_raw)[0]
    if site == 'kuopio':
        return [kuopio(roots.kuopio_raw/f'{y}.xlsx',y)[0] for y in range(2023,2026)]
    raw = roots.municipal_raw
    return [normalize(sorted(raw.glob(f'{site}-{y}-*.xlsx')),y,replay)[0]
            for y in range(2024,2027)]


def labels(frame, offsets):
    truth=frame.reference.to_numpy()-replay.issue_serial(frame)
    return truth.clip(offsets[0],offsets[-1])-offsets[0]


def numeric_frame(df):
    return replay.features(df)


def categorical_frame(df):
    result=pd.DataFrame(numeric_frame(df),columns=[f'x{j}' for j in range(8)])
    result['supplier']=df.supplier.to_numpy()
    return result


def posterior(model, frame, encode, offsets):
    q=np.zeros((len(frame),len(offsets)))
    q[:,np.asarray(model.classes_,dtype=int)]=model.predict_proba(encode(frame))
    return q


def loss(prob, observed, weights):
    return np.average(-np.log(np.maximum(prob[np.arange(len(observed)),observed],1e-12)),
                      weights=weights)


def after_maturity(a, b):
    # The source supplies a month. Requiring it to precede the next frame's
    # first issue month prevents the use of a label still in that month.
    first=replay.issue_serial(b).min()
    return a[a.reference<first].sort_values('issue',kind='stable').reset_index(drop=True)


def one(site, out, args):
    tr0,dev0,ev=frames(site, args)
    if site in ('akaa','mynamaki'):
        ev=ev[ev.issue.dt.month<=5]
    if site=='kuopio':
        ev=ev[ev.issue.dt.month<=11]
    tr=after_maturity(tr0,dev0)
    dev=after_maturity(dev0,ev)
    ev=ev.copy()
    observed=ev.pop('reference').to_numpy()
    offsets=replay.OFFSETS
    y_train,y_dev=[labels(d,offsets) for d in (tr,dev)]
    prior=replay.HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=100,
                         early_stopping=False,l2_regularization=1,random_state=716)
    prior.fit(numeric_frame(tr),y_train)
    cat=CatBoostClassifier(loss_function='MultiClass',iterations=230,depth=6,
                         learning_rate=.09,l2_leaf_reg=5,random_seed=716,has_time=True,
                         verbose=False,thread_count=1,allow_writing_files=False)
    cat.fit(categorical_frame(tr),y_train,cat_features=['supplier'])
    h=partial(posterior,prior,encode=numeric_frame,offsets=offsets)
    c=partial(posterior,cat,encode=categorical_frame,offsets=offsets)
    dev_h,ev_h=h(dev),h(ev)
    dev_c,ev_c=c(dev),c(ev)
    weight=np.minimum(np.abs(dev.cents.to_numpy()),np.quantile(np.abs(dev.cents),.95))
    scores=[]
    for temp in replay.TEMPERATURES:
        hprob=replay.scaled_probabilities(dev_h,temp)
        for k in (4.,12.,32.,np.inf):
            hsup=supplier_blend(tr,y_train,dev,hprob,k)
            scores.append((loss(hsup,y_dev,weight),temp,k))
    h_loss,t0,k=min(scores)
    h_d=supplier_blend(tr,y_train,dev,replay.scaled_probabilities(dev_h,t0),k)
    known=pd.concat([tr,dev],ignore_index=True)
    h_e=supplier_blend(known,labels(known,offsets),ev,replay.scaled_probabilities(ev_h,t0),k)
    blends=[]
    for temp in replay.TEMPERATURES:
        cp=replay.scaled_probabilities(dev_c,temp)
        for alpha in (0.,.25,.5,.75,1.):
            refined=(1-alpha)*h_d+alpha*cp
            blends.append((loss(refined,y_dev,weight),alpha,temp))
    c_loss,share,t1=min(blends)
    c_e=(1-share)*h_e + share*replay.scaled_probabilities(ev_c,t1)
    serial=replay.issue_serial(ev)
    targets=serial[:,None]+offsets
    proposed=serial+offsets[ev_h.argmax(axis=1)]
    variants={'hist':(h_e,proposed),'blend-fixed':(c_e,proposed),
              'blend-adapt':(c_e,serial+offsets[c_e.argmax(axis=1)])}
    since=ev.issue.dt.month.to_numpy()
    measures=[]
    for name,(prob,proposal) in variants.items():
        folder=out/name
        folder.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(folder/f'{site}-choices.npz',month=since,cents=ev.cents.to_numpy(),
                            proposal=proposal,targets=targets,posterior=prob)
        np.save(folder/f'{site}-evaluation.npy',observed)
        for month in np.unique(since):
            selection=since==month
            weights=np.minimum(np.abs(ev.cents.to_numpy()[selection]),np.quantile(np.abs(dev.cents),.95))
            forecast=prob[selection]
            true=observed[selection]-serial[selection]
            g=100*np.sum(np.abs(ev.cents.to_numpy()[selection])*(proposal[selection]!=observed[selection]))/np.abs(ev.cents.to_numpy()[selection]).sum()
            measures.append(dict(site=site,scorer=name,month=month,n=int(selection.sum()),actual_wrong_value=g,
                                 weighted_logloss=loss(forecast,true.clip(offsets[0],offsets[-1])-offsets[0],weights)))
    pd.DataFrame(measures).to_csv(out/f'{site}-forecast-metrics.csv',index=False)
    summary=dict(site=site,n_train=len(tr),n_dev=len(dev),n_test=len(ev),hist_loss=h_loss,
                 model_loss=c_loss,cat_share=share,temp=t1)
    print(summary,flush=True)
    pd.DataFrame([summary]).to_csv(out/f'{site}-calibration.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sites',nargs='+',choices=['akaa','mynamaki','kuopio','tyreso'])
    p.add_argument('--out',type=Path,default=Path('forecast-cache'))
    p.add_argument('--tyreso-raw',type=Path,default=Path('sources/tyreso/raw'))
    p.add_argument('--kuopio-raw',type=Path,default=Path('sources/kuopio/raw'))
    p.add_argument('--municipal-raw',type=Path,default=Path('sources/municipal/raw'))
    args=p.parse_args()
    for site in args.sites:
        one(site,args.out,args)
