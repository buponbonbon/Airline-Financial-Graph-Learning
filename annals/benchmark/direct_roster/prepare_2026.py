"""Construct 2026 evaluation batches and separate masked decision inputs."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def normalize(archives, yr, earlier):
    stats = Counter()
    rows = defaultdict(list)
    invalid = set()
    for source in archives:
        for voucher,supplier,issue,book,cents in earlier.archive_rows(source):
            stats["input_lines"] += 1
            id_pair = tuple(str(x).strip().removesuffix(".0").upper() for x in (voucher,supplier))
            if any(not x or x in {"NONE","-","#N/A"} for x in id_pair):
                stats["missing_id_lines"] += 1
                continue
            issued,posted,value = earlier.source_date(issue),earlier.source_date(book),earlier.signed_cents(cents)
            if issued is None or posted is None or value is None:
                invalid.add(id_pair)
                stats["invalid_date_amount_lines"] += 1
                continue
            rows[id_pair].append((issued,12*posted.year+posted.month-1,value))
    out = []
    stats["invalid_cases"] = len(invalid)
    for key,items in sorted(rows.items()):
        if key in invalid:
            continue
        issue,book,cents = zip(*items)
        if len(set(issue))!=1 or len(set(book))!=1:
            stats["conflicting_cases"] += 1
            continue
        if issue[0].year != yr or (yr==2026 and issue[0].month>6):
            stats["outside_cases"] += 1
            continue
        money = sum(cents)
        if money:
            tag = sha256(key[1].encode()).hexdigest()
            out.append((issue[0],book[0],money,tag))
        else:
            stats["zero_value_cases"] += 1
    df = pd.DataFrame(out,columns=["issue","reference","cents","supplier"])
    df["issue"] = pd.to_datetime(df.issue)
    stats["retained_cases"] = len(df)
    if len(df)==0:
        raise ValueError(f"No normalized vouchers for {yr}")
    return df,stats


def stratified_key(df):
    days = (df.issue.dt.days_in_month - df.issue.dt.day).to_numpy()
    return zip(df.supplier,np.digitize(days,[4,10]),df.cents.lt(0))


def supplier_blend(lookup, offsets, rows, base, k):
    if not np.isfinite(k):
        return base
    stats = defaultdict(lambda: np.zeros(base.shape[1],dtype=float))
    for key,index in zip(stratified_key(lookup),offsets):
        stats[key][index]+=1
    estimates = base.copy()
    for i,key in enumerate(stratified_key(rows)):
        known = stats.get(key)
        if known is not None:
            estimates[i] = (k * base[i] + known)/(k+known.sum())
    return estimates


def predict(train, dev, late, earlier):
    OFFSETS,TEMPS=earlier.OFFSETS,earlier.TEMPERATURES
    limits=OFFSETS[0],OFFSETS[-1]

    def outcomes(frame):
        return (frame.reference.to_numpy()-earlier.issue_serial(frame)).clip(*limits)

    model=earlier.HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=100,
                                                 early_stopping=False,l2_regularization=1,random_state=716)
    response=outcomes(train)
    model.fit(earlier.features(train),response)

    def raw(frame):
        x=np.zeros((len(frame),len(OFFSETS)))
        x[:,model.classes_-limits[0]]=model.predict_proba(earlier.features(frame))
        return x

    a,b=raw(dev),raw(late)
    y=outcomes(dev)-limits[0]
    weights=np.minimum(np.abs(dev.cents.to_numpy()),np.quantile(np.abs(dev.cents),.95))
    trials={"vendor":[],"basic":[]}
    for t in TEMPS:
        p=earlier.scaled_probabilities(a,t)
        trials["basic"].append((float(-np.log(p[np.arange(len(dev)),y]).mean()),t,np.inf))
        for k in (4,12,32,np.inf):
            fit=supplier_blend(train,response-limits[0],dev,p,k)
            loss=np.average(-np.log(fit[np.arange(len(dev)),y]),weights=weights)
            trials["vendor"].append((float(loss),t,k))
    pred=earlier.issue_serial(late)+OFFSETS[b.argmax(axis=1)]
    past=pd.concat([train,dev],ignore_index=True)
    m=earlier.issue_serial(late)[:,None]+OFFSETS
    for tag,tests in trials.items():
        loss,t,k=min(tests)
        p=supplier_blend(past,outcomes(past)-limits[0],late,earlier.scaled_probabilities(b,t),k)
        yield tag,pred,m,p,(loss,t,k)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,default=Path('manifest-2026.csv'))
    parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(args.previous.resolve()))
    import replay as earlier
    paths=defaultdict(lambda: defaultdict(list))
    with args.manifest.open(newline='') as manifest:
        for r in csv.DictReader(manifest):
            path=args.raw/r["file"]
            if sha256(path.read_bytes()).hexdigest()!=r["sha256"]:
                raise ValueError(f"Changed public source {path.name}")
            paths[r["site"]][int(r["year"])].append(path)
    args.out.mkdir(parents=True,exist_ok=True)
    counts,model_info=[],[]
    for site,files in sorted(paths.items()):
        frames=[]
        for y in (2024,2025,2026):
            frame,stats=normalize(sorted(files[y]),y,earlier)
            frames.append(frame)
            counts.append(dict(site=site,year=y,**stats))
        train,dev,holdout=frames
        truth=holdout.pop("reference").to_numpy()
        for name,proposal,targets,posterior,fit_params in predict(train,dev,holdout,earlier):
            folder=args.out/name
            folder.mkdir(exist_ok=True)
            np.savez_compressed(folder/f"{site}-choices.npz",month=holdout.issue.dt.month.to_numpy(),
                                cents=holdout.cents.to_numpy(),proposal=proposal,targets=targets,posterior=posterior)
            np.save(folder/f"{site}-evaluation.npy",truth)
            loss,temp,k=fit_params
            model_info.append(dict(site=site,scorer=name,n_train=len(train),n_dev=len(dev),n_holdout=len(holdout),
                                   loss=loss,temperature=temp,supplier_shrinkage=k))
            print(site,name,len(train),len(dev),len(holdout),fit_params,flush=True)
    pd.DataFrame(counts).fillna(0).to_csv(args.out/"source_counts.csv",index=False)
    pd.DataFrame(model_info).to_csv(args.out/"parameters.csv",index=False)


if __name__=="__main__":
    main()
