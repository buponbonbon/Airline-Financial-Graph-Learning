"""Prepare independent archive cutoffs without publishing identifiers or outcomes."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import sys
import unicodedata

import numpy as np
import pandas as pd
from openpyxl import load_workbook

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
sys.path[:0]=[str(WORK/"direct_roster"),str(WORK/"external_replay")]
import replay
from prepare_2026 import predict
import tyreso_inputs as swedish


def key(value):
    return str(value).removesuffix(".0").strip()


def token(value):
    return sha256(key(value).encode()).hexdigest()


def clean_header(value):
    return "".join(v for v in unicodedata.normalize("NFKD",str(value).lower()) if v.isascii() and v.isalnum())


def get_indices(header):
    normalized=[clean_header(v) for v in header]
    synonym=[
        ("organizationcode","organisaationnumero","organisationcode"),
        ("docid","laskuntunnistenumero"),
        ("toimittajanumero","toimittajannumero"),
        ("laskunpaiva","laskupaiva"),
        ("tositepaiva","tositteenpaivamaara"),
        ("laskunsumma","laskunkokonaissumma")
    ]
    selection=[]
    for names in synonym:
        existing = set(normalized) & set(names)
        if len(existing)!=1:
            raise ValueError((names,normalized))
        selection.append(normalized.index(existing.pop()))
    return selection


def kuopio(path,year):
    by_doc={}
    conflicting=set()
    audit=Counter()
    book=load_workbook(path,read_only=True,data_only=True)
    try:
        for sheet in book:
            values=sheet.values
            header=next(values,None)
            if header is None or not any(v is not None for v in header):
                audit["blank_sheets"] += 1
                continue
            indices=get_indices(header)
            for row in values:
                if not any(v is not None for v in row):
                    continue
                audit["raw_lines"]+=1
                organization,doc,supplier,issue,booked,amount=(row[k] for k in indices)
                org,doc,supplier=(key(m) for m in (organization,doc,supplier))
                issued,posted=replay.source_date(issue),replay.source_date(booked)
                cents=replay.signed_cents(amount)
                if doc in ("","None") or org in ("","None") or None in (issued,posted,cents):
                    audit["incomplete_lines"]+=1
                    if doc not in ("","None") and org not in ("","None"):
                        conflicting.add((org,doc))
                    continue
                label=12*posted.year+posted.month-1
                evidence=(issued,label,cents,token(supplier) if supplier not in ("","None") else "")
                if by_doc.setdefault((org,doc),evidence)!=evidence:
                    conflicting.add((org,doc))
    finally:
        book.close()
    audit["inconsistent_transactions"]=len(conflicting)
    eligible=[el for k,el in sorted(by_doc.items()) if k not in conflicting and el[0].year==year and el[2]!=0]
    result=pd.DataFrame(eligible,columns=["issue","reference","cents","supplier"])
    result.issue=pd.to_datetime(result.issue)
    audit["whole_release_vouchers"]=len(result)
    return result,dict(audit)


def new_kuopio(location):
    parsed, counts=[],[]
    with (location/"manifest.csv").open(newline="") as f:
        manifest = list(csv.DictReader(f))
    for row in manifest:
        path=location/row["file"]
        if sha256(path.read_bytes()).hexdigest()!=row["sha256"]:
            raise OSError(f"Changed Kuopio source {path.name}")
        year=int(row["year"])
        data, stats=kuopio(path,year)
        if year==2025:
            data=data[data.issue.dt.month<=6].copy()
        parsed.append(data)
        counts.append(dict(site="kuopio",year=year,analysed=len(data),**stats))
        print("Kuopio",year,len(data),flush=True)
    return parsed,counts


def new_tyreso(path):
    manifest=pd.read_csv(path/"manifest.csv")
    for row in manifest.itertuples(index=False):
        fname=path/f"{row.month}.xlsx"
        if sha256(fname.read_bytes()).hexdigest()!=row.sha256:
            raise OSError(f"Changed Tyresö source {fname.name}")
    records,_,stats=swedish.normalize(path,manifest)
    dates=records.issue
    after=[("train",dates.between("2025-01-01","2025-08-31")),
           ("calibration",dates.between("2026-01-01","2026-04-30")),
           ("test",dates.between("2026-09-01","2026-09-30"))]
    records["reference"]=records.book.dt.year*12+records.book.dt.month-1
    keep=records.payment_delay.le(30)&records.cents.ne(0)
    out=[records.loc[keep&use,["issue","reference","cents","supplier"]].copy() for _,use in after]
    return out,[dict(site="tyreso",split=name,analysed=len(data),**stats)
                for (name,_),data in zip(after,out)]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--site",choices=["kuopio","tyreso"],required=True)
    args=p.parse_args()
    (tr,dev,hold),stats=(new_kuopio if args.site=="kuopio" else new_tyreso)(args.source)
    folder=args.out/args.site
    folder.mkdir(parents=True,exist_ok=True)
    truth=hold.pop("reference").to_numpy()
    summaries=[]
    for label,proposal,targets,posterior,(loss,temp,shrink) in predict(tr,dev,hold,replay):
        case=folder/label
        case.mkdir(exist_ok=True)
        np.savez_compressed(case/f"{args.site}-choices.npz",month=hold.issue.dt.month.to_numpy(),cents=hold.cents.to_numpy(),
                            proposal=proposal,targets=targets,posterior=posterior)
        np.save(case/f"{args.site}-evaluation.npy",truth)
        info=dict(site=args.site,scorer=label,fit_rows=len(tr),calibration_rows=len(dev),holdout_rows=len(hold),
                  logloss=loss,temperature=temp,shrinkage=shrink)
        summaries.append(info)
        print(info,flush=True)
    pd.DataFrame(summaries).to_csv(folder/"parameters.csv",index=False)
    pd.DataFrame(stats).to_csv(folder/"source_summary.csv",index=False)
