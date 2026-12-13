"""Screen a published posting-date/explicit-period ledger for usable cases."""
from pathlib import Path
from collections import Counter,defaultdict
from datetime import date,datetime
import sys,re
import numpy as np
import pandas as pd
from openpyxl import load_workbook

dir0=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(dir0/"external_replay"))
from replay import source_date,signed_cents

def month(period):
    if isinstance(period,(datetime,date)):
        return (period.year,period.month)
    s=str(period).strip().removesuffix(".0")
    if s.isdigit() and 1<=int(s)<=12:
        return 2025,int(s)
    mat=re.fullmatch(r"(20\d\d)[-_/ ]?(0[1-9]|1[0-2])",s)
    if mat:
        return tuple(map(int,mat.groups()))
    mat=re.fullmatch(r"(0[1-9]|1[0-2])-25",s)
    if mat:
        return 2025,int(mat.group(1))
    return None

def run(path):
    book=load_workbook(path,read_only=True,data_only=True)
    cases=defaultdict(list)
    corrupt=set()
    schema=Counter()
    audit=Counter()
    try:
        for sheet in book:
            rows=sheet.values
            header=next(rows)
            if "Kausi" not in header:
                continue
            i,j,k,l,u=map(list(header).index,("Kausi","Kirjauspäivä","Laskunumero",
                                              "Toimittajan_Y_tunnus","Nettosumma_euroina"))
            for r in rows:
                if not any(v is not None for v in r):
                    continue
                audit["lines"]+=1
                invoice,supplier=(str(r[n]).strip().removesuffix(".0") for n in (k,l))
                if not all(z not in ("","None","nan") for z in (invoice,supplier)):
                    audit["missing_id"]+=1
                    continue
                rhs=month(r[i])
                posted=source_date(r[j])
                if posted is None and re.fullmatch(r"[0-9]{4}2025",str(r[j]).strip()):
                    try:
                        posted=datetime.strptime(str(r[j]).strip(),"%d%m%Y").date()
                    except ValueError:
                        pass
                net=signed_cents(r[u])
                if rhs is None:
                    val=str(r[i]).strip()
                    h=re.sub(r"\d","#",val)
                    schema[h]+=1
                if rhs is None or posted is None or net is None:
                    audit["invalid_date_period_or_amount"]+=1
                    corrupt.add((supplier,invoice))
                    continue
                if posted.year!=2025:
                    audit["posting_outside_source_year"]+=1
                    corrupt.add((supplier,invoice))
                    continue
                cases[(supplier,invoice)].append((posted.month,(rhs[0]-2025)*12+rhs[1],net))
    finally:
        book.close()
    months=set()
    result=[]
    inconsistent=Counter()
    for k,v in sorted(cases.items()):
        if k in corrupt:
            continue
        l,r,a=zip(*v)
        if len(set(l))!=1 or len(set(r))!=1:
            inconsistent["conflicting_dates"]+=1
            continue
        if not sum(a):
            inconsistent["zero_amount"]+=1
            continue
        result.append((l[0],r[0],sum(a)))
    df=pd.DataFrame(result,columns=["month","actual","cents"])
    out=[]
    for m,d in df.groupby("month"):
        v=np.abs(d.cents).sum()
        wrong=d.month.ne(d.actual)
        coeffs=np.r_[d[wrong].month,d[wrong].actual]
        flows=np.r_[d[wrong].cents,-d[wrong].cents]
        _,idx=np.unique(coeffs,return_inverse=True)
        net=np.abs(np.bincount(idx,weights=flows)).sum()
        out.append(dict(month=m,n=len(d),mismatch=int(wrong.sum()),gross_pct=100*np.abs(d[wrong].cents).sum()/v,net_pct=100*net/v))
    if len(df):
        pd.DataFrame(out).to_csv("espoo-screen.csv",index=False,float_format="%.10g")
    print(dict(audit),dict(inconsistent),"unknown_date_formats",dict(schema),flush=True)
    print(out,flush=True)

if __name__=="__main__":
    if len(sys.argv)!=2:
        raise SystemExit("usage: python espoo.py ARCHIVE.xlsx")
    run(Path(sys.argv[1]))
