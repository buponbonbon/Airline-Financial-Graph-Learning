"""Reconstruct the fixed BPI proposals and receipt-time candidate panels."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import bpi_close_inputs as month_model
from . import bpi_pair_baseline as pair_model
from .bpi_asof_replay import TIME_SPLIT, pair_assignments
from .bpi_data import RECEIVED, load, reference_dates


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    train_events,test_events=load(args.data)
    train_receipts=train_events[train_events.type.eq(RECEIVED)]
    labels=reference_dates(train_events).reindex(train_receipts.item).to_numpy()
    train_ids=train_receipts.index[(train_receipts.stamp<TIME_SPLIT)&(labels<TIME_SPLIT)]
    test_receipts=test_events[test_events.type.eq(RECEIVED)]
    test_ids=test_receipts.index[test_receipts.stamp>=TIME_SPLIT]

    frames=[]
    for label,events,ids in (("train",train_events,train_ids),("test",test_events,test_ids)):
        options=month_model.build(events,asof=True)
        pairs=pair_model.build(events,asof=True)
        options=options[options.id.isin(ids)].sort_values(["id","month"],kind="stable")
        pairs=pairs[pairs.id.isin(ids)]
        frames.append((options,pairs))
        print(label,len(options),len(pairs),flush=True)

    (train,train_pairs),(test,test_pairs)=frames
    info=test.drop_duplicates("id").set_index("id")
    predicted,confidence,*_=pair_assignments(train_pairs,test_pairs,info.index)
    _,encoded=np.unique(info.company,return_inverse=True)
    issue=(test_receipts.stamp.loc[info.index].to_numpy(dtype="datetime64[ns]")
           .astype("datetime64[M]").astype(int))
    np.savez_compressed(args.out/"test_controls.npz",proposal=predicted,score=confidence,
                        cents=info.signed_cents.to_numpy(),company=encoded,invoice=issue)
    np.save(args.out/"reference.npy",info.reference_month.to_numpy())
    allowed=["id","month",*month_model.FEATURES,"correct"]
    train[allowed].to_csv(args.out/"train_panel.csv.gz",index=False)
    test[[c for c in allowed if c!="correct"]].to_csv(args.out/"test_panel.csv.gz",index=False)
    print(train.id.nunique(),len(info),flush=True)


if __name__=="__main__":
    main()
