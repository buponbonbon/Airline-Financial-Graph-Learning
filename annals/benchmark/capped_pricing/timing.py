"""Compare the same native pricing routine with and without sign-window pruning."""
from itertools import product
from statistics import median
from time import perf_counter
import csv

import numpy as np

from pricing import cases,load_compiled


def measure(model,cap,review,potential,width):
    signs=np.zeros(model.buckets,dtype=np.int32)
    start=perf_counter()
    score=model.bridge(model.buckets,width,cap,model.closing_offsets,model.case_order,
                       model.offsets,model.source,model.destination,model.signed,potential,review,signs)
    return score,perf_counter()-start


if __name__=='__main__':
    bridge=load_compiled()
    rng=np.random.default_rng(72324)
    rows=[]
    for periods,range_,cap in product((8,12,16,20),(2,4),(1,3)):
        x=np.repeat(np.arange(periods),12).astype(np.int32)
        g=x+np.where(x<periods-range_,range_,-range_)
        h=x+np.where(x<periods-1,1,-1)
        probabilities=rng.dirichlet([7.,1.,2.],size=len(x))
        cents=rng.integers(3,999000,len(x))*rng.choice([1,-1],len(x))
        sample=cases(cents,x,np.column_stack((x,g,h)),probabilities,bridge)
        r=np.ascontiguousarray(rng.random(len(x))<.45,dtype=np.int32)
        potentials=rng.uniform(-1.,2.,len(sample.q))
        measured=[]
        for _ in range(5):
            compact=measure(sample,cap,r,potentials,sample.width)
            expanded=measure(sample,cap,r,potentials,sample.buckets-1)
            assert abs(compact[0]-expanded[0])<1e-8
            measured.append((compact[1],expanded[1]))
        first,second=map(median,zip(*measured))
        rows.append((periods,sample.width,cap,len(x),first,second,second/first))
    with open('pricing-time.csv','w',newline='') as out:
        write=csv.writer(out)
        write.writerow(('periods','width','cap','cases','window_seconds','retained_signs_seconds','ratio'))
        write.writerows(rows)
    print(len(rows),'timed cases and identical prices.',flush=True)
