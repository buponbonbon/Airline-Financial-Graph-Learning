"""Verify the manuscript's principal counts and replicated published summaries."""
from pathlib import Path
import numpy as np
import pandas as pd

source = Path(__file__).with_name("results")
vendor = pd.read_csv(source/"vendor-2026.csv")
basic = pd.read_csv(source/"basic-2026.csv")
new = vendor.query('month < 6 and net_cap == 5 and success == 0.9')
old = pd.read_csv(source/"locked_results.csv").query('month < 12 and net_cap == 5 and success == 0.9')

def take(frame, method):
    return frame[frame.method.eq(method)]

def issued(frame, method):
    return take(frame, method).reviews.count()

def qualifies(frame, method):
    return take(frame, method).valid_proxy.eq(True).sum()

assert take(new,"joint").n.sum() == 7734
assert take(old,"joint").n.sum() == 7144
assert len(take(new,"joint")) == 10 and len(take(old,"joint")) == 4
assert issued(old,"joint") == 0 and qualifies(old,"hindsight") == 4
assert issued(new,"joint") == 1 and qualifies(new,"joint") == 1
assert issued(new,"gross_exact") == 1 and qualifies(new,"gross_exact") == 1
assert qualifies(new,"hindsight") == 5
assert not basic.query('month < 6 and net_cap == 5 and success == .9 and method != "hindsight"').reviews.notna().any()
counts = new.dropna(subset=["reviews"]).query('method != "hindsight"').set_index("method").reviews
assert counts["gross_exact"] == counts["joint"] == 312
assert counts["confidence_fine"] == 397
stats = vendor.query("month < 6")
for success,net,expected in ((.9,5,(1,0,1,1,5)),(.9,10,(4,5,7,7,10)),
                             (1.,5,(3,5,7,7,10)),(1.,10,(7,7,7,6,10))):
    observed = stats.query("success == @success and net_cap == @net")
    names = ("confidence_fine","money_fine","gross_exact","joint","hindsight")
    assert tuple(qualifies(observed,n) for n in names) == expected
primal = pd.read_csv(source/"mechanism.csv").query("month < 12")
obstruction = primal.lower_minimum_gross.gt(8) | primal.lower_minimum_jensen.gt(5)
assert obstruction.all()
blocks = pd.read_csv(source/"block-2026.csv")
assert len(blocks)==12 and blocks.status.eq("certified").all()
assert np.allclose(blocks.net_four_period,blocks.net_separate,rtol=0,atol=1e-6)
assert not (blocks.projection_qualifies & ~blocks.old_qualifies).any()
print("Validated both protocols' central counts and the simultaneous-block diagnostic.")
