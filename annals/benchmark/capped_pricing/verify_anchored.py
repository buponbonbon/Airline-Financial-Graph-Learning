"""Check anchored upper bounds and selected rosters against exact joint-law LPs."""
import numpy as np

from anchored import evaluate, potentials, search
from pricing import Master, load_compiled
from verify_count import instance, risk_lp


rng=np.random.default_rng(20261211)
bridge=load_compiled()
for i in range(48):
    s,risk=instance(rng,6,bridge)
    r=rng.random(s.n)>.45
    k=1+i%3
    model=Master(s,risk,k,(35.,100.,0.),groups=[],span=(0,s.n))
    a,b=potentials(model,r)
    expr=evaluate(model,r,(a,b))
    exact=risk_lp(s,r,k)
    assert exact<=expr+1.e-8
    simple,gross,_=model.simple_risk(r)
    assert expr<=simple+1.e-8 or abs(simple-2*gross)<1.e-8
    result=search(model,r,.40)
    if result.result.roster is not None:
        assert risk_lp(s,result.result.roster,k)<=result.issued_bound+1e-7
print('48 anchored certificates checked against full joint laws.',flush=True)
