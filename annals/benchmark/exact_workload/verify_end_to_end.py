"""Compare selection through sign-law cuts to exhaustive 0/1 selection."""

from itertools import product
import numpy as np

from sign_pricing import Pricing
from witness_cuts import Problem, Risk, make_cut, solve_lower
from joint_exact import Instance, Support
from quantile_review import solve, deciles


def exact_by_cuts(c, p, t, q, caps):
    full=Problem(c,p,t,q)
    risk=Risk(c,p,t,q,.9)
    oracle=Pricing(full,c,.9,max_alternatives=t.shape[1])
    cuts=[]
    count=0
    for i in range(200):
        roster,lower,flag=solve_lower(c,risk,full,cuts,net=caps[0],gross=caps[1],value=caps[2],seconds=10.)
        if flag=="infeasible":
            return None,count
        assert flag=="optimal"
        found=oracle.evaluate(roster,seconds=8.)
        if found.upper<=caps[0]+3e-7:
            return int(roster.sum()),count
        cut=make_cut(full,c,found.gamma,.9,top=t.shape[1])
        assert cut.value(roster)>caps[0]+1e-7,(found, cut.value(roster))
        cuts.append(cut)
        count+=1
    raise AssertionError("Finite search cutoff reached")


def exhaustive(c,p,t,q,s,caps):
    n=len(c)
    risk=Risk(c,p,t,q,.9)
    choices=[]
    for x in product((0,1),repeat=n):
        roster=np.array(x,dtype=bool)
        if not n-round(.8*n)<=roster.sum()<=n-round(.2*n):
            continue
        _,g,v=risk.metrics(roster)
        if g>caps[1]+1e-8 or v<caps[2]-1e-8:
            continue
        if s.exhaustive(roster,.9)<=caps[0]+1e-7:
            choices.append(roster.sum())
    return min(choices,default=None)


def main():
    rng=np.random.default_rng(121019)
    total=0
    for j in range(30):
        n=4+(j%2)
        b=4
        c=rng.choice([-1,1],n)*rng.integers(1,30,n)
        p=rng.integers(0,b,n)
        t=np.array([rng.choice(np.delete(np.arange(b),u),2,replace=False) for u in p])
        q=rng.dirichlet([1,1,3],size=n)[:,:2]
        s=Support(Instance(c,p,tuple(t),tuple(q)))
        caps=(rng.uniform(10,48),rng.uniform(12,30),rng.uniform(20,54))
        got,k=exact_by_cuts(c,p,t,q,caps)
        true=exhaustive(c,p,t,q,s,caps)
        assert got==true,(j,got,true)
        total+=k
    c=np.array([1,1,1,37])
    p=np.array([0,1,2,2])
    t=np.array([1,2,0,1])[:,None]
    q=np.array([.5,.5,.5,0.])[:,None]
    caps=(5.,8.,40.)
    exact,count=exact_by_cuts(c,p,t,q,caps)
    gross=solve(Risk(c,p,t,q,.9),deciles(c),caps,(1,3),use_gross=True,seconds=10.)
    assert exact==1 and gross.optimal and gross.review.sum()==2
    print(f"30 exhaustive roster comparisons passed ({total} cuts).")
    print(f"At the paper's principal profile an odd-cycle example needs {exact} review, versus {gross.review.sum()} additive reviews.")

if __name__=="__main__":
    main()
