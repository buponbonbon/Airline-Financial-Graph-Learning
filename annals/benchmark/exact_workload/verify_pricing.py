import numpy as np

from sign_pricing import Pricing
from witness_cuts import Problem
from joint_exact import Instance, Support

def main():
    rng=np.random.default_rng(121013)
    for j in range(80):
        n=4
        b=4
        c=rng.choice([-1,1],n)*rng.integers(1,30,n)
        p=rng.integers(0,b,n)
        y=np.array([rng.choice(np.delete(np.arange(b),u),3,replace=False) for u in p])
        q=rng.dirichlet([1,1,1,3],size=n)[:,:3]
        full=Problem(c,p,y,q)
        data=Instance(c,p,tuple(y),tuple(q))
        s=Support(data)
        review=rng.integers(0,2,n)
        true=s.exhaustive(review,.9)
        for maximum in (2,3):
            a=Pricing(full,c,.9,maximum).evaluate(review,seconds=6.)
            assert a.lower<=true+3e-6 and a.upper>=true-3e-6,(j,true,a)
            assert a.upper-a.lower <= 2*a.tail_error+3e-6
    print("160 exact original and tail-interval pricing checks passed.")
if __name__=="__main__":
    main()
