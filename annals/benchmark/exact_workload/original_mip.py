"""Exact coherence across period buckets on sparse, finite-support problems."""

from dataclasses import dataclass
from itertools import product
from time import monotonic

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix


@dataclass
class Instance:
    amounts: np.ndarray
    proposed: np.ndarray
    targets: tuple
    probs: tuple

    @property
    def buckets(self):
        return np.unique(np.r_[self.proposed,np.concatenate(self.targets)])


class Support:
    """States zero (no transfer) and mutually exclusive alternative months per case."""

    def __init__(self, data, oracle="path"):
        self.data = data
        self.n = n = len(data.amounts)
        buckets = data.buckets
        self.buckets = len(buckets)
        self.weights = np.abs(data.amounts).astype(float)
        self.weights *= 100/self.weights.sum()
        destinations = [np.asarray(row,dtype=int) for row in data.targets]
        probabilities = [np.asarray(row,dtype=float) for row in data.probs]
        if any(len(a)!=len(p) or not np.all(a!=z) or len(set(a))!=len(a) or
               np.any(p<=0) or p.sum()>1+1e-8
               for a,p,z in zip(destinations,probabilities,data.proposed)):
            raise ValueError("Invalid alternative-state marginals")
        self.case = np.repeat(np.arange(n),[len(row) for row in destinations])
        self.states = m = len(self.case)
        self.q = np.concatenate(probabilities)
        self.cols_all = tuple(np.split(np.arange(m),np.cumsum([len(x) for x in destinations])[:-1]))
        self.cost = np.bincount(self.case,weights=self.q,minlength=n)*self.weights
        self.lipschitz = 2*self.weights[self.case]
        v = np.zeros((m,self.buckets))
        src = np.searchsorted(buckets,data.proposed[self.case])
        dst = np.searchsorted(buckets,np.concatenate(destinations))
        w = np.sign(data.amounts[self.case])*self.weights[self.case]
        row = np.arange(m)
        v[row,src] = w
        v[row,dst] = -w
        self.transfers = v
        self.source, self.destination, self.signed = src,dst,w
        self.states_with_zero = tuple(np.r_[-1,row] for row in self.cols_all)
        self.oracle = oracle
        if oracle == "explicit":
            if self.buckets > 16:
                raise ValueError("Explicit sign oracle is restricted to 16 buckets")
            signs = np.array(list(product((-1,1),repeat=self.buckets)),dtype=np.int8)
            self.scores = signs@self.transfers.T
        elif oracle == "path":
            closing = np.array([max(np.r_[src[row],dst[row]]) if len(row) else -1 for row in self.cols_all])
            widths = [end-min(np.r_[src[row],dst[row]]) for end,row in zip(closing,self.cols_all) if end>=0]
            self.width = max(widths,default=0)
            if self.width > 16:
                raise ValueError("Path oracle requires interval width at most 16")
            self.last = [np.flatnonzero(closing==b) for b in range(self.buckets)]
        else:
            raise ValueError(f"Unknown separation oracle {oracle}")

    def explicit(self,potentials):
        totals = np.zeros(len(self.scores))
        witness = []
        for states in self.cols_all:
            candidate = np.c_[np.zeros(len(self.scores)),self.scores[:,states]-potentials[states]]
            t = np.argmax(candidate,axis=1)
            witness.append(np.r_[-1,states][t])
            totals += candidate[np.arange(len(t)),t]
        which = np.argmax(totals)
        combo = np.asarray(witness)[:,which]
        return combo[combo>=0],float(totals[which])

    def path(self,potentials):
        """Max-sum elimination in chronological order with stored predecessors."""
        values = np.zeros(1)
        history = []
        for b,cases in enumerate(self.last):
            size = 1 << min(b+1,self.width+1)
            mask = np.arange(size,dtype=int)
            parent = mask>>1
            if b > self.width:
                farther = parent | (1 << self.width)
                parent = np.where(values[farther]>values[parent],farther,parent)
            stage = values[parent].copy()
            for case in cases:
                indices = self.cols_all[case]
                a = ((mask[:,None] >> (b-self.source[indices])) & 1)
                z = ((mask[:,None] >> (b-self.destination[indices])) & 1)
                scores = 2*self.signed[indices]*(a-z)-potentials[indices]
                stage += np.maximum(scores.max(axis=1),0)
            values = stage
            history.append(parent)
        state = int(values.argmax())
        score = float(values[state])
        signs = np.empty(self.buckets,dtype=int)
        for b in range(self.buckets-1,-1,-1):
            signs[b] = 2*(state&1)-1
            state = history[b][state]
        exposed = self.signed*(signs[self.source]-signs[self.destination])-potentials
        picked = []
        for indices in self.cols_all:
            if len(indices):
                i = indices[exposed[indices].argmax()]
                if exposed[i]>0:
                    picked.append(i)
        return np.array(picked,dtype=int),score

    def separate(self,potentials):
        chosen,score=(self.path(potentials) if self.oracle=="path" else self.explicit(potentials))
        cost=np.abs(self.transfers[chosen].sum(axis=0)).sum()
        assert abs(cost-potentials[chosen].sum()-score) < 1e-6
        return chosen,cost,score

    def exhaustive(self, review, success):
        """Independent validation, with the original exponential joint-law LP."""
        states = np.array(list(product(*self.states_with_zero)),dtype=int)
        membership = (states[:,:,None]==np.arange(self.states)).any(axis=1)
        loss = np.abs(membership @ self.transfers).sum(axis=1)
        p = self.q*(1-success*review[self.case])
        c = np.vstack((np.ones(len(states)),membership.T))
        best = linprog(-loss,A_eq=c,b_eq=np.r_[1,p],bounds=(0,None),method="highs")
        if not best.success:
            raise RuntimeError(best.message)
        return -best.fun


class Rows:
    def __init__(self, columns):
        self.columns = columns
        self.numbers, self.rindex, self.cindex = [], [], []
        self.low, self.high = [], []

    def add(self, idx, vals, low=-np.inf, high=np.inf):
        self.numbers.extend(vals)
        self.cindex.extend(idx)
        self.rindex.extend([len(self.low)]*len(idx))
        self.low.append(low)
        self.high.append(high)

    def constraint(self):
        entries = coo_matrix((self.numbers,(self.rindex,self.cindex)),shape=(len(self.low),self.columns))
        return LinearConstraint(entries.tocsc(),self.low,self.high)


@dataclass
class ExactSolution:
    roster: np.ndarray | None
    lower: int | None
    optimal: bool
    iterations: int


def solve_exact(s, success, caps, span, seconds=12., groups=()):
    """Optimize review and transport dual simultaneously by finite row generation."""
    start = monotonic()
    n,m = s.n,s.states
    net,gross,value = caps
    rosters = np.arange(n)
    pot = n+np.arange(m)
    aux = n+m+np.arange(m)
    t = n+2*m
    rows = Rows(t+1)
    rows.add(rosters,np.ones(n),*span)
    for group in groups:
        coefficient=np.full(n,-len(group)/n)
        coefficient[group]+=1
        rows.add(rosters,coefficient,low=-1.,high=1.)
    rows.add(rosters,-success*s.cost,high=gross-s.cost.sum())
    rows.add(rosters,-s.weights,low=value-s.weights.sum())
    rows.add(np.r_[t,pot,aux],np.r_[1,s.q,-success*s.q],high=net)
    for i,a,b,L in zip(s.case,pot,aux,s.lipschitz):
        rows.add([i,b],[-L,1],high=0)
        rows.add([i,b],[-L,-1],high=0)
        rows.add([i,a,b],[L,1,-1],high=L)
        rows.add([i,a,b],[L,-1,1],high=L)
    bounds = Bounds(np.r_[np.zeros(n),-np.tile(s.lipschitz,2),0],
                    np.r_[np.ones(n),np.tile(s.lipschitz,2),np.inf])
    is_integer = np.r_[np.ones(n,dtype=int),np.zeros(2*m+1,dtype=int)]
    objective = np.r_[np.ones(n),np.zeros(2*m+1)]
    lower = span[0]
    seen = set()
    for iteration in range(1,301):
        remaining = seconds-(monotonic()-start)
        if remaining<=.001:
            break
        result = milp(objective,integrality=is_integer,bounds=bounds,
                      constraints=rows.constraint(),options={"time_limit":remaining,"mip_rel_gap":0})
        if result.status==2:
            return ExactSolution(None,None,True,iteration)
        dual = getattr(result,"mip_dual_bound",None)
        if dual is not None and np.isfinite(dual):
            lower=max(lower,int(np.ceil(dual-1e-6)))
        if result.x is None:
            break
        best = result.x
        idx,cost,score = s.separate(best[pot])
        if score <= best[t]+1e-7:
            roster=best[:n].round().astype(bool)
            return ExactSolution(roster,lower,bool(roster.sum()==lower),iteration)
        witness=tuple(idx)
        if witness in seen:
            raise ArithmeticError("Repeated violated joint-law cut")
        seen.add(witness)
        rows.add(np.r_[t,pot[idx]],np.full(1+len(idx),-1.),high=-cost)
    return ExactSolution(None,lower,False,iteration)


def as_bucket_input(data):
    rows = len(data.amounts)
    cols = 1+max(map(len,data.targets))
    probs = np.zeros((rows,cols))
    targets = np.broadcast_to(data.proposed[:,None],(rows,cols)).copy()
    for i, (ds,ps) in enumerate(zip(data.targets,data.probs)):
        targets[i,1:1+len(ds)] = ds
        probs[i,1:1+len(ds)] = ps
        probs[i,0] = 1-np.sum(ps)
    return targets,probs


def verify():
    from quantile_review import Risk, solve

    rng = np.random.default_rng(751522)
    success = .9
    checks = []
    examples = []
    for j in range(32):
        n = 4 if j%2 else 5
        buckets = np.arange(3)
        proposed = rng.integers(0,3,n)
        n_alts = rng.choice([1,2],n,p=[.3,.7])
        targets = tuple(rng.choice(buckets[buckets!=p],k,replace=False) for k,p in zip(n_alts,proposed))
        masses = tuple(rng.dirichlet(np.ones(k+1))[1:] for k in n_alts)
        amounts=rng.choice([-1,1],n)*rng.integers(1,50,n)
        data=Instance(amounts,proposed,targets,masses)
        s=Support(data)
        target,prob=as_bucket_input(data)
        approx=Risk(amounts,proposed,target,prob,success)
        oracle=[]
        for mask in product((0,1),repeat=n):
            review=np.array(mask,dtype=bool)
            opt=s.exhaustive(review,success)
            upper,gross,value=approx.metrics(review)
            assert opt<=upper+1e-7 and opt<=2*gross+1e-7
            oracle.append((review,opt,upper,gross,value))
        raw_caps=[(float(rng.integers(12,40)),float(rng.integers(12,50)),float(rng.integers(20,55)))]
        # If the generated instance has an actual gap, exercise a deterministic boundary within it.
        eligible=[(rev,opt,up) for rev,opt,up,_,_ in oracle if up-opt>1e-6]
        if eligible:
            _,lo,up=max(eligible,key=lambda r:r[2]-r[1])
            raw_caps.append(((lo+up)/2,100.,20.))
        for caps in raw_caps:
            net,gross,value=caps
            ground=[row for row in oracle if row[1]<=net+1e-7 and row[3]<=gross+1e-7 and row[4]>=value-1e-7]
            ground_k=min((row[0].sum() for row in ground),default=None)
            direct=solve_exact(s,success,caps,(0,n),seconds=8.)
            sep=solve(approx,[],caps,(0,n),seconds=8.)
            assert direct.optimal and (None if direct.roster is None else direct.roster.sum())==ground_k, (j,caps,direct,ground_k)
            assert sep.optimal or sep.status=="infeasible"
            if direct.roster is not None:
                found=s.exhaustive(direct.roster,success)
                assert found<=net+1e-7
                k_sep=None if sep.review is None else int(sep.review.sum())
                if k_sep is None or k_sep>ground_k:
                    examples.append(dict(constructed_case=j,n=n,net_cap=net,gross_cap=gross,
                         value_floor=value,joint_minimum=int(ground_k),bucket_minimum=k_sep,
                         exact_at_joint=found,
                         bucket_at_joint=approx.metrics(direct.roster)[0]))
            checks.append(j)
    return len(checks),len(examples),examples


if __name__=="__main__":
    import json
    from pathlib import Path
    n,improvements,examples=verify()
    Path("joint_constructed_gaps.json").write_text(json.dumps(examples,indent=2)+"\n")
    print(f"{n} exact direct workload comparisons with enumerated joint laws passed, {improvements} strict gains over the bucket certificate.")
