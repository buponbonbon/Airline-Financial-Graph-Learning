"""Exact pricing of sign configurations with an explicit tail-error interval."""

from dataclasses import dataclass
from time import monotonic

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


@dataclass
class Estimate:
    lower: float
    upper: float
    gamma: np.ndarray | None
    iterations: int
    support: int
    tail_error: float


class Pricing:
    def __init__(self, full, cents, successes, max_alternatives=4):
        self.full = full
        self.weights = 100*cents.astype(float)/np.abs(cents).sum()
        self.success = successes
        ns = len(cents)
        width = full.bits
        iv, fr, to, original = [], [], [], []
        self.offsets = []
        self.delta = np.zeros(ns)
        for i in range(ns):
            q = full.mass[i]
            indices = np.flatnonzero(q)
            order = np.lexsort((indices,-q[indices]))
            targets = indices[order[:max_alternatives]]
            self.delta[i] = max(0.,q.sum()-q[targets].sum())
            md = int(full.pos[i])
            count = 1+len(targets)
            self.offsets.append(len(iv))
            iv.extend([i]*count)
            fr.extend([md]*count)
            to.extend([md,*targets])
            original.extend([0.,*q[targets]])
        self.src = np.array(fr)
        self.dst = np.array(to)
        self.case = np.array(iv)
        self.zeros = np.array(self.offsets)
        self.mono = np.array(original)
        self.weight = self.weights[self.case]
        self.bits = ((np.arange(1<<width)[:,None]>>np.arange(width))&1).astype(float)
        self.cases=ns
        self.states=len(self.case)

    def payoffs(self, signs):
        mat = self.bits[signs]
        return 2*self.weight*(mat[:,self.src]-mat[:,self.dst])

    def restricted(self, patterns, mass, left):
        m,n = self.states,self.cases
        k = len(patterns)
        entries = k+np.arange(k*m,dtype=int).reshape(m,k)
        r_gamma = np.arange(k)
        rr = np.r_[np.zeros(k,dtype=int), np.repeat(1+np.arange(m),k),
                   (1+m+self.case[:,None]*k+r_gamma).ravel(),
                   1+m+np.arange(n*k)]
        cc = np.r_[r_gamma,entries.ravel(),entries.ravel(),np.tile(r_gamma,n)]
        values = np.r_[np.ones(k+2*m*k),-np.ones(n*k)]
        A=coo_matrix((values,(rr,cc)),shape=(1+m+n*k,k+m*k)).tocsc()
        costs = np.r_[np.zeros(k),-self.payoffs(patterns).T.ravel()]
        return linprog(costs,A_eq=A,b_eq=np.r_[1.,mass,np.zeros(n*k)],bounds=(0,None),
            method="highs",options={"time_limit":max(.001,left),"primal_feasibility_tolerance":1e-8})

    def price(self, price):
        scores = np.empty(self.full.count)
        if self.full.bits <= 2:
            stride=self.full.count
        else:
            stride=96
        for begin in range(0,self.full.count,stride):
            ids=np.arange(begin,min(begin+stride,self.full.count))
            potential=self.payoffs(ids)-price
            scores[ids]=np.maximum.reduceat(potential,self.zeros,axis=1).sum(axis=1)
        return scores

    def evaluate(self, review, gamma=None, seconds=14., tolerance=1e-7,max_patterns=80):
        start=monotonic()
        remaining=1-self.success*review
        tail_error=float(2*np.abs(self.weights)@(remaining*self.delta))
        mass=self.mono*remaining[self.case]
        mass[self.zeros]=1-np.bincount(self.case,weights=mass,minlength=self.cases)
        pred_mean=np.bincount(self.src,weights=self.weight*mass,minlength=self.full.bits)
        pred_mean-=np.bincount(self.dst,weights=self.weight*mass,minlength=self.full.bits)
        start_sign=int(np.sum((pred_mean>=0)*(1<<np.arange(self.full.bits))))
        patterns=list(dict.fromkeys([start_sign,start_sign^self.full.full,0,self.full.full]))
        if gamma is not None:
            patterns=list(dict.fromkeys(patterns+np.argsort(-gamma,kind="stable")[:8].tolist()))
        best_upper=float(2*np.abs(self.weights[self.case])@mass)
        # Each zero state carries mass but contributes no transfer.
        best_upper -= float(2*np.abs(self.weight[self.zeros])@mass[self.zeros])
        best_upper += tail_error
        best_lower=max(0.,float(np.abs(pred_mean).sum())-tail_error)
        selected=None
        iterations=0
        while len(patterns)<=max_patterns and (left:=seconds-(monotonic()-start))>0.005:
            iterations+=1
            opt=self.restricted(patterns,mass,left)
            if not opt.success:
                break
            levels=-opt.eqlin.marginals[1:self.states+1]
            gains=self.price(levels)
            computed_upper=float(levels@mass+gains.max())+tail_error+1e-7
            objective=-opt.fun-tail_error-1e-7
            if objective>best_lower or selected is None:
                selected=np.zeros(self.full.count)
                selected[patterns]=opt.x[:len(patterns)]
                best_lower=max(best_lower,objective)
            best_upper=min(best_upper,computed_upper)
            if best_upper-best_lower<=2*tail_error+tolerance:
                break
            new=set(patterns)
            choice=[i for i in np.argsort(-gains,kind="stable") if i not in new][:4]
            if not choice:
                break
            patterns.extend(choice)
        return Estimate(best_lower,best_upper,selected,iterations,len(patterns),tail_error)
