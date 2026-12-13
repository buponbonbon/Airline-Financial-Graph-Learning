"""Exact separation for the hard-failure signed forecast dual."""

from ctypes import CDLL, c_double, c_int
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
sys.path.extend(str(BENCH / area) for area in ('direct_roster', 'tail_review', 'external_replay'))
from joint_exact import Instance, Rows, Support
from quantile_review import Risk, deciles
from forecast_guard import fraction_top


def load_compiled():
    library = CDLL(str(HERE / 'count_pricing.so'))
    bridge = library.price_count
    integer = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS')
    real = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS')
    bridge.argtypes = [c_int, c_int, c_int, integer, integer, integer, integer,
                       integer, real, real, integer, integer]
    bridge.restype = c_double
    return bridge


class CountSupport(Support):
    def __init__(self, data, bridge):
        super().__init__(data)
        self.bridge = bridge
        self.offsets = np.r_[0,np.cumsum([len(row) for row in self.cols_all])].astype(np.int32)
        self.closing_offsets = np.r_[0,np.cumsum([len(row) for row in self.last])].astype(np.int32)
        self.case_order = np.concatenate(self.last).astype(np.int32)
        self.source = self.source.astype(np.int32)
        self.destination = self.destination.astype(np.int32)
        self.signed = np.ascontiguousarray(self.signed,dtype=np.float64)

    def separate_capped(self, price, roster, cap):
        signs = np.zeros(self.buckets,dtype=np.int32)
        score = self.bridge(self.buckets,self.width,cap,self.closing_offsets,self.case_order,
                            self.offsets,self.source,self.destination,self.signed,
                            np.ascontiguousarray(price,dtype=np.float64),
                            np.ascontiguousarray(roster,dtype=np.int32),signs)
        signed = (signs[self.source]-signs[self.destination])*self.signed
        on, off = np.full(self.n,-1,dtype=int),np.full(self.n,-1,dtype=int)
        delta = np.zeros(self.n)
        for case, indices in enumerate(self.cols_all):
            if not len(indices):
                continue
            costs = signed[indices]-price[indices]
            j = costs.argmax()
            if costs[j]>0.:
                on[case] = indices[j]
            if roster[case]:
                quiet = (-price[indices]).argmax()
                if price[indices[quiet]]<0.:
                    off[case] = indices[quiet]
                delta[case] = max(0.,costs[j])-max(0.,-price[indices[quiet]])
        picked = np.flatnonzero(roster & (delta>0))
        picked = picked[np.argsort(-delta[picked],kind='stable')[:cap]]
        failed = np.zeros(self.n,dtype=bool)
        failed[picked] = True
        active = ~roster | failed
        outcome = np.where(active,on,off)
        states = outcome[outcome>=0]
        amounts = np.zeros(self.n)
        amounts[outcome>=0] = signed[states]
        verify = np.sum(amounts[active])-np.sum(price[states])
        if abs(verify-score)>2e-7:
            raise ArithmeticError((verify,score))
        return states, amounts, failed, score


def cases(cents,proposals,targets,posterior,bridge):
    choices, chances = [], []
    for p,t,q in zip(proposals,targets,posterior):
        useful=(t!=p)&(q>0.)
        choices.append(t[useful])
        chances.append(q[useful])
    return CountSupport(Instance(cents,proposals,tuple(choices),tuple(chances)),bridge)


@dataclass
class Result:
    lower: int | None
    roster: np.ndarray | None
    upper_risk: float | None
    status: str
    rounds: int


class Master:
    """Joint integer roster and marginal-law dual with priced scenario inequalities."""

    def __init__(self,s,risk,cap,thresholds,groups=None,span=None,preserve=True):
        self.s=s
        self.risk=risk
        self.cap=cap
        self.net,self.gross,self.floor=thresholds
        self.n=n=s.n
        self.span=span or (n-round(.8*n),n-round(.2*n))
        self.groups=deciles(s.weights) if groups is None else groups
        self.delta=np.divide(s.cost,s.weights,out=np.zeros_like(s.weights),where=s.weights>0.)
        self.pot=n+np.arange(s.states)
        self.eta=n+s.states
        self.theta=self.eta+1
        self.slack=self.theta+1+np.arange(n)
        self.balance=self.slack[-1]+1+np.arange(s.buckets)
        self.cols=int(self.balance[-1]+1)
        self.select=np.arange(n)
        self.rows=Rows(self.cols)
        self.preserve=preserve
        self.rows.add(self.select,np.ones(n),*self.span)
        self.rows.add(self.select,s.weights,high=100-self.floor)
        for group in self.groups:
            d=np.full(n,-len(group)/n)
            d[group]+=1.
            self.rows.add(self.select,d,-1.,1.)
        for i,row in enumerate(self.slack):
            if self.delta[i]>0:
                self.rows.add([i,self.theta,row],[s.cost[i],-self.delta[i],-1.],high=0.)
        self.rows.add(np.r_[self.select,self.theta,self.slack],
                      np.r_[-s.cost,cap,np.ones(n)],high=self.gross-s.cost.sum())
        self.rows.add(np.r_[self.eta,self.pot],np.r_[1,s.q],high=self.net)
        if preserve:
            # All reviewed errors may be corrected. Jensen on the resulting
            # automatic transfers gives a roster-valid lower certificate.
            mu=np.zeros((n,s.buckets))
            np.add.at(mu,(s.case,s.source),s.q*s.signed)
            np.add.at(mu,(s.case,s.destination),-s.q*s.signed)
            for key,balance in enumerate(self.balance):
                col=mu[:,key]
                for sign in (-1,1):
                    self.rows.add(np.r_[self.select,balance],np.r_[-sign*col,-1.],high=-sign*col.sum())
            self.rows.add(self.balance,np.ones(len(self.balance)),high=self.net)
        self.lo=np.zeros(self.cols)
        self.hi=np.full(self.cols,np.inf)
        self.lo[self.pot]=-s.lipschitz
        self.hi[self.pot]=s.lipschitz
        self.hi[self.select]=1.
        self.objective=np.r_[np.ones(n),np.zeros(self.cols-n)]
        self.seen=set()

    def simple_risk(self,r):
        net,gross,value=self.risk.metrics(r)
        extra=fraction_top(self.s.weights[r],self.delta[r],self.cap)
        return min(net+2*extra,2*(gross+extra)),gross+extra,value

    def simple_feasible(self,r):
        size=int(r.sum())
        return (self.span[0]<=size<=self.span[1]
                and all(abs(r[g].sum()-len(g)*size/self.n)<=1.+1e-8 for g in self.groups)
                and np.all(np.array(self.simple_risk(r))*[1,1,-1]
                           <=np.array([self.net,self.gross,-self.floor])+1e-8))

    def append(self,states,cost,failed):
        key=(tuple(states),cost.tobytes(),failed.tobytes())
        if key in self.seen:
            return False
        self.seen.add(key)
        usable=np.flatnonzero((~failed)&(cost!=0.))
        self.rows.add(np.r_[self.eta,self.pot[states],usable],
                      np.r_[-1.,-np.ones(len(states)),-cost[usable]],
                      high=-float(cost.sum()))
        return True

    def solve(self,seconds,incumbent=None,limit=200):
        from time import monotonic
        start=monotonic()
        lower=self.span[0]
        best=incumbent
        upper=None if best is None else float(self.simple_risk(best)[0])
        if best is not None and lower==best.sum():
            return Result(lower,best,upper,'optimal_init',0)
        # Seed with violations at an all-automatic and all-reviewed vector.
        zero=np.zeros(self.s.states)
        for flag in (False,True):
            r=np.full(self.n,flag,dtype=bool)
            choice,cost,failed,_=self.s.separate_capped(zero,r,self.cap)
            self.append(choice,cost,failed)
        for turn in range(1,limit+1):
            left=seconds-(monotonic()-start)
            if left<=.01:
                break
            if best is not None:
                if lower>=best.sum():
                    return Result(int(best.sum()),best,upper,'optimal',turn-1)
                self.rows.high[0]=int(best.sum())-1
            fit=milp(self.objective,integrality=self.objective,
                     bounds=Bounds(self.lo,self.hi),constraints=self.rows.constraint(),
                     options={'time_limit':left,'mip_rel_gap':0.})
            if fit.status==2:
                return Result(None,None,None,'infeasible',turn) if best is None else Result(int(best.sum()),best,upper,'optimal',turn)
            bound=getattr(fit,'mip_dual_bound',None)
            if bound is not None and np.isfinite(bound):
                lower=max(lower,int(np.ceil(bound-1e-6)))
            if fit.x is None:
                break
            r=fit.x[:self.n]>.5
            if self.simple_feasible(r):
                best=r
                upper=float(self.simple_risk(r)[0])
                continue
            price=fit.x[self.pot]
            states,cost,failed,score=self.s.separate_capped(price,r,self.cap)
            certified=score+self.s.q@price
            _,gross,value=self.simple_risk(r)
            if certified<=self.net+1e-7 and gross<=self.gross+1e-7 and value>=self.floor-1e-7:
                best=r
                upper=float(certified)
                continue
            if not self.append(states,cost,failed):
                break
        return Result(lower,best,upper,'bounded',turn)
