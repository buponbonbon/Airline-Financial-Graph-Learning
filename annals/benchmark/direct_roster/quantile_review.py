"""Workload certificates for signed transfers with decision-dependent marginals."""

from dataclasses import dataclass
from time import monotonic

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack


TOL = 1e-7


def weighted_rows(cases, weights, n):
    return np.bincount(cases, weights=weights, minlength=n)


class Bucket:
    """Two residual probabilities per signed contribution and its threshold cuts."""

    def __init__(self, idx, weight, q, positive, success, n):
        self.idx, self.weight, self.q, self.positive, self.n = idx, weight, q, positive, n
        self.post = q * (1 - success)
        max_pos = q[positive].max(initial=0)
        max_neg = q[~positive].max(initial=0)
        self.linear = max_pos + max_neg <= 1
        initial = lambda p: -weight * (~positive & (p > 0))
        self.before_zero = initial(q)
        self.after_zero = initial(self.post) - self.before_zero
        probabilities = np.r_[q, self.post]
        locations = np.where(np.tile(positive, 2), 1-probabilities, probabilities)
        self.order = np.argsort(locations, kind="stable")
        self.locations = locations[self.order]
        self.jump_weights = np.tile(weight, 2) * (probabilities > 0)

    def terms(self, threshold):
        def signed_integral(p):
            positive = p - 2*np.maximum(threshold + p - 1, 0)
            negative = 2*np.minimum(threshold, p) - p
            return self.weight * np.where(self.positive, positive, negative)
        no_review = signed_integral(self.q)
        return no_review, signed_integral(self.post)-no_review

    def cut(self, threshold):
        no_review, change = self.terms(threshold)
        return float(no_review.sum()), weighted_rows(self.idx, change, self.n)

    def separation(self, reviews):
        x = reviews[self.idx]
        if self.linear:
            expected = self.weight * (self.q + (self.post-self.q)*x)
            return float(expected.sum()), None
        q0 = self.before_zero.sum() + self.after_zero @ x
        jumps = (self.jump_weights * np.r_[1-x, x])[self.order].cumsum()
        crossing = np.searchsorted(jumps, -q0, side="left")
        threshold = float(self.locations[crossing]) if crossing < len(jumps) else 1.
        a, c = self.terms(threshold)
        return float(a.sum() + c@x), threshold


class Risk:
    """Conditional monetary surrogate for common proposals and costs."""

    def __init__(self, cents, proposal, all_targets, probability, success):
        self.n = n = len(cents)
        self.success = success
        self.absval = np.abs(cents).astype(float)
        self.absval *= 100 / self.absval.sum()
        option_i, option_j = np.nonzero((all_targets != proposal[:, None]) & (probability > 0))
        q = probability[option_i, option_j]
        targets = all_targets[option_i, option_j]
        self.gross = self.absval * weighted_rows(option_i, q, n)
        src = proposal[option_i]
        case_pos = cents[option_i] > 0
        indices = np.tile(option_i, 2)
        weights = self.absval[indices]
        bucket_id = np.r_[src, targets]
        prob = np.r_[q,q]
        pos = np.r_[case_pos,~case_pos]
        # Combine the mutually exclusive wrong alternatives for each case's proposal bucket.
        grouped = np.lexsort((indices, bucket_id))
        i, b, w, q, s = (v[grouped] for v in (indices,bucket_id,weights,prob,pos))
        split = np.flatnonzero((i[1:] != i[:-1]) | (b[1:] != b[:-1]))+1
        start = np.r_[0,split] if len(i) else np.array([],dtype=int)
        q = np.minimum(np.add.reduceat(q,start), 1)
        merged = (i[start],b[start],w[start],q,s[start])
        self.buckets = []
        self.by_period = {}
        self.linear_risk = np.zeros(n)
        banks = np.split(np.arange(len(start)),np.flatnonzero(np.diff(merged[1]))+1)
        for bank in banks:
            if not len(bank):
                continue
            ids, period, val, chance, plus = (v[bank] for v in merged)
            bucket = Bucket(ids,val,chance,plus,success,n)
            self.by_period[period[0]] = bucket
            if bucket.linear:
                self.linear_risk += weighted_rows(ids, val*chance,n)
            else:
                self.buckets.append(bucket)
        self.all_buckets = sum(bool(len(bank)) for bank in banks)

    def metrics(self, review):
        gross = float(self.gross @ (1-self.success*review))
        net = float(self.linear_risk @ (1-self.success*review))
        net += sum(b.separation(review)[0] for b in self.buckets)
        auto_value = float(self.absval @ (1-review))
        return np.array([net,gross,auto_value])


@dataclass
class Solution:
    review: np.ndarray | None
    minimum: int | None
    optimal: bool
    status: str
    iterations: int
    seconds: float


def base_constraints(risk, groups, count_floor, count_ceiling, gross, value, band):
    n = risk.n
    reviews = np.ones(n)
    matrix = [reviews, -risk.success*risk.gross, -risk.absval]
    total = risk.absval.sum()
    low = [count_floor, -np.inf, value-total]
    high = [count_ceiling, gross-risk.gross.sum(), value+band-total if band is not None else np.inf]
    for group in groups:
        row = np.full(n,-len(group)/n)
        row[group] += 1
        matrix.append(row)
        low.append(-1)
        high.append(1)
    return matrix,low,high


def solve(risk, groups, caps, span, seconds=15., use_gross=False, incumbent=None,
          fixed_band=None):
    start = monotonic()
    net,gross,value = caps
    n = risk.n
    constrained = min(gross,net/2) if use_gross else gross
    k = 0 if use_gross else len(risk.buckets)
    width = n+k
    fixed = fixed_band is not None
    value = fixed_band[0] if fixed else value
    band = fixed_band[1]-fixed_band[0] if fixed else None
    rows,low,high = base_constraints(risk, groups,*span,constrained,value,band)
    rows = [np.r_[r,np.zeros(k)] for r in rows]
    if not use_gross:
        rows.append(np.r_[-risk.success*risk.linear_risk,np.ones(k)])
        low.append(-np.inf)
        high.append(net-risk.linear_risk.sum())
    visited = set()

    def add(b, threshold):
        pair = b, threshold
        if pair in visited:
            return False
        visited.add(pair)
        c, v = risk.buckets[b].cut(threshold)
        row = np.r_[v,np.zeros(k)]
        row[n+b] = -1
        rows.append(row)
        low.append(-np.inf)
        high.append(-c)
        return True

    for b, bucket in [] if use_gross else enumerate(risk.buckets):
        add(b, 0.)
        add(b, 1.)
        for x in (np.zeros(n),np.ones(n),np.full(n,.5)):
            add(b, bucket.separation(x)[1])

    if incumbent is not None:
        x = incumbent.astype(float)
        assert span[0] <= x.sum() <= span[1]
        assert np.allclose(x,x.round())
        assert all(abs(x[g].sum()-len(g)*x.mean())<=1+TOL for g in groups)
        e,g,v = risk.metrics(x)
        assert (2*g if use_gross else e) <= net+TOL and g <= gross+TOL
        assert v >= value-TOL and (not fixed or v <= value+band+TOL)
        high[0] = min(high[0], x.sum())
        incumbent = x.astype(bool)
    minimum = span[0]
    bounds = Bounds(np.zeros(width),np.r_[np.ones(n),np.full(k,np.inf)])
    integrality = np.r_[np.ones(n,dtype=int),np.zeros(k,dtype=int)]
    if fixed:
        objective = (np.r_[-risk.success*risk.linear_risk,np.ones(k)] if not use_gross
                     else -2*risk.success*risk.gross)
        const_obj = risk.linear_risk.sum() if not use_gross else 2*risk.gross.sum()
        best_cost = np.inf if incumbent is None else risk.metrics(incumbent)[0 if not use_gross else 1]*(1 if not use_gross else 2)
        opt_floor = -np.inf
    else:
        objective = np.r_[np.ones(n),np.zeros(k)]
    for it in range(1,81):
        left = seconds-(monotonic()-start)
        if left <= 0.001:
            break
        opt = milp(objective,integrality=integrality,bounds=bounds,
                   constraints=LinearConstraint(vstack([csr_matrix(r) for r in rows]).tocsc(),low,high),
                   options={"time_limit":left,"mip_rel_gap":0,"presolve":True})
        if opt.status == 2:
            if incumbent is None:
                return Solution(None,None,True,"infeasible",it,monotonic()-start)
            if high[0] >= incumbent.sum():
                raise RuntimeError("MILP excluded checked incumbent")
            return Solution(incumbent,int(incumbent.sum()),True,"optimal",it,monotonic()-start)
        dual = getattr(opt,"mip_dual_bound",None)
        if dual is not None and np.isfinite(dual):
            if fixed:
                opt_floor = max(opt_floor,dual + const_obj)
            else:
                minimum = max(minimum,int(np.ceil(dual-1e-6)))
        if opt.x is None:
            break
        review = opt.x[:n].round().astype(bool)
        missing = []
        for b, bucket in [] if use_gross else enumerate(risk.buckets):
            risk_b, threshold = bucket.separation(review)
            if risk_b > opt.x[n+b]+TOL:
                missing.append((b,threshold))
        e,g,v = risk.metrics(review)
        has_budget = span[0] <= review.sum() <= span[1]
        is_balanced = all(abs(review[x].sum()-len(x)*review.mean())<=1+TOL for x in groups)
        passes = (2*g if use_gross else e) <= net+TOL and g <= constrained+TOL and v >= value-TOL
        passes &= not fixed or v <= value+band+TOL
        added = sum(add(*entry) for entry in missing)
        if has_budget and is_balanced and passes:
            if fixed:
                cost = 2*g if use_gross else e
                if cost < best_cost:
                    best_cost,incumbent = cost,review
                if best_cost<=opt_floor+TOL:
                    return Solution(incumbent,span[0],True,"optimal",it,monotonic()-start)
            else:
                if incumbent is None or review.sum()<incumbent.sum():
                    incumbent = review
                if minimum >= incumbent.sum():
                    return Solution(incumbent,int(incumbent.sum()),True,"optimal",it,monotonic()-start)
                high[0] = int(incumbent.sum())-1
                continue
        if not added:
            break
    return Solution(incumbent,minimum,False,"time_or_tolerance",it,monotonic()-start)


def deciles(cents):
    return np.array_split(np.argsort(np.abs(cents),kind="stable"),10)


def menu_ranking(score,groups,total):
    ends = np.cumsum([len(group) for group in groups])
    ranks = [g[np.argsort(-score[g],kind="stable")] for g in groups]
    for count in total:
        quotas = np.diff(np.r_[0,np.rint(count*ends/len(score)).astype(int)])
        review = np.ones(len(score),dtype=bool)
        for ranked, q in zip(ranks,quotas):
            review[ranked[:q]] = False
        yield review
