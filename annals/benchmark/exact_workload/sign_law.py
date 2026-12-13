"""Test simultaneous equality with twice gross via common sign masses."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix

OLD = Path(__file__).resolve().parents[1] / "direct_roster"
sys.path.insert(0, str(OLD))
from quantile_review import Risk, base_constraints, deciles  # noqa: E402


@dataclass
class Check:
    verdict: str
    upper_scale: float | None
    constraints: int
    iterations: int
    seconds: float


def subset_sums(q):
    values = np.zeros((len(q), 1 << q.shape[1]))
    for b in range(q.shape[1]):
        step = 1 << b
        values[:, step : 2 * step] = values[:, :step] + q[:, b, None]
    return values


def zeta(values, bits):
    summed = values.copy()
    for b in range(bits):
        step = 1 << b
        blocks = summed.reshape(-1, 2 * step)
        blocks[:, step:] += blocks[:, :step]
    return summed


class Problem:
    def __init__(self, cents, proposal, target, probability):
        self.period, all_position = np.unique(np.r_[proposal, target.ravel()], return_inverse=True)
        self.bits = len(self.period)
        if self.bits > 14:
            raise ValueError("Full sign enumeration is restricted to 14 period buckets")
        self.count = 1 << self.bits
        self.signs = np.arange(self.count, dtype=np.int32)
        self.full = self.count - 1
        self.pos = all_position[: len(cents)]
        target_pos = all_position[len(cents) :].reshape(target.shape)
        prob = np.where(target_pos != self.pos[:, None], probability, 0.0)
        self.mass = np.zeros((len(cents), self.bits))
        np.add.at(self.mass, (np.arange(len(cents))[:, None], target_pos), prob)
        self.positive = cents > 0
        self.groups = []
        # Share the subset-sum work between untreated and treated roster screens.
        self.sums = subset_sums(self.mass) if len(self.mass)<=1800 else None
        for src in range(self.bits):
            for positive in (False, True):
                cases = np.flatnonzero((self.pos == src) & (self.positive == positive))
                if not len(cases):
                    continue
                valid = ((self.signs >> src) & 1) == positive
                opposite = self.signs ^ self.full if positive else self.signs
                self.groups.append((cases, src, valid, opposite))

    def row_subsets(self,cases):
        for start in range(0,len(cases),160):
            row=cases[start:start+160]
            yield row,(subset_sums(self.mass[row]) if self.sums is None else self.sums[row])

    def demand(self, adjustment):
        demands = []
        for cases, _, _, _ in self.groups:
            local=np.zeros(self.count)
            for selected,values in self.row_subsets(cases):
                local=np.maximum(local,(values*adjustment[selected,None]).max(axis=0))
            demands.append(local)
        return demands

    def constraint(self, group_idx, subset):
        _, _, valid, opposite = self.groups[group_idx]
        return valid & ((opposite & subset) != 0)

    def gaps(self, gamma, demand):
        for (_, _, valid, opposite), required in zip(self.groups, demand):
            sub = np.where(valid, gamma, 0.0)
            capacities = zeta(sub[opposite], self.bits)
            available = capacities[-1] - capacities[self.signs ^ self.full]
            yield required - available

    def check(self, adjustment, seconds=25.0, core_size=None):
        start = monotonic()
        self.witness = None
        demands = self.demand(adjustment)
        subset_map = self.signs
        divisor = 1
        if core_size is not None and core_size < self.bits:
            # Search a subset of admissible laws with uniform independent
            # tail signs, and verify all constraints on the full network.
            weight = (self.mass * adjustment[:, None]).sum(axis=0)
            weight += np.bincount(self.pos,weights=self.mass.sum(axis=1)*adjustment,minlength=self.bits)
            core = np.argsort(-weight,kind="stable")[:core_size]
            subset_map = np.bitwise_or.reduce(((self.signs[:,None] >> core) & 1)
                         << np.arange(len(core)),axis=1)
            divisor = 1 << (self.bits-len(core))
        width = 1 + int(subset_map.max())
        entries = set()
        rows = []

        def add(group, subset):
            key = (group, int(subset))
            if key not in entries and demands[group][subset] > 0:
                entries.add(key)
                allowed = np.bincount(subset_map,weights=self.constraint(*key),minlength=width)/divisor
                rows.append(np.r_[-allowed, demands[group][subset]])

        for group, (_, src, _, _) in enumerate(self.groups):
            add(group, self.full ^ (1 << src))
            for target in range(self.bits):
                if target != src:
                    add(group, 1 << target)
        equality = np.r_[np.ones(width), 0.0][None, :]
        objective = np.r_[np.zeros(width), -1.0]
        time_left = seconds - (monotonic() - start)
        tries = 0
        rho = None
        while time_left > 0.01:
            tries += 1
            fit = linprog(objective, A_ub=csr_matrix(rows) if rows else None,
                b_ub=np.zeros(len(rows)) if rows else None, A_eq=equality, b_eq=[1.],
                bounds=[(0., None)] * width + [(0., 1.)], method="highs",
                options={"time_limit":time_left, "primal_feasibility_tolerance":1e-9,
                         "dual_feasibility_tolerance":1e-9})
            if not fit.success:
                break
            rho = fit.x[-1]
            if rho < 1 - 1e-7:
                return Check("strict_gap" if divisor == 1 else "unresolved",float(rho) if divisor == 1 else None,len(rows),tries,monotonic()-start)
            gamma = fit.x[:-1][subset_map]/divisor
            worst = 0.0
            for g, gap in enumerate(self.gaps(gamma,demands)):
                worst = max(worst, float(gap.max()))
                top = np.flatnonzero(gap > 1e-8)
                if len(top) > 10:
                    top = top[np.argsort(-gap[top],kind="stable")[:10]]
                for subset in top:
                    add(g, subset)
            if worst <= 1e-8:
                self.witness = gamma
                return Check("attained",float(rho),len(rows),tries,monotonic()-start)
            time_left = seconds - (monotonic() - start)
        return Check("unresolved",None if rho is None else float(rho),len(rows),tries,monotonic()-start)


    def essential(self):
        """Cases that must be reviewed for this sign law to remain feasible."""
        if self.witness is None:
            raise ValueError("This test requires a validated sign law")
        must_review = np.zeros(len(self.pos),dtype=bool)
        for cases,_,valid,opposite in self.groups:
            sub = np.where(valid,self.witness,0.)
            caps = zeta(sub[opposite],self.bits)
            available = caps[-1] - caps[self.signs ^ self.full]
            for selected,values in self.row_subsets(cases):
                must_review[selected] = np.any(values > available + 1e-8,axis=1)
        return must_review


def gross_roster(risk, cents, seconds=9):
    n = len(cents)
    groups = deciles(cents)
    span = (n-round(.8*n), n-round(.2*n))
    matrix, low, high = base_constraints(risk, groups, *span, 100., 40., None)
    opt = milp(-risk.success*risk.gross,integrality=np.ones(n),bounds=Bounds(0,1),
        constraints=LinearConstraint(csr_matrix(matrix),low,high),
        options={"time_limit":seconds,"mip_rel_gap":.0001})
    if opt.x is None:
        return None, None
    selected = opt.x.round().astype(bool)
    count = selected.sum()
    value = risk.metrics(selected)[-1]
    if not(span[0] <= count <= span[1] and value >= 40 - 1e-7 and all(
           abs(selected[g].sum()-len(g)*selected.mean()) <= 1+1e-7 for g in groups)):
        return None, None
    return selected, opt.mip_gap


def batch(job):
    path, month, seconds = job
    with np.load(path) as data:
        keep = data["month"] == month
        x = [data[k][keep] for k in ("cents","proposal","targets","posterior")]
    cents = x[0]
    full = Problem(*x)
    def verify(adjustment):
        for core in (6,8):
            ready = full.check(adjustment,min(8,seconds),core)
            if ready.verdict == "attained":
                return vars(ready)|{"sign_core":core}
        return vars(full.check(adjustment,seconds))|{"sign_core":full.bits}

    table = [{"site":path.name.removesuffix("-choices.npz"),"month":month,"n":len(cents),
              "buckets":full.bits,"choice":"all_auto", **verify(np.ones(len(cents)))}]
    risk = Risk(*x,.9)
    roster, gap = gross_roster(risk,cents)
    if roster is not None:
        net,gross,value = risk.metrics(roster)
        checked = verify(1-.9*roster)
        detail = {}
        if checked["verdict"]=="attained":
            essential = full.essential()
            assert np.all(roster[essential])
            groups = deciles(cents)
            count = sum(int(roster[g].sum())*int((~roster[g]).sum()) for g in groups)
            preserved = sum(int((roster[g]&~essential[g]).sum())*int((~roster[g]).sum()) for g in groups)
            detail = {"must_review":int(essential.sum()),"fixed_count_decile_swaps":count,
                      "certified_equal_decile_swaps":preserved}
        table.append({**{k:table[0][k] for k in ("site","month","n","buckets")},
                      "choice":"gross_roster","reviews":int(roster.sum()),"gross":gross,"value":value,
                      "separate_net":net,"gross_solver_rel_gap":gap,**checked,**detail})
    for row in table:
        print(row,flush=True)
    return table


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=OLD/"2026-cached/vendor")
    parser.add_argument("--seconds", type=float, default=25)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("full_certificate.csv"))
    args=parser.parse_args()
    jobs = [(path,m,args.seconds) for path in sorted(args.cache.glob("*-choices.npz")) for m in range(1,6)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results=[row for rec in pool.map(batch,jobs) for row in rec]
    pd.DataFrame(results).to_csv(args.out,index=False,float_format="%.8g")
