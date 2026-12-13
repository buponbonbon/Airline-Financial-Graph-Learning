"""Apply matched review rosters and evaluate them after decisions are fixed."""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from experiments.ablate_bpi import measure
from experiments.bpi_close_replay import automation_roster
from experiments.strong_additive import certified_additive

COVERAGES = (0.3,0.5,0.7)
SEEDS = (716,717,718,719,720)
FAMILIES = ("catboost","zhang","tabm","tabicl")


def roster(data, site, scores):
    batches = data["invoice"]
    amounts = np.abs(data["cents"])
    output, diagnostics = {}, []
    for month in np.unique(batches):
        batch = np.flatnonzero(batches == month)
        if site == "dinuba":
            batch = np.random.default_rng(716 + int(month)).permutation(batch)
        local = amounts[batch] / amounts[batch].sum()
        groups = np.array_split(np.argsort(local,kind="stable"),min(len(batch),10))
        for q in COVERAGES:
            count = round(q*len(batch))
            if site == "dinuba" and not 0 < count < len(batch):
                continue
            anchor = np.zeros(len(batch),bool)
            anchor[automation_roster(data["anchor"][batch],count,groups)] = True
            target = local[anchor].sum()
            bounds = (target-.005, target) if site == "bpi" else (max(0,target-.005),min(1,target+.005))
            for name, score in scores.items():
                confidence = np.asarray(score[batch], dtype=np.float64)
                cost = 1 - confidence
                if site == "dinuba":
                    if not np.ptp(confidence):
                        confidence = np.random.default_rng(716 + int(month)).uniform(size=len(batch))
                    cost = (confidence.max() - confidence) / max(np.ptp(confidence),1e-12)
                selected,gap = certified_additive(anchor,groups,cost,local,bounds)
                assert selected.sum() == count
                assert all(selected[g].sum() == anchor[g].sum() for g in groups)
                assert bounds[0]-1e-12 <= local[selected].sum() <= bounds[1]+1e-12
                output.setdefault((q,name),[]).append(batch[selected])
                diagnostics.append(dict(site=site,policy=name,coverage=q,intake_month=month,eligible=len(batch),
                                        automatic=count,matched_value_pct=100*local[selected].sum(),
                                        anchor_value_pct=100*target,solver_gap=gap))
    return {key:np.concatenate(indices) for key,indices in output.items()}, diagnostics


def original_rosters(root, site):
    if site == "dinuba":
        return {}
    output = {}
    for seed in SEEDS:
        folder = root / f"ijais-closure/results/bpi/seed{seed}"
        with np.load(folder/"rosters.npz") as records:
            for q in COVERAGES:
                for method in ("full_option","factorized_support","boosted_confidence"):
                    if method == "boosted_confidence" and seed != 716:
                        continue
                    output[q,f"{method}_{seed}"] = records[f"{q}_value_matched_{method}"]
    return output


def check_original(root, site, report):
    if site == "bpi":
        expected_rows = []
        for seed in SEEDS:
            path = root / f"ijais-closure/results/bpi/seed{seed}/ablation.csv"
            original = pd.read_csv(path).query("matching == 'value_matched' and scope == 'pooled'").copy()
            original = original[original.policy.isin(["boosted_confidence","full_option","factorized_support"]) & (
                original.policy.ne("boosted_confidence") | (original.seed==716))]
            original["policy"] += f"_{seed}"
            expected_rows.append(original)
        expected = pd.concat(expected_rows,ignore_index=True)
    else:
        expected = pd.read_csv(root / "independent-ap/dinuba/paid_boosted_result.csv")
        expected = expected[expected.policy.str.startswith("full_") | expected.policy.isin(
            ["direct_boosted","direct_boosted_times_amount"])]
    validated = expected.merge(report, on=["coverage","policy"],suffixes=("_old","_replay"),validate="1:1")
    assert len(validated) == len(expected), (site,len(validated),len(expected))
    for field in ("net_pct","gross_pct","value_pct","wrong","automatic"):
        assert np.allclose(validated[f"{field}_old"],validated[f"{field}_replay"],rtol=0,atol=1e-10), (site,field)
    print(site,"matched prior output rows",len(validated),flush=True)


def evaluate(args, site):
    with np.load(args.cache/f"{site}.npz") as records:
        data = dict(records)
    model_scores = {}
    for family in FAMILIES:
        with np.load(args.scores/f"{site}_{family}.npz") as archive:
            model_scores.update(dict(archive))
    quality = {k: 1.0-v.astype(np.float64) for k,v in model_scores.items()}
    with np.load(args.cache / f"{site}_matched.npz") as archive:
        quality.update(dict(archive))
    for model, score in (("histogram","platt_risk"),("lightgbm","lightgbm_platt_risk")):
        cost = model_scores[score] * np.abs(data["cents"])
        quality[f"zhang_{model}_topk"] = -cost / max(1,cost.max())
    if site == "dinuba":
        quality.update({key:data[key] for key in data if re.fullmatch(r"full_7\d\d",key)})
        quality.update(
            direct_boosted=data["anchor"], direct_boosted_times_amount=data["direct_boosted_times_amount"]
        )

    rosters, optimizer = roster(data,site,quality)
    rosters.update(original_rosters(args.work,site))
    for q in COVERAGES:
        assert len({len(selected) for (q2,_),selected in rosters.items() if q==q2})==1
    np.savez_compressed(args.out/f"{site}_committed_rosters.npz",
                        **{f"{q}_{name}":ind for (q,name),ind in rosters.items()})
    outcome_path = (args.work/"ijais-closure/cache_bpi/reference.npy" if site == "bpi"
                    else args.cache/"dinuba_reference.npy")
    reference = np.load(outcome_path)
    keep = np.ones(len(reference),bool)
    rows, sensitivity = [], []
    for (q,name),selected in rosters.items():
        seed = re.search(r"_(7\d\d)$",name)
        policy = name if seed is None else name[:-(len(seed[0]))]
        metrics = measure(data,reference,selected,keep)
        rows.append(dict(site=site,policy=name,family=policy,seed=int(seed[1]) if seed else None,coverage=q,
                         reviews=len(reference)-len(selected),**metrics))
        if q == 0.5:
            for month in np.unique(data["invoice"]):
                stat = measure(data,reference,selected,data["invoice"] != month)
                sensitivity.append(dict(site=site,policy=name,family=policy,coverage=q,
                                        omitted_intake_month=month,**stat))
    report = pd.DataFrame(rows)
    check_original(args.work,site,report)
    summary = report.groupby(["site","family","coverage"],as_index=False)[
        ["n","reviews","wrong","net_pct","gross_pct","value_pct"]].median()
    report.to_csv(args.out/f"{site}_results.csv",index=False,float_format="%.12g")
    summary.to_csv(args.out/f"{site}_medians.csv",index=False,float_format="%.12g")
    pd.DataFrame(sensitivity).to_csv(args.out/f"{site}_omit_month.csv",index=False,float_format="%.12g")
    pd.DataFrame(optimizer).to_csv(args.out/f"{site}_optimization.csv",index=False,float_format="%.12g")
    errors = reference != data["proposal"]
    if site == "bpi":
        quality["full_option_716"] = data["anchor"]
    pd.DataFrame([dict(site=site,policy=key,error_average_precision=average_precision_score(errors,-score))
                  for key,score in quality.items()]).to_csv(args.out/f"{site}_ranking.csv",index=False)
    print(summary.query("coverage==.5").round(6).to_string(index=False),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,default=Path(".."))
    parser.add_argument("--cache",type=Path,default=Path("cache"))
    parser.add_argument("--scores",type=Path,default=Path("scores"))
    parser.add_argument("--out",type=Path,default=Path("results"))
    parser.add_argument("--sites",nargs="+",choices=["bpi","dinuba"],default=["bpi","dinuba"])
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for site in args.sites:
        evaluate(args,site)
