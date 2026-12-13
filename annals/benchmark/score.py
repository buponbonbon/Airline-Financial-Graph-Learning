"""Fit published comparator models without accessing holdout reference dates."""
import argparse
import copy
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logit, softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEEDS = (716, 717, 718, 719, 720)


def catboost_scores(data, seed, balance):
    from catboost import CatBoostClassifier

    x, y = data["X_fit"], data["y_fit"]
    real = np.bincount(y, minlength=3)
    assert min(real) > 0
    rng = np.random.default_rng(seed)
    keep = np.arange(len(y))
    if balance:
        correct = np.flatnonzero(y == 0)
        cap = 3 * max(real[1:])
        keep = np.sort(np.r_[rng.choice(correct, min(len(correct), cap), replace=False),
                             np.flatnonzero(y != 0)])
    effective = np.bincount(y[keep], minlength=3)
    model = CatBoostClassifier(iterations=400, depth=5, learning_rate=0.04,
                               l2_leaf_reg=3, random_seed=seed, thread_count=1,
                               verbose=False, allow_writing_files=False, loss_function="MultiClass")
    model.fit(x[keep], y[keep])
    assert np.array_equal(model.classes_, [0,1,2])
    prior = np.log(real / effective)
    cal_logits = model.predict(data["X_cal"], prediction_type="RawFormulaVal") + prior
    temperature = minimize_scalar(
        lambda t: log_loss(data["y_cal"], softmax(cal_logits / t, axis=1), labels=[0,1,2]),
        bounds=(0.1,10), method="bounded"
    ).x
    test_logits = model.predict(data["X_test"], prediction_type="RawFormulaVal") + prior
    return softmax(test_logits / temperature, axis=1)[:, 1:].sum(axis=1), float(temperature)


def zhang_scores(data, model):
    model.fit(data["X_fit"], data["y_fit"] != 0)

    def logits(x):
        p = model.predict_proba(x)[:,1]
        return logit(np.clip(p,1e-6,1-1e-6)).reshape(-1,1)

    calibrator = LogisticRegression(C=1e3, max_iter=200, random_state=716)
    calibrator.fit(logits(data["X_cal"]), data["y_cal"] != 0)
    raw = model.predict_proba(data["X_test"])[:,1]
    calibrated = calibrator.predict_proba(logits(data["X_test"]))[:,1]
    return raw, calibrated


def zhang_comparisons(data):
    from lightgbm import LGBMClassifier

    histogram = HistGradientBoostingClassifier(
        max_iter=120, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.,
        random_state=716, early_stopping=False
    )
    lightgbm = LGBMClassifier(n_estimators=120, num_leaves=15, min_child_samples=20,
                              learning_rate=0.1, reg_lambda=1., random_state=716,
                              n_jobs=1, verbosity=-1)
    hist_raw, hist_platt = zhang_scores(data,histogram)
    lgbm_raw, lgbm_platt = zhang_scores(data,lightgbm)
    return {"histogram_risk":hist_raw, "platt_risk":hist_platt,
            "lightgbm_risk":lgbm_raw, "lightgbm_platt_risk":lgbm_platt}


def tabm_scores(data, seed):
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits
    from tabm import TabM

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    scaler = StandardScaler().fit(data["X_fit"])

    def tensor(data_matrix):
        scaled = scaler.transform(data_matrix).clip(-8,8)
        return torch.from_numpy(scaled.astype("float32"))

    x = tensor(data["X_fit"])
    cal = tensor(data["X_cal"])
    test = tensor(data["X_test"])
    y = torch.from_numpy((data["y_fit"] != 0).astype("float32"))
    model = TabM.make(n_num_features=x.shape[1], d_out=1, n_blocks=2,
                      d_block=128, k=8, dropout=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)

    def predict(batch):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(part).sigmoid().mean(dim=1).squeeze(-1)
                              for part in batch.split(1024)]).numpy()

    checkpoint = None
    best_loss = float("inf")
    best_epoch = 0
    for epoch in range(80):
        model.train()
        for idx in torch.randperm(len(x)).split(256):
            optimizer.zero_grad()
            logits = model(x[idx]).squeeze(-1)
            target = y[idx,None].expand_as(logits)
            loss = binary_cross_entropy_with_logits(logits, target)
            loss.backward()
            optimizer.step()
        error = log_loss(data["y_cal"] != 0,predict(cal),labels=[False,True])
        if error < best_loss - 1e-6:
            best_loss = error
            checkpoint = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
        if epoch + 1 - best_epoch >= 12:
            break
    model.load_state_dict(checkpoint)
    return predict(test), best_epoch


def icl_scores(data, checkpoint):
    from tabicl import TabICLClassifier

    x, y = data["X_fit"], (data["y_fit"] != 0)
    if len(y)>2048:
        context, _ = train_test_split(np.arange(len(y)),train_size=2048,
                                      stratify=y,random_state=716)
    else:
        context = np.arange(len(y))
    model = TabICLClassifier(
        n_estimators=2, device="cpu", model_path=checkpoint, allow_auto_download=False,
        random_state=716, batch_size=1, n_jobs=2, kv_cache=True, verbose=False,
    )
    model.fit(x[context],y[context])
    batches = [data["X_test"][start:start+1024] for start in range(0,len(data["X_test"]),1024)]
    predictions = []
    for step, batch in enumerate(batches,1):
        predictions.append(model.predict_proba(batch)[:,1])
        if step % 5 == 0 or step == len(batches):
            print("TabICLv2 batches", step,len(batches),flush=True)
    return np.concatenate(predictions), len(context)


def run(cache, site, family, out, checkpoint):
    data = dict(np.load(cache / f"{site}.npz"))
    if family=="zhang":
        scores = zhang_comparisons(data)
    elif family=="catboost":
        scores = {}
        for seed in SEEDS:
            for sampled in (True,False):
                prediction, temp = catboost_scores(data,seed,sampled)
                name = f"catboost_{'undersample' if sampled else 'full'}_{seed}"
                print(site,name,"temperature",round(temp,3),flush=True)
                scores[name] = prediction
    elif family=="tabm":
        scores = {}
        for seed in SEEDS:
            prediction, epoch = tabm_scores(data,seed)
            print(site,"TabM seed",seed,"best epoch",epoch,flush=True)
            scores[f"tabm_{seed}"] = prediction
    else:
        prediction, n = icl_scores(data,checkpoint)
        print(site,"TabICLv2 context",n,flush=True)
        scores = {"tabiclv2":prediction}
    assert all(s.shape==(len(data["X_test"]),) and np.isfinite(s).all() for s in scores.values())
    assert all(((0<=s)&(s<=1)).all() for s in scores.values())
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/f"{site}_{family}.npz",**scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=Path("cache"))
    parser.add_argument("--out",type=Path,default=Path("scores"))
    parser.add_argument("--sites",nargs="+",choices=["bpi","dinuba"],default=["bpi","dinuba"])
    parser.add_argument("--family",choices=["zhang","catboost","tabm","tabicl"],required=True)
    parser.add_argument("--checkpoint",type=Path,default=Path("models/tabicl-classifier-v2-20260212.ckpt"))
    args = parser.parse_args()
    for site in args.sites:
        run(args.cache,site,args.family,args.out,args.checkpoint)
