"""Value-matched swap search for signed company-month error."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.special import ndtr


@dataclass
class Moments:
    mean: np.ndarray
    var: np.ndarray
    gross: np.ndarray
    value: np.ndarray


def moments(receipt, month, cents, company, pmf, offsets):
    value = np.abs(cents) / np.abs(cents).sum()
    signed = np.sign(cents) * value
    month_index = receipt[:, None] + offsets
    first = month_index.min()
    width = month_index.max() - first + 1
    layer = company * width
    row = np.arange(len(cents))
    alternatives = layer[:, None] + month_index - first
    chosen = layer + month - first

    mean = np.zeros((len(cents), (company.max() + 1) * width))
    var = mean.copy()
    mean[row[:, None], alternatives] = -signed[:, None] * pmf
    mean[row, chosen] += signed
    var[row[:, None], alternatives] = signed[:, None] ** 2 * pmf * (1 - pmf)
    match = pmf[row, month - receipt - offsets[0]]
    return Moments(mean=mean, var=var, gross=value * (1 - match), value=value)


def aggregate_loss(mean, var, kind):
    if kind == "mean":
        return np.abs(mean).sum(axis=-1)
    if kind == "rms":
        return np.sqrt(mean ** 2 + np.maximum(var, 0)).sum(axis=-1)
    sigma = np.sqrt(np.maximum(var, 0))
    ratio = np.divide(mean, sigma, out=np.zeros_like(mean), where=sigma > 0)
    folded = (np.sqrt(2 / np.pi) * sigma * np.exp(-0.5 * ratio ** 2)
              + mean * (2 * ndtr(ratio) - 1))
    return np.where(sigma > 0, folded, np.abs(mean)).sum(axis=-1)


def cancellation_edges(data, width=48, *, dependence_robust=False):
    """Build a fixed disjoint matching in each bucket without outcome labels."""
    row_indices, col_indices, weights = [], [], []
    for contribution in data.mean.T:
        positive = np.flatnonzero(contribution > 0)
        negative = np.flatnonzero(contribution < 0)
        left = positive[np.argsort(-contribution[positive], kind="stable")[:width]]
        right = negative[np.argsort(contribution[negative], kind="stable")[:width]]
        q_left = contribution[left] / data.value[left]
        q_right = -contribution[right] / data.value[right]
        if dependence_robust:
            overlap = np.maximum(q_left[:, None] + q_right - 1, 0)
        else:
            overlap = q_left[:, None] * q_right
        score = np.minimum(data.value[left, None], data.value[right]) * overlap
        used_left, used_right = set(), set()
        for pick in np.argsort(-score.ravel(), kind="stable"):
            i, j = np.unravel_index(pick, score.shape)
            if score[i, j] <= 0:
                break
            if i in used_left or j in used_right:
                continue
            used_left.add(i)
            used_right.add(j)
            row_indices.extend((left[i], right[j]))
            col_indices.extend((right[j], left[i]))
            weights.extend((score[i, j], score[i, j]))
            if min(len(left), len(right)) == len(used_left):
                break
    n = len(data.value)
    return coo_matrix((weights, (row_indices, col_indices)), shape=(n, n)).tocsr()


def _best(values, ids, width):
    return ids[np.argsort(values[ids], kind="stable")[:width]]


def improve(roster, groups, data, kind, amount_anchor, gross_cap=np.inf, steps=40, width=8,
            edges=None, *, prior_mean=0, prior_var=0, value_limits=None):
    """Improve a feasible initial roster while keeping its counts in each group."""
    keep = roster.copy()
    mu = prior_mean + data.mean[keep].sum(axis=0)
    var = prior_var + data.var[keep].sum(axis=0)
    gross = data.gross[keep].sum()
    value = data.value[keep].sum()
    low, high = value_limits if value_limits is not None else (amount_anchor - .005, amount_anchor + .005)
    gross_weight = 0.25

    for _ in range(steps):
        if kind == "paired_bound":
            related = edges @ keep
            removal = -data.gross + related
            addition = data.gross - related
        elif kind == "additive":
            removal = -data.gross
            addition = data.gross
        else:
            removal = aggregate_loss(mu - data.mean, var - data.var, kind) - gross_weight * data.gross
            addition = aggregate_loss(mu + data.mean, var + data.var, kind) + gross_weight * data.gross
        drops, adds = [], []
        for group in groups:
            old = _best(removal, group[keep[group]], width)
            new = _best(addition, group[~keep[group]], width)
            drops.append(np.repeat(old, len(new)))
            adds.append(np.tile(new, len(old)))
        drop, add = np.concatenate(drops), np.concatenate(adds)
        value_candidates = value - data.value[drop] + data.value[add]
        gross_candidates = gross - data.gross[drop] + data.gross[add]
        valid = ((value_candidates >= low - 1e-14) & (value_candidates <= high + 1e-14) &
                 (gross_candidates <= gross_cap + 1e-14))
        drop, add, gross_candidates = drop[valid], add[valid], gross_candidates[valid]
        if not len(drop):
            break
        if kind == "paired_bound":
            reward = related[keep].sum() / 2
            reward_change = related[add] - related[drop] - np.asarray(edges[drop, add]).ravel()
            scores = gross_candidates - reward - reward_change
            current = gross - reward
        elif kind == "additive":
            scores = gross_candidates
            current = gross
        else:
            means = mu - data.mean[drop] + data.mean[add]
            variances = var - data.var[drop] + data.var[add]
            scores = aggregate_loss(means, variances, kind) + gross_weight * gross_candidates
            current = aggregate_loss(mu, var, kind) + gross_weight * gross
        index = np.argmin(scores)
        if scores[index] >= current - 1e-12:
            break
        i, j = drop[index], add[index]
        keep[i], keep[j] = False, True
        mu += data.mean[j] - data.mean[i]
        var += data.var[j] - data.var[i]
        gross = gross_candidates[index]
        value += data.value[j] - data.value[i]

    assert all(keep[group].sum() == roster[group].sum() for group in groups)
    assert low - 1e-12 <= data.value[keep].sum() <= high + 1e-12
    assert data.gross[keep].sum() <= gross_cap + 1e-12
    return keep
