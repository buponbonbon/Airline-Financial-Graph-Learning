"""Check the bucket certificate against exact small finite-law linear programs."""
import itertools

import numpy as np
from scipy.optimize import linprog


def bucket_bound(automatic, transfers, failure):
    positive = np.maximum(transfers, 0)
    negative = np.maximum(-transfers, 0)
    p_sum = positive.sum()
    n_sum = negative.sum()
    p_mean = (positive @ failure) / p_sum if p_sum else 0.0
    n_mean = (negative @ failure) / n_sum if n_sum else 0.0
    both = max(0.0, p_mean + n_mean - 1)
    return (
        (1 - p_mean - n_mean + both) * abs(automatic)
        + (p_mean - both) * abs(automatic + p_sum)
        + (n_mean - both) * abs(automatic - n_sum)
        + both * abs(automatic + p_sum - n_sum)
    )


def maximum_over_joint_laws(automatic, transfers, failure):
    n = len(failure)
    states = np.asarray(list(itertools.product((0, 1), repeat=n)))
    objective = np.abs(automatic + states @ transfers.T).sum(axis=1)
    optimum = linprog(
        -objective, A_eq=np.vstack((np.ones(len(states)), states.T)),
        b_eq=np.r_[1, failure], method="highs",
    )
    assert optimum.success, optimum.message
    return -optimum.fun


def main():
    rng = np.random.default_rng(190127)
    for same_side in (False, True):
        for _ in range(250):
            transfer = rng.integers(-12, 13, 5)
            automatic = rng.integers(-18, 19)
            failure = rng.choice(np.linspace(0, 1, 11), size=len(transfer))
            if same_side:
                failure = np.where(transfer >= 0, failure[0], failure[1])
            bound = bucket_bound(automatic, transfer, failure)
            exact = maximum_over_joint_laws(np.array([automatic]), transfer[None, :], failure)
            assert bound + 1e-8 >= exact
            if same_side:
                assert np.isclose(exact, bound, atol=1e-8)
    for _ in range(200):
        transfer = np.zeros((4, 5))
        automatic = np.zeros(4)
        auto_values = rng.integers(1, 15, 3)
        for value in auto_values:
            u, v = rng.choice(4, size=2, replace=False)
            automatic[u] += value
            automatic[v] -= value
        review_values = rng.integers(1, 15, 5)
        for i, value in enumerate(review_values):
            u, v = rng.choice(4, size=2, replace=False)
            transfer[u, i] = value
            transfer[v, i] = -value
        failure = rng.choice(np.linspace(0, 1, 11), size=len(review_values))
        gross = auto_values.sum() + review_values @ failure
        bound = min(2 * gross, sum(
            bucket_bound(a, v, failure) for a, v in zip(automatic, transfer, strict=True)
        ))
        exact = maximum_over_joint_laws(automatic, transfer, failure)
        assert bound + 1e-8 >= exact
    print("250 heterogeneous and 250 same-side bucket laws checked; "
          "200 multi-bucket laws checked with the gross cap.")


if __name__ == "__main__":
    main()
