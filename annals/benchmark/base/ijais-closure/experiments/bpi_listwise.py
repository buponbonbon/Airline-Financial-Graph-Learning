"""Fine-tune a masked listwise month scorer from a binary candidate scorer."""
import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from sklearn.preprocessing import StandardScaler

from .bpi_close_inputs import FEATURES


def panel(frame, scaler):
    """Pack candidate months into padded lists with one final review option."""
    frame = frame.sort_values(["id", "month"]).reset_index(drop=True)
    rows, receipt_ids = pd.factorize(frame.id, sort=False)
    slots = frame.groupby("id").cumcount().to_numpy()
    width = int(slots.max()) + 2
    values = np.zeros((len(receipt_ids), width, len(FEATURES) + 1), np.float32)
    allowed = np.zeros(values.shape[:2], dtype=bool)
    target = np.full(len(values), width - 1)
    months = np.full(values.shape[:2], -99999)

    values[rows, slots, :-1] = scaler.transform(frame[FEATURES])
    allowed[rows, slots] = True
    months[rows, slots] = frame.month
    correct = frame.correct.to_numpy()
    assert not frame.loc[correct, "id"].duplicated().any()
    target[rows[correct]] = slots[correct]
    values[:, -1, :-1] = values[:, :, :-1].sum(axis=1) / allowed.sum(axis=1)[:, None]
    values[:, -1, -1] = 1
    allowed[:, -1] = True
    return values, allowed, target, months


class NeuralScorer:
    def __init__(self, features, seed=716):
        rng = np.random.default_rng(seed)
        self.weights = [
            rng.normal(0, 0.2, (features, 32)).astype(np.float32),
            np.zeros(32, np.float32),
            rng.normal(0, 0.1, (32, 1)).astype(np.float32),
            np.zeros(1, np.float32),
        ]

    def score(self, values, mask):
        weight, bias, output_weight, output_bias = self.weights
        hidden = np.tanh(values @ weight + bias)
        return np.where(mask, (hidden @ output_weight + output_bias).squeeze(-1), -1e8), hidden

    def fit(self, values, mask, labels, objective, epochs, *, ignore=None):
        rng = np.random.default_rng(986)
        first_moment = [np.zeros_like(weight) for weight in self.weights]
        second_moment = [moment.copy() for moment in first_moment]
        step = 0
        for _ in range(epochs):
            for indices in np.array_split(rng.permutation(len(values)), min(48, len(values))):
                batch, allowed, target_slots = values[indices], mask[indices], labels[indices]
                scores, hidden = self.score(batch, allowed)
                target = np.zeros_like(scores)
                target[np.arange(len(batch)), target_slots] = 1
                probability = softmax(scores, axis=1) if objective == "list" else expit(scores)
                error = (np.where(allowed, probability - target, 0) / len(batch))[:, :, None]
                if ignore is not None:
                    error[ignore[indices]] = 0
                back = (error @ self.weights[2].T) * (1 - hidden * hidden)
                gradients = [
                    batch.reshape(-1, batch.shape[-1]).T @ back.reshape(-1, hidden.shape[-1]),
                    back.sum(axis=(0, 1)),
                    hidden.reshape(-1, hidden.shape[-1]).T @ error.reshape(-1, 1),
                    error.sum(axis=(0, 1)),
                ]
                step += 1
                for i, gradient in enumerate(gradients):
                    first_moment[i] = 0.9 * first_moment[i] + 0.1 * gradient
                    second_moment[i] = 0.999 * second_moment[i] + 0.001 * gradient * gradient
                    mean = first_moment[i] / (1 - 0.9 ** step)
                    variance = second_moment[i] / (1 - 0.999 ** step)
                    self.weights[i] -= 0.002 * mean / (np.sqrt(variance) + 1e-8)
        return self


def predict(train, test):
    scaler = StandardScaler().fit(train[FEATURES])
    values, mask, labels, _ = panel(train, scaler)
    test_values, test_mask, _, months = panel(test, scaler)
    model = NeuralScorer(values.shape[-1])
    model.fit(values, mask, labels, "binary", 12)
    model.fit(values, mask, labels, "list", 10)
    logits, _ = model.score(test_values, test_mask)
    scores = softmax(logits, axis=1)
    best_month = scores[:, :-1].argmax(axis=1)
    cases = np.arange(len(test_values))
    return months[cases, best_month], scores[cases, best_month]
