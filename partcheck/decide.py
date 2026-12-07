"""Turn the three checks into one score per part.

    own score = logistic(offset + a * outline + b * CAD match)
    score     = logistic(offset + a * outline + b * CAD match + c * (likeness to twins - neutral likeness))

The logistic function squeezes a sum into 0 to 1. At 0.5 and above the part counts as present.

Twins are parts of the same kind. A twin's opinion counts as much as we believe, from its own score,
that the twin is there. A clearly present bolt can therefore confirm or convict the bolt next to it,
but a row of empty holes cannot vouch for each other. Parts without twins keep their own score.

The five numbers were fitted by stress_test.py on variants of the two unedited photos.
"""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

WEIGHTS_FILE = Path(__file__).with_name("weights.json")
DOUBT = (0.3, 0.7)   # scores in between are flagged for a look by eye


@dataclass
class Evidence:
    """What the three checks found in one photo. One entry per measured part, in the order of `parts`."""
    parts: list
    outline: np.ndarray
    cad_match: np.ndarray
    likeness: np.ndarray     # parts x parts: how alike two parts look in the photo
    twins: np.ndarray        # parts x parts: True if two parts are the same kind


@dataclass
class Weights:
    offset: float
    outline: float
    cad_match: float
    twins: float
    neutral: float

    @classmethod
    def load(cls, path=WEIGHTS_FILE):
        return cls(**json.loads(Path(path).read_text()))

    def save(self, path=WEIGHTS_FILE):
        Path(path).write_text(json.dumps({k: round(float(v), 3) for k, v in asdict(self).items()}, indent=2) + "\n")


def logistic(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def score_parts(evidence, weights):
    """Return the score of every part, and its average likeness to its twins (NaN without twins)."""
    own = _own(evidence, weights)
    votes = evidence.twins * logistic(own)
    total = votes.sum(1)
    opinion = (votes * (evidence.likeness - weights.neutral)).sum(1) / np.maximum(1, total)
    likeness = np.full(len(total), np.nan)
    asked = evidence.twins.any(1)
    likeness[asked] = (votes * evidence.likeness).sum(1)[asked] / total[asked]
    return logistic(own + weights.twins * opinion), likeness


def _own(evidence, weights):
    return weights.offset + weights.outline * evidence.outline + weights.cad_match * evidence.cad_match


def fit_weights(samples, rounds=8, calm=3e-4):
    """Fit the five numbers by logistic regression on a list of (Evidence, present), one True/False per part.

    Present and absent parts count equally in total, however many there are of each. The votes of the
    twins depend on the numbers themselves, so this fits, updates the votes and repeats.
    """
    present = np.concatenate([np.asarray(p, bool) for _, p in samples])
    importance = np.where(present, 0.5 / present.sum(), 0.5 / (~present).sum())
    weights = Weights(-9, 7, 12, 0, 0.5)
    for _ in range(rounds):
        table = np.concatenate([_columns(evidence, weights) for evidence, _ in samples])
        a, b, c, d, e = _logistic_regression(table, present, importance, calm)
        weights = Weights(a, b, c, d, e / d if abs(d) > 1e-6 else 0.5)
    return weights


def _columns(evidence, weights):
    votes = evidence.twins * logistic(_own(evidence, weights))
    total = np.maximum(1, votes.sum(1))
    return np.stack([np.ones(len(evidence.parts)), evidence.outline, evidence.cad_match,
                     (votes * evidence.likeness).sum(1) / total, -votes.sum(1) / total], 1)


def _logistic_regression(table, present, importance, calm, steps=60):
    """Newton's method. A little ridge (`calm`) keeps the numbers moderate even if the data separates perfectly."""
    numbers = np.zeros(table.shape[1])
    ridge = np.diag([0.0] + [2 * calm] * (table.shape[1] - 1))
    for _ in range(steps):
        p = logistic(table @ numbers)
        gradient = table.T @ (importance * (p - present)) + ridge @ numbers
        curvature = (table * (importance * p * (1 - p))[:, None]).T @ table + ridge + 1e-9 * np.eye(len(numbers))
        step = np.linalg.solve(curvature, gradient)
        numbers = numbers - step * min(1.0, 5.0 / max(np.abs(step).max(), 1e-12))
    return numbers
