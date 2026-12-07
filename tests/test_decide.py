import numpy as np
import pytest

from partcheck.decide import Evidence, Weights, fit_weights, score_parts

W = Weights(offset=-8.5, outline=7, cad_match=10, twins=5, neutral=0.7)


def evidence(outline, cad_match, likeness=None, twins=True):
    n = len(outline)
    same = np.full((n, n), twins)
    np.fill_diagonal(same, False)
    likeness = np.eye(n) if likeness is None else np.array(likeness, float)
    return Evidence(list(range(n)), np.array(outline, float), np.array(cad_match, float), likeness, same)


def test_outline_and_cad_match_both_count():
    sure, no_outline, wrong_look, nothing = score_parts(evidence([0.8, 0.0, 0.8, 0.0], [0.65, 0.65, 0.1, 0.1], twins=False), W)[0]
    assert sure > 0.95
    assert no_outline < 0.5 and wrong_look < 0.5
    assert nothing < 0.01


def test_empty_holes_do_not_vouch_for_each_other():
    """Every bolt is gone and all the holes look alike."""
    scores, _ = score_parts(evidence([0.35] * 4, [0.4] * 4, np.full((4, 4), 0.95)), W)
    assert scores.max() < 0.3


def test_a_clear_twin_settles_a_doubtful_part():
    def doubtful(likeness):
        return score_parts(evidence([0.9, 0.5], [0.7, 0.5], [[1, likeness], [likeness, 1]]), W)[0][1]

    alone = score_parts(evidence([0.9, 0.5], [0.7, 0.5], twins=False), W)[0][1]
    assert alone == pytest.approx(0.5, abs=0.01)
    assert doubtful(0.9) > 0.65
    assert doubtful(0.4) < 0.25


def test_a_missing_twin_cannot_drag_down_a_part_that_is_there():
    scores, _ = score_parts(evidence([0.8, 0.05], [0.65, 0.2], [[1, 0.2], [0.2, 1]]), W)
    assert scores[0] > 0.95 and scores[1] < 0.05


def test_likeness_is_only_given_for_parts_with_twins():
    assert np.isnan(score_parts(evidence([0.9], [0.7]), W)[1][0])
    assert score_parts(evidence([0.9, 0.9], [0.7, 0.7], [[1, 0.8], [0.8, 1]]), W)[1] == pytest.approx([0.8, 0.8])


def test_fitting_separates_present_from_absent():
    rng = np.random.default_rng(0)
    samples = []
    for _ in range(60):
        present = rng.random(5) < 0.7
        outline = np.where(present, 0.65, 0.35) + rng.normal(0, 0.12, 5)
        cad_match = np.where(present, 0.6, 0.4) + rng.normal(0, 0.08, 5)
        likeness = np.where(present[:, None] & present, 0.85, 0.5) + rng.normal(0, 0.05, (5, 5))
        samples.append((evidence(outline, cad_match, (likeness + likeness.T) / 2), present))
    weights = fit_weights(samples[:30])
    right = [((score_parts(e, weights)[0] >= 0.5) == present).mean() for e, present in samples[30:]]
    assert np.mean(right) > 0.95
    assert min(weights.outline, weights.cad_match, weights.twins) > 0


def test_weights_survive_saving(tmp_path):
    W.save(tmp_path / "w.json")
    assert Weights.load(tmp_path / "w.json") == W
