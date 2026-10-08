"""QuaDapt on reshaped real training scores (DySyn's scores_source flag)."""
import numpy as np
import pytest

from methods.quadapt import ACCSyn, HDySyn, SMMSyn, selected_reference
from methods.quantifiers import DySyn, DySyn_DyS
from methods.quantifiers_utils import (
    MoSS,
    gamma_for_mean,
    getTPRandFPRbyThreshold,
    reference_candidates,
    reshape_scores,
    shared_gamma_grid,
)


def moss_classes(n, alpha, m, seed):
    np.random.seed(seed)
    scores = MoSS(n, alpha, m)
    return scores[scores[:, 1] == 1, 0], scores[scores[:, 1] == 0, 0]


def test_reshape_identity_and_direction():
    p, n = moss_classes(2000, 0.5, 0.3, seed=0)
    p1, n1 = reshape_scores(p, n, 1.0, 1.0)
    assert np.allclose(p1, np.clip(p, 1e-3, 1 - 1e-3))
    assert np.allclose(n1, np.clip(n, 1e-3, 1 - 1e-3))
    # gamma > 1 pushes both classes toward the middle, gamma < 1 apart
    p2, n2 = reshape_scores(p, n, 2.0, 2.0)
    assert p2.mean() < p1.mean() and n2.mean() > n1.mean()
    p_half, n_half = reshape_scores(p, n, 0.5, 0.5)
    assert p_half.mean() > p1.mean() and n_half.mean() < n1.mean()


def test_symmetric_moss_full_mixing_gammas():
    # mean of U ** (m * g) is 1 / (1 + m * g): it reaches 0.5 at g = 1 / m
    p, n = moss_classes(20000, 0.5, 0.3, seed=1)
    assert gamma_for_mean(p, 0.5) == pytest.approx(1 / 0.3, rel=0.05)
    assert gamma_for_mean(1 - n, 0.5) == pytest.approx(1 / 0.3, rel=0.05)


def test_shared_gamma_grid():
    p, n = moss_classes(4000, 0.5, 0.3, seed=2)
    grid, g_max_pos, g_max_neg = shared_gamma_grid(p, n, n_grid=30, g_top="max")
    assert 1.0 in grid
    assert grid[0] == pytest.approx(0.05)
    assert grid[-1] == pytest.approx(max(g_max_pos, g_max_neg))
    grid_min, _, _ = shared_gamma_grid(p, n, n_grid=30, g_top="min")
    assert grid_min[-1] == pytest.approx(min(g_max_pos, g_max_neg))
    with pytest.raises(ValueError):
        shared_gamma_grid(p, n, g_top="median")


def test_reshaped_source_needs_training_scores():
    with pytest.raises(ValueError):
        reference_candidates([0.5], "shared_gamma")
    with pytest.raises(ValueError):
        reference_candidates([0.5], "free_gamma", p_score=[0.9], n_score=[0.1])


def test_synthetic_source_is_unchanged():
    # The default path draws MoSS(1000, 0.5, m) per m in MF, in order, and
    # keeps the m with the smallest DySyn_DyS distance -- as before the flag.
    test = MoSS(200, 0.3, 0.5)[:, 0]
    MF = np.arange(0.1, 1.0, 0.2)

    np.random.seed(3)
    expected = []
    for mf in np.round(MF, 2):
        scores = MoSS(1000, 0.5, mf)
        expected.append(DySyn_DyS(scores[scores[:, 1] == 1, 0], scores[scores[:, 1] == 0, 0], test, "topsoe"))
    best = int(np.argmin([r[1] for r in expected]))

    np.random.seed(3)
    result = DySyn(test, "topsoe", MF)
    assert result[0][0] == pytest.approx(round(expected[best][0][0], 2))
    assert result[1] == pytest.approx(expected[best][1])
    assert result[2] == pytest.approx(np.round(MF, 2)[best])


def test_harder_moss_test_recovers_gamma_and_alpha():
    # Training behaves like MoSS(0.3); a large MoSS(0.6) test is that training
    # reshaped with gamma = 2, so the search should land near it.
    p, n = moss_classes(4000, 0.5, 0.3, seed=4)
    np.random.seed(5)
    test = MoSS(5000, 0.3, 0.6)[:, 0]

    result = DySyn(test, "topsoe", scores_source="shared_gamma", p_score=p, n_score=n,
                   n_grid=40, return_metadata=True)
    assert result[2] == pytest.approx(2.0, rel=0.2)
    assert result[0][0] == pytest.approx(0.3, abs=0.05)
    meta = result[3]
    assert meta["scores_source"] == "shared_gamma"
    assert meta["selected_mf"] == result[2]
    assert {"g_max_pos", "g_max_neg"} <= set(meta)


def test_moss_layout():
    np.random.seed(9)
    scores = MoSS(1001, 0.3, 0.5)
    assert scores.shape == (1001, 2)
    assert np.sum(scores[:, 1] == 1) == round(1001 * 0.3)
    assert np.sum(scores[:, 1] == 0) == 1001 - round(1001 * 0.3)


def test_tpr_fpr_counts_moss_negatives():
    np.random.seed(6)
    table = getTPRandFPRbyThreshold(MoSS(1000, 0.5, 0.3)).astype(float)
    fpr_at_half = table[np.isclose(table[:, 0], 0.5), 2][0]
    assert 0 < fpr_at_half < 0.5


def test_tpr_fpr_same_table_for_both_layouts():
    # Classifier layout (score_negative, score_positive, label) and MoSS layout
    # (score, label) of the same scores give the same table.
    np.random.seed(10)
    moss = MoSS(500, 0.4, 0.5)
    clf_like = np.column_stack((1 - moss[:, 0], moss[:, 0], moss[:, 1]))
    assert np.allclose(getTPRandFPRbyThreshold(moss).astype(float),
                       getTPRandFPRbyThreshold(clf_like).astype(float))


def test_quadapt_family_accepts_the_flag():
    p, n = moss_classes(2000, 0.5, 0.3, seed=7)
    np.random.seed(8)
    test = MoSS(500, 0.3, 0.3)[:, 0]
    MF = np.arange(0.1, 1.0, 0.2)
    kwargs = {"scores_source": "shared_gamma", "p_score": p, "n_score": n, "n_grid": 20}

    dysyn_result = DySyn(test, "topsoe", MF, return_metadata=True, **kwargs)
    reference = selected_reference(test, "topsoe", MF, dysyn_result=dysyn_result, **kwargs)
    assert reference.shape == (len(p) + len(n), 2)
    assert set(np.unique(reference[:, 1])) == {0.0, 1.0}

    # The search is deterministic on real scores: a shared DySyn call gives the
    # same answer as each quantifier searching by itself.
    shared = ACCSyn(test, "topsoe", MF, dysyn_result=dysyn_result, **kwargs)
    assert np.allclose(shared, ACCSyn(test, "topsoe", MF, **kwargs))
    assert np.allclose(SMMSyn(test, "topsoe", MF, dysyn_result=dysyn_result, **kwargs),
                       SMMSyn(test, "topsoe", MF, **kwargs))
    hdy = HDySyn(test, MF, **kwargs)
    assert 0 <= hdy[0][0] <= 1
    assert hdy[2] in reference_candidates(MF, **kwargs)[0]
