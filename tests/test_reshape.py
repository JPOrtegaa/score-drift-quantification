"""QuaDapt on reshaped real training scores (DySyn's scores_source flag)."""
import numpy as np
import pytest

from methods.quadapt import ACCSyn, HDySyn, SMMSyn, selected_reference
from methods.quantifiers import DySyn, DySyn_DyS
from methods.quantifiers_utils import (
    MoSS,
    gamma_for_mean,
    gamma_meet,
    getTPRandFPRbyThreshold,
    mixing_gamma_grid,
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


def test_symmetric_moss_means_meet_at_full_mixing():
    # Mirror-image classes meet at 0.5, i.e. where each class fully mixes.
    p, n = moss_classes(20000, 0.5, 0.3, seed=11)
    assert gamma_meet(p, n) == pytest.approx(1 / 0.3, rel=0.05)


def test_mixing_grid_starts_at_one_and_stops_where_means_meet():
    # Both classes near 0 with positives above negatives (the Walking 14-vs-rest
    # layout): the grid only goes up from 1, and the means are equal at its end.
    rng = np.random.default_rng(12)
    p, n = rng.beta(2, 30, 3000), rng.beta(1, 45, 6000)
    grid, g_meet = mixing_gamma_grid(p, n, n_grid=25)
    assert len(grid) == 25
    assert grid[0] == pytest.approx(1.0) and grid[-1] == pytest.approx(g_meet)
    assert g_meet > 1 and np.all(np.diff(grid) > 0)
    p_end, n_end = reshape_scores(p, n, g_meet, g_meet)
    assert p_end.mean() == pytest.approx(n_end.mean(), abs=1e-6)
    p_in, n_in = reshape_scores(p, n, grid[-2], grid[-2])
    assert p_in.mean() > n_in.mean()


def test_mixing_grid_goes_below_one_when_classes_start_swapped():
    rng = np.random.default_rng(13)
    p, n = rng.beta(1, 45, 3000), rng.beta(2, 30, 3000)
    grid, g_meet = mixing_gamma_grid(p, n, n_grid=10)
    assert g_meet < 1 and grid[0] == pytest.approx(1.0) and np.all(np.diff(grid) < 0)


def test_mixing_source_candidates():
    p, n = moss_classes(2000, 0.5, 0.3, seed=14)
    params, candidates, info = reference_candidates(None, "mixing_gamma", p_score=p, n_score=n, n_grid=15)
    assert len(params) == len(candidates) == 15
    assert params[0] == pytest.approx(1.0)
    assert info["g_meet"] == pytest.approx(params[-1])
    p1, n1 = candidates[0]
    assert np.allclose(p1, np.clip(p, 1e-3, 1 - 1e-3)) and np.allclose(n1, np.clip(n, 1e-3, 1 - 1e-3))

    np.random.seed(15)
    test = MoSS(500, 0.3, 0.3)[:, 0]
    result = DySyn(test, "topsoe", scores_source="mixing_gamma", p_score=p, n_score=n,
                   n_grid=15, return_metadata=True)
    assert result[2] in params
    assert result[3]["scores_source"] == "mixing_gamma" and "g_meet" in result[3]
    assert HDySyn(test, scores_source="mixing_gamma", p_score=p, n_score=n, n_grid=15)[0].shape == (2,)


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
