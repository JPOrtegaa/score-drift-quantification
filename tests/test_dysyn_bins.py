"""DySyn_DyS scores a candidate by its mean distance over bins 4-30, not the 2-bin minimum."""
import numpy as np

from methods.quantifiers import DYSYN_BIN_SIZES, DySyn, DySyn_DyS
from methods.quantifiers_utils import MoSS

MF = np.arange(0.1, 1.0, 0.2)


def moss_classes(n, alpha, m):
    scores = MoSS(n, alpha, m)
    return scores[scores[:, 1] == 1, 0], scores[scores[:, 1] == 0, 0]


def test_two_bins_left_out():
    assert 2 not in DYSYN_BIN_SIZES
    assert DYSYN_BIN_SIZES == [4, 6, 8, 10, 12, 14, 16, 18, 20, 30]


def test_distance_measures_fit_not_search_leftover():
    # With the 2-bin minimum every candidate scored ~1e-8 (search leftover);
    # the mean over 4-30 bins separates the true m from a wrong one.
    np.random.seed(1000)
    ts = MoSS(100, 0.3, 0.3)[:, 0]
    d_true = DySyn_DyS(*moss_classes(1000, 0.5, 0.3), ts, "topsoe")[1]
    d_wrong = DySyn_DyS(*moss_classes(1000, 0.5, 0.5), ts, "topsoe")[1]
    assert d_true > 1e-4 and d_wrong > 1e-4
    assert d_true < d_wrong


def test_dysyn_picks_true_m_on_the_deck_example():
    # The seed-1000 bag from the 2-bin deck: the 2-bin minimum picked m = 0.5
    # (alpha 0.25); the mean over 4-30 bins picks the true m = 0.3.
    np.random.seed(1000)
    ts = MoSS(100, 0.3, 0.3)[:, 0]
    result = DySyn(ts, "topsoe", MF)
    assert result[2] == 0.3
    assert abs(result[0][0] - 0.3) <= 0.03


def test_dysyn_picks_true_m_in_most_bags():
    picks = []
    for seed in range(1000, 1030):
        np.random.seed(seed)
        ts = MoSS(100, 0.3, 0.3)[:, 0]
        picks.append(DySyn(ts, "topsoe", MF)[2])
    # 89% over 300 bags; the 2-bin minimum managed 22%.
    assert np.mean(np.isclose(picks, 0.3)) >= 0.7
