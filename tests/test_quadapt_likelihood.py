import numpy as np
import pandas as pd
import pytest

import quadapt_likelihood as ql
from methods.quantifiers_utils import MoSS


def test_moss_auc_endpoints_and_monotone():
    assert ql.moss_auc(1.0) == pytest.approx(0.5)
    a = ql.moss_auc(ql.M_GRID)
    assert np.all(np.diff(a) < 0)
    assert a[0] > 0.999


@pytest.mark.parametrize("m", [0.1, 0.3, 0.5, 0.8])
def test_empirical_auc_of_moss_matches_closed_form(m):
    np.random.seed(0)
    s = MoSS(40000, 0.5, m)
    emp = ql.auc(s[s[:, 1] == 1, 0], s[s[:, 1] == 0, 0])
    assert emp == pytest.approx(ql.moss_auc(m), abs=0.01)


def test_auc_to_m_inverts_moss_auc():
    m = np.array([0.05, 0.2, 0.45, 0.9])
    assert ql.auc_to_m(ql.moss_auc(m)) == pytest.approx(m, abs=1e-3)
    assert ql.auc_to_m(0.4) == pytest.approx(1.0)  # worse than random clips to m = 1


def test_auc_counts_ties_as_half():
    assert ql.auc([0.5], [0.5]) == 0.5
    assert ql.auc([0.9, 0.1], [0.5]) == 0.5
    assert np.isnan(ql.auc([], [0.5]))


def _fake_results(path):
    # Every cell and prevalence bin: the classic AE is 0.20, the Syn AE 0.10,
    # except ACC's Syn, which ties.
    m = ql.M_GRID
    prev = (np.arange(ql.N_PREV) + 0.5) / ql.N_PREV
    tr, te, r1 = (a.ravel() for a in np.meshgrid(m, m, prev, indexing="ij"))
    rows = []
    for _, classic, syn, _, _ in ql.PAIRS:
        rows.append(pd.DataFrame({"MFtr": tr, "MFte": te, "R_1": r1, "AE": 0.2, "Qnt": classic}))
        rows.append(pd.DataFrame({"MFtr": tr, "MFte": te, "R_1": r1,
                                  "AE": 0.2 if classic == "ACC" else 0.1, "Qnt": syn}))
    pd.concat(rows).to_csv(path, index=False)


def test_build_surface_win_and_gap(tmp_path):
    csv = tmp_path / "syn.csv"
    _fake_results(csv)
    s = ql.build_surface(str(csv), cache=str(tmp_path / "surface.npz"))
    acc = ql.PAIR_NAMES.index("ACC")
    others = [k for k in range(len(ql.PAIRS)) if k != acc]
    assert s["win"].shape == (len(ql.PAIRS), ql.N_M, ql.N_M, ql.N_PREV)
    assert np.allclose(s["win"][acc], 0.5) and np.allclose(s["gap"][acc], 0.0)
    assert np.allclose(s["win"][others], 1.0) and np.allclose(s["gap"][others], 0.1)


def test_build_surface_refuses_empty_cells(tmp_path):
    csv = tmp_path / "syn.csv"
    _fake_results(csv)
    df = pd.read_csv(csv)
    df[~((df.MFtr == 0.5) & (df.MFte == 0.5))].to_csv(csv, index=False)
    with pytest.raises(ValueError):
        ql.build_surface(str(csv), cache=str(tmp_path / "surface.npz"))


def test_lookup_hits_cells_and_interpolates():
    arr = np.zeros((1, ql.N_M, ql.N_M, ql.N_PREV))
    arr[0, :, :, 3] = np.add.outer(np.arange(ql.N_M), 10 * np.arange(ql.N_M))  # i + 10 j
    prev = np.array([0.35, 0.35, 0.35, 0.35])
    out = ql.lookup(arr, np.array([0.05, 0.95, 0.125, 2.0]), np.array([0.10, 0.95, 0.10, 0.10]), prev)[0]
    assert out[0] == pytest.approx(0 + 10 * 1)
    assert out[1] == pytest.approx(18 + 10 * 18)
    assert out[2] == pytest.approx(1.5 + 10 * 1)  # halfway between MFtr 0.10 and 0.15
    assert out[3] == pytest.approx(18 + 10 * 1)  # off the grid: clipped to 0.95


def test_wide_results_csv_becomes_long():
    wide = pd.DataFrame({"qnt": ["ACC", "ACC_syn"], "batch_index": [0, 0],
                         "c0_p": [0.3, 0.4], "c1_p": [0.7, 0.6], "c0_p_normalized": [0.3, 0.4],
                         "c1_p_normalized": [0.7, 0.6], "c0_real": [0.35, 0.35], "c1_real": [0.65, 0.65]})
    long = ql.wide_to_long(wide)
    assert len(long) == 4
    row = long[(long.qnt == "ACC_syn") & (long["class"] == "1")].iloc[0]
    assert row.p == 0.6 and row.real == 0.65
