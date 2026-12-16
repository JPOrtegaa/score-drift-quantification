import json

import numpy as np
import pandas as pd
import pytest

import quadapt_likelihood as ql
import quadapt_variants as qv
from methods.quantifiers_utils import DySyn_distance, MoSS, getHist


def test_auc_counts_ties_as_half():
    assert ql.auc([0.5], [0.5]) == 0.5
    assert ql.auc([0.9, 0.1], [0.5]) == 0.5
    assert np.isnan(ql.auc([], [0.5]))


@pytest.mark.parametrize("b", [4, 10, 30])
def test_hist_matches_gethist(b):
    rng = np.random.default_rng(1)
    s = np.concatenate([rng.uniform(size=200), [0.0, 1.0, 0.5]])
    assert ql.hist(s, b) == pytest.approx(getHist(s, b))


def test_reference_fit_matches_brute_force_topsoe():
    np.random.seed(0)
    refs = [("a", 1.0, MoSS(400, 0.5, 0.3)[:200, 0], MoSS(400, 0.5, 0.3)[200:, 0]),
            ("b", 2.0, np.random.uniform(size=150) ** 0.8, 1 - np.random.uniform(size=150) ** 0.8)]
    test = np.random.uniform(size=100)
    got = ql.ReferenceFit(refs).distances([test])[0]
    for k, (_, _, p, n) in enumerate(refs):
        want = np.mean([min(DySyn_distance(np.vstack([getHist(p, b) * a + getHist(n, b) * (1 - a),
                                                      getHist(test, b)]), "topsoe") for a in ql.ALPHAS)
                        for b in ql.BIN_SIZES])
        assert got[k] == pytest.approx(want, rel=1e-9)


def test_reference_fit_prefers_the_reshape_that_made_the_test():
    rng = np.random.default_rng(3)
    pos, neg = rng.beta(5, 2, 3000), rng.beta(2, 5, 3000)
    refs, g_meet = ql.references(pos, neg)
    assert g_meet > 1  # positives above negatives: mixing runs upward
    g = 1.6  # inside the mixing range (g_meet ~ 2.2)
    tp, tn = (pos ** g)[:300], (1 - (1 - neg) ** g)[:300]
    fit = ql.ReferenceFit(refs)
    d = fit.distances([np.concatenate([tp, tn])])[0]
    g1 = fit.source == "gamma1"
    best = fit.param[g1][d[g1].argmin()]
    assert d[g1].min() < d[fit.source == "train"][0]
    assert abs(np.log(best / g)) < 0.1


def test_dashboard_id_handles_slugs_and_prefixes():
    ids = {"land_use", "iris", "dataset_1457_amazon", "dataset_4552_bachchoralharmony"}
    assert ql.dashboard_id("Land-use", ids) == "land_use"
    assert ql.dashboard_id("IRIS", ids) == "iris"
    assert ql.dashboard_id("dataset_1457_amazon-commerce-reviews", ids) == "dataset_1457_amazon"
    assert ql.dashboard_id("unknown", ids) is None


def test_dataset_descriptors_follow_the_dashboard():
    data = {"classes": ["a", "b"], "y_test": np.array(["a"] * 6 + ["b"] * 4), "n_train": 10, "n_test": 10,
            "batches": [np.array([0, 1, 2, 6]), np.array([0, 6, 7, 8])]}  # prevalences (.75,.25), (.25,.75)
    d = ql.dataset_descriptors(data, n_features=4)
    assert d["n_classes"] == 2
    assert d["log_imbalance"] == pytest.approx(0.0)
    assert d["entropy_norm"] == pytest.approx(1.0)
    assert d["mean_tv"] == pytest.approx(0.25)
    assert d["log_rows_per_col"] == pytest.approx(np.log(5))


def test_model_features_picks_sum_to_one():
    ref = pd.DataFrame({
        "dataset": "x", "class": "1", "batch_index": [0, 1, 2], "prevalence": [0.2, 0.5, 0.8],
        "auc_tr": 0.9, "auc_te": [0.85, 0.9, 0.95], "prior_tr": 0.3, "g_meet": 4.0,
        "d_train": [0.10, 0.10, 0.10], "d_gamma1": [0.05, 0.20, 0.10], "p_gamma1": [2.0, 1.5, 1.2],
        "d_gamma": [0.04, 0.2, 0.2], "p_gamma": [2.5, 0.5, 0.5], "d_syn": [0.08, 0.03, 0.2], "p_syn": [0.3, 0.5, 0.7],
    })
    f = ql.model_features(ref, {"n_classes": 3}).iloc[0]
    assert f.pick_train + f.pick_gamma1 + f.pick_syn == pytest.approx(1.0)
    assert f.pick_gamma1 == pytest.approx(1 / 3) and f.pick_syn == pytest.approx(1 / 3)
    assert f.gain_gamma1 == pytest.approx(np.log(2) / 3)
    assert f.n_classes == 3


def _fake_dashboard(root):
    rdir = root / "public" / "data" / "results" / "recommender"
    rdir.mkdir(parents=True)
    general = {"datasets": [{"id": "toy", "name": "Toy", "source": "ours", "meta": {"nClasses": 2}}]}
    (rdir / "general.json").write_text(json.dumps(general))
    methods = [{"name": "ACC", "meanAE": 0.10, "perClassAE": {"a": 0.10, "b": 0.10}},
               {"name": "ACC_syn", "meanAE": 0.08, "perClassAE": {"a": 0.06, "b": 0.10}},
               {"name": "ACC_gamma1", "meanAE": 0.12, "perClassAE": {"a": 0.12, "b": 0.12}}]
    js = {"classes": ["a", "b"], "methods": methods, "tv": [0.1, 0.3],
          "variantBoxes": {"members": {"ACC": {"classic": "ACC", "syn": "ACC_syn", "gamma1": "ACC_gamma1"}}},
          "detectors": {"models": {"ibdd": {"all": {"flags": "10"}}}},
          "families": [{"base": "ACC", "aeBase": [0.1, 0.2], "aeSyn": [0.05, 0.3]}]}
    (rdir / "toy.json").write_text(json.dumps(js))


def test_variants_load_reads_dashboard(tmp_path):
    _fake_dashboard(tmp_path)
    units, meta, batches = qv.load(str(tmp_path), "recommender")
    syn_a = units[(units.variant == "syn") & (units["class"] == "a")].iloc[0]
    assert syn_a.delta == pytest.approx(-0.04) and syn_a.win == 1
    tie = units[(units.variant == "syn") & (units["class"] == "b")].iloc[0]
    assert tie.win == 0.5
    allrow = units[(units.variant == "gamma1") & (units["class"] == "__all__")].iloc[0]
    assert allrow.delta == pytest.approx(0.02) and allrow.win == 0
    assert meta.ibdd_drift_rate.iloc[0] == pytest.approx(0.5)
    assert list(batches.ibdd_drift) == [True, False]
    ov = qv.overview(units)
    assert ov[(ov.variant == "syn") & (ov.base == "ALL")].dataset_win_rate.iloc[0] == 1.0
