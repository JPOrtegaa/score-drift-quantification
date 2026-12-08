"""QuaDapt_Detector: a drift flag decides whether gamma1 vs synthetic is searched."""
import math

import numpy as np
import pytest

from methods.quadapt import (
    ACCSyn,
    DETECTOR_SOURCES,
    MS2Syn,
    SMMSyn,
    QuaDapt_Detector,
    QuaDapt_Recommender,
    selected_reference,
)
from methods.quantifiers import DySyn
from methods.quantifiers_utils import MoSS, reshape_scores

MF = np.arange(0.1, 1.0, 0.2)


def moss_classes(n, alpha, m, seed):
    np.random.seed(seed)
    scores = MoSS(n, alpha, m)
    return scores[scores[:, 1] == 1, 0], scores[scores[:, 1] == 0, 0]


def skewed_training(n, seed):
    # Asymmetric classes no single MoSS(m) reproduces.
    rng = np.random.default_rng(seed)
    return rng.beta(8, 1, n), rng.beta(2, 3, n)


def test_no_drift_keeps_training_and_searches_nothing(monkeypatch):
    import methods.quadapt as quadapt

    def fail(*args, **kwargs):
        raise AssertionError("no search should run without drift")

    monkeypatch.setattr(quadapt, "DySyn", fail)
    p, n = skewed_training(1000, seed=0)
    ts = np.concatenate((p[:30], n[:70]))
    prev, distance, param, meta = QuaDapt_Detector(ts, p, n, drift=False, measure="topsoe", MF=MF)

    assert meta["drift"] is False
    assert meta["scores_source"] == "detector"
    assert meta["chosen_source"] == "training"
    assert param == 1.0
    assert distance == meta["training_distance"]
    assert prev.sum() == pytest.approx(1)
    assert meta["selected_p_scores"] is not None and np.array_equal(meta["selected_p_scores"], p)
    for name in ("gamma1", "synthetic"):
        for key in ("distance", "alpha", "param"):
            assert math.isnan(meta[f"{name}_{key}"])
    assert meta["g_meet"] is None


def test_drift_never_picks_training_search():
    # The training scores match the test bag, but under drift only gamma1 and
    # synthetic compete; gamma1 at gamma = 1 is then reported as "training".
    p, n = skewed_training(2000, seed=1)
    rng = np.random.default_rng(2)
    ts = np.concatenate((rng.choice(p, 40), rng.choice(n, 60)))
    meta = QuaDapt_Detector(ts, p, n, drift=True, measure="topsoe", MF=MF)[3]
    assert meta["drift"] is True
    assert meta["winning_search"] in ("gamma1", "synthetic")
    assert not math.isnan(meta["gamma1_distance"]) and not math.isnan(meta["synthetic_distance"])
    if meta["winning_search"] == "gamma1" and meta["gamma1_param"] == 1.0:
        assert meta["chosen_source"] == "training"


def test_drift_picks_synthetic_when_test_is_moss():
    p, n = skewed_training(2000, seed=3)
    tp, tn = moss_classes(400, 0.5, 0.3, seed=4)
    ts = np.concatenate((tp, tn))
    np.random.seed(5)
    result = QuaDapt_Detector(ts, p, n, drift=True, measure="topsoe", MF=MF)
    meta = result[3]
    assert meta["chosen_source"] == "synthetic"
    assert meta["selected_mf"] == pytest.approx(0.3)
    assert result[1] == min(meta["gamma1_distance"], meta["synthetic_distance"])


def test_drift_picks_gamma1_when_test_is_reshaped_training():
    p, n = skewed_training(2000, seed=6)
    rp, rn = reshape_scores(p, n, 3.0, 3.0)
    rng = np.random.default_rng(7)
    ts = np.concatenate((rng.choice(rp, 200), rng.choice(rn, 200)))
    np.random.seed(8)
    meta = QuaDapt_Detector(ts, p, n, drift=True, measure="topsoe", MF=MF)[3]
    assert meta["winning_search"] == "gamma1"
    assert meta["chosen_source"] == "gamma1"
    assert meta["selected_mf"] > 1.0


def test_reuses_given_searches():
    p, n = skewed_training(1000, seed=9)
    tp, tn = moss_classes(400, 0.5, 0.9, seed=10)
    ts = np.concatenate((tp, tn))
    np.random.seed(11)
    syn = DySyn(ts, "topsoe", MF, return_metadata=True)
    gamma1 = DySyn(ts, "topsoe", MF, return_metadata=True, scores_source="mixing_gamma",
                   p_score=p, n_score=n, n_grid=40)
    meta = QuaDapt_Detector(ts, p, n, drift=True, measure="topsoe", MF=MF,
                            gamma1_result=gamma1, synthetic_result=syn)[3]
    assert meta["synthetic_distance"] == syn[1]
    assert meta["gamma1_distance"] == gamma1[1]
    if meta["chosen_source"] == "synthetic":
        assert meta["selected_p_scores"] is syn[3]["selected_p_scores"]


def test_drift_matches_recommender_without_training():
    # With the same searches, the detector picks the recommender's winner
    # whenever the recommender did not pick the plain training scores.
    p, n = skewed_training(1000, seed=12)
    tp, tn = moss_classes(400, 0.5, 0.3, seed=13)
    ts = np.concatenate((tp, tn))
    np.random.seed(14)
    syn = DySyn(ts, "topsoe", MF, return_metadata=True)
    rec = QuaDapt_Recommender(ts, p, n, measure="topsoe", MF=MF, synthetic_result=syn)
    det = QuaDapt_Detector(ts, p, n, drift=True, measure="topsoe", MF=MF, synthetic_result=syn)
    assert rec[3]["winning_search"] != "training"
    assert det[3]["winning_search"] == rec[3]["winning_search"]
    assert det[1] == rec[1]
    for name in DETECTOR_SOURCES:
        assert det[3][f"{name}_distance"] == rec[3][f"{name}_distance"]


def test_syn_family_takes_detector_result():
    p, n = skewed_training(1000, seed=15)
    ts = np.concatenate((p[:30], n[:70]))
    for drift in (False, True):
        det = QuaDapt_Detector(ts, p, n, drift=drift, measure="topsoe", MF=MF)
        ref = selected_reference(ts, "topsoe", MF, dysyn_result=det, scores_source="detector")
        assert np.array_equal(ref[ref[:, 1] == 1, 0], det[3]["selected_p_scores"])
        assert np.array_equal(ref[ref[:, 1] == 0, 0], det[3]["selected_n_scores"])
        for fn in (ACCSyn, MS2Syn, SMMSyn):
            out = fn(ts, "topsoe", MF, dysyn_result=det, scores_source="detector")
            assert 0 <= out[0] <= 1

    # Without a precomputed result the {base}Syn functions run the detector.
    out = ACCSyn(ts, "topsoe", MF, scores_source="detector", p_score=p, n_score=n, drift=True)
    assert 0 <= out[0] <= 1


# ---- ovr.py wiring ----

def _map(drift, monkeypatch, cache):
    import ovr
    p, n = skewed_training(1000, seed=16)
    ts = np.concatenate((p[:30], n[:70]))
    tpr_fpr = ovr.getTPRandFPRbyThreshold(np.column_stack((np.concatenate((p, n)),
                                                            np.concatenate((np.ones(len(p)), np.zeros(len(n)))))))
    return ovr.get_quantifier_map(ts, tpr_fpr, p, n, detector_drift=drift, detector_cache=cache), ts, p, n


def test_det_family_without_drift_is_the_base_quantifier(monkeypatch):
    import ovr
    monkeypatch.setattr(ovr, "RUN_QUADAPT_DETECTOR", True)
    cache = {}
    qmap, *_ = _map(False, monkeypatch, cache)
    for base in ovr.GATED_BASES:
        name = f"{base}_{ovr.QUADAPT_DETECTOR_SUFFIX}"
        assert np.allclose(np.asarray(qmap[name]()), np.asarray(qmap[base]()))
    assert cache["result"][3]["drift"] is False


def test_det_family_with_drift_uses_detector_scores(monkeypatch):
    import ovr
    from methods.quantifiers import HDy
    monkeypatch.setattr(ovr, "RUN_QUADAPT_DETECTOR", True)
    cache = {}
    qmap, ts, p, n = _map(True, monkeypatch, cache)
    det = ovr.QUADAPT_DETECTOR_SUFFIX
    dys = qmap[f"DyS_{det}"]()
    meta = cache["result"][3]
    assert meta["drift"] is True
    assert np.array_equal(dys, cache["result"][0])
    hdy = qmap[f"HDy_{det}"]()
    assert np.allclose(hdy, HDy(meta["selected_p_scores"], meta["selected_n_scores"], ts)[0])
    acc = qmap[f"ACC_{det}"]()
    assert np.allclose(acc, ACCSyn(ts, "topsoe", MF, dysyn_result=cache["result"], scores_source="detector"))


def test_det_family_needs_the_gate_flag(monkeypatch):
    import ovr
    monkeypatch.setattr(ovr, "RUN_QUADAPT_DETECTOR", True)
    qmap, *_ = _map(None, monkeypatch, {})
    with pytest.raises(ValueError, match="drift flag unavailable"):
        qmap[f"DyS_{ovr.QUADAPT_DETECTOR_SUFFIX}"]()


@pytest.mark.parametrize("batch_index,source,drift,kept", [
    (0, "training", False, True),
    (40, "training", False, False),
    (40, "gamma1", True, False),
    (999, "synthetic", True, True),
])
def test_trace_keeps_detector_scores_only_where_needed(batch_index, source, drift, kept):
    import json
    import ovr

    assert ovr.QUADAPT_DETECTOR_SCORES_BATCHES == 40
    meta = {"chosen_source": source, "selected_mf": 0.7, "drift": drift, "g_meet": None,
            "selected_p_scores": np.array([0.9, 0.8]), "selected_n_scores": np.array([0.1, 0.2]),
            **{f"{s}_{k}": 0.0 for s in DETECTOR_SOURCES for k in ("distance", "alpha", "param")}}
    row = ovr.detector_qnt_trace_row(3, batch_index, [np.array([0.4, 0.6]), 0.01, 0.7, meta], 12.5)

    assert row["model_id"] == 3 and row["gate"] == ovr.QUADAPT_DETECTOR_GATE
    assert row["gate_statistic"] == 12.5 and row["drift"] is drift
    assert row["chosen_source"] == source and row["param"] == 0.7 and row["alpha"] == 0.4
    if kept:
        assert json.loads(row["p_scores"]) == [0.9, 0.8] and json.loads(row["n_scores"]) == [0.1, 0.2]
    else:
        assert row["p_scores"] is None and row["n_scores"] is None
