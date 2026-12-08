"""QuaDapt_Recommender: training vs gamma1 vs synthetic reference scores."""
import numpy as np
import pytest

from methods.quadapt import (
    ACCSyn,
    MS2Syn,
    RECOMMENDER_SOURCES,
    SMMSyn,
    QuaDapt_Recommender,
    selected_reference,
)
from methods.quantifiers import DySyn
from methods.quantifiers_utils import MoSS

MF = np.arange(0.1, 1.0, 0.2)


def moss_classes(n, alpha, m, seed):
    np.random.seed(seed)
    scores = MoSS(n, alpha, m)
    return scores[scores[:, 1] == 1, 0], scores[scores[:, 1] == 0, 0]


def skewed_training(n, seed):
    # Asymmetric classes no single MoSS(m) reproduces: positives piled near 1,
    # negatives spread over the lower half.
    rng = np.random.default_rng(seed)
    return rng.beta(8, 1, n), rng.beta(2, 3, n)


def test_result_shape_and_metadata():
    p, n = skewed_training(1000, seed=0)
    ts = np.concatenate((p[:30], n[:70]))
    result = QuaDapt_Recommender(ts, p, n, measure="topsoe", MF=MF)

    prev, distance, param, meta = result
    assert prev.shape == (2,) and prev.sum() == pytest.approx(1)
    assert meta["scores_source"] == "recommender"
    assert meta["winning_search"] in RECOMMENDER_SOURCES
    assert meta["chosen_source"] in RECOMMENDER_SOURCES
    assert distance == min(meta[f"{s}_distance"] for s in RECOMMENDER_SOURCES)
    assert param == meta[f"{meta['winning_search']}_param"]
    assert meta["training_param"] == 1.0


def test_picks_training_when_test_matches_training():
    p, n = skewed_training(2000, seed=1)
    rng = np.random.default_rng(2)
    ts = np.concatenate((rng.choice(p, 40), rng.choice(n, 60)))
    meta = QuaDapt_Recommender(ts, p, n, measure="topsoe", MF=MF)[3]
    assert meta["chosen_source"] == "training"


def test_picks_synthetic_when_test_is_moss():
    p, n = skewed_training(2000, seed=3)
    # Well-separated symmetric classes. (At m = 0.9 both classes are near
    # uniform and m = 0.5, 0.7, 0.9 fit within noise of each other.)
    tp, tn = moss_classes(400, 0.5, 0.3, seed=4)
    ts = np.concatenate((tp, tn))
    np.random.seed(5)
    meta = QuaDapt_Recommender(ts, p, n, measure="topsoe", MF=MF)[3]
    assert meta["chosen_source"] == "synthetic"
    assert meta["selected_mf"] == pytest.approx(0.3)


def test_synthetic_scores_are_the_selected_sample():
    # The synthetic source hands over the exact MoSS sample DySyn measured.
    p, n = skewed_training(1000, seed=6)
    tp, tn = moss_classes(400, 0.5, 0.9, seed=7)
    ts = np.concatenate((tp, tn))
    np.random.seed(8)
    syn = DySyn(ts, "topsoe", MF, return_metadata=True)
    meta = QuaDapt_Recommender(ts, p, n, measure="topsoe", MF=MF, synthetic_result=syn)[3]
    assert meta["chosen_source"] == "synthetic"
    assert meta["selected_p_scores"] is syn[3]["selected_p_scores"]
    assert meta["selected_n_scores"] is syn[3]["selected_n_scores"]


def test_gamma1_at_one_is_reported_as_training():
    p, n = skewed_training(1000, seed=9)
    ts = np.concatenate((p[:50], n[:50]))
    gamma1 = DySyn(ts, "topsoe", MF, return_metadata=True, scores_source="mixing_gamma",
                   p_score=p, n_score=n, n_grid=40)
    gamma1[1] = -1.0  # force gamma1 to win
    gamma1[2] = 1.0   # at its first grid point, gamma = 1
    meta = QuaDapt_Recommender(ts, p, n, measure="topsoe", MF=MF, gamma1_result=gamma1)[3]
    assert meta["winning_search"] == "gamma1"
    assert meta["chosen_source"] == "training"


def test_syn_family_takes_recommender_result():
    p, n = skewed_training(1000, seed=10)
    ts = np.concatenate((p[:30], n[:70]))
    rec = QuaDapt_Recommender(ts, p, n, measure="topsoe", MF=MF)

    ref = selected_reference(ts, "topsoe", MF, dysyn_result=rec, scores_source="recommender")
    assert np.array_equal(ref[ref[:, 1] == 1, 0], rec[3]["selected_p_scores"])
    assert np.array_equal(ref[ref[:, 1] == 0, 0], rec[3]["selected_n_scores"])

    for fn in (ACCSyn, MS2Syn, SMMSyn):
        out = fn(ts, "topsoe", MF, dysyn_result=rec, scores_source="recommender")
        assert 0 <= out[0] <= 1

    # Without a precomputed result the {base}Syn functions run the recommender.
    out = ACCSyn(ts, "topsoe", MF, scores_source="recommender", p_score=p, n_score=n)
    assert 0 <= out[0] <= 1


@pytest.mark.parametrize("batch_index,source,kept", [
    (0, "training", True),
    (39, "gamma1", True),
    (40, "training", False),
    (999, "gamma1", False),
    (999, "synthetic", True),
])
def test_batch_files_keep_recommender_scores_only_where_needed(tmp_path, monkeypatch, batch_index, source, kept):
    import pandas as pd
    import ovr

    monkeypatch.setattr(ovr, "SAVE_DISTRIBUTIONS", True)  # off in the detector part run

    assert ovr.RECOMMENDER_SCORES_BATCHES == 40
    recommender = {"chosen_source": source, "selected_mf": 0.7,
                   "selected_p_scores": np.array([0.9, 0.8]), "selected_n_scores": np.array([0.1, 0.2])}
    ovr.persist_batch_scores(str(tmp_path), batch_index, 1, np.array([0.5]), recommender=recommender)

    row = pd.read_csv(tmp_path / f"batch_{batch_index:04d}_1.csv", keep_default_na=False).iloc[0]
    assert row["recommender_source"] == source
    assert row["recommender_param"] == 0.7
    assert (row["recommender_p_scores"] != "") == kept
    assert (row["recommender_n_scores"] != "") == kept
