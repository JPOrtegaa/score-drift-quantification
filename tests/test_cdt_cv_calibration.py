"""CDT calibrated on the main model's cross-validated scores (CDT.from_cv_scores)."""
import numpy as np
import pytest
from sklearn.model_selection import StratifiedKFold

from methods.drift_detectors import CDT


# Records every bag CDT scores, with the reference it scores it against.
class Spy(CDT):
    calls = []

    def _distance(self, pos_scores, neg_scores, test_scores):
        Spy.calls.append((np.asarray(pos_scores), np.asarray(neg_scores), np.asarray(test_scores)))
        return float(len(Spy.calls))


@pytest.fixture
def spy():
    Spy.calls = []
    yield Spy
    Spy.calls = []


# n rows in 10 folds; every row gets its own score, fold k's in [k, k + 1), so
# a score tells which fold it came from.
def cv_scores(n=400, pos_share=0.3, seed=0):
    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < pos_share).astype(int)
    fold_ids = np.empty(n, dtype=int)
    for k, (_, val_idx) in enumerate(StratifiedKFold(10, shuffle=True, random_state=0).split(labels, labels)):
        fold_ids[val_idx] = k
    scores = fold_ids + rng.random(n) * 0.999
    return scores, labels, fold_ids


def test_bags_come_from_their_fold_and_the_reference_from_the_others(spy):
    scores, labels, fold_ids = cv_scores()
    cdt = spy.from_cv_scores(scores, labels, fold_ids, sizes=100)
    assert len(spy.calls) == 10 * 100 and len(cdt.distances) == 1000
    for i, (pos, neg, bag) in enumerate(spy.calls):
        k = i // 100
        assert len(bag) == 100
        assert np.all(np.floor(bag) == k)                                  # bag rows: fold k only
        assert not np.any(np.floor(pos) == k) and not np.any(np.floor(neg) == k)  # reference: the others
        ref = fold_ids != k
        assert np.array_equal(np.sort(pos), np.sort(scores[ref & (labels == 1)]))
        assert np.array_equal(np.sort(neg), np.sort(scores[ref & (labels == 0)]))


def test_binary_bags_follow_the_prevalence_grid(spy):
    scores, labels, fold_ids = cv_scores()
    pos_set = set(scores[labels == 1])
    spy.from_cv_scores(scores, labels, fold_ids, sizes=100)
    expected = [int(round(100 * p)) for p in np.linspace(0, 1, 100)]
    for k in range(10):
        n_pos = [sum(s in pos_set for s in bag) for _, _, bag in spy.calls[k * 100:(k + 1) * 100]]
        assert n_pos == expected


def test_thresholds_are_mean_plus_minus_two_sd_and_reproducible():
    rng = np.random.default_rng(3)
    labels = (rng.random(500) < 0.4).astype(int)
    scores = np.where(labels == 1, rng.beta(5, 2, 500), rng.beta(2, 5, 500))
    fold_ids = rng.integers(0, 10, 500)
    a = CDT.from_cv_scores(scores, labels, fold_ids, sizes=100)
    b = CDT.from_cv_scores(scores, labels, fold_ids, sizes=100)
    assert np.array_equal(a.distances, b.distances)
    assert a.thr_upper == pytest.approx(a.distances.mean() + 2 * a.distances.std())
    assert a.thr_lower == pytest.approx(a.distances.mean() - 2 * a.distances.std())
    assert a.distances.min() > 0


def test_a_fold_lacking_a_class_in_its_reference_gives_no_bags(spy):
    scores, labels, fold_ids = cv_scores()
    labels = np.zeros_like(labels)
    labels[0] = 1                         # one positive: its fold's reference has none
    spy.from_cv_scores(scores, labels, fold_ids, sizes=100)
    assert len(spy.calls) == 9 * 100
    pos_set = set(scores[labels == 1])
    assert all(not any(s in pos_set for s in bag) for _, _, bag in spy.calls)  # no positive left to draw
    with pytest.raises(ValueError):
        CDT.from_cv_scores(scores, labels, np.zeros_like(fold_ids), sizes=100)


def test_upp_bags_move_the_mix_inside_rest(spy):
    pytest.importorskip("mlquantify")
    scores, _, fold_ids = cv_scores(n=900)
    rng = np.random.default_rng(1)
    original = rng.choice(np.array(["a", "b", "c"]), len(scores))
    labels = (original == "a").astype(int)
    by_score = dict(zip(scores, original))
    spy.from_cv_scores(scores, labels, fold_ids, bag_labels=original, sizes=100)
    assert len(spy.calls) == 10 * 100
    b_share_of_rest = []
    for i, (_, _, bag) in enumerate(spy.calls):
        assert len(bag) == 100 and np.all(np.floor(bag) == i // 100)
        cls = np.array([by_score[s] for s in bag])
        if (cls != "a").sum() >= 20:
            b_share_of_rest.append((cls == "b").sum() / (cls != "a").sum())
    assert np.std(b_share_of_rest) > 0.1   # "rest" is not held at its training mix


def test_ovr_calibrates_cdt_on_each_models_fold_scores(monkeypatch):
    ovr = pytest.importorskip("ovr")
    from test_parallel_training import dataset
    train_df = dataset(n_classes=3, n=300)
    monkeypatch.setattr(ovr, "DRIFT_DETECTORS", ["cdt"])
    labels = train_df["class"].to_numpy()
    X = train_df.copy().drop(columns=["class"])
    for mode in ("cv", "cv_upp"):
        monkeypatch.setattr(ovr, "CDT_CALIBRATION", mode)
        classifiers = ovr.train_one_vs_rest_classifiers(train_df, n_jobs=2, batch_size=50)
        fits = ovr.cross_validated_fits(X, {c: (labels == c).astype(int) for c in classifiers}, 2, with_folds=True)
        for c, got in classifiers.items():
            _, scores, _, row_index, fold_id = fits[c]
            ref = CDT.from_cv_scores(scores[:, 1], scores[:, 2], fold_id, sizes=50, measure="topsoe",
                                     bag_labels=labels[row_index] if mode == "cv_upp" else None)
            detector = got["detectors"]["cdt"]
            assert (detector.thr_lower, detector.thr_upper) == (ref.thr_lower, ref.thr_upper)
    monkeypatch.setattr(ovr, "CDT_CALIBRATION", "folds")
    with pytest.raises(ValueError):
        ovr.train_one_vs_rest_classifiers(train_df, n_jobs=2, batch_size=50)


def test_cross_validated_fits_with_folds():
    ovr = pytest.importorskip("ovr")
    from test_parallel_training import dataset
    train_df = dataset(n_classes=3, n=300)
    X, y = train_df.drop(columns=["class"]), train_df["class"].to_numpy()
    targets = {c: (y == c).astype(int) for c in np.unique(y)}
    plain = ovr.cross_validated_fits(X, targets, n_jobs=2)
    folded = ovr.cross_validated_fits(X, targets, n_jobs=2, with_folds=True)
    for c, target in targets.items():
        _, scores, y_val = plain[c]
        _, f_scores, f_y_val, row_index, fold_id = folded[c]
        assert np.array_equal(scores, f_scores) and np.array_equal(y_val, f_y_val)
        assert np.array_equal(np.sort(row_index), np.arange(len(y)))       # every row once
        assert np.array_equal(target[row_index], y_val)                    # positions line up
        splits = StratifiedKFold(10, shuffle=True, random_state=42).split(X, target)
        for k, (_, val_idx) in enumerate(splits):
            assert np.array_equal(row_index[fold_id == k], val_idx)
