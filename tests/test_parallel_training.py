"""Parallel one-vs-rest training gives exactly what the sequential loop gave."""
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

import ovr
from methods.quantifiers_utils import getTPRandFPRbyThreshold


# The training code before parallelization (ovr.py at e599f40), as reference.
def sequential_train_classifier(train_df):
    X_train = train_df.drop(columns=['class'])
    y_train = train_df['class']
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    clf = LogisticRegression(random_state=42, max_iter=2000, n_jobs=-1)
    fold_scores, fold_labels = [], []
    for train_idx, val_idx in skf.split(X_train, y_train):
        clf.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        proba = clf.predict_proba(X_train.iloc[val_idx])
        fold_scores.append(np.column_stack((proba, y_train.iloc[val_idx])))
        fold_labels.append(y_train.iloc[val_idx].to_numpy())
    clf.fit(X_train, y_train)
    validation_scores = np.vstack(fold_scores)
    y_validation = np.concatenate(fold_labels)
    if len(y_train.unique()) > 2:
        return clf, None, None, None, validation_scores[:, :-1], y_validation
    tpr_fpr = getTPRandFPRbyThreshold(validation_scores)
    pos = validation_scores[validation_scores[:, 2] == 1, 1].astype(float)
    neg = validation_scores[validation_scores[:, 2] == 0, 1].astype(float)
    return clf, tpr_fpr, pos, neg, validation_scores, y_validation


def dataset(n_classes, labels=None, n=600, n_features=8, int_columns=0, seed=0):
    X, y = make_classification(n_samples=n, n_features=n_features, n_informative=5, n_classes=n_classes,
                               n_clusters_per_class=1, random_state=seed)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(n_features)])
    for i in range(int_columns):
        df[f"f{i}"] = (df[f"f{i}"] * 10).round().astype(int)
    df["class"] = np.asarray(labels)[y] if labels is not None else y
    return df


def same_model(a, b):
    assert np.array_equal(a.coef_, b.coef_) and np.array_equal(a.intercept_, b.intercept_)
    assert np.array_equal(a.classes_, b.classes_)
    assert list(a.feature_names_in_) == list(b.feature_names_in_)


CASES = {
    "binary": dict(n_classes=2),
    "binary_string_labels": dict(n_classes=2, labels=["neg", "pos"]),
    "three_classes": dict(n_classes=3),
    "five_string_classes_int_columns": dict(n_classes=5, labels=list("EDCBA"), int_columns=3),
}


@pytest.mark.parametrize("n_jobs", [1, 4])
@pytest.mark.parametrize("case", CASES)
def test_one_vs_rest_matches_sequential(monkeypatch, case, n_jobs):
    monkeypatch.setattr(ovr, "DRIFT_DETECTORS", [])
    train_df = dataset(**CASES[case])
    trains = ovr.binarize_dataset(train_df)
    classifiers = ovr.train_one_vs_rest_classifiers(train_df, n_jobs=n_jobs)

    assert list(classifiers) == list(trains)  # same models, same order
    for cls, bin_df in trains.items():
        clf, tpr_fpr, pos, neg, _, _ = sequential_train_classifier(bin_df)
        got = classifiers[cls]
        same_model(got["model"], clf)
        assert np.array_equal(got["tpr_fpr"], tpr_fpr)
        assert np.array_equal(got["pos_scores"], pos) and np.array_equal(got["neg_scores"], neg)
        assert got["detectors"] == {}


@pytest.mark.parametrize("n_jobs", [1, 4])
@pytest.mark.parametrize("labels", [None, list("CBA")])
def test_multiclass_train_classifier_matches_sequential(labels, n_jobs):
    train_df = dataset(n_classes=3, labels=labels)
    clf, tpr_fpr, pos, neg, scores, cdt, y_val = ovr.train_classifier(train_df, fit_cdt=False, n_jobs=n_jobs)
    ref_clf, _, _, _, ref_scores, ref_y = sequential_train_classifier(train_df)
    same_model(clf, ref_clf)
    assert tpr_fpr is None and pos is None and neg is None and cdt is None
    assert scores.dtype == ref_scores.dtype and np.array_equal(scores, ref_scores)
    assert y_val.dtype == ref_y.dtype and np.array_equal(y_val, ref_y)


def test_cross_validated_fits_layout():
    train_df = dataset(n_classes=2, n=200)
    X, y = train_df.drop(columns=["class"]), train_df["class"].to_numpy()
    fits = ovr.cross_validated_fits(X, {"a": y, "b": 1 - y}, n_jobs=2)
    assert list(fits) == ["a", "b"]
    for key, labels in (("a", y), ("b", 1 - y)):
        clf, scores, y_val = fits[key]
        assert scores.shape == (len(y), 3)                       # proba0, proba1, label
        assert np.array_equal(scores[:, 2], y_val)
        assert sorted(y_val) == sorted(labels)                   # every row once
        assert np.allclose(scores[:, :2].sum(axis=1), 1)


def test_models_predict_dataframes_without_feature_name_warnings():
    train_df = dataset(n_classes=3)
    classifiers = ovr.train_one_vs_rest_classifiers(train_df, n_jobs=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for c in classifiers.values():
            c["model"].predict_proba(train_df.drop(columns=["class"]).iloc[:5])
