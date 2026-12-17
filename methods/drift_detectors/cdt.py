import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from ..quantifiers import DyS, DYSYN_BIN_SIZES
from .base import DriftDetector


# Concept Distance Threshold class implementation (CDT)
class CDT(DriftDetector):
    name = "cdt"
    per_class = True

    # random_state seeds the calibration bags drawn in fit(): one generator per
    # fit, so fit() is reproducible while every bag is still a different draw.
    # None falls back to numpy's global RNG (the behavior before the seed existed).
    # bins and distance_reduce set the DyS distance used both to calibrate and to
    # test: the mean over DYSYN_BIN_SIZES (4-30), as DySyn scores its candidates.
    # The minimum over bins 2-30 (the CDT before 2026-12-17: bins=None,
    # distance_reduce="min") is in practice always the 2-bin fit leftover, ~1e-12,
    # so it only saw whether the share of scores >= 0.5 left the training range.
    def __init__(self, classifier=None, sizes=1000, repetitions=10, pos_prev = np.linspace(0, 1, 100), measure="topsoe",
                 random_state=42, bins=DYSYN_BIN_SIZES, distance_reduce="mean"):
        self.classifier = classifier
        # Allow a single batch size (scalar) or multiple sizes (iterable)
        self.sizes = [sizes] if np.isscalar(sizes) else sizes
        self.repetitions = repetitions
        self.pos_prev = pos_prev
        self.measure = measure
        self.random_state = random_state
        self.bins = bins
        self.distance_reduce = distance_reduce
        self.distances = None
        self.thr_upper, self.thr_lower = None, None

    # Train classifier with k-fold cross-validation and store the positive and negative scores.
    def _train_classifier(self, train):
        X_train = train.drop(columns=['class'])
        y_train = train['class']

        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

        fold_scores = []
        for train_idx, val_idx in skf.split(X_train, y_train):
            X_fold_train, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_fold_train, y_fold_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

            self.classifier.fit(X_fold_train, y_fold_train)
            proba = self.classifier.predict_proba(X_fold_val)
            fold_scores.append(np.column_stack((proba, y_fold_val)))

        train_scores = np.vstack(fold_scores)
        pos_scores = train_scores[train_scores[:, 2] == 1, 1].astype(float)
        neg_scores = train_scores[train_scores[:, 2] == 0, 1].astype(float)

        self.classifier.fit(train.drop(columns=['class']), train['class'])

        return pos_scores, neg_scores

    def _split_train(self, train):
        # 50% train, 50% validation, stratified by class
        train_data, validation_data = train_test_split(
            train, test_size=0.5, stratify=train['class'], random_state=42
        )
        return train_data, validation_data

    def _test_batch(self, validation, n_pos, size, rng=None):
        val_pos = validation[validation['class'] == 1]
        val_neg = validation[validation['class'] == 0]

        batch = pd.concat([
            val_pos.sample(n=min(n_pos, len(val_pos)), random_state=rng),
            val_neg.sample(n=min(size - n_pos, len(val_neg)), random_state=rng),
        ])
        test_scores = self.classifier.predict_proba(batch.drop(columns=['class']))[:, 1]

        return test_scores

    # Fit Concept Distance Threshold (CDT)
    def fit(self, train):
        distances = []

        # Split train into training and validation sets
        train, validation = self._split_train(train)
        pos_scores, neg_scores = self._train_classifier(train)
        rng = None if self.random_state is None else np.random.default_rng(self.random_state)

        # APP sampling and distance extraction. Without replacement: a bag asking
        # for more rows of a class than the validation half has comes out smaller.
        for _ in range(self.repetitions):
            for size in self.sizes:
                for prev in self.pos_prev:
                    n_pos = int(round(size * prev))

                    test_scores = self._test_batch(validation, n_pos, size, rng)

                    distances.append(self._distance(pos_scores, neg_scores, test_scores))

        return self._set_thresholds(distances)

    # Thresholds from the calibration distances: mean +/- 2 sd.
    def _set_thresholds(self, distances):
        self.distances = np.array(distances)
        sd = np.std(distances)
        self.thr_upper = np.mean(distances) + (2 * sd)
        self.thr_lower = np.mean(distances) - (2 * sd)
        return self

    # CDT calibrated on the cross-validated scores the main model already has,
    # instead of fit()'s own 50/50 split, CV and refit (the CDT paper's recipe).
    # scores: each training row's out-of-fold positive-class score; labels: its
    # binary label; fold_ids: the fold that scored it. For each fold k, the other
    # folds' scores are the reference histograms (as the main model's are at test
    # time) and fold k's scores, which its model never saw, fill the bags: one
    # bag per prevalence per size, so each fold plays one of fit()'s repetitions
    # (10 folds x 100 prevalences = 1000 bags; repetitions is not used here). The
    # bags draw rows with replacement, as UPP does for the test batches.
    #   bag_labels=None: binary bags, round(size * p) positives for p in pos_prev.
    #   bag_labels given (e.g. the rows' original multiclass labels): the bags are
    #   UPP batches over those labels (mlquantify's UPP, Kraemer prevalences), so
    #   the mix inside "rest" moves as it does in the one-vs-rest test batches.
    # A fold whose reference lacks a class gives no bags; a class missing from a
    # fold's pool is left out of its bags.
    @classmethod
    def from_cv_scores(cls, scores, labels, fold_ids, bag_labels=None, **params):
        cdt = cls(**params)
        scores = np.asarray(scores, dtype=float)
        labels = np.asarray(labels).astype(int)
        fold_ids = np.asarray(fold_ids)
        group = labels if bag_labels is None else np.asarray(bag_labels)
        rng = np.random.default_rng(cdt.random_state)

        distances = []
        for fold in np.unique(fold_ids):
            ref, pool = fold_ids != fold, fold_ids == fold
            pos_ref, neg_ref = scores[ref & (labels == 1)], scores[ref & (labels == 0)]
            if len(pos_ref) == 0 or len(neg_ref) == 0:
                continue
            pool_scores, pool_group = scores[pool], group[pool]
            bags = cdt._binary_bags(pool_group, rng) if bag_labels is None else cdt._upp_bags(pool_group, rng)
            for idx in bags:
                distances.append(cdt._distance(pos_ref, neg_ref, pool_scores[idx]))
        if not distances:
            raise ValueError("No fold has both classes in its reference scores; cannot calibrate CDT.")
        return cdt._set_thresholds(distances)

    # Row positions (in a fold's pool) of binary bags: round(size * p) positives.
    def _binary_bags(self, pool_labels, rng):
        pos, neg = np.flatnonzero(pool_labels == 1), np.flatnonzero(pool_labels == 0)
        for size in self.sizes:
            for prev in self.pos_prev:
                n_pos = int(round(size * prev))
                if len(pos) == 0:
                    n_pos = 0
                elif len(neg) == 0:
                    n_pos = size
                yield np.concatenate([rng.choice(pos, n_pos, replace=True),
                                      rng.choice(neg, size - n_pos, replace=True)]).astype(int)

    # Row positions (in a fold's pool) of UPP batches over the pool's labels.
    def _upp_bags(self, pool_labels, rng):
        from mlquantify.model_selection import UPP
        for size in self.sizes:
            if len(np.unique(pool_labels)) < 2:
                for _ in self.pos_prev:
                    yield rng.choice(len(pool_labels), size, replace=True)
                continue
            upp = UPP(batch_size=size, n_prevalences=len(self.pos_prev), repeats=1,
                      random_state=int(rng.integers(2 ** 31 - 1)))
            for idx in upp.split(np.zeros((len(pool_labels), 1)), pool_labels):
                yield np.asarray(idx, dtype=int)

    # DyS distance between the training score distributions and a test batch,
    # the same in fit() and statistic(). bins=None keeps DyS's own bins (2-30).
    def _distance(self, pos_scores, neg_scores, test_scores):
        bins = {} if self.bins is None else {"bins": self.bins}
        _, distance = DyS(pos_scores, neg_scores, test_scores, return_distance=True, measure=self.measure,
                          distance_reduce=self.distance_reduce, **bins)
        return distance

    # DyS distance between the training score distributions and the test batch.
    def statistic(self, ctx):
        return self._distance(ctx.pos_scores, ctx.neg_scores, ctx.test_scores)
