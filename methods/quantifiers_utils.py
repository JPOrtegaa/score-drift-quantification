import numpy as np
from scipy.optimize import brentq

# from methods.quantifiers import DyS

def getTPRandFPRbyThreshold(validation_scores):
    # The last two columns are (positive score, label), label 1 positive / 0
    # negative. That covers both layouts it receives: classifier scores
    # (score_negative, score_positive, label), as np.column_stack((clf.predict_proba(X), y))
    # gives for classes_ = [0, 1], and MoSS() scores (score, label).
    unique_scores = np.arange(0.01, 1.00, 0.01)
    arrayOfTPRandFPRByTr = []

    scores = validation_scores[:, -2]
    labels = validation_scores[:, -1]
    total_positive = np.sum(labels == 1)
    total_negative = np.sum(labels == 0)

    for threshold in unique_scores:
        fp = np.sum((scores > threshold) & (labels == 0))
        tp = np.sum((scores > threshold) & (labels == 1))
        tpr = tp / total_positive if total_positive > 0 else 0
        fpr = fp / total_negative if total_negative > 0 else 0

        arrayOfTPRandFPRByTr.append([round(threshold, 2), tpr, fpr])

    return np.array(arrayOfTPRandFPRByTr, dtype=object)

def DySyn_distance(x, method="hellinger"):
    if method == "ord":
        x_dif = x[0, :] - x[1, :]
        acum = 0
        aux = 0
        for val in x_dif:
            aux += val
            acum += aux
        return abs(acum)

    if method == "topsoe":
        return sum(x[0, i] * np.log((2 * x[0, i]) / (x[0, i] + x[1, i])) +
                   x[1, i] * np.log((2 * x[1, i]) / (x[1, i] + x[0, i])) for i in range(x.shape[1]))

    if method == "jensen_difference":
        return sum(((x[0, i] * np.log(x[0, i]) + x[1, i] * np.log(x[1, i])) / 2) -
                   ((x[0, i] + x[1, i]) / 2) * np.log((x[0, i] + x[1, i]) / 2) for i in range(x.shape[1]))

    if method == "taneja":
        return sum(((x[0, i] + x[1, i]) / 2) * np.log((x[0, i] + x[1, i]) / (2 * np.sqrt(x[0, i] * x[1, i])))
                   for i in range(x.shape[1]))

    if method == "hellinger":
        return 2 * np.sqrt(1 - sum(np.sqrt(x[0, i] * x[1, i]) for i in range(x.shape[1])))

    if method == "prob_symm":
        return 2 * sum(((x[0, i] - x[1, i]) ** 2) / (x[0, i] + x[1, i]) for i in range(x.shape[1]))

    raise ValueError("measure argument must be a valid option")

def getHist(scores, nbins):
    breaks = np.linspace(0, 1, nbins + 1)
    breaks[-1] = 1.1
    re = np.full(len(breaks) - 1, 1 / (len(breaks) - 1))

    for i in range(1, len(breaks)):
        re[i - 1] = (re[i - 1] + np.sum((scores >= breaks[i - 1]) & (scores < breaks[i]))) / (len(scores) + 1)

    return re

def TernarySearch(left, right, f, eps=1e-4):
    while True:
        if abs(left - right) < eps:
            return (left + right) / 2

        leftThird = left + (right - left) / 3
        rightThird = right - (right - left) / 3

        if f(leftThird) > f(rightThird):
            left = leftThird
        else:
            right = rightThird

# Columns are (score, label), label 1 positive / 0 negative -- the same labels
# as the classifier scores.
def MoSS(n, alpha, m):
    n_pos = int(round(n * alpha))  # n_pos + n_neg == n (int() could drop one score)
    n_neg = n - n_pos
    p_score = np.random.uniform(size=n_pos) ** m
    n_score = 1 - (np.random.uniform(size=n_neg) ** m)
    scores = np.column_stack((np.concatenate((p_score, n_score)), np.concatenate((np.ones(n_pos), np.zeros(n_neg)))))
    return scores


# Power reshape of real training scores. gamma = 1 leaves them unchanged,
# gamma < 1 pulls the classes apart (easier), gamma > 1 pushes them together
# (harder); negatives are mirrored so both classes move toward the middle. The
# scores are clipped first because 0 and 1 never move under a power. If the
# scores behave like MoSS(m), applying gamma gives MoSS(m * gamma).
def reshape_scores(p_score, n_score, g_pos, g_neg, eps=1e-3):
    p_score = np.clip(p_score, eps, 1 - eps)
    n_score = np.clip(n_score, eps, 1 - eps)
    return p_score ** g_pos, 1 - (1 - n_score) ** g_neg

# Gamma at which mean(s ** gamma) reaches target. mean(s ** g) strictly
# decreases in g, so the root is unique. With target 0.5 this is the gamma that
# fully mixes a class; past it the class starts to invert.
def gamma_for_mean(s, target, eps=1e-3):
    s = np.clip(s, eps, 1 - eps)
    return brentq(lambda g: np.mean(s ** g) - target, 1e-8, 1e4)

# Grid of the shared gamma (one gamma for both classes): log-spaced from g_min to
# the full-mixing gamma, so gamma = 1 sits mid-range. g_top "max" stops at the
# class that mixes last (the other starts inverting near the top), "min" at the
# class that mixes first (the other never fully mixes). gamma = 1 is always in
# the grid, so plain DyS is one of the candidates.
def shared_gamma_grid(p_score, n_score, n_grid=40, g_min=0.05, g_top="max"):
    g_max_pos = gamma_for_mean(p_score, 0.5)
    g_max_neg = gamma_for_mean(1 - np.asarray(n_score), 0.5)
    if g_top == "max":
        top = max(g_max_pos, g_max_neg)
    elif g_top == "min":
        top = min(g_max_pos, g_max_neg)
    else:
        raise ValueError(f"g_top must be 'max' or 'min', got {g_top!r}")

    grid = np.union1d(np.geomspace(g_min, max(top, g_min), n_grid), [1.0])
    return grid, g_max_pos, g_max_neg

# Gamma at which the reshaped class means meet. mean(p ** g) falls and
# mean(1 - (1 - n) ** g) rises with g, so their gap strictly decreases from 1
# (g -> 0) to -1 (g -> inf) and the root is unique. Past it the classes swap
# sides: the positives sit below the negatives.
def gamma_meet(p_score, n_score, eps=1e-3):
    p = np.clip(p_score, eps, 1 - eps)
    n = np.clip(n_score, eps, 1 - eps)
    return brentq(lambda g: np.mean(p ** g) - np.mean(1 - (1 - n) ** g), 1e-8, 1e4)

# Grid of the mixing gamma (one gamma for both classes): log-spaced from the
# training scores (gamma = 1) to gamma_meet, so the search only ever mixes the
# classes and never swaps them. It runs above 1 when the positives start above
# the negatives (the usual case) and below 1 otherwise. gamma = 1 is the first
# candidate, so on ties argmin keeps the reference closest to the training scores.
def mixing_gamma_grid(p_score, n_score, n_grid=40):
    g_meet = gamma_meet(p_score, n_score)
    return np.geomspace(1.0, g_meet, n_grid), g_meet

# Where QuaDapt's reference scores come from (DySyn's scores_source flag):
#   "synthetic"    - MoSS(n_samples, alpha, m) for every m in MF (the paper's DySyn).
#   "shared_gamma" - variant A: the real training scores p_score/n_score
#                    reshaped with one gamma shared by both classes, over
#                    shared_gamma_grid(n_grid, g_top). MF is ignored.
#   "mixing_gamma" - the same shared-gamma reshape, but over
#                    mixing_gamma_grid(n_grid): start at the training scores and
#                    stop where the class means meet. MF and g_top are ignored.
SCORES_SOURCES = ("synthetic", "shared_gamma", "mixing_gamma")

# Candidate references a QuaDapt search runs over, one per value of the shape
# parameter (m or gamma). Returns (params, candidates, info): candidates[i] is
# the (positive, negative) score pair for params[i], and info carries the
# per-training-set diagnostics of the source (empty for "synthetic").
def reference_candidates(MF, scores_source="synthetic", p_score=None, n_score=None,
                         n_samples=1000, alpha=0.5, n_grid=40, g_top="max"):
    if scores_source == "synthetic":
        params = np.atleast_1d(np.round(MF, 2)).astype(float)
        candidates = []
        for mf in params:
            scores = MoSS(n_samples, alpha, mf)
            candidates.append((scores[scores[:, 1] == 1, 0], scores[scores[:, 1] == 0, 0]))
        return params, candidates, {}

    if scores_source not in SCORES_SOURCES:
        raise ValueError(f"scores_source must be one of {SCORES_SOURCES}, got {scores_source!r}")
    if p_score is None or n_score is None:
        raise ValueError(f"scores_source={scores_source!r} needs the training p_score and n_score")

    p_score = np.asarray(p_score, dtype=float)
    n_score = np.asarray(n_score, dtype=float)

    if scores_source == "mixing_gamma":
        params, g_meet = mixing_gamma_grid(p_score, n_score, n_grid=n_grid)
        candidates = [reshape_scores(p_score, n_score, g, g) for g in params]
        return params, candidates, {"g_meet": g_meet}

    # "shared_gamma"
    params, g_max_pos, g_max_neg = shared_gamma_grid(p_score, n_score, n_grid=n_grid, g_top=g_top)
    candidates = [reshape_scores(p_score, n_score, g, g) for g in params]
    return params, candidates, {"g_max_pos": g_max_pos, "g_max_neg": g_max_neg}
