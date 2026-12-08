import numpy as np

from .quantifiers import CC, PCC, T50, DySyn, DySyn_DyS, DySyn_SORD, HDy, SMM
from .quantifiers_utils import getTPRandFPRbyThreshold, MoSS, reference_candidates

# Reference scores the {base}Syn quantifiers calibrate on, in MoSS layout
# (score, label 1 positive / 0 negative). dysyn_kwargs are DySyn's
# scores_source flag and its parameters. "synthetic" draws a fresh
# MoSS(1000, 0.5, m) at the m DySyn selected, as before; the reshaped sources
# return the reshaped training scores DySyn selected. dysyn_result reuses a
# DySyn call already made with the same flag and return_metadata=True (on real
# scores the search is deterministic, so one call per test batch can serve the
# whole family).
# scores_source "recommender" runs QuaDapt_Recommender instead (it needs
# p_score/n_score and takes n_grid) and returns the scores it chose;
# "detector" does the same with QuaDapt_Detector (which also needs drift).
def selected_reference(ts, measure, MF_dysyn, dysyn_result=None, **dysyn_kwargs):
    if dysyn_kwargs.get("scores_source", "synthetic") == "synthetic":
        rQnt = dysyn_result if dysyn_result is not None else DySyn(ts, measure, MF_dysyn)
        return MoSS(1000, 0.5, rQnt[2])

    selector = {"recommender": QuaDapt_Recommender, "detector": QuaDapt_Detector}.get(dysyn_kwargs["scores_source"])
    if dysyn_result is None and selector is not None:
        sel_kwargs = {k: v for k, v in dysyn_kwargs.items() if k != "scores_source"}
        dysyn_result = selector(ts, measure=measure, MF=MF_dysyn, **sel_kwargs)
    if dysyn_result is None:
        dysyn_result = DySyn(ts, measure, MF_dysyn, return_metadata=True, **dysyn_kwargs)
    p_score = dysyn_result[3]["selected_p_scores"]
    n_score = dysyn_result[3]["selected_n_scores"]
    scores = np.concatenate((p_score, n_score))
    labels = np.concatenate((np.ones(len(p_score)), np.zeros(len(n_score))))
    return np.column_stack((scores, labels))

def ACCSyn(ts, measure, MF_dysyn, **dysyn_kwargs):
    TprFpr = np.array(getTPRandFPRbyThreshold(selected_reference(ts, measure, MF_dysyn, **dysyn_kwargs))).astype(float)

    dC = CC(ts)  # Implement CC function separately

    tpr_fpr_row = TprFpr[TprFpr[:, 0] == 0.5, 1:3].astype(float)
    if tpr_fpr_row.size == 0:
        raise ValueError("Threshold value not found in TprFpr.")

    tpr, fpr = tpr_fpr_row[0]

    result = (dC[0] - fpr) / (tpr - fpr) if (tpr - fpr) != 0 else 0
    result = max(0, min(result, 1))

    return np.array([result, 1 - result], dtype=float)

def XSyn(ts, measure, MF_dysyn, **dysyn_kwargs):
    TprFpr = np.array(getTPRandFPRbyThreshold(selected_reference(ts, measure, MF_dysyn, **dysyn_kwargs))).astype(float)
    
    # Usual X implementation
    min_index = abs((1 - TprFpr[:, 1]) - TprFpr[:, 2])
    min_index = np.argmin(min_index)

    tpr_fpr_row = TprFpr[min_index, 0:3].astype(float)
    # if tpr_fpr_row.size == 0:
    #   raise ValueError("Threshold value not found in TprFpr.")

    thr, tpr, fpr = tpr_fpr_row
    dC = CC(ts, thr)  # Implement CC function separately

    result = (dC[0] - fpr) / (tpr - fpr) if (tpr - fpr) != 0 else 0
    result = max(0, min(result, 1))

    return np.array([result, 1 - result], dtype=float)

def MAXSyn(ts, measure, MF_dysyn, **dysyn_kwargs):
    TprFpr = np.array(getTPRandFPRbyThreshold(selected_reference(ts, measure, MF_dysyn, **dysyn_kwargs))).astype(float)

    # Usual MAX implementation
    max_index = abs(TprFpr[:, 1] - TprFpr[:, 2])
    max_index = np.argmax(max_index)

    tpr_fpr_row = TprFpr[max_index, 0:3].astype(float)

    thr, tpr, fpr = tpr_fpr_row
    dC = CC(ts, thr)  # Implement CC function separately

    result = (dC[0] - fpr) / (tpr - fpr) if (tpr - fpr) != 0 else 0
    result = max(0, min(result, 1))

    return np.array([result, 1 - result], dtype=float)

def T50Syn(ts, measure, MF_dysyn, **dysyn_kwargs):
    TprFpr = np.array(getTPRandFPRbyThreshold(selected_reference(ts, measure, MF_dysyn, **dysyn_kwargs))).astype(float)

    return T50(ts, TprFpr)  # Reuse the T50 function

def MSSyn(ts, measure, MF_dysyn, **dysyn_kwargs):
    results = []

    TprFpr = np.array(getTPRandFPRbyThreshold(selected_reference(ts, measure, MF_dysyn, **dysyn_kwargs))).astype(float)

    # Usual MS implementation
    threshold_set = np.arange(0.01, 1.00, 0.01)

    for threshold in threshold_set:
      threshold = round(threshold, 2) # 0.060000003 shenanigans
      tpr, fpr = TprFpr[TprFpr[:, 0] == threshold, 1:3].astype(float)[0]
      dC = CC(ts, threshold)  # Implement CC function separately

      result = (dC[0] - fpr) / (tpr - fpr) if (tpr - fpr) != 0 else 0
      result = max(0, min(result, 1))

      results.append(result)

    result = np.median(results)
    return np.array([result, 1 - result], dtype=float)

def MS2Syn(ts, measure, MF_dysyn, **dysyn_kwargs):
    results = []

    TprFpr = np.array(getTPRandFPRbyThreshold(selected_reference(ts, measure, MF_dysyn, **dysyn_kwargs))).astype(float)
    
    # Usual MS2 implementation
    index = np.where(abs(TprFpr[:,1]-TprFpr[:,2]) > (1/4))[0].tolist()
    threshold_set = TprFpr[index,0]
    if threshold_set.shape[0] == 0:
      threshold_set = np.arange(0.01, 1.00, 0.01)

    # else usual MS
    for threshold in threshold_set:
      threshold = round(threshold, 2) # 0.060000003 shenanigans
      tpr, fpr = TprFpr[TprFpr[:, 0] == threshold, 1:3].astype(float)[0]
      dC = CC(ts, threshold)  # Implement CC function separately

      result = (dC[0] - fpr) / (tpr - fpr) if (tpr - fpr) != 0 else 0
      result = max(0, min(result, 1))

      results.append(result)

    result = np.median(results)
    return np.array([result, 1 - result], dtype=float)

def PACCSyn(ts, measure, MF_dysyn, **dysyn_kwargs):
    TprFpr = np.array(getTPRandFPRbyThreshold(selected_reference(ts, measure, MF_dysyn, **dysyn_kwargs))).astype(float)

    dC = PCC(ts)

    tpr_fpr_row = TprFpr[TprFpr[:, 0] == 0.5, 1:3].astype(float)
    if tpr_fpr_row.size == 0:
        raise ValueError("Threshold value not found in TprFpr.")

    tpr, fpr = tpr_fpr_row[0]

    result = (dC[0] - fpr) / (tpr - fpr) if (tpr - fpr) != 0 else 0
    result = max(0, min(result, 1))

    return np.array([result, 1 - result], dtype=float)

def SMMSyn(ts, measure, MF_dysyn, **dysyn_kwargs):
    best_scores = selected_reference(ts, measure, MF_dysyn, **dysyn_kwargs) # sempre NaN em 0 de distances

    best_p = best_scores[best_scores[:, 1] == 1, 0]
    best_n = best_scores[best_scores[:, 1] == 0, 0]
    result = SMM(best_p, best_n, ts)

    return result

# Same scores_source flag as DySyn (see reference_candidates), searched with HDy.
def HDySyn(ts, MF=np.arange(0.1, 1.0, 0.2), **source_kwargs):
    # reference_candidates keeps MF iterable (handles scalar numpy.float64 / 0-d arrays)
    params, candidates, _ = reference_candidates(MF, **source_kwargs)

    results = []
    distances = []

    for test_p, test_n in candidates:
        rQnt = HDy(test_p, test_n, ts)  # Implement DySyn_DyS separately

        distances.append(rQnt[1])
        results.append(rQnt[0][0])

    best_result = round(results[np.argmin(distances)], 2)
    return [np.array([best_result, 1 - best_result]), min(distances), params[np.argmin(distances)]]

# The reference sources QuaDapt_Recommender compares, in tie-break order: on
# equal distances argmin keeps the first, so the simplest reference wins.
#   "training"  - the model's own cross-validated training scores, unchanged.
#   "gamma1"    - DySyn over the mixing-gamma reshapes of the training scores
#                 (scores_source "mixing_gamma": gamma from 1 to where the class
#                 means meet).
#   "synthetic" - DySyn over MoSS(1000, 0.5, m) for m in MF (the paper's DySyn).
RECOMMENDER_SOURCES = ("training", "gamma1", "synthetic")

# The sources QuaDapt_Detector compares once its drift detector flags a batch,
# in tie-break order. Without drift it keeps "training" and searches nothing.
DETECTOR_SEARCH_SOURCES = ("gamma1", "synthetic")
DETECTOR_SOURCES = ("training",) + DETECTOR_SEARCH_SOURCES

_SOURCE_KEYS = ("distance", "alpha", "param")


# The "training" source: the same per-candidate search DySyn runs, on the
# training scores as they are.
def _training_source(ts, p_score, n_score, measure):
    if measure == "sord":
        training = DySyn_SORD(p_score, n_score, ts)
    else:
        training = DySyn_DyS(p_score, n_score, ts, measure)
    return {
        "alpha": float(training[0][0]),
        "distance": float(training[1]),
        "param": 1.0,
        "p_scores": p_score,
        "n_scores": n_score,
    }


# A source searched by DySyn (return_metadata=True): its best candidate.
def _search_source(result):
    return {
        "alpha": float(result[0][0]),
        "distance": float(result[1]),
        "param": float(result[2]),
        "p_scores": result[3]["selected_p_scores"],
        "n_scores": result[3]["selected_n_scores"],
    }


def _gamma1_search(ts, p_score, n_score, measure, MF, n_grid):
    return DySyn(ts, measure, MF, return_metadata=True, scores_source="mixing_gamma",
                 p_score=p_score, n_score=n_score, n_grid=n_grid)


def _synthetic_search(ts, measure, MF):
    return DySyn(ts, measure, MF, return_metadata=True, scores_source="synthetic")


# Keep the source (among names, in tie-break order) closest to the test scores
# and build the DySyn-shaped result both selectors return. gamma1 at its first
# grid point (gamma = 1) is the training scores, so it is reported as
# "training".
def _select_source(per_source, names, scores_source, all_sources, g_meet, extra=None):
    distances = [per_source[name]["distance"] for name in names]
    winner = names[int(np.argmin(distances))]
    best = per_source[winner]
    chosen_source = "training" if winner == "gamma1" and best["param"] == 1.0 else winner

    alpha = round(best["alpha"], 2)
    return [
        np.array([alpha, 1 - alpha]),
        best["distance"],
        best["param"],
        {
            "selected_p_scores": best["p_scores"],
            "selected_n_scores": best["n_scores"],
            "selected_mf": best["param"],
            "scores_source": scores_source,
            "chosen_source": chosen_source,
            "winning_search": winner,
            "g_meet": g_meet,
            **(extra or {}),
            **{f"{name}_{key}": per_source[name][key] if name in per_source else float("nan")
               for name in all_sources for key in _SOURCE_KEYS},
        },
    ]


# QuaDapt_Recommender: run the DyS search over each source, keep the one whose
# best reference is closest to the test scores ts, and hand its scores to the
# quantifiers. Every distance comes from the same DySyn_DyS (or DySyn_SORD) call
# with the same measure -- for DySyn_DyS the mean over DYSYN_BIN_SIZES -- so
# they are comparable across sources.
#
# Returns a DySyn-shaped result, [prevalences, distance, param, metadata], so
# the {base}Syn functions take it as dysyn_result (with scores_source
# "recommender"). param is the winner's shape parameter: gamma for "training"
# (1.0) and "gamma1", m for "synthetic". metadata holds the selected scores --
# the exact sample whose distance won, never a fresh MoSS draw -- the chosen
# source and, per source, its distance, DyS estimate and parameter.
#
# gamma1's grid starts at gamma = 1, i.e. the (clipped) training scores, so
# gamma1 can never lose to "training" by more than the clipping. When gamma1
# wins at gamma = 1 the chosen source is reported as "training".
#
# gamma1_result / synthetic_result reuse DySyn searches already made for this
# batch with return_metadata=True (the gamma1 search is deterministic).
def QuaDapt_Recommender(ts, p_score, n_score, measure="topsoe", MF=np.arange(0.1, 1.0, 0.2), n_grid=40,
                        gamma1_result=None, synthetic_result=None):
    p_score = np.asarray(p_score, dtype=float)
    n_score = np.asarray(n_score, dtype=float)

    if gamma1_result is None:
        gamma1_result = _gamma1_search(ts, p_score, n_score, measure, MF, n_grid)
    if synthetic_result is None:
        synthetic_result = _synthetic_search(ts, measure, MF)

    per_source = {
        "training": _training_source(ts, p_score, n_score, measure),
        "gamma1": _search_source(gamma1_result),
        "synthetic": _search_source(synthetic_result),
    }
    return _select_source(per_source, RECOMMENDER_SOURCES, "recommender", RECOMMENDER_SOURCES,
                          g_meet=gamma1_result[3].get("g_meet"))


# QuaDapt_Detector: a drift detector (IBDD in the experiments) decides first
# whether the batch needs QuaDapt at all.
#   drift False - keep the training scores; neither search runs.
#   drift True  - run the gamma1 and synthetic DyS searches and keep the one
#                 closest to the test scores, as QuaDapt_Recommender does but
#                 without "training" among the candidates.
# The training source is always measured (one DyS fit, cheap) and reported in
# the metadata as a diagnostic; it only competes when there is no drift. When
# gamma1 wins at gamma = 1 under drift the chosen source is reported as
# "training" (the detector flagged drift, but the scores did not move).
#
# Returns the same DySyn-shaped result as QuaDapt_Recommender (scores_source
# "detector"), plus metadata["drift"]. The gamma1/synthetic entries are NaN on
# batches without drift. gamma1_result / synthetic_result reuse searches
# already made for this batch; they are ignored when there is no drift.
def QuaDapt_Detector(ts, p_score, n_score, drift, measure="topsoe", MF=np.arange(0.1, 1.0, 0.2), n_grid=40,
                     gamma1_result=None, synthetic_result=None):
    p_score = np.asarray(p_score, dtype=float)
    n_score = np.asarray(n_score, dtype=float)
    drift = bool(drift)

    per_source = {"training": _training_source(ts, p_score, n_score, measure)}
    if not drift:
        return _select_source(per_source, ("training",), "detector", DETECTOR_SOURCES,
                              g_meet=None, extra={"drift": False})

    if gamma1_result is None:
        gamma1_result = _gamma1_search(ts, p_score, n_score, measure, MF, n_grid)
    if synthetic_result is None:
        synthetic_result = _synthetic_search(ts, measure, MF)
    per_source["gamma1"] = _search_source(gamma1_result)
    per_source["synthetic"] = _search_source(synthetic_result)
    return _select_source(per_source, DETECTOR_SEARCH_SOURCES, "detector", DETECTOR_SOURCES,
                          g_meet=gamma1_result[3].get("g_meet"), extra={"drift": True})
