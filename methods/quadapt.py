import numpy as np

from .quantifiers import CC, PCC, T50, DySyn, HDy, SMM
from .quantifiers_utils import getTPRandFPRbyThreshold, MoSS, reference_candidates

# Reference scores the {base}Syn quantifiers calibrate on, in MoSS layout
# (score, label 1 positive / 0 negative). dysyn_kwargs are DySyn's
# scores_source flag and its parameters. "synthetic" draws a fresh
# MoSS(1000, 0.5, m) at the m DySyn selected, as before; the reshaped sources
# return the reshaped training scores DySyn selected. dysyn_result reuses a
# DySyn call already made with the same flag and return_metadata=True (on real
# scores the search is deterministic, so one call per test batch can serve the
# whole family).
def selected_reference(ts, measure, MF_dysyn, dysyn_result=None, **dysyn_kwargs):
    if dysyn_kwargs.get("scores_source", "synthetic") == "synthetic":
        rQnt = dysyn_result if dysyn_result is not None else DySyn(ts, measure, MF_dysyn)
        return MoSS(1000, 0.5, rQnt[2])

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