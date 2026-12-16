"""How likely each QuaDapt strategy beats its classic quantifier on a dataset.

Learned from the recommender run as the QuaDapt-Dashboard shows it
(public/data/results/recommender/, read through quadapt_variants.py): for every
dataset, class and quantifier, the mean AE of the classic base and of six
QuaDapt strategies (syn, gamma, gamma1, rec, ibdd, det; see quadapt_variants).

Features come from the dataset itself, the way ovr.py sees it, so a dataset the
run never saw can be scored too:

1. Scores as ovr.py makes them: the same split and scaling, per positive class
   the 10-fold cross-validated LogisticRegression training scores and the refit
   model's scores on the test half, and the run's UPP batches (batch_index lines
   up with the real runs).
2. Reference fit, training scores first. For every OvR model and test batch,
   the DyS distance (Topsoe, mean over ovr.py's bin sizes 4..20 and 30, best
   mixture weight on a 0.02 grid) between the batch's scores and each reference
   QuaDapt can choose from:
       train   the model's own training scores (what classic DyS uses)
       gamma1  their power reshapes from gamma = 1 to where the class means
               meet (mixing_gamma_grid, 40 points)
       gamma   their power reshapes up to the gamma that fully mixes the last
               class (shared_gamma_grid, g_top "max", 40 points)
       syn     MoSS(m) samples, m = 0.05 .. 0.95 (only after the real ones)
   How much a reshape of the real training scores closes the gap to the test
   batch (log d_train / d_best), and which source the recommender would take,
   are the features QuaDapt's own choice rests on.
3. Per OvR model: the training AUC, positive share and g_meet; the batch
   features above averaged over the batches; the AUC shift of the batches
   (their negatives' class mix, as before) and how far their prevalence moves.
   Per dataset: classes, prior imbalance / entropy and mean TV of the batches
   (the dashboard's definitions), rows, features.
4. Per strategy, gradient-boosted trees on (class features, quantifier) predict
   whether the strategy's per-class mean AE beats classic and by how much.
   Because the dashboard's dataset AE is the mean of its per-class AEs, the
   mean predicted per-class delta is the predicted dataset delta. Everything is
   scored leave-one-dataset-out against the dashboard (validation.csv), next to
   a quantifier-only baseline.

Usage:
    python quadapt_likelihood.py -exp recommender_aedes.txt -exp recommender_sabethes.txt
    python quadapt_likelihood.py -dts datasets/ours/Nursery.csv
    python quadapt_likelihood.py --fit-only           # refit/report from cached features

Outputs (results/quadapt_likelihood/, gitignored):
    scores/<dataset>.pkl         cached scores and batches (--refresh to redo)
    reference_fit/<dataset>.csv  one row per (model, batch): distances per source
    features.csv                 one row per (dataset, OvR model)
    validation.csv               leave-one-dataset-out scores per strategy
    drivers.csv                  Spearman of each feature with each strategy's
                                 per-class gain (classic AE - strategy AE)
    predictions.csv              per (dataset, strategy, quantifier): predicted
                                 P(class win), predicted and real AE delta
    summary.csv                  per (dataset, strategy): best quantifier and verdict
    likelihood_heatmap.png       predicted gain, datasets x strategies
    drivers.png                  what drives each strategy's gain
"""
import argparse
import glob
import os
import pickle
import re
import sys

import numpy as np
import pandas as pd

import quadapt_variants as qv
from methods.quantifiers_utils import mixing_gamma_grid, reshape_scores, shared_gamma_grid

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(ROOT, "results", "quadapt_likelihood")

BIN_SIZES = list(range(4, 21, 2)) + [30]  # methods/quantifiers.py DYSYN_BIN_SIZES
ALPHAS = np.linspace(0, 1, 51)
N_GRID = 40
MOSS_M = np.round(np.arange(0.05, 1.0, 0.05), 2)
MOSS_N = 1000

STRATEGIES = qv.VARIANTS
BASES = qv.BASES

MODEL_FEATURES = [
    "auc_tr", "prior_tr", "log_g_meet",
    "log_d_train", "gain_gamma1", "gain_gamma", "gain_syn",
    "pick_train", "pick_gamma1", "pick_syn", "abs_log_gamma1", "log_gamma", "m_syn",
    "auc_shift", "auc_shift_abs", "prev_dev",
]
DATASET_FEATURES = ["n_classes", "log_imbalance", "entropy_norm", "mean_tv", "log_rows", "log_features",
                    "log_rows_per_col"]
FEATURES = DATASET_FEATURES + MODEL_FEATURES

# Verdicts on the predicted P(per-class win) of the best quantifier.
LIKELY, UNLIKELY = 0.5, 0.3


# ---------------------------------------------------------------- helpers

def auc(pos, neg):
    """P(pos > neg) + 0.5 P(pos == neg) over all pairs (Mann-Whitney AUC)."""
    pos = np.sort(np.asarray(pos, dtype=float))
    neg = np.asarray(neg, dtype=float)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    lo = np.searchsorted(pos, neg, side="left")
    hi = np.searchsorted(pos, neg, side="right")
    return ((len(pos) - hi).sum() + 0.5 * (hi - lo).sum()) / (len(pos) * len(neg))


def hist(scores, b):
    """methods.quantifiers_utils.getHist: b equal bins on [0, 1], smoothed."""
    scores = np.asarray(scores, dtype=float)
    idx = np.clip((scores * b).astype(int), 0, b - 1)
    return (1.0 / b + np.bincount(idx, minlength=b)) / (len(scores) + 1)


def dataset_name_of(path):
    return path.replace("\\", "/").split("/")[-1].rsplit(".", 1)[0]


def dashboard_id(name, ids):
    """The dashboard id of a dataset file name (slug, or a slug prefix as for amazon)."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
    if slug in ids:
        return slug
    hits = [i for i in ids if slug.startswith(i + "_")]
    return max(hits, key=len) if hits else None


# ---------------------------------------------------------------- reference fit

def references(pos, neg, seed=0):
    """(source, parameter, positive scores, negative scores) of every reference."""
    refs = [("train", 1.0, pos, neg)]
    g1, g_meet = mixing_gamma_grid(pos, neg, n_grid=N_GRID)
    refs += [("gamma1", g, *reshape_scores(pos, neg, g, g)) for g in g1 if not np.isclose(g, 1.0)]
    gg, _, _ = shared_gamma_grid(pos, neg, n_grid=N_GRID, g_top="max")
    refs += [("gamma", g, *reshape_scores(pos, neg, g, g)) for g in gg if not np.isclose(g, 1.0)]
    rng = np.random.default_rng(seed)
    for m in MOSS_M:
        refs.append(("syn", m, rng.uniform(size=MOSS_N // 2) ** m, 1 - rng.uniform(size=MOSS_N // 2) ** m))
    return refs, g_meet


class ReferenceFit:
    """DyS distance of a test sample to every reference, at its best mixture weight."""

    def __init__(self, refs):
        self.source = np.array([r[0] for r in refs])
        self.param = np.array([r[1] for r in refs], dtype=float)
        self.mix = []
        for b in BIN_SIZES:
            hp = np.array([hist(r[2], b) for r in refs])
            hn = np.array([hist(r[3], b) for r in refs])
            self.mix.append(ALPHAS[None, :, None] * hp[:, None, :] + (1 - ALPHAS)[None, :, None] * hn[:, None, :])

    def distances(self, tests, chunk=16):
        """(n_tests, n_refs): Topsoe distance at the best alpha, mean over bin sizes."""
        out = np.zeros((len(tests), len(self.source)))
        for start in range(0, len(tests), chunk):
            part = tests[start:start + chunk]
            for b, M in zip(BIN_SIZES, self.mix):
                U = np.array([hist(t, b) for t in part])[:, None, None, :]
                S = M[None] + U
                d = (M[None] * np.log(2 * M[None] / S) + U * np.log(2 * U / S)).sum(-1)
                out[start:start + len(part)] += d.min(-1)
        return out / len(BIN_SIZES)


# ---------------------------------------------------------------- real scores

def dataset_scores(path, batch_size=100, n_jobs=12, refresh=False):
    """Scores and test batches of one dataset under ovr.py's OvR configuration."""
    name = dataset_name_of(path)
    suffix = "" if batch_size == 100 else f"_bs{batch_size}"
    cache = os.path.join(OUT_ROOT, "scores", f"{name}{suffix}.pkl")
    if os.path.exists(cache) and not refresh:
        with open(cache, "rb") as f:
            return pickle.load(f)

    import ovr  # heavy (sklearn, mlquantify, the detectors), only needed here
    from mlquantify.model_selection import UPP
    from sklearn.model_selection import train_test_split

    ovr.N_JOBS = n_jobs
    ovr.UPP_BATCH_SIZE = batch_size
    path = path.replace("\\", "/")

    df = ovr.pre_process_dts(pd.read_csv(path), name, path)
    synthetic = ovr.is_synthetic_dataset(path)
    if synthetic:
        train_df, test_df, batch_indices, _ = ovr.split_synthetic_by_time(df)
    else:
        train_df, test_df = train_test_split(df, test_size=0.5, stratify=df["class"], random_state=42)
        batch_indices = None
    if not (synthetic and not getattr(ovr, "SCALE_SYNTHETIC", True)):
        train_df, scaler, scaled = ovr.scale_dataset(train_df)
        if scaled:
            test_df, _, _ = ovr.scale_dataset(test_df, scaler=scaler)

    labels = train_df["class"].to_numpy()
    positives = ovr.ovr_positive_classes(train_df["class"])
    X_train = train_df.copy().drop(columns=["class"])
    print(f"  training {len(positives)} OvR model(s) on {len(train_df)} rows ...")
    fits = ovr.cross_validated_fits(X_train, {c: (labels == c).astype(int) for c in positives}, n_jobs)

    X_test = test_df.drop(columns=["class"])
    y_test = test_df["class"].to_numpy()
    if batch_indices is None:
        upp = UPP(batch_size=batch_size, n_prevalences=100, repeats=10, random_state=42)
        batch_indices = list(upp.split(X_test, test_df["class"]))

    models = {}
    for c in positives:
        clf, validation_scores, _ = fits[c]
        _, pos, neg = ovr.binary_score_summary(validation_scores)
        models[c] = {"cv_pos": pos, "cv_neg": neg, "test": clf.predict_proba(X_test)[:, 1]}

    data = {
        "name": name, "path": path, "synthetic": synthetic, "batch_size": batch_size,
        "classes": sorted(pd.unique(labels).tolist(), key=str), "positives": positives,
        "n_train": len(train_df), "n_test": len(test_df),
        "y_test": y_test, "batches": [np.asarray(b) for b in batch_indices], "models": models,
    }
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(data, f)
    return data


def dataset_descriptors(data, n_features):
    """The dashboard's prior / drift descriptors, from the run's own batches;
    n_features counts the CSV's columns but the class, as the dashboard does."""
    classes = data["classes"]
    idx = {c: k for k, c in enumerate(classes)}
    y = np.array([idx[v] for v in data["y_test"]])
    real = np.array([np.bincount(y[b], minlength=len(classes)) / len(b) for b in data["batches"]])
    prior = real.mean(0)
    p = prior[prior > 0]
    entropy = float(-(p * np.log(p)).sum())
    n_rows = data["n_train"] + data["n_test"]
    n_feat = n_features
    return {
        "n_classes": len(classes),
        "log_imbalance": np.log(prior.max() / prior.min()) if prior.min() > 0 else np.nan,
        "entropy_norm": entropy / np.log(len(classes)) if len(classes) > 1 else 0.0,
        "mean_tv": float((0.5 * np.abs(real - prior).sum(1)).mean()),
        "log_rows": np.log(n_rows), "log_features": np.log(n_feat),
        "log_rows_per_col": np.log(n_rows / n_feat),
    }


def reference_table(data, stride=5):
    """One row per (OvR model, batch): AUC drift and distances to every source."""
    y = data["y_test"]
    classes = data["classes"]
    class_idx = {c: k for k, c in enumerate(classes)}
    y_idx = np.array([class_idx[v] for v in y])
    keep = np.arange(0, len(data["batches"]), stride)
    batches = [data["batches"][k] for k in keep]
    counts = np.array([np.bincount(y_idx[b], minlength=len(classes)) for b in batches])
    sizes = counts.sum(1)

    frames = []
    for c in data["positives"]:
        m = data["models"][c]
        s = m["test"]
        kc = class_idx[c]
        pos_te = s[y_idx == kc]
        if len(pos_te) == 0:
            continue
        auc_tr = auc(m["cv_pos"], m["cv_neg"])
        auc_all = auc(pos_te, s[y_idx != kc])
        if data["synthetic"]:
            auc_te = np.array([auc(s[b][y_idx[b] == kc], s[b][y_idx[b] != kc])
                               if 0 < (y_idx[b] == kc).sum() < len(b) else auc_all for b in batches])
        else:
            auc_k = np.array([auc(pos_te, s[y_idx == k]) if k != kc else 0.0 for k in range(len(classes))])
            neg_counts = counts.copy()
            neg_counts[:, kc] = 0
            n_neg = neg_counts.sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                auc_te = (neg_counts * np.nan_to_num(auc_k)).sum(1) / n_neg
            auc_te = np.where(n_neg > 0, auc_te, auc_all)

        refs, g_meet = references(np.asarray(m["cv_pos"], float), np.asarray(m["cv_neg"], float))
        fit = ReferenceFit(refs)
        D = fit.distances([s[b] for b in batches])
        frame = {"dataset": data["name"], "class": str(c), "batch_index": keep,
                 "prevalence": counts[:, kc] / sizes, "auc_tr": auc_tr, "auc_te": auc_te,
                 "prior_tr": len(m["cv_pos"]) / (len(m["cv_pos"]) + len(m["cv_neg"])), "g_meet": g_meet,
                 "d_train": D[:, fit.source == "train"][:, 0]}
        for src in ("gamma1", "gamma", "syn"):
            cols = np.flatnonzero(fit.source == src)
            best = cols[D[:, cols].argmin(1)]
            frame[f"d_{src}"] = D[np.arange(len(D)), best]
            frame[f"p_{src}"] = fit.param[best]
        frames.append(pd.DataFrame(frame))
    return pd.concat(frames, ignore_index=True)


def model_features(ref, descriptors):
    """One row per OvR model: the reference-fit table summarized over batches."""
    r = ref.copy()
    d_tr = r.d_train.clip(lower=1e-12)
    d_g1 = np.minimum(r.d_train, r.d_gamma1)
    r["gain_gamma1"] = np.log(d_tr / d_g1.clip(lower=1e-12))
    r["gain_gamma"] = np.log(d_tr / np.minimum(r.d_train, r.d_gamma).clip(lower=1e-12))
    r["gain_syn"] = np.log(d_tr / r.d_syn.clip(lower=1e-12))
    # QuaDapt_Recommender's pick: training, its gamma1 reshape or MoSS, whichever is closest.
    r["pick_train"] = (r.d_train <= np.minimum(r.d_gamma1, r.d_syn)).astype(float)
    r["pick_syn"] = ((r.d_syn < r.d_gamma1) & (r.d_syn < r.d_train)).astype(float)
    r["pick_gamma1"] = 1.0 - r.pick_train - r.pick_syn
    r["abs_log_gamma1"] = np.where(r.d_gamma1 < r.d_train, np.abs(np.log(r.p_gamma1)), 0.0)
    r["log_gamma"] = np.where(r.d_gamma < r.d_train, np.log(r.p_gamma), 0.0)
    r["log_d_train"] = np.log(d_tr)
    r["auc_shift"] = r.auc_te - r.auc_tr
    r["auc_shift_abs"] = r.auc_shift.abs()
    prior_c = r.groupby("class").prevalence.transform("mean")
    r["prev_dev"] = (r.prevalence - prior_c).abs()
    f = r.groupby(["dataset", "class"]).agg(
        auc_tr=("auc_tr", "first"), prior_tr=("prior_tr", "first"), g_meet=("g_meet", "first"),
        log_d_train=("log_d_train", "mean"), gain_gamma1=("gain_gamma1", "mean"),
        gain_gamma=("gain_gamma", "mean"), gain_syn=("gain_syn", "mean"),
        pick_train=("pick_train", "mean"), pick_gamma1=("pick_gamma1", "mean"), pick_syn=("pick_syn", "mean"),
        abs_log_gamma1=("abs_log_gamma1", "mean"), log_gamma=("log_gamma", "mean"), m_syn=("p_syn", "median"),
        auc_shift=("auc_shift", "mean"), auc_shift_abs=("auc_shift_abs", "mean"), prev_dev=("prev_dev", "mean"),
    ).reset_index()
    f["log_g_meet"] = np.log(f.pop("g_meet"))
    for k, v in descriptors.items():
        f[k] = v
    return f


def features_for(path, args):
    data = dataset_scores(path, args.batch_size, args.n_jobs, args.refresh)
    ref = reference_table(data, args.stride)
    ref.to_csv(os.path.join(OUT_ROOT, "reference_fit", f"{data['name']}.csv"), index=False)
    n_features = pd.read_csv(path, nrows=2).shape[1] - 1
    f = model_features(ref, dataset_descriptors(data, n_features))
    # A binary dataset has one OvR model; the dashboard reports both classes, with the
    # same AE (normalized predictions), so the other class shares its features.
    missing = [str(c) for c in data["classes"] if str(c) not in set(f["class"])]
    if len(data["positives"]) == 1 and len(missing) == 1:
        f = pd.concat([f, f.assign(**{"class": missing[0]})], ignore_index=True)
    return f


# ---------------------------------------------------------------- learning

def training_table(features, units):
    """Features joined to the dashboard's per-class outcomes, one row per
    (dataset, class, quantifier, strategy)."""
    ids = set(units.dataset)
    f = features.assign(id=features.dataset.map(lambda n: dashboard_id(n, ids)))
    u = units[units["class"] != "__all__"]
    t = f.merge(u, left_on=["id", "class"], right_on=["dataset", "class"], suffixes=("", "_dash"))
    return t.drop(columns=["dataset_dash"])


def design(t):
    X = t[FEATURES].astype(float).copy()
    for b in BASES:
        X[f"base_{b}"] = (t.base == b).astype(float)
    return X


def _classifier():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
                                          min_samples_leaf=40, random_state=0)


def _regressor():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
                                         min_samples_leaf=40, random_state=0)


def lodo_predict(t, base_only=False):
    """Leave-one-dataset-out predictions of P(class win) and the class AE delta."""
    X = design(t)
    if base_only:
        X = X[[c for c in X if c.startswith("base_")]]
    y_win = (t.win == 1).astype(int).to_numpy()
    y_delta = t.delta.to_numpy()
    p_win = np.full(len(t), np.nan)
    p_delta = np.full(len(t), np.nan)
    for d in t.id.unique():
        test = (t.id == d).to_numpy()
        if y_win[~test].min() == y_win[~test].max():
            continue
        clf = _classifier().fit(X[~test], y_win[~test])
        p_win[test] = clf.predict_proba(X[test])[:, 1]
        reg = _regressor().fit(X[~test], y_delta[~test])
        p_delta[test] = reg.predict(X[test])
    return p_win, p_delta


def _spearman(a, b):
    a, b = pd.Series(a), pd.Series(b)
    ok = a.notna() & b.notna()
    return a[ok].rank().corr(b[ok].rank()) if ok.sum() > 3 else np.nan


def evaluate(t):
    """LODO scores of the full model and a quantifier-only baseline per strategy."""
    rows, preds = [], []
    for s in STRATEGIES:
        ts = t[t.variant == s].reset_index(drop=True)
        if ts.id.nunique() < 5:
            continue
        for kind in ("full", "base_only"):
            pw, pdl = lodo_predict(ts, base_only=(kind == "base_only"))
            e = ts.assign(p_win=pw, p_delta=pdl)
            # dataset x quantifier: mean over classes (= the dashboard's dataset delta)
            db = e.groupby(["id", "base"]).agg(p_win=("p_win", "mean"), p_delta=("p_delta", "mean"),
                                               delta=("delta", "mean")).reset_index()
            dd = db.groupby("id")[["p_win", "p_delta", "delta"]].mean()
            won = db.delta < 0
            rows.append({
                "strategy": s, "model": kind, "n_datasets": ts.id.nunique(), "n_units": len(ts),
                "class_win_rate": (ts.win == 1).mean(),
                "class_auc": auc(e.p_win[ts.win == 1], e.p_win[ts.win == 0]),
                "class_spearman_delta": _spearman(e.p_delta, e.delta),
                "pair_win_rate": won.mean(),
                "pair_auc_pwin": auc(db.p_win[won], db.p_win[~won]) if won.any() and (~won).any() else np.nan,
                "pair_auc_pdelta": auc(-db.p_delta[won], -db.p_delta[~won]) if won.any() and (~won).any() else np.nan,
                "pair_spearman_delta": _spearman(db.p_delta, db.delta),
                # the baseline predicts the same mean for every dataset: no ranking to score
                "dataset_spearman_delta": _spearman(dd.p_delta, dd.delta) if kind == "full" else np.nan,
            })
            if kind == "full":
                preds.append(db.assign(strategy=s))
    return pd.DataFrame(rows), (pd.concat(preds, ignore_index=True) if preds else pd.DataFrame())


def drivers(t):
    """Spearman of each feature with each strategy's per-class gain (-delta)."""
    rows = []
    for s, g in t.groupby("variant"):
        for k in FEATURES:
            rows.append({"strategy": s, "feature": k, "spearman": _spearman(g[k], -g.delta), "n": len(g)})
    return pd.DataFrame(rows)


def fit_full(t):
    """Models on every dashboard dataset, per strategy, for datasets outside the run."""
    models = {}
    for s in STRATEGIES:
        ts = t[t.variant == s]
        if ts.id.nunique() < 5:
            continue
        X = design(ts)
        models[s] = (_classifier().fit(X, (ts.win == 1).astype(int)), _regressor().fit(X, ts.delta))
    return models


def predict_new(features, models):
    rows = []
    for s, (clf, reg) in models.items():
        for b in BASES:
            x = features.assign(base=b)
            X = design(x)
            rows.append(x[["dataset", "class", "base"]].assign(
                strategy=s, p_win=clf.predict_proba(X)[:, 1], p_delta=reg.predict(X)))
    p = pd.concat(rows, ignore_index=True)
    return p.groupby(["dataset", "strategy", "base"]).agg(p_win=("p_win", "mean"),
                                                          p_delta=("p_delta", "mean")).reset_index()


def summarize(pred):
    """Per (dataset, strategy): the quantifier with the best predicted delta."""
    out = []
    for (d, s), g in pred.groupby(["dataset", "strategy"]):
        best = g.loc[g.p_delta.idxmin()]
        row = {"dataset": d, "strategy": s, "best_base": best.base, "best_p_delta": best.p_delta,
               "best_p_win": best.p_win, "mean_p_delta": g.p_delta.mean(), "mean_p_win": g.p_win.mean(),
               "n_bases_pred_better": int((g.p_delta < 0).sum())}
        if "delta" in g and g.delta.notna().any():
            row.update({"real_best_delta": g.loc[g.p_delta.idxmin(), "delta"], "real_mean_delta": g.delta.mean(),
                        "real_bases_better": int((g.delta < 0).sum())})
        row["verdict"] = ("likely" if best.p_delta < 0 and best.p_win >= LIKELY
                          else "unlikely" if best.p_delta > 0 and best.p_win < UNLIKELY else "toss-up")
        out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- figures

def plot_heatmap(summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    cmap = LinearSegmentedColormap.from_list("div", ["#1b64be", "#9dc8f7", "#efefef", "#f3b5ab", "#dc3c3d"])
    piv = summary.pivot(index="dataset", columns="strategy", values="best_p_delta").reindex(columns=STRATEGIES)
    piv = piv.loc[piv.min(axis=1).sort_values().index]
    lim = np.nanpercentile(np.abs(piv.to_numpy()), 95) or 0.01
    fig, ax = plt.subplots(figsize=(8, 0.22 * len(piv) + 1.8))
    im = ax.imshow(piv.to_numpy(), cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    best = summary.set_index(["dataset", "strategy"]).best_base
    for i, d in enumerate(piv.index):
        for j, s in enumerate(piv.columns):
            if (d, s) in best.index and np.isfinite(piv.iat[i, j]):
                ax.text(j, i, best[(d, s)], ha="center", va="center", fontsize=6, color="#191919")
    ax.set_xticks(range(len(piv.columns)), [qv.VARIANT_LABEL[s] for s in piv.columns], fontsize=8, rotation=25, ha="right")
    ax.set_yticks(range(len(piv)), [n if len(n) < 34 else n[:31] + "..." for n in piv.index], fontsize=7)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Predicted AE delta of the best quantifier per strategy (blue = QuaDapt better)\n"
                 "dashboard datasets: leave-one-dataset-out; label = that quantifier", loc="left", fontsize=9)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_drivers(dr, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    cmap = LinearSegmentedColormap.from_list("div", ["#dc3c3d", "#f3b5ab", "#efefef", "#9dc8f7", "#1b64be"])
    piv = dr.pivot(index="feature", columns="strategy", values="spearman").reindex(index=FEATURES,
                                                                                   columns=STRATEGIES)
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(piv) + 1.5))
    im = ax.imshow(piv.to_numpy(), cmap=cmap, norm=TwoSlopeNorm(0, -0.6, 0.6), aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7, color="#191919")
    ax.set_xticks(range(piv.shape[1]), [qv.VARIANT_LABEL[s] for s in piv.columns], fontsize=8, rotation=25, ha="right")
    ax.set_yticks(range(piv.shape[0]), piv.index, fontsize=8)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Spearman of each feature with the strategy's per-class gain\n(blue: higher value, QuaDapt "
                 "gains more; per (dataset, class, quantifier))", loc="left", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- main

def experiment_paths(files):
    paths = []
    for f in files:
        with open(f) as fh:
            for line in fh:
                hit = re.search(r"-dts\s+(\S+)", line)
                if hit and not line.strip().startswith("#") and hit.group(1) not in paths:
                    paths.append(hit.group(1))
    return paths


def fit_and_report(dashboard, experiment):
    files = sorted(glob.glob(os.path.join(OUT_ROOT, "features", "*.csv")))
    if not files:
        print("No features yet.")
        return
    features = pd.concat([pd.read_csv(f, dtype={"class": str}) for f in files], ignore_index=True)
    features.to_csv(os.path.join(OUT_ROOT, "features.csv"), index=False)
    units, _, _ = qv.load(dashboard, experiment)
    t = training_table(features, units)
    print(f"{t.id.nunique()} of {features.dataset.nunique()} featured datasets are in the dashboard's "
          f"{experiment} run ({units.dataset.nunique()} datasets)")

    val, lodo = evaluate(t)
    if lodo.empty:
        print("Too few dashboard datasets with features to fit (need 5).")
        return
    val.to_csv(os.path.join(OUT_ROOT, "validation.csv"), index=False)
    dr = drivers(t)
    dr.to_csv(os.path.join(OUT_ROOT, "drivers.csv"), index=False)

    # Dashboard datasets: their leave-one-out predictions next to the real deltas.
    name_of = t.drop_duplicates("id").set_index("id").dataset
    pred = lodo.assign(dataset=lodo.id.map(name_of)).drop(columns="id")
    new = features[~features.dataset.isin(set(t.dataset))]
    if not new.empty:
        pred = pd.concat([pred, predict_new(new, fit_full(t))], ignore_index=True)
    pred = pred[["dataset", "strategy", "base", "p_win", "p_delta"] + (["delta"] if "delta" in pred else [])]
    pred.to_csv(os.path.join(OUT_ROOT, "predictions.csv"), index=False)
    summ = summarize(pred)
    summ.to_csv(os.path.join(OUT_ROOT, "summary.csv"), index=False)
    plot_heatmap(summ, os.path.join(OUT_ROOT, "likelihood_heatmap.png"))
    plot_drivers(dr, os.path.join(OUT_ROOT, "drivers.png"))

    with pd.option_context("display.width", 200, "display.precision", 3, "display.max_rows", 200):
        print("\nLeave-one-dataset-out validation against the dashboard")
        print(val.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="How likely each QuaDapt strategy beats classic on a dataset")
    parser.add_argument("-dts", "--dataset", action="append", default=[], help="dataset CSV (repeatable)")
    parser.add_argument("-exp", "--experiments", action="append", default=[], help="experiments TXT with -dts lines")
    parser.add_argument("-bs", "--batch-size", type=int, default=100, help="UPP test batch size, as in ovr.py")
    parser.add_argument("-j", "--n-jobs", type=int, default=12, help="parallel training jobs")
    parser.add_argument("--stride", type=int, default=5, help="use every k-th test batch for the reference fit")
    parser.add_argument("--refresh", action="store_true", help="recompute cached scores")
    parser.add_argument("--dashboard", default=qv.DASHBOARD, help="QuaDapt-Dashboard checkout")
    parser.add_argument("--experiment", default=qv.EXPERIMENT, help="dashboard experiment id")
    parser.add_argument("--fit-only", action="store_true", help="only refit and report from cached features")
    args = parser.parse_args()

    os.chdir(ROOT)  # ovr.py's preprocessors and dataset paths are relative to the repo
    paths = args.dataset + experiment_paths(args.experiments)
    if not paths and not args.fit_only:
        parser.error("give -dts, -exp or --fit-only")
    for sub in ("features", "reference_fit"):
        os.makedirs(os.path.join(OUT_ROOT, sub), exist_ok=True)
    for k, path in enumerate([] if args.fit_only else paths, 1):
        name = dataset_name_of(path)
        print(f"[{k}/{len(paths)}] {name}")
        if not os.path.exists(path):
            print(f"  missing: {path}")
            continue
        try:
            f = features_for(path, args)
            f.to_csv(os.path.join(OUT_ROOT, "features", f"{name}.csv"), index=False)
            print(f"  {len(f)} model(s): mean gain gamma1 {f.gain_gamma1.mean():.3f}, syn {f.gain_syn.mean():.3f}")
        except Exception as e:  # keep going, as ovr.py does
            print(f"  ERROR: {type(e).__name__}: {e}")
    fit_and_report(args.dashboard, args.experiment)


if __name__ == "__main__":
    sys.exit(main())
