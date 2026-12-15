"""How likely QuaDapt's {base}_syn quantifiers beat their classic base on a dataset.

The MoSS synthetic experiment (Lequa2025.py, results_paper/results_syn_t50.csv)
measured, for every training overlap MFtr and test overlap MFte of MoSS scores
and every test prevalence, the absolute error of each classic quantifier and of
its Syn version. That gives a win surface: P(AE_syn < AE_classic) over
(MFtr, MFte, prevalence). This tool places every one-vs-rest model of a real
dataset on that surface, batch by batch, under the OvR configuration of ovr.py:

1. Scores as ovr.py makes them: the same 50/50 stratified split (the temporal
   split for datasets/synthetic), the same scaling, and per positive class the
   10-fold cross-validated LogisticRegression scores (what the classic
   quantifiers calibrate on) plus the refit model's scores on the test half.
2. Overlap as a MoSS m. MoSS(m) has AUC(m) = 1 - B(1/m, 1 + 1/m) / m, which
   falls monotonically from 1 (m -> 0) to 0.5 (m = 1). A real score
   distribution gets the m with the same AUC ("AUC-equivalent m"): MFtr from
   the training (CV) scores, MFte from each test batch.
3. Test batches as ovr.py draws them: UPP(batch_size, 100 prevalences, 10
   repeats, random_state=42) on the test half, so batch_index lines up with the
   real runs. Within one OvR model the positives always come from the same
   class; what moves is the mix of negative classes. The batch's population AUC
   is sum_k w_k AUC(positives, class k), with w_k the share of class k among
   the batch's negatives (AUCs measured on the whole test half, so a batch of
   100 does not add sampling noise the synthetic MFte did not have). A temporal
   bag of a synthetic dataset gets the AUC of its own scores instead, since its
   drift is not a mix of known classes.
4. Each batch's (MFtr, MFte, positive prevalence) is read off the surface by
   bilinear interpolation in (MFtr, MFte) inside its prevalence bin, giving per
   pair the win probability and the expected AE gap (classic - Syn).

What this predicts follows from the surface: QuaDapt wins when the test batch is
easier than training (the batch's negatives come mostly from classes the model
separates well) or when the training scores barely separate the classes
(MFtr >= 0.85); it loses on the diagonal (no drift: an already-binary dataset
under UPP never leaves it) and when a mid-overlap model meets a harder batch.

Caveats: the surface comes from the old DySyn (before the bins 4-30 update) and
from MoSS scores, which are symmetric and calibrated at 0.5; real OvR scores
are neither, and AUC ignores where the scores sit. Overlaps past the MoSS grid
(AUC above MoSS(0.05) or below MoSS(0.95)) are clipped to it and flagged.
Use --validate on a run's Parquet results to check predictions against the
real outcomes.

Usage:
    python quadapt_likelihood.py -dts datasets/ours/Nursery.csv
    python quadapt_likelihood.py -exp all.txt -exp synthetic.txt -j 12
    python quadapt_likelihood.py -dts datasets/synthetic/subclass_shift.csv \
        --validate results/ovr_results_recommender_parquet
    python quadapt_likelihood.py --summary-only --validate results/ovr_results_recommender

Outputs (results/quadapt_likelihood/, gitignored):
    surface.npz                  the win surface (built once from the CSV)
    scores/<dataset>.pkl         cached scores and batches (--refresh to redo)
    batches/<dataset>.csv        one row per (model, batch)
    summary.csv                  one row per dataset, ranked by P(win)
    summary_pairs.csv            one row per (dataset, pair)
    summary_models.csv           one row per (dataset, OvR model)
    validation.csv               predicted vs real, per (dataset, pair)
    likelihood_map.png           every OvR model on the win surface
    likelihood_ranking.png       datasets ranked by P(win)
"""
import argparse
import glob
import os
import pickle
import re
import sys

import numpy as np
import pandas as pd
from scipy.special import betaln

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(ROOT, "results", "quadapt_likelihood")
SYN_RESULTS = os.path.join(ROOT, "results_paper", "results_syn_t50.csv")

M_GRID = np.round(np.arange(0.05, 1.0, 0.05), 2)  # MFtr / MFte of the synthetic experiment
M_STEP = 0.05
N_M = len(M_GRID)
PREV_EDGES = np.linspace(0, 1, 11)  # positive-prevalence bins of the surface
N_PREV = len(PREV_EDGES) - 1
N_AE = 101  # AE is stored with 2 decimals: 0.00 .. 1.00

# (pair, synthetic classic, synthetic Syn, ovr.py classic, ovr.py Syn)
PAIRS = [
    ("ACC", "ACC", "ACCSyn-TS", "ACC", "ACC_syn"),
    ("PACC", "PACC", "PACCSyn-TS", "PACC", "PACC_syn"),
    ("X", "X", "XSyn-TS", "X", "X_syn"),
    ("MAX", "MAX", "MAXSyn-TS", "MAX", "MAX_syn"),
    ("T50", "T50", "T50Syn-TS", "T50", "T50_syn"),
    ("MS", "MS", "MSSyn-TS", "MS", "MS_syn"),
    ("MS2", "MS2", "MS2Syn-TS", "MS2", "MS2_syn"),
    ("SMM", "SMM", "SMMSyn-TS", "SMM", "SMM_syn"),
    ("DyS", "DyS-TS", "DySyn-TS", "DyS", "DySyn"),
    ("HDy", "HDy", "HDySyn", "HDy", "HDy_syn"),
]
PAIR_NAMES = [p[0] for p in PAIRS]

# Verdict thresholds on the mean win probability.
LIKELY, UNLIKELY = 0.55, 0.45


# ---------------------------------------------------------------- MoSS overlap

def moss_auc(m):
    """AUC of MoSS(m): P(U1^m > 1 - U2^m) = 1 - B(1/m, 1 + 1/m) / m."""
    m = np.asarray(m, dtype=float)
    return 1.0 - np.exp(betaln(1.0 / m, 1.0 + 1.0 / m) - np.log(m))


_M_FINE = np.linspace(0.001, 1.0, 20000)
_AUC_FINE = moss_auc(_M_FINE)  # strictly decreasing in m


def auc_to_m(auc):
    """The MoSS m with this AUC (AUC <= 0.5 gives m = 1, AUC -> 1 gives m -> 0)."""
    return np.interp(-np.asarray(auc, dtype=float), -_AUC_FINE, _M_FINE)


def auc(pos, neg):
    """P(pos > neg) + 0.5 P(pos == neg) over all pairs (Mann-Whitney AUC)."""
    pos = np.sort(np.asarray(pos, dtype=float))
    neg = np.asarray(neg, dtype=float)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    lo = np.searchsorted(pos, neg, side="left")
    hi = np.searchsorted(pos, neg, side="right")
    return ((len(pos) - hi).sum() + 0.5 * (hi - lo).sum()) / (len(pos) * len(neg))


# ---------------------------------------------------------------- win surface

def build_surface(results_csv=SYN_RESULTS, cache=None, refresh=False):
    """Win probability and expected AE gap of every pair over the synthetic grid.

    Returns {"win", "gap", "n"} arrays of shape (pairs, MFtr, MFte, prevalence
    bin). win = P(AE_syn < AE_classic) + 0.5 P(tie) between the two methods'
    bags in the cell (the bags are drawn per method, so they are compared as
    independent samples); gap = mean AE_classic - mean AE_syn.
    """
    cache = cache or os.path.join(OUT_ROOT, "surface.npz")
    if os.path.exists(cache) and not refresh:
        z = np.load(cache)
        return {k: z[k] for k in ("win", "gap", "n")}

    print(f"Building the win surface from {results_csv} ...")
    df = pd.read_csv(results_csv, usecols=["MFtr", "MFte", "R_1", "AE", "Qnt"])
    i = np.rint((df.MFtr.to_numpy() - M_GRID[0]) / M_STEP).astype(int)
    j = np.rint((df.MFte.to_numpy() - M_GRID[0]) / M_STEP).astype(int)
    b = np.clip(np.digitize(df.R_1.to_numpy(), PREV_EDGES[1:-1]), 0, N_PREV - 1)
    a = np.clip(np.rint(df.AE.to_numpy() * 100), 0, N_AE - 1).astype(int)
    key = ((i * N_M + j) * N_PREV + b) * N_AE + a
    qnt = df.Qnt.to_numpy()
    values = np.arange(N_AE) / 100.0

    def hist(name):
        k = key[qnt == name]
        return np.bincount(k, minlength=N_M * N_M * N_PREV * N_AE).reshape(N_M, N_M, N_PREV, N_AE).astype(float)

    win, gap, n = [], [], []
    for _, syn_classic, syn_syn, _, _ in PAIRS:
        hc, hs = hist(syn_classic), hist(syn_syn)
        nc, ns = hc.sum(-1), hs.sum(-1)
        at_least = np.cumsum(hc[..., ::-1], axis=-1)[..., ::-1]  # #classic with AE >= v
        above = np.concatenate([at_least[..., 1:], np.zeros_like(at_least[..., :1])], axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            win.append((hs * (above + 0.5 * hc)).sum(-1) / (nc * ns))
            gap.append((hc * values).sum(-1) / nc - (hs * values).sum(-1) / ns)
        n.append(np.minimum(nc, ns))
    surface = {"win": np.array(win), "gap": np.array(gap), "n": np.array(n)}
    if np.isnan(surface["win"]).any():
        raise ValueError("The synthetic results leave a surface cell empty.")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez_compressed(cache, **surface)
    return surface


def lookup(arr, m_tr, m_te, prev):
    """Bilinear interpolation of arr (pairs, MFtr, MFte, bin) at each point."""
    x = np.clip((np.asarray(m_tr) - M_GRID[0]) / M_STEP, 0, N_M - 1)
    y = np.clip((np.asarray(m_te) - M_GRID[0]) / M_STEP, 0, N_M - 1)
    i0 = np.minimum(np.floor(x).astype(int), N_M - 2)
    j0 = np.minimum(np.floor(y).astype(int), N_M - 2)
    fx, fy = x - i0, y - j0
    b = np.clip(np.digitize(np.asarray(prev), PREV_EDGES[1:-1]), 0, N_PREV - 1)
    return (arr[:, i0, j0, b] * (1 - fx) * (1 - fy) + arr[:, i0 + 1, j0, b] * fx * (1 - fy)
            + arr[:, i0, j0 + 1, b] * (1 - fx) * fy + arr[:, i0 + 1, j0 + 1, b] * fx * fy)


# ---------------------------------------------------------------- real scores

def dataset_name_of(path):
    return path.replace("\\", "/").split("/")[-1].split(".")[0]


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


def batch_table(data, surface):
    """One row per (OvR model, test batch): overlaps, prevalence and predictions."""
    y = data["y_test"]
    classes = data["classes"]
    class_idx = {c: k for k, c in enumerate(classes)}
    y_idx = np.array([class_idx[v] for v in y])
    counts = np.array([np.bincount(y_idx[b], minlength=len(classes)) for b in data["batches"]])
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
        auc_test_all = auc(pos_te, s[y_idx != kc])

        if data["synthetic"]:
            auc_te = np.array([
                auc(s[b][y_idx[b] == kc], s[b][y_idx[b] != kc])
                if 0 < (y_idx[b] == kc).sum() < len(b) else auc_test_all
                for b in data["batches"]
            ])
        else:
            auc_k = np.array([auc(pos_te, s[y_idx == k]) if k != kc else 0.0 for k in range(len(classes))])
            neg_counts = counts.copy()
            neg_counts[:, kc] = 0
            n_neg = neg_counts.sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                auc_te = (neg_counts * np.nan_to_num(auc_k)).sum(1) / n_neg
            auc_te = np.where(n_neg > 0, auc_te, auc_test_all)

        m_tr = float(auc_to_m(auc_tr))
        m_te = auc_to_m(auc_te)
        prev = counts[:, kc] / sizes
        win = lookup(surface["win"], np.full(len(m_te), m_tr), m_te, prev)
        gap = lookup(surface["gap"], np.full(len(m_te), m_tr), m_te, prev)

        frame = pd.DataFrame({
            "dataset": data["name"], "class": str(c), "batch_index": np.arange(len(m_te)),
            "prevalence": prev, "auc_tr": auc_tr, "auc_te": auc_te, "m_tr": m_tr, "m_te": m_te,
            "off_grid": (m_tr < M_GRID[0]) | (m_tr > M_GRID[-1]) | (m_te < M_GRID[0]) | (m_te > M_GRID[-1]),
        })
        for p, name in enumerate(PAIR_NAMES):
            frame[f"win_{name}"] = win[p]
            frame[f"gap_{name}"] = gap[p]
        frame["win_mean"] = win.mean(0)
        frame["gap_mean"] = gap.mean(0)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- summaries

def verdict(p):
    return "likely" if p >= LIKELY else ("unlikely" if p <= UNLIKELY else "toss-up")


def summarize(batches):
    """Dataset, (dataset, pair) and (dataset, model) summaries of the batch tables."""
    b = batches.copy()
    b["drift"] = b.m_te - b.m_tr
    models = b.groupby(["dataset", "class"]).agg(
        m_tr=("m_tr", "first"), auc_tr=("auc_tr", "first"),
        m_te_p10=("m_te", lambda s: s.quantile(0.1)), m_te_median=("m_te", "median"),
        m_te_p90=("m_te", lambda s: s.quantile(0.9)),
        share_test_easier=("drift", lambda s: (s < -M_STEP).mean()),
        share_test_harder=("drift", lambda s: (s > M_STEP).mean()),
        p_win=("win_mean", "mean"), gap=("gap_mean", "mean"),
        share_batches_favourable=("win_mean", lambda s: (s > 0.5).mean()),
        off_grid=("off_grid", "mean"),
    ).reset_index()
    models["verdict"] = models.p_win.map(verdict)

    datasets = b.groupby("dataset").agg(
        n_models=("class", "nunique"), n_batches=("batch_index", "nunique"),
        m_tr_mean=("m_tr", "mean"), m_te_median=("m_te", "median"),
        mean_abs_drift=("drift", lambda s: s.abs().mean()),
        share_test_easier=("drift", lambda s: (s < -M_STEP).mean()),
        share_test_harder=("drift", lambda s: (s > M_STEP).mean()),
        p_win=("win_mean", "mean"), gap=("gap_mean", "mean"),
        share_batches_favourable=("win_mean", lambda s: (s > 0.5).mean()),
        off_grid=("off_grid", "mean"),
    ).reset_index()
    likely = (models.p_win >= LIKELY).groupby(models.dataset).mean()
    datasets["share_models_likely"] = datasets.dataset.map(likely)
    best = []
    for d in datasets.dataset:
        sub = b[b.dataset == d]
        means = {p: sub[f"win_{p}"].mean() for p in PAIR_NAMES}
        top = max(means, key=means.get)
        best.append(f"{top} ({means[top]:.2f})")
    datasets["best_pair"] = best
    datasets["verdict"] = datasets.p_win.map(verdict)
    datasets = datasets.sort_values("p_win", ascending=False)

    pairs = []
    for d, sub in b.groupby("dataset"):
        for p in PAIR_NAMES:
            pairs.append({"dataset": d, "pair": p, "p_win": sub[f"win_{p}"].mean(),
                          "gap": sub[f"gap_{p}"].mean(),
                          "share_batches_favourable": (sub[f"win_{p}"] > 0.5).mean()})
    pairs = pd.DataFrame(pairs)
    pairs["verdict"] = pairs.p_win.map(verdict)
    return datasets, pairs, models


# ---------------------------------------------------------------- validation

def wide_to_long(wide):
    """ovr.py's <dataset>_results.csv (qnt, batch_index, c<cls>_p, ..., c<cls>_real)
    in the Parquet results layout (qnt, batch_index, class, p, real)."""
    classes = [m.group(1) for m in (re.match(r"^c(.+)_p$", c) for c in wide.columns) if m]
    parts = [pd.DataFrame({"qnt": wide.qnt, "batch_index": wide.batch_index, "class": c,
                           "p": wide[f"c{c}_p"], "real": wide[f"c{c}_real"]}) for c in classes]
    return pd.concat(parts, ignore_index=True)


def load_real_results(results, dataset):
    """Rows of a run's results for this dataset, in the Parquet layout. results is
    the run's Parquet folder, its CSV folder (<dataset>/<dataset>_results.csv)
    or one results file."""
    if os.path.isfile(results):
        r = pd.read_parquet(results) if results.endswith(".parquet") else pd.read_csv(results)
        if "qnt" in r.columns and "p" not in r.columns:
            return wide_to_long(r)
        return r[r.dataset == dataset] if "dataset" in r.columns else r
    files = sorted(glob.glob(os.path.join(glob.escape(results), "results", f"{glob.escape(dataset)}.parquet"))
                   + glob.glob(os.path.join(glob.escape(results), "results", f"{glob.escape(dataset)}+*.parquet")))
    if files:
        return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    csv = os.path.join(results, dataset, f"{dataset}_results.csv")
    if os.path.exists(csv):
        return wide_to_long(pd.read_csv(csv))
    return None


def validate(batches, results):
    """Predicted vs real win rate per (dataset, pair), on the run's own batches."""
    rows = []
    for d, pred in batches.groupby("dataset"):
        real = load_real_results(results, d)
        if real is None or real.empty:
            print(f"  no results for {d} under {results}")
            continue
        real = real.assign(ae=(real.p - real.real).abs(), **{"class": real["class"].astype(str)})
        ae = real.pivot_table(index=["batch_index", "class"], columns="qnt", values="ae", aggfunc="first")
        merged = pred.set_index(["batch_index", "class"]).join(ae, how="inner")
        if merged.empty:
            print(f"  results for {d} do not share any (batch, class) with the prediction")
            continue
        for pair, _, _, cls_name, syn_name in PAIRS:
            if cls_name not in merged or syn_name not in merged:
                continue
            ok = merged[[cls_name, syn_name]].notna().all(1)
            m = merged[ok]
            outcome = (m[syn_name] < m[cls_name]) + 0.5 * (m[syn_name] == m[cls_name])
            pw = m[f"win_{pair}"]
            # does the prediction rank the real wins above the real losses?
            won, lost = pw[outcome == 1].to_numpy(), pw[outcome == 0].to_numpy()
            rows.append({
                "dataset": d, "pair": pair, "n": len(m),
                "pred_p_win": pw.mean(), "real_win_rate": outcome.mean(),
                "pred_gap": m[f"gap_{pair}"].mean(), "real_gap": (m[cls_name] - m[syn_name]).mean(),
                "brier": ((pw - outcome) ** 2).mean(),
                "rank_auc": auc(won, lost) if len(won) and len(lost) else np.nan,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures

def plot_map(batches, models, surface, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    text, text2 = "#191919", "#666666"
    cmap = LinearSegmentedColormap.from_list("div", ["#dc3c3d", "#f3b5ab", "#efefef", "#9dc8f7", "#1b64be"])
    # the surface at the prevalences the batches actually had
    w = np.bincount(np.clip(np.digitize(batches.prevalence, PREV_EDGES[1:-1]), 0, N_PREV - 1), minlength=N_PREV)
    w = w / w.sum()
    grid = (surface["win"].mean(0) * w).sum(-1)

    fig, ax = plt.subplots(figsize=(10.5, 9))
    ext = [M_GRID[0] - M_STEP / 2, M_GRID[-1] + M_STEP / 2] * 2
    im = ax.imshow(grid.T, origin="lower", extent=ext, cmap=cmap, norm=TwoSlopeNorm(0.5, 0.0, 1.0), aspect="equal")
    ax.plot(ext[:2], ext[:2], color=text, lw=1, ls="--")
    for _, r in models.iterrows():
        x = np.clip(r.m_tr, M_GRID[0], M_GRID[-1])
        lo, mid, hi = (np.clip(v, M_GRID[0], M_GRID[-1]) for v in (r.m_te_p10, r.m_te_median, r.m_te_p90))
        ax.plot([x, x], [lo, hi], color=text, lw=1, alpha=0.35)
        ax.plot(x, mid, "o", ms=4.5, mfc="#ffffff", mec=text, mew=1)
    ax.set_xlim(ext[:2]); ax.set_ylim(ext[:2])
    ax.set_xlabel("MFtr: AUC-equivalent MoSS m of the training (CV) scores", color=text2)
    ax.set_ylabel("MFte: AUC-equivalent MoSS m of the test batch", color=text2)
    ax.tick_params(colors=text2, labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("P(QuaDapt-Syn beats classic), mean over 10 pairs  ·  blue = Syn", color=text2)
    cb.outline.set_visible(False)
    fig.suptitle(f"Every OvR model on the MoSS win surface ({models.dataset.nunique()} datasets, {len(models)} models)\n"
                 "dot = median test batch, line = 10-90% of batches; above the dashed line the test is harder than training",
                 color=text, fontsize=11, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_ranking(datasets, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text, text2, grid = "#191919", "#666666", "#e6e6e6"
    d = datasets.sort_values("p_win")
    colour = d.p_win.map(lambda p: "#1b64be" if p >= LIKELY else ("#dc3c3d" if p <= UNLIKELY else "#9c9c9c"))
    fig, ax = plt.subplots(figsize=(9, max(3, 0.3 * len(d) + 1.2)))
    ax.axvspan(UNLIKELY, LIKELY, color="#f3f3f3", zorder=0)
    ax.axvline(0.5, color=text2, lw=0.8)
    ax.hlines(range(len(d)), 0.5, d.p_win, color=colour, lw=2)
    ax.scatter(d.p_win, range(len(d)), color=colour, s=40, zorder=3)
    ax.set_yticks(range(len(d)), [n if len(n) < 40 else n[:37] + "..." for n in d.dataset], fontsize=8)
    ax.set_xlabel("P(QuaDapt-Syn beats classic) per batch, mean over models, batches and 10 pairs", color=text2)
    ax.tick_params(colors=text2)
    ax.grid(axis="x", color=grid)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.set_title(f"blue: likely (>= {LIKELY}) · grey: toss-up · red: unlikely (<= {UNLIKELY})",
                 color=text, fontsize=10, loc="left")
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


def rebuild_outputs(surface, validate_results=None):
    files = sorted(glob.glob(os.path.join(OUT_ROOT, "batches", "*.csv")))
    if not files:
        print("No batch tables yet.")
        return
    batches = pd.concat([pd.read_csv(f, dtype={"class": str}) for f in files], ignore_index=True)
    datasets, pairs, models = summarize(batches)
    datasets.to_csv(os.path.join(OUT_ROOT, "summary.csv"), index=False)
    pairs.to_csv(os.path.join(OUT_ROOT, "summary_pairs.csv"), index=False)
    models.to_csv(os.path.join(OUT_ROOT, "summary_models.csv"), index=False)
    plot_map(batches, models, surface, os.path.join(OUT_ROOT, "likelihood_map.png"))
    plot_ranking(datasets, os.path.join(OUT_ROOT, "likelihood_ranking.png"))

    cols = ["dataset", "n_models", "m_tr_mean", "mean_abs_drift", "share_test_easier",
            "share_test_harder", "p_win", "gap", "best_pair", "verdict"]
    with pd.option_context("display.width", 200, "display.max_rows", 200, "display.precision", 3):
        print(datasets[cols].to_string(index=False))

    if validate_results:
        val = validate(batches, validate_results)
        if not val.empty:
            val.to_csv(os.path.join(OUT_ROOT, "validation.csv"), index=False)
            with pd.option_context("display.width", 200, "display.precision", 3):
                print("\nValidation against", validate_results)
                print(val.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="How likely QuaDapt beats the classic quantifiers on a dataset")
    parser.add_argument("-dts", "--dataset", action="append", default=[], help="dataset CSV (repeatable)")
    parser.add_argument("-exp", "--experiments", action="append", default=[], help="experiments TXT with -dts lines (repeatable)")
    parser.add_argument("-bs", "--batch-size", type=int, default=100, help="UPP test batch size, as in ovr.py")
    parser.add_argument("-j", "--n-jobs", type=int, default=12, help="parallel training jobs")
    parser.add_argument("--refresh", action="store_true", help="recompute cached scores")
    parser.add_argument("--refresh-surface", action="store_true", help="rebuild the win surface from the CSV")
    parser.add_argument("--validate", metavar="RESULTS",
                        help="a run's Parquet folder, CSV folder or results file to check against")
    parser.add_argument("--summary-only", action="store_true", help="only rebuild summaries/figures from the batch tables")
    args = parser.parse_args()

    os.chdir(ROOT)  # ovr.py's preprocessors and dataset paths are relative to the repo
    surface = build_surface(refresh=args.refresh_surface)
    paths = args.dataset + experiment_paths(args.experiments)
    if not paths and not args.summary_only:
        parser.error("give -dts, -exp or --summary-only")

    os.makedirs(os.path.join(OUT_ROOT, "batches"), exist_ok=True)
    for k, path in enumerate(paths if not args.summary_only else [], 1):
        name = dataset_name_of(path)
        print(f"[{k}/{len(paths)}] {name}")
        if not os.path.exists(path):
            print(f"  missing: {path}")
            continue
        try:
            data = dataset_scores(path, args.batch_size, args.n_jobs, args.refresh)
            table = batch_table(data, surface)
            table.to_csv(os.path.join(OUT_ROOT, "batches", f"{name}.csv"), index=False)
            print(f"  P(win) = {table.win_mean.mean():.3f} over {table['class'].nunique()} model(s), "
                  f"{table.batch_index.nunique()} batches")
        except Exception as e:  # keep going, as ovr.py does
            print(f"  ERROR: {type(e).__name__}: {e}")

    rebuild_outputs(surface, args.validate)


if __name__ == "__main__":
    sys.exit(main())
