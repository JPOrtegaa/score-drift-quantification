"""Where each QuaDapt strategy beats its classic quantifier, from the dashboard.

The QuaDapt-Dashboard turns the recommender run (ovr.py, results/
ovr_results_recommender*) into one JSON per dataset under
public/data/results/recommender/. Those files hold, for every method, the mean
absolute error over the run's 1000 UPP batches, overall and per class, measured
the dashboard's way: the OvR predictions are normalized to sum to 1 and the
batch AE is the mean over classes. This module reads them (read only; nothing
in the dashboard repo is imported or changed) and compares every QuaDapt
strategy with its classic base:

    syn     {base}_syn / DySyn      MoSS synthetic references, every batch
    gamma   {base}_gamma            power reshapes of the training scores, up to
                                    the gamma that fully mixes the last class
    gamma1  {base}_gamma1           the same reshape from gamma = 1 (the training
                                    scores) to where the class means meet
    rec     {base}_rec              QuaDapt_Recommender: per batch, the closest of
                                    training / gamma1 / synthetic references
    ibdd    {base}_ibdd             IBDD-gated: syn on drift batches, else classic
    det     {base}_det              QuaDapt_Detector: IBDD-gated, gamma1 or
                                    synthetic on drift batches, else classic

A "win" is a lower mean AE than the classic base on the same unit: a
(dataset, quantifier) pair, or a (dataset, class, quantifier) triple with the
per-class mean AE. Per-batch outcomes exist in the dashboard for syn only
(families[].aeBase / aeSyn, rounded to 3 decimals), with the batch's drift (TV
from the training prior) and the IBDD drift flag next to them.

Usage:
    python quadapt_variants.py                      # tables + figures
    python quadapt_variants.py --dashboard ../QuaDapt-Dashboard

Outputs (results/quadapt_likelihood/variants/):
    units_class.csv     one row per (dataset, class, base, variant)
    units_dataset.csv   one row per (dataset, base, variant)
    datasets.csv        one row per (dataset, variant): mean over bases
    batches_syn.csv     one row per (dataset, base, batch) for syn
    overview.csv        per (variant, base) win rates and deltas
    drivers.csv         Spearman correlation of each variant's gain with the
                        dataset descriptors
    *.png               figures
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DASHBOARD = os.path.join(os.path.dirname(ROOT), "QuaDapt-Dashboard")
EXPERIMENT = "recommender"
OUT = os.path.join(ROOT, "results", "quadapt_likelihood", "variants")

VARIANTS = ["syn", "gamma", "gamma1", "rec", "ibdd", "det"]
VARIANT_LABEL = {
    "syn": "Syn (MoSS)", "gamma": "Gamma", "gamma1": "Gamma1", "rec": "Recommender",
    "ibdd": "IBDD-gated Syn", "det": "Detector",
}
BASES = ["DyS", "ACC", "PACC", "X", "MAX", "T50", "MS", "MS2", "SMM", "HDy"]
META = ["nClasses", "priorImbalance", "priorEntropyNorm", "meanTV", "instances", "features",
        "rowsPerCol", "pctCategorical", "avgAbsCorr", "missingPct", "meanAbsSkew"]


def results_dir(dashboard=DASHBOARD, experiment=EXPERIMENT):
    return os.path.join(dashboard, "public", "data", "results", experiment)


def load(dashboard=DASHBOARD, experiment=EXPERIMENT):
    """Tidy tables of the dashboard's run: (class units, dataset meta, syn batches)."""
    rdir = results_dir(dashboard, experiment)
    general = json.load(open(os.path.join(rdir, "general.json")))
    meta = pd.DataFrame([{"id": d["id"], "name": d["name"], "source": d["source"], **d["meta"]}
                         for d in general["datasets"]])

    rows, batch_rows, drift = [], [], []
    for d in general["datasets"]:
        js = json.load(open(os.path.join(rdir, f"{d['id']}.json")))
        methods = {m["name"]: m for m in js["methods"]}
        members = js["variantBoxes"]["members"]
        for base in BASES:
            if base not in members or "classic" not in members[base]:
                continue
            classic = methods.get(members[base]["classic"])
            if classic is None:
                continue
            for variant in VARIANTS:
                name = members[base].get(variant)
                m = methods.get(name) if name else None
                if m is None:
                    continue
                for cls in js["classes"]:
                    rows.append({"dataset": d["id"], "class": str(cls), "base": base, "variant": variant,
                                 "ae_classic": classic["perClassAE"].get(cls), "ae": m["perClassAE"].get(cls)})
                rows.append({"dataset": d["id"], "class": "__all__", "base": base, "variant": variant,
                             "ae_classic": classic["meanAE"], "ae": m["meanAE"]})

        flags = None
        det = js.get("detectors", {}).get("models", {}).get("ibdd", {}).get("all")
        if det and det.get("flags"):
            flags = np.array([c == "1" for c in det["flags"]])
        tv = np.asarray(js.get("tv", []), dtype=float)
        drift.append({"dataset": d["id"], "ibdd_drift_rate": flags.mean() if flags is not None else np.nan})
        for fam in js.get("families", []):
            base = "DyS" if fam["base"] == "DyS" else fam["base"]
            a, s = np.asarray(fam["aeBase"], float), np.asarray(fam["aeSyn"], float)
            n = len(a)
            batch_rows.append(pd.DataFrame({
                "dataset": d["id"], "base": base, "batch_index": np.arange(n), "ae_classic": a, "ae_syn": s,
                "tv": tv[:n] if len(tv) >= n else np.nan,
                "ibdd_drift": flags[:n] if flags is not None and len(flags) >= n else np.nan,
            }))

    units = pd.DataFrame(rows)
    units["delta"] = units.ae - units.ae_classic          # < 0: the variant is better
    units["rel_delta"] = units.delta / units.ae_classic.where(units.ae_classic > 0)
    units["win"] = (units.delta < 0).astype(float)
    units.loc[units.delta == 0, "win"] = 0.5
    meta = meta.merge(pd.DataFrame(drift), left_on="id", right_on="dataset", how="left").drop(columns="dataset")
    batches = pd.concat(batch_rows, ignore_index=True) if batch_rows else pd.DataFrame()
    return units, meta, batches


# ---------------------------------------------------------------- summaries

def overview(units):
    """Win rate of every variant over its classic base, per base and overall."""
    ds = units[units["class"] == "__all__"]
    cl = units[units["class"] != "__all__"]
    out = []
    for (variant, base), g in pd.concat([ds.assign(b=ds.base), ds.assign(b="ALL")]).groupby(["variant", "b"]):
        c = cl[(cl.variant == variant) & ((cl.base == base) if base != "ALL" else True)]
        out.append({
            "variant": variant, "base": base, "n_datasets": g.dataset.nunique(),
            "dataset_win_rate": g.win.mean(),
            "median_delta": g.delta.median(), "mean_delta": g.delta.mean(),
            "median_rel_delta": g.rel_delta.median(),
            "class_win_rate": c.win.mean(),
        })
    return pd.DataFrame(out)


def dataset_table(units, meta):
    """One row per (dataset, variant): mean over the 10 bases."""
    ds = units[units["class"] == "__all__"]
    t = ds.groupby(["dataset", "variant"]).agg(
        n_bases=("base", "nunique"), bases_won=("win", "sum"), mean_delta=("delta", "mean"),
        mean_rel_delta=("rel_delta", "mean"),
        best_base_delta=("delta", "min")).reset_index()
    cl = units[units["class"] != "__all__"]
    t = t.merge(cl.groupby(["dataset", "variant"]).win.mean().rename("class_win_rate").reset_index(),
                on=["dataset", "variant"])
    return t.merge(meta, left_on="dataset", right_on="id", how="left").drop(columns="id")


def drivers(dtab):
    """Spearman correlation of each variant's gain (-mean_delta) with the descriptors."""
    out = []
    for variant, g in dtab.groupby("variant"):
        gain = -g.mean_delta
        for k in META + ["ibdd_drift_rate"]:
            x = g[k]
            ok = x.notna() & gain.notna()
            if ok.sum() < 8:
                continue
            out.append({"variant": variant, "descriptor": k, "spearman": x[ok].rank().corr(gain[ok].rank()),
                        "n": int(ok.sum())})
    return pd.DataFrame(out)


def best_variant(units):
    """Per (dataset, base): which of classic and the variants has the lowest mean AE."""
    ds = units[units["class"] == "__all__"]
    piv = ds.pivot_table(index=["dataset", "base"], columns="variant", values="ae")
    piv["classic"] = ds.groupby(["dataset", "base"]).ae_classic.first()
    return piv.idxmin(axis=1).rename("best").reset_index()


# ---------------------------------------------------------------- figures

COLORS = {"classic": "#4169e1", "syn": "#dc143c", "gamma": "#9370db", "gamma1": "#663399",
          "rec": "#00ced1", "ibdd": "#ff8c00", "det": "#d4a017"}


def plot_heatmap(ov, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    cmap = LinearSegmentedColormap.from_list("div", ["#dc3c3d", "#f3b5ab", "#efefef", "#9dc8f7", "#1b64be"])
    cols = BASES + ["ALL"]
    piv = ov.pivot(index="variant", columns="base", values="dataset_win_rate").reindex(index=VARIANTS, columns=cols)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    im = ax.imshow(piv.to_numpy(), cmap=cmap, norm=TwoSlopeNorm(0.5, 0, 1), aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=9, color="#191919")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(VARIANTS)), [VARIANT_LABEL[v] for v in VARIANTS])
    ax.tick_params(length=0, colors="#444444")
    for s in ax.spines.values():
        s.set_visible(False)
    n = ov[ov.base == "ALL"].set_index("variant").n_datasets
    ax.set_title("Share of datasets where the QuaDapt strategy has a lower mean AE than its classic base\n"
                 f"recommender run, {n.max()} datasets (gated strategies: {n.min()}), dashboard AE",
                 loc="left", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01).outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_dataset_deltas(dtab, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    piv = dtab.pivot(index="dataset", columns="variant", values="mean_delta")
    order = piv[["syn", "gamma", "gamma1", "rec", "det"]].min(axis=1).sort_values().index
    piv = piv.loc[order]
    fig, ax = plt.subplots(figsize=(10, 0.22 * len(piv) + 1.5))
    ax.axvline(0, color="#666666", lw=0.8)
    for k, v in enumerate(["syn", "gamma", "gamma1", "rec", "det"]):
        ax.scatter(piv[v], np.arange(len(piv)) + (k - 2) * 0.12, s=14, color=COLORS[v], label=VARIANT_LABEL[v],
                   zorder=3)
    ax.set_yticks(range(len(piv)), piv.index, fontsize=7)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlabel("mean AE of the strategy - mean AE of classic (mean over 10 quantifiers); left of 0 = QuaDapt better")
    ax.grid(axis="x", color="#e6e6e6")
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dashboard", default=DASHBOARD)
    p.add_argument("--experiment", default=EXPERIMENT)
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    units, meta, batches = load(a.dashboard, a.experiment)
    units[units["class"] != "__all__"].to_csv(os.path.join(OUT, "units_class.csv"), index=False)
    units[units["class"] == "__all__"].drop(columns="class").to_csv(os.path.join(OUT, "units_dataset.csv"), index=False)
    batches.to_csv(os.path.join(OUT, "batches_syn.csv"), index=False)
    ov = overview(units)
    ov.to_csv(os.path.join(OUT, "overview.csv"), index=False)
    dtab = dataset_table(units, meta)
    dtab.to_csv(os.path.join(OUT, "datasets.csv"), index=False)
    dr = drivers(dtab)
    dr.to_csv(os.path.join(OUT, "drivers.csv"), index=False)
    best_variant(units).to_csv(os.path.join(OUT, "best_variant.csv"), index=False)
    plot_heatmap(ov, os.path.join(OUT, "win_heatmap.png"))
    plot_dataset_deltas(dtab, os.path.join(OUT, "dataset_deltas.png"))
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(ov[ov.base == "ALL"].to_string(index=False))


if __name__ == "__main__":
    main()
