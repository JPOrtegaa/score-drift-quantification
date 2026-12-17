import pandas as pd
import numpy as np
import sys
import os
import json
import warnings

# Suppress all warnings from sklearn
warnings.filterwarnings('ignore')

import os
os.environ['PYTHONWARNINGS'] = 'ignore'

from mlquantify.model_selection import UPP
from mlquantify.adjust_counting import AC, PAC, FM
from mlquantify.neighbors import KDEyHD, KDEyCS, KDEyML
from mlquantify.likelihood import EMQ
from mlquantify.mixture import HDx
from mlquantify.neighbors import PWK

from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

import pdb

from tqdm import tqdm
from joblib import Parallel, delayed

# Import preprocessing functions from different dataset folders
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'datasets', 'kaggle'))
import datasets.kaggle.preprocess as kaggle_preprocess

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'datasets', 'openml'))
import datasets.openml.preprocess as openml_preprocess

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'datasets', 'ours'))
import datasets.ours.preprocess as ours_preprocess

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'datasets', 'schumacher'))
import datasets.schumacher.preprocess as schumacher_preprocess

from methods.quantifiers import (
    CC,
    CC2,
    ACC,
    PCC,
    PACC,
    T50,
    MAX,
    MS,
    MS2,
    SMM,
    DyS,
    DySyn,
    HDy,
    X,
)
from methods.quadapt import (
    ACCSyn,
    PACCSyn,
    XSyn,
    MAXSyn,
    T50Syn,
    MSSyn,
    MS2Syn,
    SMMSyn,
    HDySyn,
    QuaDapt_Recommender,
    QuaDapt_Detector,
    RECOMMENDER_SOURCES,
    DETECTOR_SOURCES,
)
from methods.quantifiers_utils import getTPRandFPRbyThreshold
from methods.drift_detectors import BatchContext, CDT, DETECTORS, build_detector
import results_parquet
import math
import sys
import argparse

# Root folder for all per-dataset output (results CSV, distances.csv,
# test_scores/, distributions). Each dataset gets its own subfolder underneath.
# Runs from before DySyn_DyS scored candidates by the mean distance over bins
# 4-30 (it took the minimum over 2-30, i.e. the 2-bin value) are not comparable
# for the DySyn, {base}_syn, {base}_gamma(1) and {base}_rec variants.
RESULTS_ROOT = os.path.join("results", "ovr_results_recommender")

# Add this run to the run already in RESULTS_ROOT as a named part instead of
# writing a run of its own (None: a run of its own). The part's CSV/NPZ files
# go to <RESULTS_ROOT>_<part>/<dataset>/, so the run's own folders are never
# written to, and its Parquet goes into the run's Parquet folder as
# <table>/<dataset>+<part>.parquet (see results_parquet.py), next to the run's
# own <dataset>.parquet files, which it leaves alone. results_parquet.load()
# then returns both. A part should only add what the run does not have, or
# load() repeats rows: here the {base}_det family and its trace, with the
# outputs the recommender run already holds switched off below (base, syn,
# {base}_ibdd and {base}_rec quantifiers, test and training scores, the IBDD
# trace, reference and images). Its UPP batches and IBDD flags are the
# recommender run's (both seeded), so the rows line up batch by batch.
# The IBDD-gated detector run was part "det" ({base}_det). The CDT-gated one is
# part "detcdt": its quantifiers are {base}_detcdt (QUADAPT_DETECTOR_SUFFIX), its
# CSV/NPZ files go to results/ovr_results_recommender_detcdt/<dataset>/ and its
# Parquet to <table>/<dataset>+detcdt.parquet, so no file, folder or method name
# is shared with the "det" part. Only CDT runs here (no IBDD), so its detector
# trace and distances.csv hold CDT rows only, none of which the run has.
RESULTS_PART = "detcdt"


# Folder of the CSV/NPZ files this run writes (see RESULTS_PART).
def results_source_root():
    return RESULTS_ROOT if RESULTS_PART is None else f"{RESULTS_ROOT}_{RESULTS_PART}"

# Toggle persistence of score distributions: training distributions, per-batch
# test scores (with the true label of every score), and the DySyn selected
# distributions (the <RESULTS_ROOT>/<dataset>/{test_scores,<class>,multiclass}
# file structure). Set to False to skip writing them; the final
# <dataset>_results.csv is always written. Off in the detector part: the
# recommender run holds the same test and training scores.
SAVE_DISTRIBUTIONS = False

# Toggle the per-batch drift detector trace: <RESULTS_ROOT>/<dataset>/
# detector_trace.csv, one row per (batch, detector, model) with the statistic
# the detector computed, its thresholds and the drift flag. CDT gets one row per
# one-vs-rest model, IBDD one row per batch (model_id "all"). Off in the IBDD
# "det" part (the recommender run has the same IBDD trace); on in the "detcdt"
# part, whose CDT rows (mean-over-bins statistic) the recommender run lacks.
SAVE_DETECTOR_TRACE = True

# Toggle persistence of the fitted dataset-level detectors: their calibration
# distances and thresholds (<dataset>/distances_<name>.csv). Off in the
# detector part: the recommender run saved the same IBDD calibration.
SAVE_DETECTOR_REFERENCE = True

# Toggle persistence of the IBDD images: the training reference image
# (<dataset>/ibdd/reference.npz) and the image of every test batch as IBDD
# compared it (<dataset>/ibdd/batch_XXXX.npz, with the batch labels in image
# column order, the MSD and the drift flag). One compressed features x
# batch_size array per batch, so this is the heaviest output of a run.
# Off in the detector run: the recommender run already saved the same images.
SAVE_IBDD_IMAGES = False

# Drift detectors that gate QuaDapt (see methods/drift_detectors). For every
# name listed, the {base}_{name} quantifiers (base in GATED_BASES) are added to
# the binary list: on each test batch the detector's flag picks the synthetic
# version ({base}_syn, or DySyn for DyS) on drift and the base quantifier
# otherwise. An empty list trains and runs no detector, so a run only exercises
# the base and synthetic quantifiers.
#   "cdt"  - Concept Distance Threshold: DyS distance between the training and
#            test scores, one detector per one-vs-rest model.
#   "ibdd" - Image-Based Drift Detector: MSD between images of the training and
#            test-batch features, one detector per dataset shared by every model.
# The recommender run left CDT out. Since 2026-12-17 CDT's statistic is the mean
# DyS distance over bins 4-30 (it was the minimum over 2-30, the 2-bin leftover),
# so {base}_cdt results and CDT traces from before then are not comparable.
# The "detcdt" part runs CDT only, as the gate of {base}_detcdt.
DRIFT_DETECTORS = ["cdt"]

# Constructor arguments per detector. CDT's calibration bag size (sizes) and
# IBDD's window_length default to the test batch size; with CDT_CALIBRATION
# "split", CDT also gets its own copy of the OvR classifier (new_classifier).
# CDT keeps both thresholds (mean -/+ 2 sd of its calibration distances); the
# paper uses the upper only.
DETECTOR_PARAMS = {
    "cdt": {"measure": "topsoe"},
    "ibdd": {"image_backend": "jpeg", "n_permutations": 20},
}

# Where CDT learns its thresholds (see train_one_vs_rest_classifiers):
#   "split"  - the CDT paper's recipe (CDT.fit): a second classifier trained on
#              half of the training set, bags from the other half. Its band comes
#              from another model than the main one whose scores CDT tests, and
#              until 2026-12-17 it was the only mode.
#   "cv"     - the main OvR model's own 10-fold out-of-fold scores
#              (CDT.from_cv_scores): fold k's scores fill the bags, the other
#              folds' are the reference. No extra fit; binary bags.
#   "cv_upp" - as "cv", with bags drawn as UPP draws the test batches, over the
#              original classes, so the mix inside "rest" moves as in the test.
CDT_CALIBRATION = "cv_upp"

# Base quantifiers that get a detector-gated variant {base}_{detector}.
GATED_BASES = ["DyS", "ACC", "PACC", "X", "MAX", "T50", "MS", "MS2", "SMM", "HDy"]

# Toggle the {base}_{detector} families. When False the detectors in
# DRIFT_DETECTORS are still fitted and traced (QuaDapt_Detector reads their
# flags), but their gated quantifiers are not added to the binary list.
RUN_GATED_VARIANTS = False

# Toggle the CDT threshold source. When True, reuse the pre-computed CDT
# thresholds from an existing <RESULTS_ROOT>/<dataset>/distances.csv instead of
# training a new CDT per binary classifier (no distances file is rewritten).
# When False, train a fresh CDT per binary classifier and persist its DyS
# distances/thresholds to distances.csv. The distances file carries two-sided
# thresholds (thr_lower/thr_upper); a legacy file with a single `thr` column is
# read as the upper bound only (lower = None). Only used when "cdt" is in
# DRIFT_DETECTORS.
USE_PRECOMPUTED_CDT_DISTANCES = False

# Toggle the multiclass (aggregate) quantifiers. When False the multiclass list
# is emptied and none of the machinery behind it runs: no PWK/HDx fit, no extra
# multiclass classifier with its own 10-fold cross-validation, no per-batch
# multiclass prediction. Only the binary and synthetic quantifiers are evaluated,
# and the results CSV simply has no GAC/GPAC/EMQ/KDEy*/FM/HDx/PWK/CC2 rows.
RUN_MULTICLASS = False

# Toggle the base and synthetic binary quantifiers (CC through HDy_syn in
# process_single_dataset). When False the binary list holds only the
# detector-gated and RESHAPE_VARIANTS families, so a run exercises just those.
# The {base}_det quantifiers still compute their base quantifier on demand on
# batches without drift.
RUN_BASE_QUANTIFIERS = False

# Multiclass quantifiers evaluated when RUN_MULTICLASS is True. PWK and HDx are
# only fitted when listed here. Full list: CC2, PWK, HDx, GAC, GPAC, FM, EMQ,
# KDEyHD, KDEyCS, KDEyML.
MULTICLASS_QUANTIFIERS = ["CC2"]

# Distance measure used by every synthetic (MoSS-based) quantifier: DySyn and
# the {base}_syn family. Keep it in one place so the standalone DySyn call in
# test_classifier cannot drift away from the quantifier map.
SYN_MEASURE = "topsoe"

# QuaDapt on reshaped real training scores (DySyn's scores_source flag, see
# reference_candidates in methods/quantifiers_utils.py): instead of MoSS, the
# search runs over power reshapes of each model's own cross-validated training
# scores. Every entry adds the {base}_{suffix} family (base in GATED_BASES:
# DyS_{suffix}, HDy_{suffix} and the {base}Syn ones) to the binary list, run on
# every batch with no detector gating. The value is passed to DySyn/HDySyn as
# keyword arguments. An empty dict runs no reshaped variant.
#   "gamma"  - variant A, one gamma shared by both classes, grid up to the
#              gamma that fully mixes the last class (g_top "max").
#   "gamma1" - the same shared gamma, starting at the training scores (gamma = 1)
#              and stopping where the class means meet (scores_source
#              "mixing_gamma"), so the classes are mixed but never swapped.
# e.g. add "gammamin": {"scores_source": "shared_gamma", "n_grid": 40, "g_top": "min"}
# The detector run adds none: QuaDapt_Detector runs its own gamma1 search.
RESHAPE_VARIANTS = {}

# QuaDapt_Recommender (methods/quadapt.py): on every batch, run the DyS search
# over the model's training scores, the gamma1 reshapes of them and the MoSS
# synthetic scores, keep the source closest to the test scores and feed its
# scores to the whole {base}_{RECOMMENDER_SUFFIX} family (base in GATED_BASES).
# HDy runs on the chosen scores directly (DyS picks the reference, not HDy).
# The synthetic source uses the exact MoSS sample DySyn selected, so the
# {base}_syn quantifiers (which redraw) are left untouched. RECOMMENDER_PARAMS
# go to QuaDapt_Recommender; a RESHAPE_VARIANTS entry with the same
# mixing_gamma settings shares its gamma1 search with the recommender.
RUN_RECOMMENDER = False
RECOMMENDER_SUFFIX = "rec"
RECOMMENDER_PARAMS = {"n_grid": 40}

# Toggle the per-batch recommender trace: <RESULTS_ROOT>/<dataset>/
# recommender_trace.csv, one row per (batch, model) with the source the
# recommender chose (chosen_source: training / gamma1 / synthetic), its
# parameter, DyS estimate and distance, and the distance, estimate and
# parameter of every source it compared. The chosen scores themselves go to
# the recommender_* columns of the test_scores/ batch files (SAVE_DISTRIBUTIONS).
SAVE_RECOMMENDER_TRACE = True

# How many test batches (batch_index < this) keep the recommender's chosen
# scores in recommender_p_scores/recommender_n_scores. For the training and
# gamma1 sources those are the model's whole training scores (about 1.6 MB of
# text per file on Walking, ~176 GB on aedes if written for every batch), and
# they can be rebuilt for any batch: training from <class>/
# training_distributions.csv, gamma1 as reshape_scores(pos, neg, g, g) with
# g = recommender_param. Later batches keep recommender_source and
# recommender_param, and the scores only when the source is synthetic (the
# MoSS sample, ~10 KB, which cannot be regenerated). None keeps every batch.
RECOMMENDER_SCORES_BATCHES = 40

# QuaDapt_Detector (methods/quadapt.py): the drift detector named in
# QUADAPT_DETECTOR_GATE (it must be in DRIFT_DETECTORS) decides on every batch
# whether QuaDapt runs at all. No drift: {base}_{QUADAPT_DETECTOR_SUFFIX}
# returns the base quantifier (the training scores), like {base}_ibdd. Drift:
# the gamma1 and synthetic DyS searches run, the one closest to the test scores
# wins, and its scores feed the {base}Syn quantifiers (HDy runs on them
# directly), like {base}_rec without "training" as a candidate. So {base}_det
# and {base}_ibdd differ only on drift batches. The gamma1 search is shared
# with a matching RESHAPE_VARIANTS entry and the recommender, the synthetic one
# with the recommender. QUADAPT_DETECTOR_PARAMS go to QuaDapt_Detector.
RUN_QUADAPT_DETECTOR = True
# "det" with the IBDD gate (part "det"), "detcdt" with the CDT gate (part
# "detcdt"): a different gate needs a different suffix, or the two families
# share method names in results_parquet.load().
QUADAPT_DETECTOR_SUFFIX = "detcdt"
QUADAPT_DETECTOR_GATE = "cdt"
QUADAPT_DETECTOR_PARAMS = {"n_grid": 40}

# Toggle the per-batch QuaDapt_Detector trace: <RESULTS_ROOT>/<dataset>/
# detector_qnt_trace.csv, one row per (batch, model) with the gate's statistic
# and drift flag, the source chosen (training without drift; gamma1 or
# synthetic with drift, or training when gamma1 wins at gamma = 1), its
# parameter, DyS estimate and distance, and those of every source (gamma1 and
# synthetic are empty without drift). The chosen scores themselves go to its
# p_scores/n_scores columns, kept for the first QUADAPT_DETECTOR_SCORES_BATCHES
# batches and for synthetic picks, as for the recommender (see
# RECOMMENDER_SCORES_BATCHES).
SAVE_QUADAPT_DETECTOR_TRACE = True
QUADAPT_DETECTOR_SCORES_BATCHES = 40

# Toggle the per-batch reshape trace: <RESULTS_ROOT>/<dataset>/reshape_trace.csv,
# one row per (batch, model, variant) with the selected gamma, the DyS estimate
# and mean distance at it, and the model's full-mixing gammas g_max_pos/g_max_neg
# ("shared_gamma") or the gamma where the class means meet g_meet ("mixing_gamma").
SAVE_RESHAPE_TRACE = True

# Toggle the Parquet copy of each finished dataset (results_parquet.py): the
# dataset's CSV/NPZ files become one Parquet file per table under
# <RESULTS_ROOT>_parquet/<table>/<dataset>.parquet, read back and checked cell
# by cell against the source files, with <RESULTS_ROOT>_parquet/_manifest/
# <dataset>.json recording the run settings below and the check result.
# DELETE_SOURCES_AFTER_PARQUET then removes the CSV/NPZ files, but only after a
# check that passed; a failed conversion keeps them and the run goes on.
WRITE_PARQUET = True
DELETE_SOURCES_AFTER_PARQUET = True

# Index of the last training bag for the synthetic datasets (see
# datasets/synthetic/). Those files carry their own temporal batching in the `t`
# column: 50 bags at t = linspace(0, 1, 50). Bags 0..SYNTHETIC_TRAIN_LAST_BAG
# (inclusive) form the training set, every later bag becomes one test batch.
# 0: train (and cross-validate, for the training scores) on the t = 0 bag only,
# so training holds no drift and the 49 later bags are the test batches. Runs
# before this change used 10 (bags 0-10, t <= 0.204, 39 test batches).
SYNTHETIC_TRAIN_LAST_BAG = 0

# Toggle the StandardScaler for the synthetic datasets. Their features are
# already on a common scale (2D Gaussian blobs), so they are left as generated.
# The other datasets keep scale_dataset's own check. Runs before this toggle
# scaled them whenever that check fired.
SCALE_SYNTHETIC = False

# Size of the UPP test batches drawn for the non-synthetic datasets. Override
# with -bs/--batch-size; any size other than DEFAULT_UPP_BATCH_SIZE writes to
# <RESULTS_ROOT>_bs<size> so batch-size sweeps don't overwrite each other.
DEFAULT_UPP_BATCH_SIZE = 100
UPP_BATCH_SIZE = DEFAULT_UPP_BATCH_SIZE

# Joblib workers that process the test batches of one dataset in parallel.
# Override with -j/--n-jobs to fit the machine (e.g. 16 on aedes, 12 on sabethes).
DEFAULT_N_JOBS = 12
N_JOBS = DEFAULT_N_JOBS

def serialize_scores(scores):
    if scores is None:
        return ""

    return json.dumps(np.asarray(scores).tolist())

def sanitize_model_name(model_id):
    return str(model_id).replace(os.sep, "_").replace("/", "_").replace(" ", "_")

def build_dataset_output_dirs(dataset_name):
    dataset_dir = os.path.join(".", results_source_root(), dataset_name)
    test_scores_dir = os.path.join(dataset_dir, "test_scores")
    os.makedirs(dataset_dir, exist_ok=True)
    if SAVE_DISTRIBUTIONS:
        os.makedirs(test_scores_dir, exist_ok=True)
    return dataset_dir, test_scores_dir

def persist_training_distributions(dataset_dir, classifiers, validation_scores):
    if not SAVE_DISTRIBUTIONS:
        return
    for cls, model_data in classifiers.items():
        class_dir = os.path.join(dataset_dir, sanitize_model_name(cls))
        os.makedirs(class_dir, exist_ok=True)
        training_row = {
            "model_id": cls,
            "pos_scores": serialize_scores(model_data["pos_scores"]),
            "neg_scores": serialize_scores(model_data["neg_scores"]),
        }
        pd.DataFrame([training_row]).to_csv(os.path.join(class_dir, "training_distributions.csv"), index=False)

    multiclass_dir = os.path.join(dataset_dir, "multiclass")
    os.makedirs(multiclass_dir, exist_ok=True)
    multiclass_row = {
        "model_id": "multiclass",
        "training_scores": serialize_scores(validation_scores),
    }
    pd.DataFrame([multiclass_row]).to_csv(os.path.join(multiclass_dir, "training_distributions.csv"), index=False)

# incoming_test_labels holds the true label of every incoming test score, in the
# same order: the 0/1 one-vs-rest label for a binary model, the original class
# for the multiclass one.
# recommender is the QuaDapt_Recommender result of this batch (binary models
# with RUN_RECOMMENDER only): its chosen source and the exact scores it chose
# (left empty past RECOMMENDER_SCORES_BATCHES unless the source is synthetic).
def keep_selected_scores(selection, batch_index, keep_batches):
    return (keep_batches is None
            or batch_index < keep_batches
            or selection["chosen_source"] == "synthetic")

def persist_batch_scores(test_scores_dir, batch_index, model_id, incoming_test_scores, selected_p_scores=None, selected_n_scores=None, incoming_test_labels=None, recommender=None):
    if not SAVE_DISTRIBUTIONS:
        return
    file_name = f"batch_{batch_index:04d}_{sanitize_model_name(model_id)}.csv"
    file_path = os.path.join(test_scores_dir, file_name)
    row = {
        "batch_index": batch_index,
        "model_id": model_id,
        "incoming_test_scores": serialize_scores(incoming_test_scores),
        "incoming_test_labels": serialize_scores(incoming_test_labels),
        "selected_p_scores": serialize_scores(selected_p_scores),
        "selected_n_scores": serialize_scores(selected_n_scores),
    }
    if recommender is not None:
        keep_scores = keep_selected_scores(recommender, batch_index, RECOMMENDER_SCORES_BATCHES)
        row["recommender_source"] = recommender["chosen_source"]
        row["recommender_param"] = recommender["selected_mf"]
        row["recommender_p_scores"] = serialize_scores(recommender["selected_p_scores"]) if keep_scores else None
        row["recommender_n_scores"] = serialize_scores(recommender["selected_n_scores"]) if keep_scores else None
    pd.DataFrame([row]).to_csv(file_path, index=False)

# Run each detector on one batch and keep what it computed: the drift flags
# (what the gated quantifiers read) and one trace row per detector with the
# statistic, the thresholds it was compared against and the flag. Same decision
# as detector.detect(ctx), which would only return the flag.
def evaluate_detectors(detectors, ctx, model_id):
    flags, trace_rows = {}, []
    for name, detector in detectors.items():
        statistic = detector.statistic(ctx)
        flags[name] = detector.predict(statistic)
        trace_rows.append({
            "detector": name,
            "model_id": model_id,
            "statistic": statistic,
            "thr_lower": detector.thr_lower,
            "thr_upper": detector.thr_upper,
            "drift": flags[name],
        })
    return flags, trace_rows

# Save the image IBDD compared for this batch next to the reference image
# (<dataset_dir>/ibdd/). labels are the batch's true classes in batch row order;
# they are stored in image column order, so column j of the image is an example
# of class labels[j].
def persist_ibdd_batch_image(dataset_dir, batch_index, detector, ctx, labels, statistic, drift):
    if not SAVE_IBDD_IMAGES or dataset_dir is None:
        return
    ibdd_dir = os.path.join(dataset_dir, "ibdd")
    os.makedirs(ibdd_dir, exist_ok=True)
    image, order = detector.batch_image(ctx)
    np.savez_compressed(
        os.path.join(ibdd_dir, f"batch_{batch_index:04d}.npz"),
        image=image,
        labels=np.asarray(labels).astype(str)[order],  # str, not object: loads without pickle
        msd=statistic,
        drift=drift,
    )

def get_quantifier_map(test_scores, tpr_fpr, pos_scores, neg_scores, reshape_cache=None, recommender_cache=None,
                       detector_drift=None, detector_cache=None):
    """Returns a dictionary mapping quantifier names to their callable functions.

    reshape_cache collects the DySyn search of every RESHAPE_VARIANTS entry run
    on this batch ({suffix: DySyn result with metadata}), so the whole
    {base}_{suffix} family shares one search and the caller can trace it.
    recommender_cache does the same for QuaDapt_Recommender ({"result": ...}),
    and detector_cache for QuaDapt_Detector, gated by detector_drift (the
    QUADAPT_DETECTOR_GATE flag of this batch; None if that detector did not run).
    """
    measure = SYN_MEASURE
    MF_dysyn = np.arange(0.1, 1.0, 0.2)
    reshape_cache = {} if reshape_cache is None else reshape_cache
    recommender_cache = {} if recommender_cache is None else recommender_cache
    detector_cache = {} if detector_cache is None else detector_cache

    def reshaped_dysyn(suffix):
        if suffix not in reshape_cache:
            reshape_cache[suffix] = DySyn(
                test_scores, measure, MF_dysyn, return_metadata=True,
                p_score=pos_scores, n_score=neg_scores, **RESHAPE_VARIANTS[suffix],
            )
        return reshape_cache[suffix]

    reshaped_map = {}
    syn_family = {"ACC": ACCSyn, "PACC": PACCSyn, "X": XSyn, "MAX": MAXSyn, "T50": T50Syn,
                  "MS": MSSyn, "MS2": MS2Syn, "SMM": SMMSyn}
    for suffix, source_kwargs in RESHAPE_VARIANTS.items():
        reshaped_map[f"DyS_{suffix}"] = lambda s=suffix: reshaped_dysyn(s)[0]
        reshaped_map[f"HDy_{suffix}"] = lambda kw=source_kwargs: HDySyn(
            test_scores, MF=MF_dysyn, p_score=pos_scores, n_score=neg_scores, **kw)[0]
        for base, syn_fn in syn_family.items():
            reshaped_map[f"{base}_{suffix}"] = lambda fn=syn_fn, s=suffix, kw=source_kwargs: fn(
                test_scores, measure=measure, MF_dysyn=MF_dysyn, dysyn_result=reshaped_dysyn(s), **kw)

    # The RESHAPE_VARIANTS entry whose search is the recommender's gamma1 source.
    gamma1_kwargs = {"scores_source": "mixing_gamma", "n_grid": RECOMMENDER_PARAMS.get("n_grid", 40)}
    gamma1_suffix = next((s for s, kw in RESHAPE_VARIANTS.items() if kw == gamma1_kwargs), None)

    # The gamma1 and synthetic searches the recommender and the detector share.
    # gamma1 is the RESHAPE_VARIANTS one when there is a match (it is then also
    # traced), otherwise searched here; synthetic is searched once per batch.
    shared_searches = {}

    def gamma1_search(n_grid):
        kwargs = {"scores_source": "mixing_gamma", "n_grid": n_grid}
        suffix = next((s for s, kw in RESHAPE_VARIANTS.items() if kw == kwargs), None)
        if suffix is not None:
            return reshaped_dysyn(suffix)
        key = ("gamma1", n_grid)
        if key not in shared_searches:
            shared_searches[key] = DySyn(test_scores, measure, MF_dysyn, return_metadata=True,
                                         p_score=pos_scores, n_score=neg_scores, **kwargs)
        return shared_searches[key]

    def synthetic_search():
        if "synthetic" not in shared_searches:
            shared_searches["synthetic"] = DySyn(test_scores, measure, MF_dysyn, return_metadata=True,
                                                 scores_source="synthetic")
        return shared_searches["synthetic"]

    def recommender():
        if "result" not in recommender_cache:
            recommender_cache["result"] = QuaDapt_Recommender(
                test_scores, pos_scores, neg_scores, measure=measure, MF=MF_dysyn,
                gamma1_result=reshaped_dysyn(gamma1_suffix) if gamma1_suffix else None,
                synthetic_result=synthetic_search() if RUN_QUADAPT_DETECTOR else None,
                **RECOMMENDER_PARAMS,
            )
        return recommender_cache["result"]

    def quadapt_detector():
        if "result" not in detector_cache:
            if detector_drift is None:
                raise ValueError(f"{QUADAPT_DETECTOR_GATE} drift flag unavailable for the "
                                 f"{{base}}_{QUADAPT_DETECTOR_SUFFIX} quantifiers")
            n_grid = QUADAPT_DETECTOR_PARAMS.get("n_grid", 40)
            searched = {"gamma1_result": gamma1_search(n_grid), "synthetic_result": synthetic_search()} \
                if detector_drift else {}
            detector_cache["result"] = QuaDapt_Detector(
                test_scores, pos_scores, neg_scores, detector_drift, measure=measure, MF=MF_dysyn,
                **searched, **QUADAPT_DETECTOR_PARAMS,
            )
        return detector_cache["result"]

    if RUN_RECOMMENDER:
        rec = RECOMMENDER_SUFFIX
        reshaped_map[f"DyS_{rec}"] = lambda: recommender()[0]
        reshaped_map[f"HDy_{rec}"] = lambda: HDy(
            recommender()[3]["selected_p_scores"], recommender()[3]["selected_n_scores"], test_scores)[0]
        for base, syn_fn in syn_family.items():
            reshaped_map[f"{base}_{rec}"] = lambda fn=syn_fn: fn(
                test_scores, measure=measure, MF_dysyn=MF_dysyn, dysyn_result=recommender(),
                scores_source="recommender")

    base_map = {
        "CC": lambda: CC(test_scores, thr=0.5),
        "PCC": lambda: PCC(test_scores),
        "ACC": lambda: ACC(test_scores, tpr_fpr, thr=0.5),
        "PACC": lambda: PACC(test_scores, pos_scores, neg_scores),
        "T50": lambda: T50(test_scores, tpr_fpr),
        "MAX": lambda: MAX(test_scores, tpr_fpr),
        "MS": lambda: MS(test_scores, tpr_fpr),
        "MS2": lambda: MS2(test_scores, tpr_fpr),
        "X": lambda: X(test_scores, tpr_fpr),
        "SMM": lambda: SMM(pos_scores, neg_scores, test_scores),
        "DyS": lambda: DyS(pos_scores, neg_scores, test_scores),
        "DySyn": lambda: DySyn(test_scores, measure=measure)[0],
        "HDy": lambda: HDy(pos_scores, neg_scores, test_scores)[0],
        "ACC_syn": lambda: ACCSyn(test_scores, measure=measure, MF_dysyn=np.arange(0.1, 1.0, 0.2)),
        "PACC_syn": lambda: PACCSyn(test_scores, measure=measure, MF_dysyn=np.arange(0.1, 1.0, 0.2)),
        "X_syn": lambda: XSyn(test_scores, measure=measure, MF_dysyn=np.arange(0.1, 1.0, 0.2)),
        "MAX_syn": lambda: MAXSyn(test_scores, measure=measure, MF_dysyn=np.arange(0.1, 1.0, 0.2)),
        "T50_syn": lambda: T50Syn(test_scores, measure=measure, MF_dysyn=np.arange(0.1, 1.0, 0.2)),
        "MS_syn": lambda: MSSyn(test_scores, measure=measure, MF_dysyn=np.arange(0.1, 1.0, 0.2)),
        "MS2_syn": lambda: MS2Syn(test_scores, measure=measure, MF_dysyn=np.arange(0.1, 1.0, 0.2)),
        "SMM_syn": lambda: SMMSyn(test_scores, measure=measure, MF_dysyn=np.arange(0.1, 1.0, 0.2)),
        "HDy_syn": lambda: HDySyn(test_scores, MF=np.arange(0.1, 1.0, 0.2))[0],
    }

    # {base}_det: the base quantifier without drift, QuaDapt on the scores
    # QuaDapt_Detector chose with drift. The detector result is always taken,
    # so every batch gets a trace row.
    def detector_gated(base):
        result = quadapt_detector()
        if not result[3]["drift"]:
            return base_map[base]()
        if base == "DyS":
            return result[0]
        if base == "HDy":
            return HDy(result[3]["selected_p_scores"], result[3]["selected_n_scores"], test_scores)[0]
        return syn_family[base](test_scores, measure=measure, MF_dysyn=MF_dysyn, dysyn_result=result,
                                scores_source="detector")

    if RUN_QUADAPT_DETECTOR:
        for base in GATED_BASES:
            reshaped_map[f"{base}_{QUADAPT_DETECTOR_SUFFIX}"] = lambda b=base: detector_gated(b)

    return reshaped_map | base_map


def get_multiclass_quantifier_map(y_train, X_test, priors, posteriors, qnt_models, classifier):
    """Returns a dictionary mapping multiclass quantifier names to their callable functions."""

    # Initialize quantifiers that use aggregate pattern
    gac = AC()
    gpac = PAC()
    emq = EMQ(max_iter=2000)
    kde = KDEyHD()
    kde_cs = KDEyCS()
    kde_ml = KDEyML()
    fm = FM()

    # Get hard predictions for GAC and map to actual class labels
    train_pred_indices = np.argmax(priors, axis=1)
    test_pred_indices = np.argmax(posteriors, axis=1)
    
    # Map indices to actual class labels using classifier's classes_
    train_preds = classifier.classes_[train_pred_indices]
    test_preds = classifier.classes_[test_pred_indices]

    return {
        "GAC": lambda: gac.aggregate(train_predictions=train_preds, predictions=test_preds, y_train=y_train),
        "GPAC": lambda: gpac.aggregate(train_predictions=priors, predictions=posteriors, y_train=y_train),
        "EMQ": lambda: emq.aggregate(predictions=posteriors, y_train=y_train),
        "KDEyHD": lambda: kde.aggregate(train_predictions=priors, predictions=posteriors, y_train=y_train),
        "KDEyCS": lambda: kde_cs.aggregate(train_predictions=priors, predictions=posteriors, y_train=y_train),
        "KDEyML": lambda: kde_ml.aggregate(train_predictions=priors, predictions=posteriors, y_train=y_train),
        "FM": lambda: fm.aggregate(train_predictions=priors, predictions=posteriors, y_train=y_train),
        "HDx": lambda: qnt_models["HDx"].predict(X=X_test),
        "PWK": lambda: qnt_models["PWK"].predict(X=X_test),
        "CC2": lambda: CC2(posteriors),
    }

def scale_dataset(df, scaler=None):
    df_scaled = df.copy()
    
    # Get feature columns (all except 'class')
    feature_cols = [col for col in df_scaled.columns if col != 'class']
    
    # Check if scaling is needed (if data is not already scaled)
    needs_scaling = False

    # More lenient check - consider range and variance
    if scaler is None:  # Only check on training data
        for col in feature_cols:
            col_range = df_scaled[col].max() - df_scaled[col].min()
            col_std = df_scaled[col].std()
            # If range > 10 or std differs significantly from 1, scale it
            if col_range > 10 or abs(col_std - 1.0) > 0.5:
                needs_scaling = True
                break

    if needs_scaling or scaler is not None:
        if scaler is None:
            scaler = StandardScaler()
            df_scaled[feature_cols] = scaler.fit_transform(df_scaled[feature_cols])
        else:
            # If scaler is provided, use it
            df_scaled[feature_cols] = scaler.transform(df_scaled[feature_cols])
    
    scaled_flag = needs_scaling or (scaler is not None)

    return df_scaled, scaler, scaled_flag

# The positive class of each one-vs-rest model, in order of first appearance.
# Already-binary dataset: One-vs-Rest is unnecessary, a single classifier for
# the positive class (the larger label) carries all the information. The
# caller reads the positive prevalence directly and derives the negative one
# as its complement.
def ovr_positive_classes(labels):
    classes = pd.Series(labels).unique()
    if len(classes) == 2:
        return [max(classes)]
    return list(classes)

def binarize_dataset(train_df):
    trains = {}
    for cls in ovr_positive_classes(train_df['class']):
        bin_train_df = train_df.copy()
        bin_train_df['class'] = (bin_train_df['class'] == cls).astype(int)
        trains[cls] = bin_train_df
    return trains

def train_quantifiers(train_df):
    # Only the models whose quantifier is in MULTICLASS_QUANTIFIERS are fitted.
    builders = {
        "PWK": lambda: PWK(n_neighbors=11, n_jobs=-1),
        "HDx": lambda: HDx(bins_size=np.linspace(10, 110, 11)),
    }

    X_train, y_train = train_df.drop(columns=['class']), train_df['class']
    models = {}
    for name, build in builders.items():
        if name in MULTICLASS_QUANTIFIERS:
            models[name] = build()
            models[name].fit(X_train, y_train)

    return models

# Classifier of every model (one-vs-rest and multiclass), and the number of
# folds of the cross-validation that gives its training scores.
CV_FOLDS = 10

def new_classifier():
    return LogisticRegression(random_state=42, max_iter=2000)

# One training job: a fresh classifier fitted on the rows train_idx of the
# features X_df (all rows when None). With val_idx it returns the probabilities
# of those validation rows stacked with their labels (one fold of the
# cross-validation), without it the fitted model. The rows are taken from the
# DataFrame with iloc, as the sequential loop did: a NumPy copy would change
# the memory layout and, with it, the last digits of the probabilities.
def _fit_job(X_df, y, train_idx=None, val_idx=None):
    clf = new_classifier()
    if train_idx is None:
        clf.fit(X_df, y)
    else:
        clf.fit(X_df.iloc[train_idx], y[train_idx])
    if val_idx is None:
        return clf
    proba = clf.predict_proba(X_df.iloc[val_idx])
    return np.column_stack((proba, y[val_idx]))

# Cross-validated training of several models on the same features at once.
# targets maps a model key to its labels for the rows of X_df. Every fold of
# every model and every final refit on all rows is an independent job, run on
# n_jobs workers (default N_JOBS): a dataset with K one-vs-rest models gives
# K x (CV_FOLDS + 1) jobs, so even a binary dataset uses CV_FOLDS + 1 workers.
# The features go to the workers once (joblib memory-maps the DataFrame). The
# folds are each model's StratifiedKFold(CV_FOLDS, shuffle, random_state=42)
# split, and each model's folds are stacked in split order, so the training
# scores come out exactly as from fitting one fold after another.
# Returns {key: (fitted model, validation_scores, y_validation)}: each
# validation row's probabilities with its label, and the labels alone in the
# same (shuffled) row order. with_folds=True appends, in that row order, each
# validation row's position in X_df (row_index) and the fold that scored it
# (fold_id, 0..CV_FOLDS-1): what CDT needs to calibrate on these scores (see
# cdt_from_cv). The scores themselves do not change.
def cross_validated_fits(X_df, targets, n_jobs=None, with_folds=False):
    splits = {
        key: list(StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42).split(X_df, y))
        for key, y in targets.items()
    }
    jobs = []
    for key, y in targets.items():
        jobs += [delayed(_fit_job)(X_df, y, train_idx, val_idx) for train_idx, val_idx in splits[key]]
        jobs.append(delayed(_fit_job)(X_df, y))
    outputs = iter(Parallel(n_jobs=N_JOBS if n_jobs is None else n_jobs, backend='loky')(jobs))

    fits = {}
    for key, y in targets.items():
        folds = [next(outputs) for _ in range(CV_FOLDS)]
        clf = next(outputs)
        y_validation = np.concatenate([y[val_idx] for _, val_idx in splits[key]])
        fits[key] = (clf, np.vstack(folds), y_validation)
        if with_folds:
            row_index = np.concatenate([val_idx for _, val_idx in splits[key]])
            fold_id = np.concatenate([np.full(len(val_idx), k) for k, (_, val_idx) in enumerate(splits[key])])
            fits[key] += (row_index, fold_id)
    return fits

# What the binary quantifiers read from a model's cross-validated scores: the
# TPR/FPR per threshold and the scores of each class.
def binary_score_summary(validation_scores):
    tpr_fpr = getTPRandFPRbyThreshold(validation_scores)
    pos_scores = validation_scores[validation_scores[:, 2] == 1, 1].astype(float)
    neg_scores = validation_scores[validation_scores[:, 2] == 0, 1].astype(float)
    return tpr_fpr, pos_scores, neg_scores

# CDT calibrates on bags of the test batch size (batch_size, UPP_BATCH_SIZE when
# None), as the CDT paper does, unless DETECTOR_PARAMS["cdt"] sets sizes. Its mean
# DyS distance grows as the bag shrinks (noisier histograms): calibrated on bags
# of 1000 and tested on batches of 100, it flagged ~all batches in a smoke test.
# It calibrates with new_classifier(), the one-vs-rest models' own classifier,
# because its statistic is computed on those models' scores. Until 2026-12-17 it
# used a RandomForest(200) here while the OvR models were LogisticRegression, so
# its thresholds came from another classifier's score distributions.
def fit_cdt_detector(bin_train_df, batch_size=None):
    params = dict(DETECTOR_PARAMS["cdt"])
    params.setdefault("sizes", UPP_BATCH_SIZE if batch_size is None else batch_size)
    cdt = CDT(classifier=new_classifier(), **params)
    cdt.fit(bin_train_df)
    return cdt

# CDT calibrated on one OvR model's cross-validated scores (CDT_CALIBRATION
# "cv"/"cv_upp", see CDT.from_cv_scores): validation_scores, row_index and
# fold_id as cross_validated_fits(with_folds=True) gives them, labels the
# training set's original labels (row order of train_df). Small arrays only, so
# the models of a dataset calibrate in parallel (train_one_vs_rest_classifiers).
def cdt_from_cv(validation_scores, row_index, fold_id, labels, batch_size=None, mode=None):
    mode = CDT_CALIBRATION if mode is None else mode
    if mode not in ("cv", "cv_upp"):
        raise ValueError(f"cdt_from_cv needs CDT_CALIBRATION 'cv' or 'cv_upp', not {mode!r}")
    params = dict(DETECTOR_PARAMS["cdt"])
    params.setdefault("sizes", UPP_BATCH_SIZE if batch_size is None else batch_size)
    bag_labels = np.asarray(labels)[row_index] if mode == "cv_upp" else None
    return CDT.from_cv_scores(validation_scores[:, 1].astype(float), validation_scores[:, 2].astype(int),
                              fold_id, bag_labels=bag_labels, **params)

# One model on train_df's own labels: the multiclass classifier, or a binary
# one (with its CDT when fit_cdt). Its folds and refit run in parallel (see
# cross_validated_fits).
def train_classifier(train_df, fit_cdt=True, n_jobs=None, batch_size=None):
    X_train = train_df.drop(columns=['class'])
    y_train = train_df['class']
    binary = len(y_train.unique()) == 2

    cdt = fit_cdt_detector(train_df, batch_size) if fit_cdt and binary else None

    clf, validation_scores, y_validation = cross_validated_fits(X_train, {"model": y_train.to_numpy()}, n_jobs)["model"]

    if not binary: # Multiclass
        validation_scores = validation_scores[:, :-1]  # Remove last column (labels)
        tpr_fpr = None
        pos_scores = None
        neg_scores = None
    else: # Binary
        tpr_fpr, pos_scores, neg_scores = binary_score_summary(validation_scores)

    return clf, tpr_fpr, pos_scores, neg_scores, validation_scores, cdt, y_validation

def fit_dataset_detectors(train_df, batch_size, dataset_dir=None):
    """Fit the dataset-level drift detectors in DRIFT_DETECTORS (per_class=False,
    e.g. IBDD) once on the training features; every one-vs-rest model shares
    them. IBDD compares windows of exactly batch_size examples, so its window
    defaults to the test batch size; when the training set is smaller than one
    batch there is no training window to compare against, so IBDD is skipped
    (with a warning) and its gated quantifiers are left out for this dataset.
    The calibration distances and thresholds go to <dataset_dir>/distances_<name>.csv."""
    unknown = [name for name in DRIFT_DETECTORS if name not in DETECTORS]
    if unknown:
        raise ValueError(f"Unknown drift detectors {unknown}; available: {sorted(DETECTORS)}")

    detectors = {}
    for name in DRIFT_DETECTORS:
        if DETECTORS[name].per_class:
            continue
        params = dict(DETECTOR_PARAMS.get(name, {}))
        if name == "ibdd":
            params.setdefault("window_length", batch_size)
            if len(train_df) < params["window_length"]:
                print(f"WARNING: skipping IBDD, {len(train_df)} training rows < window of {params['window_length']}")
                continue
        detector = build_detector(name, **params).fit(train_df.drop(columns=['class']))
        if dataset_dir is not None and SAVE_DETECTOR_REFERENCE:
            detector.save_distances(os.path.join(dataset_dir, f"distances_{name}.csv"), model_id="all", overwrite=True)
            if name == "ibdd" and SAVE_IBDD_IMAGES:
                detector.save_reference(os.path.join(dataset_dir, "ibdd", "reference.npz"))
        detectors[name] = detector
    return detectors

# Train the one-vs-rest models of train_df (one per ovr_positive_classes, keyed
# by that class, in that order) with every fold of every model in parallel
# (cross_validated_fits), without a copy of the training set per class. CDTs,
# when on, are calibrated afterwards on bags of batch_size: on those models' own
# fold scores, every model in parallel (CDT_CALIBRATION "cv"/"cv_upp"), or with
# their own split and classifier, one model after another ("split").
def train_one_vs_rest_classifiers(train_df, dataset_dir=None, n_jobs=None, batch_size=None):
    classifiers = {}
    run_cdt = "cdt" in DRIFT_DETECTORS

    distances_path = os.path.join(dataset_dir, "distances.csv") if dataset_dir else None

    # When reusing pre-computed thresholds, load them from distances.csv up
    # front (no distances file is rewritten). The file carries two-sided
    # thresholds (thr_lower/thr_upper); a legacy file with a single `thr` column
    # is read as the upper bound only (lower = None).
    thr_by_model = {}
    if run_cdt and USE_PRECOMPUTED_CDT_DISTANCES and distances_path is not None and os.path.exists(distances_path):
        thr_df = pd.read_csv(distances_path, usecols=lambda c: c != "distances")
        has_two_sided = "thr_upper" in thr_df.columns
        for r in thr_df.itertuples(index=False):
            model = str(r.model_id)
            if has_two_sided:
                lower = getattr(r, "thr_lower", None)
                thr_by_model[model] = {
                    "lower": None if lower is None or pd.isna(lower) else float(lower),
                    "upper": float(r.thr_upper),
                }
            else:
                thr_by_model[model] = {"lower": None, "upper": float(r.thr)}

    labels = train_df['class'].to_numpy()
    positives = ovr_positive_classes(train_df['class'])
    # The features as the per-class copies of binarize_dataset held them: a
    # DataFrame copy can store them in the other memory order, which moves the
    # probabilities in their last digit (~1e-16). One copy for all models keeps
    # the training scores bit for bit what they were.
    X_train = train_df.copy().drop(columns=['class'])
    fits = cross_validated_fits(X_train, {cls: (labels == cls).astype(int) for cls in positives}, n_jobs,
                                with_folds=True)

    # Only train a fresh CDT when we are not reusing pre-computed thresholds.
    fit_cdt = run_cdt and not USE_PRECOMPUTED_CDT_DISTANCES
    if CDT_CALIBRATION not in ("split", "cv", "cv_upp"):
        raise ValueError(f"Unknown CDT_CALIBRATION {CDT_CALIBRATION!r}; use 'split', 'cv' or 'cv_upp'")
    cv_cdts = {}
    if fit_cdt and CDT_CALIBRATION != "split":
        jobs = [delayed(cdt_from_cv)(fits[cls][1], fits[cls][3], fits[cls][4], labels, batch_size, CDT_CALIBRATION)
                for cls in positives]
        workers = min(len(jobs), N_JOBS if n_jobs is None else n_jobs)
        cv_cdts = dict(zip(positives, Parallel(n_jobs=workers, backend='loky')(jobs)))

    first_saved = True
    for cls in positives:
        clf, validation_scores = fits[cls][:2]
        tpr_fpr, pos_scores, neg_scores = binary_score_summary(validation_scores)
        cdt = None
        if fit_cdt and CDT_CALIBRATION == "split":
            bin_train_df = train_df.copy()
            bin_train_df['class'] = (labels == cls).astype(int)
            cdt = fit_cdt_detector(bin_train_df, batch_size)
        elif fit_cdt:
            cdt = cv_cdts[cls]

        # Per-class detectors that gate this model's quantifiers (the
        # dataset-level ones are evaluated once per batch in
        # process_single_batch). CDT is kept as a thresholds-only instance: the
        # batches run in joblib workers, so its fitted classifier ("split") and
        # distances are not shipped with it.
        detectors = {}
        if not run_cdt:
            cdt_thr = None
        elif USE_PRECOMPUTED_CDT_DISTANCES:
            cdt_thr = thr_by_model.get(str(cls), None)
        elif cdt is not None:
            cdt_thr = {"lower": cdt.thr_lower, "upper": cdt.thr_upper}
            # Persist the freshly-computed distances/thresholds so they can be
            # reused on a later run. Overwrite for the first classifier of the
            # dataset, then append one row per subsequent classifier.
            if distances_path is not None:
                cdt.save_distances(distances_path, model_id=cls, overwrite=first_saved)
                first_saved = False
        else:
            cdt_thr = None

        if cdt_thr is not None:
            detectors["cdt"] = CDT.from_thresholds(cdt_thr["upper"], cdt_thr["lower"], **DETECTOR_PARAMS["cdt"])

        classifiers[cls] = {
            "model": clf,
            "tpr_fpr": tpr_fpr,
            "pos_scores": pos_scores,
            "neg_scores": neg_scores,
            "detectors": detectors,
        }

    return classifiers

# One detector_qnt_trace.csv row: the gate's statistic and flag, the source
# QuaDapt_Detector chose with its estimate, distance and parameter, every
# source's, and the chosen scores (see QUADAPT_DETECTOR_SCORES_BATCHES).
def detector_qnt_trace_row(model_id, batch_index, det_result, gate_statistic):
    meta = det_result[3]
    keep_scores = keep_selected_scores(meta, batch_index, QUADAPT_DETECTOR_SCORES_BATCHES)
    return {
        "model_id": model_id,
        "gate": QUADAPT_DETECTOR_GATE,
        "gate_statistic": gate_statistic,
        "drift": meta["drift"],
        "chosen_source": meta["chosen_source"],
        "param": det_result[2],
        "alpha": det_result[0][0],
        "distance": det_result[1],
        **{f"{name}_{key}": meta[f"{name}_{key}"]
           for name in DETECTOR_SOURCES for key in ("distance", "alpha", "param")},
        "g_meet": meta["g_meet"],
        "p_scores": serialize_scores(meta["selected_p_scores"]) if keep_scores else None,
        "n_scores": serialize_scores(meta["selected_n_scores"]) if keep_scores else None,
    }


def test_classifier(batch, classifier, quantifiers, validation_scores=None, qnt_models=None, y_validation=None, batch_index=None, model_id=None, dataset_flags=None, dataset_statistics=None):
    # The binary quantifiers return [positive_prevalence, 1 - positive]; index 0
    # (the positive prevalence) is always stored, so the value is the prevalence
    # of the class the classifier treats as positive -- the same class whose true
    # prevalence is written to c{cls}_real.

    if isinstance(classifier, dict): # Binary
        clf = classifier["model"]
        tpr_fpr = classifier["tpr_fpr"]
        pos_scores = classifier["pos_scores"]
        neg_scores = classifier["neg_scores"]
        detectors = classifier.get("detectors", {})

        X_test = batch.drop(columns=['class'])
        test_scores = clf.predict_proba(X_test)[:, 1]

        # Drift detectors (binary only): one flag per detector for this batch,
        # reused by every gated quantifier. The dataset-level flags (IBDD) come
        # in already computed, once per batch for all classes; the per-class
        # detectors (CDT) read this model's scores from the context.
        drift_flags = dict(dataset_flags or {})
        drift_statistics = dict(dataset_statistics or {})
        detector_trace = []
        if detectors:
            ctx = BatchContext(X=X_test, test_scores=test_scores, pos_scores=pos_scores, neg_scores=neg_scores)
            model_flags, detector_trace = evaluate_detectors(detectors, ctx, model_id)
            drift_flags.update(model_flags)
            drift_statistics.update({row["detector"]: row["statistic"] for row in detector_trace})

        # Get quantifier map with all necessary parameters
        reshape_cache = {}
        recommender_cache = {}
        detector_cache = {}
        quantifier_map = get_quantifier_map(test_scores, tpr_fpr, pos_scores, neg_scores, reshape_cache, recommender_cache,
                                            detector_drift=drift_flags.get(QUADAPT_DETECTOR_GATE),
                                            detector_cache=detector_cache)

        results = {}
        selected_p_scores = None
        selected_n_scores = None

        for q in quantifiers:
            # Detector-gated variant ({base}_{detector}): drift -> synthetic
            # version, otherwise fall back to the base (non-synthetic)
            # quantifier. "_syn" never matches: it is not a detector name.
            base_q, _, detector_name = q.rpartition("_")
            if detector_name in DETECTORS:
                syn_q = "DySyn" if base_q == "DyS" else f"{base_q}_syn"
                if detector_name not in drift_flags:
                    raise ValueError(f"{detector_name} detector unavailable for gated quantifier: {q}")
                chosen = syn_q if drift_flags[detector_name] else base_q
                if chosen not in quantifier_map:
                    raise ValueError(f"Unknown quantifier for {detector_name} gating: {chosen}")
                # Reuse the already-computed prevalence when available, otherwise
                # compute it on demand so this does not depend on list ordering.
                results[q] = results[chosen] if chosen in results else quantifier_map[chosen]()[0]
                continue

            if q not in quantifier_map:
                raise ValueError(f"Unknown quantifier: {q}")
            if q == "DySyn":
                qnt_result = DySyn(
                    test_scores,
                    measure=SYN_MEASURE,
                    write_distribution=False,
                    return_metadata=True,
                )
                results[q] = qnt_result[0][0]
                selected_p_scores = qnt_result[3]["selected_p_scores"]
                selected_n_scores = qnt_result[3]["selected_n_scores"]
            else:
                results[q] = quantifier_map[q]()[0]

        # One row per reshaped variant the quantifiers above actually searched.
        reshape_trace = [
            {
                "model_id": model_id,
                "variant": suffix,
                "scores_source": dysyn_result[3]["scores_source"],
                "param": dysyn_result[2],
                "alpha": dysyn_result[0][0],
                "distance": dysyn_result[1],
                "g_max_pos": dysyn_result[3].get("g_max_pos"),
                "g_max_neg": dysyn_result[3].get("g_max_neg"),
                "g_meet": dysyn_result[3].get("g_meet"),
            }
            for suffix, dysyn_result in reshape_cache.items()
        ]

        # One row with the source the recommender chose and what every source
        # measured, if any {base}_rec quantifier ran on this batch.
        recommender = recommender_cache["result"][3] if "result" in recommender_cache else None
        recommender_trace = []
        if recommender is not None:
            rec_result = recommender_cache["result"]
            recommender_trace.append({
                "model_id": model_id,
                "chosen_source": recommender["chosen_source"],
                "param": rec_result[2],
                "alpha": rec_result[0][0],
                "distance": rec_result[1],
                **{f"{name}_{key}": recommender[f"{name}_{key}"]
                   for name in RECOMMENDER_SOURCES for key in ("distance", "alpha", "param")},
                "g_meet": recommender["g_meet"],
            })

        # One row with the drift flag and the source QuaDapt_Detector chose, if
        # any {base}_det quantifier ran on this batch.
        detector_qnt_trace = []
        if "result" in detector_cache:
            detector_qnt_trace.append(detector_qnt_trace_row(
                model_id, batch_index, detector_cache["result"], drift_statistics.get(QUADAPT_DETECTOR_GATE)))

        metadata = {
            "batch_index": batch_index,
            "model_id": model_id,
            "incoming_test_scores": test_scores,
            "incoming_test_labels": batch['class'].to_numpy(),
            "selected_p_scores": selected_p_scores,
            "selected_n_scores": selected_n_scores,
            "detector_trace": detector_trace,
            "reshape_trace": reshape_trace,
            "recommender": recommender,
            "recommender_trace": recommender_trace,
            "detector_qnt_trace": detector_qnt_trace,
        }

    else: # Multiclass
        # y_validation holds the training labels in the same row order as the
        # cross-validated scores in validation_scores; the aggregate-style
        # quantifiers pair the two row by row.
        X_test = batch.drop(columns=['class'])
        test_scores = classifier.predict_proba(X_test)

        multiclass_map = get_multiclass_quantifier_map(y_validation, X_test, validation_scores, test_scores, qnt_models, classifier)

        results = {}
        for q in quantifiers:
            if q not in multiclass_map:
                raise ValueError(f"Unknown quantifier: {q}")
            results[q] = multiclass_map[q]()

        metadata = {
            "batch_index": batch_index,
            "model_id": model_id,
            "incoming_test_scores": test_scores,
            "incoming_test_labels": batch['class'].to_numpy(),
            "selected_p_scores": None,
            "selected_n_scores": None,
            "detector_trace": [],
            "reshape_trace": [],
            "recommender": None,
            "recommender_trace": [],
            "detector_qnt_trace": [],
        }

    return results, metadata

def handle_batch_results(batch_result, multiclass_result, batch_df, quantifiers, batch_index, classes):
    # Get real prevalence from batch
    real_prevalence = batch_df['class'].value_counts(normalize=True).sort_index().to_dict()

    # Binary datasets are handled by a single classifier (no One-vs-Rest), which
    # already reports the positive prevalence; the negative one is its
    # complement, so the pair sums to 1 and needs no normalization.
    is_binary = len(classes) == 2 and len(batch_result) == 1
    pos_cls = max(batch_result.keys()) if is_binary else None
    neg_cls = min(cls for cls in classes if cls != pos_cls) if is_binary else None

    # Restructure results: one row per quantifier
    quantifier_results = {}
    for q in quantifiers:
        # Collect predictions for each class (positive class probability)
        if is_binary:
            pos_pred = batch_result[pos_cls][q]
            class_predictions = {pos_cls: pos_pred, neg_cls: 1 - pos_pred}
            normalized_predictions = dict(class_predictions)
        else:
            class_predictions = {}
            for cls in sorted(batch_result.keys()):
                class_predictions[cls] = batch_result[cls][q]

            # Normalize predictions to sum to 1
            total = sum(class_predictions.values())
            normalized_predictions = {cls: pred / total if total > 0 else 0 for cls, pred in class_predictions.items()}

        quantifier_results[q] = {
            'predictions': class_predictions,
            'normalized_predictions': normalized_predictions,
            'real_prevalence': real_prevalence,
            'batch_index': batch_index,
        }

    # Add multiclass quantifiers
    for q in multiclass_result:
        if isinstance(multiclass_result[q], dict):
            predictions = multiclass_result[q]
        else:
            # Transform array into dict based on the sorted class list (the same
            # order mlquantify uses, i.e. classifier.classes_)
            ordered_classes = [int(cls) if isinstance(cls, (int, np.integer)) else cls for cls in sorted(classes)]
            predictions = {cls: float(multiclass_result[q][i]) for i, cls in enumerate(ordered_classes)}

        quantifier_results[q] = {
            'predictions': predictions,
            'normalized_predictions': predictions,  # Assuming multiclass predictions are already normalized
            'real_prevalence': real_prevalence,
            'batch_index': batch_index,
        }
    
    return quantifier_results

def process_single_batch(batch_index, idx, y_validation, tests, test_df, classifiers, quantifiers, classifier, validation_scores, qnt_models, test_scores_dir, classes, dataset_detectors=None, dataset_dir=None):
    """Process a single batch - designed for parallel execution.

    Returns the per-quantifier results of the batch, the detector trace rows
    (one per detector and model, see evaluate_detectors), the reshape trace
    rows (one per model and RESHAPE_VARIANTS entry), the recommender trace
    rows and the QuaDapt_Detector trace rows (one per model each), all tagged
    with batch_index.
    """
    # Dataset-level drift detectors (IBDD) only see the batch features, which
    # every one-vs-rest model shares, so each flag is computed once here.
    dataset_flags, dataset_statistics, trace_rows = {}, {}, []
    if dataset_detectors:
        batch_df = test_df.iloc[idx]
        ctx = BatchContext(X=batch_df.drop(columns=['class']))
        dataset_flags, trace_rows = evaluate_detectors(dataset_detectors, ctx, "all")
        dataset_statistics = {row["detector"]: row["statistic"] for row in trace_rows}
        if "ibdd" in dataset_detectors:
            ibdd_row = next(row for row in trace_rows if row["detector"] == "ibdd")
            persist_ibdd_batch_image(dataset_dir, batch_index, dataset_detectors["ibdd"], ctx,
                                     batch_df['class'].to_numpy(), ibdd_row["statistic"], ibdd_row["drift"])

    batch_result = {}
    reshape_rows = []
    recommender_rows = []
    detector_qnt_rows = []
    for cls in tests:
        binary_test = tests[cls]
        binary_classifier = classifiers[cls]
        binary_batch = binary_test.iloc[idx]
        batch_result[cls], score_metadata = test_classifier(
            binary_batch,
            binary_classifier,
            quantifiers['binary'],
            batch_index=batch_index,
            model_id=cls,
            dataset_flags=dataset_flags,
            dataset_statistics=dataset_statistics,
        ) # put binary quantifiers only.
        trace_rows.extend(score_metadata["detector_trace"])
        reshape_rows.extend(score_metadata["reshape_trace"])
        recommender_rows.extend(score_metadata["recommender_trace"])
        detector_qnt_rows.extend(score_metadata["detector_qnt_trace"])
        persist_batch_scores(
            test_scores_dir,
            batch_index,
            cls,
            score_metadata["incoming_test_scores"],
            score_metadata["selected_p_scores"],
            score_metadata["selected_n_scores"],
            incoming_test_labels=score_metadata["incoming_test_labels"],
            recommender=score_metadata["recommender"],
        )
    
    # Also get multiclass quantifiers (skipped entirely when RUN_MULTICLASS is
    # off -- handle_batch_results then only emits the binary quantifier rows).
    multiclass_result = {}
    if RUN_MULTICLASS:
        batch = test_df.iloc[idx]
        multiclass_result, multiclass_metadata = test_classifier(
            batch,
            classifier,
            quantifiers['multiclass'],
            validation_scores,
            qnt_models,
            y_validation,
            batch_index=batch_index,
            model_id="multiclass",
        ) # multiclass quantifiers
        persist_batch_scores(
            test_scores_dir,
            batch_index,
            "multiclass",
            multiclass_metadata["incoming_test_scores"],
            multiclass_metadata["selected_p_scores"],
            multiclass_metadata["selected_n_scores"],
            incoming_test_labels=multiclass_metadata["incoming_test_labels"],
        )


    result = handle_batch_results(batch_result, multiclass_result, test_df.iloc[idx], quantifiers['binary'], batch_index, classes)
    trace_rows = [{"batch_index": batch_index, **row} for row in trace_rows]
    reshape_rows = [{"batch_index": batch_index, **row} for row in reshape_rows]
    recommender_rows = [{"batch_index": batch_index, **row} for row in recommender_rows]
    detector_qnt_rows = [{"batch_index": batch_index, **row} for row in detector_qnt_rows]

    return result, trace_rows, reshape_rows, recommender_rows, detector_qnt_rows


def test_one_vs_rest_classifiers(y_validation, tests, test_df, classifiers, quantifiers, classifier, validation_scores, qnt_models, test_scores_dir, classes, batch_indices=None, n_jobs=-1, dataset_detectors=None, dataset_dir=None):
    """
    Test classifiers using parallel processing.

    Parameters:
    -----------
    batch_indices : list of positional index arrays, default=None
        Pre-built test batches. When None, artificial batches are drawn with UPP.
        The synthetic datasets pass their own temporal bags here instead.
    n_jobs : int, default=-1
        Number of CPU cores to use. -1 means all available cores.
    dataset_detectors : dict, default=None
        Fitted dataset-level drift detectors (per_class=False, e.g. IBDD), each
        evaluated once per batch and shared by every one-vs-rest model.
    dataset_dir : str, default=None
        Dataset output folder; the IBDD batch images go to <dataset_dir>/ibdd/.

    Returns one (results, detector trace rows, reshape trace rows, recommender
    trace rows, QuaDapt_Detector trace rows) tuple per batch, in batch order.
    """
    if batch_indices is None:
        upp = UPP(batch_size=UPP_BATCH_SIZE, n_prevalences=100, repeats=10, random_state=42)

        X = test_df.drop(columns=['class'])
        y = test_df['class']

        # Collect all batch indices first
        batch_indices = list(upp.split(X, y))

    total_batches = len(batch_indices)

    # Process batches in parallel
    all_results = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(process_single_batch)(batch_index, idx, y_validation, tests, test_df, classifiers, quantifiers, classifier, validation_scores, qnt_models, test_scores_dir, classes, dataset_detectors, dataset_dir)
        for batch_index, idx in enumerate(tqdm(batch_indices, total=total_batches, desc="Processing batches", unit="batch"))
    )

    return all_results

def is_synthetic_dataset(dataset_path):
    """True for the generated drift datasets living in datasets/synthetic/."""
    return 'datasets/synthetic' in str(dataset_path).replace(os.sep, '/')

def preprocess_synthetic(df):
    """Adapt a synthetic_generator CSV (x1, x2, label, t, blob) to the shared
    convention. The `t` column is kept here and consumed by
    split_synthetic_by_time; `blob` is generator metadata and is dropped."""
    df = df.rename(columns={'label': 'class'})
    return df.drop(columns=['blob'], errors='ignore')

def split_synthetic_by_time(df, train_last_bag=SYNTHETIC_TRAIN_LAST_BAG):
    """Split a synthetic dataset along its own temporal bags.

    Bags 0..train_last_bag (inclusive) become the training set; every later bag
    becomes one test batch, in temporal order. Returns the two frames without
    the `t` column (scale_dataset treats every non-'class' column as a feature),
    plus the positional index array of each test bag.
    """
    bags = sorted(df['t'].unique())
    train_bags, test_bags = bags[:train_last_bag + 1], bags[train_last_bag + 1:]

    train_df = df[df['t'].isin(train_bags)]
    test_df = df[df['t'].isin(test_bags)]

    test_t = test_df['t'].to_numpy()
    batch_indices = [np.flatnonzero(test_t == bag) for bag in test_bags]

    train_df = train_df.drop(columns=['t'])
    test_df = test_df.drop(columns=['t'])

    return train_df, test_df, batch_indices, test_bags

def pre_process_dts(df, dataset_name, dataset_path):
    # Mapping of dataset names to preprocessing functions
    kaggle_datasets = {
        'cirrhosis': kaggle_preprocess.preprocess_cirrhosis,
        'predictive_maintenance': kaggle_preprocess.preprocess_predictive_maintenance,
        'star_classification': kaggle_preprocess.preprocess_star_classification,
        'Student_performance_data': kaggle_preprocess.preprocess_student_performance,
        'zoo': kaggle_preprocess.preprocess_zoo,
        'healthcare': kaggle_preprocess.preprocess_healthcare,
        'music_genre': kaggle_preprocess.preprocess_music_genre,
        'customer_segmentation': kaggle_preprocess.preprocess_customer_segmentation,
        'fashion-mnist': kaggle_preprocess.preprocess_fashion_mnist,
        'zoo2': kaggle_preprocess.preprocess_zoo2,
        'zoo3': kaggle_preprocess.preprocess_zoo3
    }
    
    openml_datasets = {
        'dataset_313_spectrometer': openml_preprocess.preprocess_spectrometer,
        'dataset_4552_BachChoralHarmony': openml_preprocess.preprocess_bach_choral_harmony,
        'dataset_1457_amazon-commerce-reviews': openml_preprocess.preprocess_amazon_commerce_reviews,
        'fabert': openml_preprocess.preprocess_fabert,
        'dataset_44478_amazon-commerce-reviews_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True': openml_preprocess.preprocess_amazon_commerce_reviews_subset,
        'dataset_44479_amazon-commerce-reviews_seed_1_nrows_2000_nclasses_10_ncols_100_stratify_True': openml_preprocess.preprocess_amazon_commerce_reviews_subset,
        'dataset_44480_amazon-commerce-reviews_seed_2_nrows_2000_nclasses_10_ncols_100_stratify_True': openml_preprocess.preprocess_amazon_commerce_reviews_subset,
        'dataset_44481_amazon-commerce-reviews_seed_3_nrows_2000_nclasses_10_ncols_100_stratify_True': openml_preprocess.preprocess_amazon_commerce_reviews_subset,
        'dataset_44482_amazon-commerce-reviews_seed_4_nrows_2000_nclasses_10_ncols_100_stratify_True': openml_preprocess.preprocess_amazon_commerce_reviews_subset,
        'fars': openml_preprocess.preprocess_fars,
    }

    schumacher_datasets = {
        'bike_sharing_data': schumacher_preprocess.preprocess_bike,
        'blog_feedback_data': schumacher_preprocess.preprocess_blog_feedback,
        'concrete_data': schumacher_preprocess.preprocess_concrete,
        'contraceptive_data': schumacher_preprocess.preprocess_contraceptive,
        'diamonds_data': schumacher_preprocess.preprocess_diamonds,
        'drugs_data': schumacher_preprocess.preprocess_drugs,
        'energy_data': schumacher_preprocess.preprocess_energy,
        'fifa19_data': schumacher_preprocess.preprocess_fifa19,
        'news_popularity_data': schumacher_preprocess.preprocess_news_popularity,
        'skillcraft_data': schumacher_preprocess.preprocess_skillcraft,
        'superconductor_data': schumacher_preprocess.preprocess_superconductor,
        'turk_student_eval_data': schumacher_preprocess.preprocess_turk_student_eval,
        'video_game_sales_data': schumacher_preprocess.preprocess_video_game_sales,
        'yeast_data': schumacher_preprocess.preprocess_yeast,
        'theorem_data': schumacher_preprocess.preprocess_theorem,
    }

    # Apply preprocessing based on dataset name
    if is_synthetic_dataset(dataset_path):
        df = preprocess_synthetic(df)
    elif dataset_name in kaggle_datasets:
        df = kaggle_datasets[dataset_name](df)
    elif dataset_name in openml_datasets:
        df = openml_datasets[dataset_name](df)
    elif dataset_name in schumacher_datasets:
        df = schumacher_datasets[dataset_name](df)

    # Keep existing preprocessing for other datasets
    elif dataset_name == 'Avila':
        df = df.rename(columns={'V11': 'class'})
    elif dataset_name == 'Chessgame':
        df = df.rename(columns={'game': 'class'})
        # Transform categorical columns (chess board letters) to numerical
        categorical_cols = ['white_king_col', 'white_rook_col', 'black_king_col']
        for col in categorical_cols:
            if col in df.columns:
                df[col] = df[col].apply(lambda x: ord(x.lower()) - ord('a') + 1 if isinstance(x, str) else x)
    elif dataset_name == 'HAR':
        df = ours_preprocess.preprocess_har(df)
    elif dataset_name == 'Covertype':
        df = ours_preprocess.preprocess_covertype(df)
    elif dataset_name == 'Dermatology':
        df = ours_preprocess.preprocess_dermatology(df)
    elif dataset_name == 'Mosquitoes':
        df = ours_preprocess.preprocess_mosquitoes(df)
    elif dataset_name == 'Land-use' or dataset_name == 'Walking':
        df = df.rename(columns={'Class': 'class'})
    elif dataset_name == 'Nursery':
        feature_cols = ['parents', 'has_nurs', 'form', 'children', 'housing', 'finance', 'social', 'health']
        categories = [
            ['usual', 'pretentious', 'great_pret'],
            ['proper', 'less_proper', 'improper', 'critical', 'very_crit'],
            ['foster', 'incomplete', 'complete', 'completed'],
            ['1', '2', '3', 'more'],
            ['convenient', 'less_conv', 'critical'],
            ['convenient', 'inconv'],
            ['nonprob', 'slightly_prob', 'problematic'],
            ['not_recom', 'recommended', 'priority']
        ]
        ordinal_encoder = OrdinalEncoder(categories=categories)
        df[feature_cols] = ordinal_encoder.fit_transform(df[feature_cols])
        df = df[df['class'] != 'recommend']
    elif dataset_name == 'Walking':
        df = df.rename(columns={'Class': 'class'})

    # Drop missing values from the entire dataset (both features and target)
    df = df.dropna()

    if df['class'].dtype == 'float64' or df['class'].dtype == 'int64':
        df['class'] = df['class'].astype(int)
    
    return df

def process_single_dataset(dataset_path):
    """Process a single dataset and save results."""
    dataset_name = dataset_path.split('/')[-1].split('.')[0]
    dataset_dir, test_scores_dir = build_dataset_output_dirs(dataset_name)
    print(f"\n{'='*60}")
    print(f"Processing dataset: {dataset_name}")
    print(f"{'='*60}")
    
    df = pd.read_csv(dataset_path)
    df = pre_process_dts(df, dataset_name, dataset_path)

    # The synthetic datasets carry their own temporal batching in the `t`
    # column: train on the first bags and use every later bag as one test batch,
    # preserving the drift the generator encodes. Every other dataset keeps the
    # random 50/50 split plus UPP-sampled batches.
    synthetic = is_synthetic_dataset(dataset_path)
    if synthetic:
        train_df, test_df, batch_indices, test_bags = split_synthetic_by_time(df)
        print(f"Synthetic split: train on bags 0..{SYNTHETIC_TRAIN_LAST_BAG} ({len(train_df)} rows), "
              f"{len(batch_indices)} test batches ({len(test_df)} rows)")
    else:
        train_df, test_df = train_test_split(df, test_size=0.5, stratify=df['class'], random_state=42)
        batch_indices, test_bags = None, None

    if synthetic and not SCALE_SYNTHETIC:
        print("Synthetic dataset: features left unscaled (SCALE_SYNTHETIC = False)")
    else:
        train_df, train_scaler, scaled_flag = scale_dataset(train_df)
        if scaled_flag:
            test_df, _, _ = scale_dataset(test_df, scaler=train_scaler)

    tests = binarize_dataset(test_df)

    classes = sorted(train_df['class'].unique())
    # Every binary quantifier returns [positive_prevalence, 1 - positive], where
    # "positive" is the class its OvR classifier was trained to detect. Always
    # store the positive entry (index 0) so the stored value is the estimated
    # prevalence of that class -- the same class whose true prevalence is written
    # to c{cls}_real. handle_batch_results then normalizes the K per-class
    # estimates onto the simplex (multiclass) or pairs the single estimate with
    # its complement (binary). Reading index 1 instead stored 1 - p_cls, the
    # prevalence of "not this class", leaving prediction and truth on opposite
    # sides of the OvR problem.
    is_binary_dataset = len(classes) == 2

    # The drift detectors are fitted for the test batch size (the synthetic bag
    # size or the UPP size): IBDD's window and CDT's calibration bags.
    batch_size = len(batch_indices[0]) if batch_indices is not None else UPP_BATCH_SIZE
    dataset_detectors = fit_dataset_detectors(train_df, batch_size, dataset_dir)

    classifiers = train_one_vs_rest_classifiers(train_df, dataset_dir, batch_size=batch_size)

    # The plain (non-OvR) classifier and its cross-validated scores only feed the
    # multiclass quantifiers, so its 10-fold fit is skipped along with them.
    classifier, validation_scores, y_validation, priors = None, None, None, None
    if RUN_MULTICLASS:
        classifier, _, _, _, validation_scores, _, y_validation = train_classifier(train_df, fit_cdt=False)

        # train_classifier only strips the label column from the validation scores
        # on the multiclass branch; the multiclass quantifiers need the posteriors
        # alone, so strip it here for binary datasets too.
        priors = validation_scores[:, :-1] if is_binary_dataset else validation_scores

    quantifiers = {
        "binary": [
            "PCC",
            "ACC",
            "PACC",
            "T50",
            "MAX",
            "MS",
            "MS2",
            "X",
            "SMM",
            "DyS",
            "DySyn",
            "HDy",
            "ACC_syn",
            "PACC_syn",
            "X_syn",
            "MAX_syn",
            "T50_syn",
            "MS_syn",
            "MS2_syn",
            "SMM_syn",
            "HDy_syn",
        ],
        "multiclass": list(MULTICLASS_QUANTIFIERS) if RUN_MULTICLASS else []
    }
    if not RUN_BASE_QUANTIFIERS:
        quantifiers["binary"] = []

    # The detector-gated variants only exist for the detectors that are on (and,
    # for the dataset-level ones, that could be fitted on this dataset).
    def detector_available(detector_name):
        return DETECTORS[detector_name].per_class or detector_name in dataset_detectors

    for detector_name in DRIFT_DETECTORS if RUN_GATED_VARIANTS else []:
        if not detector_available(detector_name):
            continue
        quantifiers["binary"] += [f"{base}_{detector_name}" for base in GATED_BASES]

    # Reshaped-real-score variants: the whole family, on every batch.
    for suffix in RESHAPE_VARIANTS:
        if suffix in DETECTORS:
            raise ValueError(f"RESHAPE_VARIANTS suffix {suffix!r} clashes with a drift detector name")
        quantifiers["binary"] += [f"{base}_{suffix}" for base in GATED_BASES]

    # QuaDapt_Recommender family: the whole family, on every batch.
    if RUN_RECOMMENDER:
        if RECOMMENDER_SUFFIX in DETECTORS or RECOMMENDER_SUFFIX in RESHAPE_VARIANTS:
            raise ValueError(f"RECOMMENDER_SUFFIX {RECOMMENDER_SUFFIX!r} clashes with a detector or reshape variant")
        quantifiers["binary"] += [f"{base}_{RECOMMENDER_SUFFIX}" for base in GATED_BASES]

    # QuaDapt_Detector family: on every batch, gated by QUADAPT_DETECTOR_GATE.
    # Left out (with a warning) when that detector could not be fitted here.
    if RUN_QUADAPT_DETECTOR:
        det = QUADAPT_DETECTOR_SUFFIX
        if det in DETECTORS or det in RESHAPE_VARIANTS or (RUN_RECOMMENDER and det == RECOMMENDER_SUFFIX):
            raise ValueError(f"QUADAPT_DETECTOR_SUFFIX {det!r} clashes with a detector, reshape variant or the recommender")
        if QUADAPT_DETECTOR_GATE not in DRIFT_DETECTORS:
            raise ValueError(f"QUADAPT_DETECTOR_GATE {QUADAPT_DETECTOR_GATE!r} is not in DRIFT_DETECTORS {DRIFT_DETECTORS}")
        if detector_available(QUADAPT_DETECTOR_GATE):
            quantifiers["binary"] += [f"{base}_{det}" for base in GATED_BASES]
        else:
            print(f"WARNING: {QUADAPT_DETECTOR_GATE} unavailable, skipping the {{base}}_{det} quantifiers")

    # PWK and HDx are only ever called through the multiclass map, so fitting
    # them (HDx in particular is expensive on wide datasets) is skipped too.
    qnt_models = train_quantifiers(train_df) if RUN_MULTICLASS else None
    persist_training_distributions(dataset_dir, classifiers, validation_scores)

    results = test_one_vs_rest_classifiers(
        y_validation,
        tests,
        test_df,
        classifiers,
        quantifiers,
        classifier,
        priors,
        qnt_models,
        test_scores_dir,
        classes,
        batch_indices=batch_indices,
        n_jobs=N_JOBS,
        dataset_detectors=dataset_detectors,
        dataset_dir=dataset_dir,
    )

    # Flatten results into rows for CSV
    rows = []
    for batch_result, *_ in results:
        for quantifier, data in batch_result.items():
            row = {
                'qnt': quantifier,
                'batch_index': data['batch_index'],
            }
            # Synthetic runs: keep the bag's timestamp alongside the batch index
            # so drift can be plotted against t directly.
            if test_bags is not None:
                row['t'] = test_bags[data['batch_index']]

            row_classes = sorted(data['predictions'].keys())

            # Add predictions
            for cls in row_classes:
                row[f'c{cls}_p'] = data['predictions'][cls]

            # Add normalized predictions
            for cls in row_classes:
                row[f'c{cls}_p_normalized'] = data['normalized_predictions'][cls]

            # Add real prevalence
            for cls in row_classes:
                row[f'c{cls}_real'] = data['real_prevalence'].get(cls, 0)

            rows.append(row)

    # Write to CSV
    results_df = pd.DataFrame(rows)
    # Round the prevalences only: `t` identifies the bag and must keep its
    # precision (consecutive bags are ~0.02 apart).
    round_cols = [col for col in results_df.columns if col != 't']
    results_df[round_cols] = results_df[round_cols].round(2)
    output_path = os.path.join(dataset_dir, f'{dataset_name}_results.csv')
    results_df.to_csv(output_path, index=False)
    print(f"Results saved to: {output_path}")

    # Per-batch drift detector trace: what every detector measured on every
    # batch and whether it flagged drift (the decision behind the gated
    # quantifiers).
    trace_rows = [row for batch in results for row in batch[1]]
    if SAVE_DETECTOR_TRACE and trace_rows:
        trace_df = pd.DataFrame(trace_rows)
        if test_bags is not None:
            trace_df.insert(1, 't', [test_bags[i] for i in trace_df['batch_index']])
        trace_path = os.path.join(dataset_dir, "detector_trace.csv")
        trace_df.to_csv(trace_path, index=False)
        print(f"Detector trace saved to: {trace_path}")

    # Per-batch reshape trace: the gamma each reshaped variant selected, with
    # its DyS estimate and distance, plus the model's full-mixing gammas.
    reshape_rows = [row for batch in results for row in batch[2]]
    if SAVE_RESHAPE_TRACE and reshape_rows:
        reshape_df = pd.DataFrame(reshape_rows)
        if test_bags is not None:
            reshape_df.insert(1, 't', [test_bags[i] for i in reshape_df['batch_index']])
        reshape_path = os.path.join(dataset_dir, "reshape_trace.csv")
        reshape_df.to_csv(reshape_path, index=False)
        print(f"Reshape trace saved to: {reshape_path}")

    # Per-batch recommender trace: which reference source QuaDapt_Recommender
    # chose for each (batch, model), and the distance of every source it compared.
    recommender_rows = [row for batch in results for row in batch[3]]
    if SAVE_RECOMMENDER_TRACE and recommender_rows:
        recommender_df = pd.DataFrame(recommender_rows)
        if test_bags is not None:
            recommender_df.insert(1, 't', [test_bags[i] for i in recommender_df['batch_index']])
        recommender_path = os.path.join(dataset_dir, "recommender_trace.csv")
        recommender_df.to_csv(recommender_path, index=False)
        print(f"Recommender trace saved to: {recommender_path}")

    # Per-batch QuaDapt_Detector trace: the gate's flag for each (batch, model)
    # and, on drift, which of gamma1/synthetic was closest to the test scores.
    detector_qnt_rows = [row for batch in results for row in batch[4]]
    if SAVE_QUADAPT_DETECTOR_TRACE and detector_qnt_rows:
        detector_qnt_df = pd.DataFrame(detector_qnt_rows)
        if test_bags is not None:
            detector_qnt_df.insert(1, 't', [test_bags[i] for i in detector_qnt_df['batch_index']])
        detector_qnt_path = os.path.join(dataset_dir, "detector_qnt_trace.csv")
        detector_qnt_df.to_csv(detector_qnt_path, index=False)
        print(f"QuaDapt_Detector trace saved to: {detector_qnt_path}")

    if WRITE_PARQUET:
        persist_parquet(dataset_dir)


# The settings that shape a run's output, kept in the Parquet manifest so a
# results folder says how it was produced.
def run_config():
    return {
        "results_root": RESULTS_ROOT,
        "results_part": RESULTS_PART,
        "upp_batch_size": UPP_BATCH_SIZE,
        "n_jobs": N_JOBS,
        "drift_detectors": DRIFT_DETECTORS,
        "detector_params": DETECTOR_PARAMS,
        "gated_bases": GATED_BASES,
        "run_gated_variants": RUN_GATED_VARIANTS,
        "use_precomputed_cdt_distances": USE_PRECOMPUTED_CDT_DISTANCES,
        "cdt_calibration": CDT_CALIBRATION,
        "run_multiclass": RUN_MULTICLASS,
        "multiclass_quantifiers": MULTICLASS_QUANTIFIERS,
        "run_base_quantifiers": RUN_BASE_QUANTIFIERS,
        "syn_measure": SYN_MEASURE,
        "reshape_variants": RESHAPE_VARIANTS,
        "run_recommender": RUN_RECOMMENDER,
        "recommender_suffix": RECOMMENDER_SUFFIX,
        "recommender_params": RECOMMENDER_PARAMS,
        "recommender_scores_batches": RECOMMENDER_SCORES_BATCHES,
        "run_quadapt_detector": RUN_QUADAPT_DETECTOR,
        "quadapt_detector_suffix": QUADAPT_DETECTOR_SUFFIX,
        "quadapt_detector_gate": QUADAPT_DETECTOR_GATE,
        "quadapt_detector_params": QUADAPT_DETECTOR_PARAMS,
        "quadapt_detector_scores_batches": QUADAPT_DETECTOR_SCORES_BATCHES,
        "synthetic_train_last_bag": SYNTHETIC_TRAIN_LAST_BAG,
        "scale_synthetic": SCALE_SYNTHETIC,
        "save_distributions": SAVE_DISTRIBUTIONS,
        "save_detector_trace": SAVE_DETECTOR_TRACE,
        "save_detector_reference": SAVE_DETECTOR_REFERENCE,
        "save_ibdd_images": SAVE_IBDD_IMAGES,
    }

# The Parquet goes to RESULTS_ROOT's Parquet folder, as RESULTS_PART of that
# run when set (the source files are under results_source_root()).
def persist_parquet(dataset_dir):
    out_dir = results_parquet.default_out_dir(os.path.join(".", RESULTS_ROOT))
    try:
        manifest = results_parquet.convert_dataset(dataset_dir, out_dir, verify=True, run_config=run_config(), produced_by="ovr.py",
                                                   part=RESULTS_PART)
    except results_parquet.ConversionError as e:
        print(f"WARNING: Parquet conversion failed, CSV/NPZ files kept: {e}")
        return
    if manifest["empty"]:
        print(f"No result rows to convert (every quantifier skipped); empty manifest saved to: {out_dir}")
    else:
        print(f"Parquet saved to: {out_dir} ({manifest['parquet_bytes'] / 1e6:.1f} MB, verified)")
    if DELETE_SOURCES_AFTER_PARQUET:
        results_parquet.remove_sources(dataset_dir, manifest)
        print(f"Removed the CSV/NPZ files of {dataset_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='One-vs-Rest Quantification')
    parser.add_argument('-dts', '--dataset', required=False, help='Path to the dataset CSV file')
    parser.add_argument('-exp', '--experiments', required=False, help='Path to the experiments TXT file')
    parser.add_argument('-bs', '--batch-size', type=int, default=DEFAULT_UPP_BATCH_SIZE, help='UPP test batch size')
    parser.add_argument('-j', '--n-jobs', type=int, default=DEFAULT_N_JOBS, help='Parallel workers for the test batches')

    args = parser.parse_args()

    N_JOBS = args.n_jobs
    UPP_BATCH_SIZE = args.batch_size
    if UPP_BATCH_SIZE != DEFAULT_UPP_BATCH_SIZE:
        RESULTS_ROOT = f"{RESULTS_ROOT}_bs{UPP_BATCH_SIZE}"

    # Check that at least one argument is provided
    if not args.dataset and not args.experiments:
        parser.error("At least one of -dts/--dataset or -exp/--experiments is required")
    
    # Process experiments file if provided
    if args.experiments:
        with open(args.experiments, 'r') as f:
            commands = [line.strip() for line in f if line.strip() and not line.strip().startswith('#')]
        
        print(f"Found {len(commands)} datasets to process")
        
        for i, command in enumerate(commands, 1):
            # Parse the command to extract the dataset path
            # Expected format: python ovr.py -dts datasets/kaggle/cirrhosis.csv
            parts = command.split()
            if '-dts' in parts:
                dts_index = parts.index('-dts')
                if dts_index + 1 < len(parts):
                    dataset_path = parts[dts_index + 1]
                    print(f"\n[{i}/{len(commands)}] Processing: {dataset_path}")
                    try:
                        process_single_dataset(dataset_path)
                    except Exception as e:
                        print(f"ERROR processing {dataset_path}: {e}")
                        continue
        
        print(f"\n{'='*60}")
        print(f"Completed processing all {len(commands)} datasets")
        print(f"{'='*60}")
    
    # Process single dataset if provided
    elif args.dataset:
        process_single_dataset(args.dataset)
