"""Parquet storage for ovr.py results: convert, verify and load.

ovr.py writes one folder per dataset with thousands of small CSV/NPZ files
(one per test batch and model). This module turns one dataset folder into a
few Parquet tables, checks the conversion cell by cell against the source
files, and loads the tables back for analysis.

Layout of a converted run (one file per table and dataset, so each dataset is
written on its own and runs from different hosts merge by copying folders):

    <run>_parquet/
        results/<dataset>.parquet               <dataset>_results.csv, one row per (row, class)
        detector_trace/<dataset>.parquet        detector_trace.csv
        reshape_trace/<dataset>.parquet         reshape_trace.csv
        recommender_trace/<dataset>.parquet     recommender_trace.csv
        detector_qnt_trace/<dataset>.parquet    detector_qnt_trace.csv (QuaDapt_Detector)
        detector_reference/<dataset>.parquet    distances.csv (CDT) + distances_<name>.csv (IBDD, ...)
        training_binary/<dataset>.parquet       <class>/training_distributions.csv
        training_multiclass/<dataset>.parquet   multiclass/training_distributions.csv
        test_scores_binary/<dataset>.parquet    test_scores/batch_NNNN_<class>.csv
        test_scores_multiclass/<dataset>.parquet test_scores/batch_NNNN_multiclass.csv
        ibdd_images/<dataset>.parquet           ibdd/batch_NNNN.npz
        ibdd_reference/<dataset>.parquet        ibdd/reference.npz
        _manifest/<dataset>.json                source, file counts, headers, run config, check result
        _extra/<dataset>/...                    any file this module does not know, copied as is

Every table has a fixed schema (SCHEMAS) with a leading `dataset` column, so
the files of all datasets and runs read back together.

A source CSV with no data rows gives no table; the manifest lists it under
`empty_sources`, and sets `empty` when the dataset has no table at all (ovr.py
ran no quantifier on it, e.g. the detector run on datasets too small for IBDD).

Parts: a later run that only adds quantifiers to an existing run (e.g. the
detector run, {base}_det, on top of the recommender run) is converted with
part="det" into the same Parquet folder. Its files are <table>/<dataset>+det.parquet
and _manifest/<dataset>+det.json, so the existing <dataset>.parquet files are
never touched, and load() returns the run and all its parts together (pass
parts= to pick). A part should hold only what is new, or load() repeats rows. Columns a source file
does not have (`t` outside the synthetic datasets, `g_meet` in older runs, the
recommender/detector columns outside their runs) are null. A source column
that is not in the schema stops the conversion instead of being dropped: add it
to SCHEMAS.

Class ids (model_id, class, multiclass labels) are stored as text, because they
are numbers in some datasets and names in others. The manifest's
`class_dtype` says which, and the loaders can give the numbers back.

Usage:
    python results_parquet.py convert results/ovr_results_recommender --datasets wine zoo
    python results_parquet.py verify  results/ovr_results_recommender --datasets wine
    python results_parquet.py convert results/ovr_results_recommender_det --part det --out results/ovr_results_recommender_parquet
    df = results_parquet.load("results/ovr_results_recommender_parquet", "results", dataset="wine")
"""
import argparse
import csv
import datetime
import json
import math
import os
import re
import shutil
import socket
import subprocess

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

FORMAT_VERSION = 1
PARQUET_SUFFIX = "_parquet"
COMPRESSION = "zstd"

csv.field_size_limit(2**31 - 1)  # score lists are single CSV cells of several MB

F64, I64, STR, BOOL, BIN = pa.float64(), pa.int64(), pa.string(), pa.bool_(), pa.binary()
L_F64 = pa.list_(F64)
L2_F64 = pa.list_(pa.list_(F64))
L_I64 = pa.list_(I64)
L_STR = pa.list_(STR)


def _schema(*fields):
    return pa.schema([pa.field("dataset", STR, nullable=False)] + [pa.field(name, typ) for name, typ in fields])


_TRACE_KEY = (("batch_index", I64), ("t", F64))

SCHEMAS = {
    # <dataset>_results.csv is wide (c<cls>_p, c<cls>_p_normalized, c<cls>_real
    # per class); here it is one row per (source row, class), in source order.
    "results": _schema(
        ("qnt", STR), ("batch_index", I64), ("t", F64), ("class", STR),
        ("p", F64), ("p_normalized", F64), ("real", F64)),
    "detector_trace": _schema(
        *_TRACE_KEY, ("detector", STR), ("model_id", STR), ("statistic", F64),
        ("thr_lower", F64), ("thr_upper", F64), ("drift", BOOL)),
    "reshape_trace": _schema(
        *_TRACE_KEY, ("model_id", STR), ("variant", STR), ("scores_source", STR),
        ("param", F64), ("alpha", F64), ("distance", F64),
        ("g_max_pos", F64), ("g_max_neg", F64), ("g_meet", F64)),
    "recommender_trace": _schema(
        *_TRACE_KEY, ("model_id", STR), ("chosen_source", STR),
        ("param", F64), ("alpha", F64), ("distance", F64),
        ("training_distance", F64), ("training_alpha", F64), ("training_param", F64),
        ("gamma1_distance", F64), ("gamma1_alpha", F64), ("gamma1_param", F64),
        ("synthetic_distance", F64), ("synthetic_alpha", F64), ("synthetic_param", F64),
        ("g_meet", F64)),
    "detector_qnt_trace": _schema(
        *_TRACE_KEY, ("model_id", STR), ("gate", STR), ("gate_statistic", F64), ("drift", BOOL),
        ("chosen_source", STR), ("param", F64), ("alpha", F64), ("distance", F64),
        ("training_distance", F64), ("training_alpha", F64), ("training_param", F64),
        ("gamma1_distance", F64), ("gamma1_alpha", F64), ("gamma1_param", F64),
        ("synthetic_distance", F64), ("synthetic_alpha", F64), ("synthetic_param", F64),
        ("g_meet", F64), ("p_scores", L_F64), ("n_scores", L_F64)),
    # One row per fitted detector: CDT has one per one-vs-rest model (from
    # distances.csv), the dataset-level detectors one with model_id "all" (from
    # distances_<name>.csv). A legacy distances.csv with a single `thr` column
    # goes to thr_upper.
    "detector_reference": _schema(
        ("detector", STR), ("model_id", STR), ("thr_lower", F64), ("thr_upper", F64),
        ("distances", L_F64)),
    "training_binary": _schema(("model_id", STR), ("pos_scores", L_F64), ("neg_scores", L_F64)),
    "training_multiclass": _schema(("model_id", STR), ("training_scores", L2_F64)),
    "test_scores_binary": _schema(
        ("batch_index", I64), ("model_id", STR),
        ("incoming_test_scores", L_F64), ("incoming_test_labels", L_I64),
        ("selected_p_scores", L_F64), ("selected_n_scores", L_F64),
        ("recommender_source", STR), ("recommender_param", F64),
        ("recommender_p_scores", L_F64), ("recommender_n_scores", L_F64)),
    "test_scores_multiclass": _schema(
        ("batch_index", I64), ("model_id", STR),
        ("incoming_test_scores", L2_F64), ("incoming_test_labels", L_STR),
        ("selected_p_scores", L_F64), ("selected_n_scores", L_F64)),
    # Images as raw C-order bytes plus shape and dtype; see ibdd_image().
    "ibdd_images": _schema(
        ("batch_index", I64), ("image", BIN), ("image_shape", L_I64), ("image_dtype", STR),
        ("labels", L_STR), ("msd", F64), ("drift", BOOL)),
    "ibdd_reference": _schema(
        ("reference_image", BIN), ("reference_image_shape", L_I64), ("reference_image_dtype", STR),
        ("distances", L_F64), ("thr_lower", F64), ("thr_upper", F64),
        ("window_length", I64), ("image_backend", STR)),
}

# Source columns stored under another name.
RENAMES = {"detector_reference": {"thr": "thr_upper"}}

# Columns that hold text class ids whose numeric form the manifest records.
CLASS_ID_COLUMNS = {"model_id", "class"}

# npz keys per table, and how each one is stored.
NPZ_KEYS = {
    "ibdd_images": {"image": "array", "labels": "str_list", "msd": "scalar", "drift": "scalar"},
    "ibdd_reference": {"reference_image": "array", "distances": "float_list", "thr_lower": "scalar",
                       "thr_upper": "scalar", "window_length": "scalar", "image_backend": "scalar"},
}

_BATCH_RE = re.compile(r"^batch_(\d+)_(.+)\.csv$")
_IBDD_BATCH_RE = re.compile(r"^batch_(\d+)\.npz$")
_DISTANCES_RE = re.compile(r"^distances(?:_(.+))?\.csv$")
_RESULTS_SUFFIXES = ("_p_normalized", "_real", "_p")  # longest first
_RESULTS_ID_COLUMNS = ("qnt", "batch_index", "t")


class ConversionError(Exception):
    pass


# ---------------------------------------------------------------------------
# Source discovery
# ---------------------------------------------------------------------------

def classify_dataset_files(dataset_dir):
    """Map every file of a dataset folder to the table it feeds.

    Returns {table: [relative paths]}, with unknown files under "_extra".
    """
    dataset = os.path.basename(os.path.normpath(dataset_dir))
    found = {}
    for root, _, files in os.walk(dataset_dir):
        for name in files:
            rel = os.path.relpath(os.path.join(root, name), dataset_dir).replace(os.sep, "/")
            parts = rel.split("/")
            table = "_extra"
            if len(parts) == 1:
                if name == f"{dataset}_results.csv":
                    table = "results"
                elif name in ("detector_trace.csv", "reshape_trace.csv", "recommender_trace.csv",
                              "detector_qnt_trace.csv"):
                    table = name[:-4]
                elif _DISTANCES_RE.match(name):
                    table = "detector_reference"
            elif len(parts) == 2 and parts[0] == "test_scores" and _BATCH_RE.match(name):
                table = "test_scores_multiclass" if _BATCH_RE.match(name).group(2) == "multiclass" else "test_scores_binary"
            elif len(parts) == 2 and name == "training_distributions.csv":
                table = "training_multiclass" if parts[0] == "multiclass" else "training_binary"
            elif len(parts) == 2 and parts[0] == "ibdd":
                if name == "reference.npz":
                    table = "ibdd_reference"
                elif _IBDD_BATCH_RE.match(name):
                    table = "ibdd_images"
            found.setdefault(table, []).append(rel)
    for paths in found.values():
        paths.sort()
    return found


def is_complete(dataset_dir):
    """ovr.py writes <dataset>_results.csv only after every batch is done."""
    dataset = os.path.basename(os.path.normpath(dataset_dir))
    return os.path.isfile(os.path.join(dataset_dir, f"{dataset}_results.csv"))


# ---------------------------------------------------------------------------
# Cell parsing (shared by convert and verify)
# ---------------------------------------------------------------------------

def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows:
        raise ConversionError(f"{path}: empty file")
    header, body = rows[0], rows[1:]
    for i, row in enumerate(body):
        if len(row) != len(header):
            raise ConversionError(f"{path}: row {i + 1} has {len(row)} cells, header has {len(header)}")
    return header, body


def _csv_without_rows(path):
    """True for a CSV with a header (or a single blank line) and no data rows.

    ovr.py writes such a file when it ran no quantifier at all on a dataset,
    e.g. the {base}_det quantifiers when IBDD needs more training rows than the
    dataset has. It needs no Parquet table: the manifest lists it under
    empty_sources and verify_dataset accepts the missing table.
    """
    return path.endswith(".csv") and not _read_csv(path)[1]


def _is_list_type(typ):
    return pa.types.is_list(typ)


def _parse_cell(text, typ, path, column):
    """CSV text -> Python value for an Arrow type. Empty text is null."""
    if text == "":
        return None
    try:
        if typ == STR:
            return text
        if typ == F64:
            return float(text)
        if typ == I64:
            value = int(text)
            return value
        if typ == BOOL:
            if text not in ("True", "False"):
                raise ValueError(f"not a bool: {text!r}")
            return text == "True"
        if _is_list_type(typ):
            value = json.loads(text)
            if typ == L_STR:  # class labels: text, numeric form in the manifest
                return [str(v) for v in value]
            return value
    except (ValueError, json.JSONDecodeError) as e:
        raise ConversionError(f"{path}: column {column!r}: {e}") from e
    raise ConversionError(f"{path}: column {column!r}: unsupported type {typ}")


def _label_kind(values):
    """'int' when every JSON label is an int, 'str' when every one is a str."""
    kinds = {type(v).__name__ for v in values}
    if kinds <= {"int"}:
        return "int"
    if kinds <= {"str"}:
        return "str"
    raise ConversionError(f"mixed class label types {sorted(kinds)}")


def _restore_labels(values, kind):
    return [int(v) for v in values] if kind == "int" else list(values)


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------

class _TableBuilder:
    def __init__(self, table, dataset):
        self.table = table
        self.schema = SCHEMAS[table]
        self.columns = {name: [] for name in self.schema.names}
        self.dataset = dataset

    def add(self, row):
        extra = set(row) - set(self.columns)
        if extra:
            raise ConversionError(f"table {self.table}: columns {sorted(extra)} are not in its schema; add them to SCHEMAS")
        for name, values in self.columns.items():
            values.append(self.dataset if name == "dataset" else row.get(name))

    def __len__(self):
        return len(self.columns["dataset"])

    def to_arrow(self):
        try:
            return pa.Table.from_pydict(self.columns, schema=self.schema)
        except (pa.ArrowInvalid, pa.ArrowTypeError) as e:
            raise ConversionError(f"table {self.table}: {e}") from e


def _csv_rows(path, table):
    """Typed rows of a CSV whose columns map one to one onto the table."""
    header, body = _read_csv(path)
    schema = SCHEMAS[table]
    renames = RENAMES.get(table, {})
    targets = [renames.get(c, c) for c in header]
    for source, target in zip(header, targets):
        if target not in schema.names:
            raise ConversionError(f"{path}: column {source!r} is not in the {table} schema; add it to SCHEMAS")
    types = [schema.field(t).type for t in targets]
    rows = []
    for raw in body:
        rows.append({t: _parse_cell(text, typ, path, t) for t, typ, text in zip(targets, types, raw)})
    return header, rows


def _results_layout(header, path):
    """Split a wide results header into id columns and the class order."""
    ids = [c for c in header if c in _RESULTS_ID_COLUMNS]
    groups = {suffix: [] for suffix in _RESULTS_SUFFIXES}
    for col in header:
        if col in _RESULTS_ID_COLUMNS:
            continue
        for suffix in _RESULTS_SUFFIXES:
            if col.startswith("c") and col.endswith(suffix):
                groups[suffix].append(col[1:-len(suffix)])
                break
        else:
            raise ConversionError(f"{path}: unexpected results column {col!r}")
    classes = groups["_p"]
    for suffix in ("_p_normalized", "_real"):
        if sorted(groups[suffix]) != sorted(classes):
            raise ConversionError(f"{path}: class columns differ between _p and {suffix}")
    if len(set(classes)) != len(classes):
        raise ConversionError(f"{path}: duplicated class columns")
    return ids, classes


def _results_rows(path):
    header, body = _read_csv(path)
    ids, classes = _results_layout(header, path)
    index = {c: i for i, c in enumerate(header)}
    id_types = {"qnt": STR, "batch_index": I64, "t": F64}
    rows = []
    for raw in body:
        base = {c: _parse_cell(raw[index[c]], id_types[c], path, c) for c in ids}
        for cls in classes:
            row = dict(base)
            row["class"] = cls
            row["p"] = _parse_cell(raw[index[f"c{cls}_p"]], F64, path, f"c{cls}_p")
            row["p_normalized"] = _parse_cell(raw[index[f"c{cls}_p_normalized"]], F64, path, f"c{cls}_p_normalized")
            row["real"] = _parse_cell(raw[index[f"c{cls}_real"]], F64, path, f"c{cls}_real")
            rows.append(row)
    return header, classes, rows


def _npz_row(path, table):
    spec = NPZ_KEYS[table]
    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        if keys != set(spec):
            raise ConversionError(f"{path}: npz keys {sorted(keys)} differ from the expected {sorted(spec)}")
        row = {}
        for key, kind in spec.items():
            value = data[key]
            if kind == "array":
                row[key] = np.ascontiguousarray(value).tobytes()
                row[f"{key}_shape"] = list(value.shape)
                row[f"{key}_dtype"] = value.dtype.str
            elif kind == "str_list":
                row[key] = [str(v) for v in value.tolist()]
            elif kind == "float_list":
                row[key] = [float(v) for v in value.tolist()]
            else:
                row[key] = value.item()
    return row


def _check_model_file_name(path, name, model_id):
    """A per-model file must be named after the model_id it holds, as ovr.py's
    sanitize_model_name() names it (on Linux or Windows). Labels that differ
    only in case ("A m" / "A M") share one file on a case-insensitive disk
    (Windows, macOS): extracting such a run there overwrites one model with
    the other, which leaves a file named after one label holding the other."""
    label = str(model_id)
    expected = {label.replace("/", "_").replace(" ", "_"), label.replace("\\", "_").replace("/", "_").replace(" ", "_")}
    if name not in expected:
        raise ConversionError(
            f"{path}: holds model_id {label!r} but is named {name!r}; if the class labels differ only in "
            "letter case, the files were overwritten on a case-insensitive disk (extract into a case-sensitive "
            "folder: fsutil file setCaseSensitiveInfo <empty dir> enable)")


def _git_commit():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=here, capture_output=True, text=True, timeout=10).stdout.strip()
        return {"commit": commit or None, "dirty": bool(dirty)}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


PART_SEP = "+"


# File stem of a dataset's tables and manifest: <dataset>, or <dataset>+<part>
# for a part (see the module docstring).
def _stem(dataset, part=None):
    if part is None:
        return dataset
    if not part or PART_SEP in part or os.sep in part or "/" in part:
        raise ValueError(f"invalid part name {part!r}")
    return f"{dataset}{PART_SEP}{part}"


def _table_path(out_run_dir, table, dataset, part=None):
    return os.path.join(out_run_dir, table, f"{_stem(dataset, part)}.parquet")


def _manifest_path(out_run_dir, dataset, part=None):
    return os.path.join(out_run_dir, "_manifest", f"{_stem(dataset, part)}.json")


def _write_atomic_parquet(arrow_table, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    pq.write_table(arrow_table, tmp, compression=COMPRESSION)
    os.replace(tmp, path)


def convert_dataset(dataset_dir, out_run_dir, verify=True, include_incomplete=False, run_config=None, produced_by="results_parquet.py",
                    part=None):
    """Convert one dataset folder to Parquet tables under out_run_dir.

    With part, the tables are written as a part of the run already in
    out_run_dir (<dataset>+<part>.parquet), leaving its own tables alone.
    Returns the manifest dict. With verify=True the written tables are read
    back and compared with every source file (see verify_dataset); a mismatch
    raises ConversionError and the manifest records verified=False.
    """
    dataset_dir = os.path.normpath(dataset_dir)
    dataset = os.path.basename(dataset_dir)
    complete = is_complete(dataset_dir)
    if not complete and not include_incomplete:
        raise ConversionError(f"{dataset}: no {dataset}_results.csv, the run is unfinished or crashed")

    sources = classify_dataset_files(dataset_dir)
    builders = {}
    headers = {}
    results_classes = None
    class_ids = set()
    label_kinds = set()
    empty_sources = []  # source CSVs without data rows: no Parquet rows to write

    def builder(table):
        if table not in builders:
            builders[table] = _TableBuilder(table, dataset)
        return builders[table]

    def same_header(key, header, path):
        if headers.setdefault(key, header) != header:
            raise ConversionError(f"{path}: header differs from the other {key} files of this dataset")

    for table, rels in sources.items():
        if table == "_extra":
            continue
        for rel in rels:
            path = os.path.join(dataset_dir, rel)
            if table == "results":
                header, results_classes, rows = _results_rows(path)
                headers["results"] = header
                class_ids.update(results_classes)
            elif table in NPZ_KEYS:
                row = _npz_row(path, table)
                if table == "ibdd_images":
                    row["batch_index"] = int(_IBDD_BATCH_RE.match(os.path.basename(rel)).group(1))
                rows = [row]
            else:
                header, rows = _csv_rows(path, table)
                if table == "detector_reference":
                    detector = _DISTANCES_RE.match(os.path.basename(rel)).group(1) or "cdt"
                    headers[rel] = header
                    for row in rows:
                        row["detector"] = detector
                elif table in ("detector_trace", "reshape_trace", "recommender_trace", "detector_qnt_trace"):
                    headers[rel] = header
                else:
                    same_header(table, header, path)
                if table == "test_scores_multiclass":
                    with open(path, newline="", encoding="utf-8") as f:
                        raw = next(csv.DictReader(f))
                    if raw.get("incoming_test_labels"):
                        label_kinds.add(_label_kind(json.loads(raw["incoming_test_labels"])))
                if table in ("test_scores_binary", "test_scores_multiclass"):
                    match = _BATCH_RE.match(os.path.basename(rel))
                    for row in rows:
                        if row["batch_index"] != int(match.group(1)):
                            raise ConversionError(f"{path}: batch_index {row['batch_index']} differs from the file name")
                if table in ("test_scores_binary", "training_binary"):
                    name = _BATCH_RE.match(os.path.basename(rel)).group(2) if table == "test_scores_binary" else rel.split("/")[0]
                    for row in rows:
                        _check_model_file_name(path, name, row.get("model_id"))
            if not rows:
                empty_sources.append(rel)
            for row in rows:
                builder(table).add(row)
                for col in CLASS_ID_COLUMNS & set(row):
                    if row[col] is not None and row[col] not in ("multiclass", "all"):
                        class_ids.add(row[col])

    if len(label_kinds) > 1:
        raise ConversionError(f"{dataset}: multiclass labels mix types {sorted(label_kinds)}")
    class_dtype = "int" if class_ids and all(re.fullmatch(r"-?\d+", c) for c in class_ids) else "str"

    # Drop this dataset's old tables first (of this part only), so a table the
    # source no longer has does not survive from an earlier conversion.
    for table in SCHEMAS:
        stale = _table_path(out_run_dir, table, dataset, part)
        if os.path.exists(stale):
            os.remove(stale)
    extra_dir = os.path.join(out_run_dir, "_extra", _stem(dataset, part))
    if os.path.isdir(extra_dir):
        shutil.rmtree(extra_dir)

    row_counts = {}
    for table, b in builders.items():
        arrow_table = b.to_arrow()
        _write_atomic_parquet(arrow_table, _table_path(out_run_dir, table, dataset, part))
        row_counts[table] = arrow_table.num_rows

    for rel in sources.get("_extra", []):
        dest = os.path.join(extra_dir, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy2(os.path.join(dataset_dir, rel), dest)

    manifest = {
        "format_version": FORMAT_VERSION,
        "dataset": dataset,
        "part": part,
        "complete": complete,
        "source_dir": os.path.abspath(dataset_dir),
        "host": socket.gethostname(),
        "converted_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "produced_by": produced_by,
        "git": _git_commit(),
        "run_config": run_config,
        "class_dtype": class_dtype,
        "multiclass_label_dtype": label_kinds.pop() if label_kinds else None,
        "results_classes": results_classes,
        "source_files": {t: len(r) for t, r in sorted(sources.items())},
        "source_bytes": sum(os.path.getsize(os.path.join(dataset_dir, r)) for rels in sources.values() for r in rels),
        "parquet_bytes": sum(os.path.getsize(_table_path(out_run_dir, t, dataset, part)) for t in builders),
        "rows": row_counts,
        # No table at all: the run wrote no data rows for this dataset (e.g. every
        # quantifier skipped). The manifest still marks it as converted.
        "empty": not row_counts,
        "empty_sources": empty_sources,
        "headers": headers,
        "extra_files": sources.get("_extra", []),
        "verified": None,
    }
    _write_manifest(out_run_dir, manifest)

    if verify:
        report = verify_dataset(dataset_dir, out_run_dir, manifest)
        manifest["verified"] = report["ok"]
        manifest["verification"] = report
        _write_manifest(out_run_dir, manifest)
        if not report["ok"]:
            raise ConversionError(f"{dataset}: verification failed: {report['mismatches'][:5]}")
    return manifest


def _write_manifest(out_run_dir, manifest):
    path = _manifest_path(out_run_dir, manifest["dataset"], manifest.get("part"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Verification: read the Parquet back and compare with every source cell
# ---------------------------------------------------------------------------

def _float_equal(a, b):
    if a is None or b is None:
        return a is None and b is None
    return a == b or (math.isnan(a) and math.isnan(b))


class _Checker:
    def __init__(self, limit=20):
        self.mismatches = []
        self.cells = 0
        self.limit = limit

    def check(self, ok, where):
        self.cells += 1
        if not ok and len(self.mismatches) < self.limit:
            self.mismatches.append(where)
        return ok

    def text_cell(self, text, value, typ, where, label_kind=None):
        """Source CSV text against the value read back from Parquet."""
        if text == "":
            return self.check(value is None, where + ": empty source cell, Parquet has a value")
        if value is None:
            return self.check(False, where + ": Parquet null for a non-empty cell")
        if typ == STR:
            return self.check(value == text, where)
        if typ == I64:
            return self.check(int(text) == value and str(value) == text, where)
        if typ == F64:
            return self.check(_float_equal(float(text), value), where)
        if typ == BOOL:
            return self.check(text == str(value), where)
        if _is_list_type(typ):
            # The source cell is json.dumps of the list, so dumping the list read
            # back must give the very same text: every value, its type (int vs
            # float) and its order.
            if typ == L_STR:
                value = _restore_labels(value, label_kind)
            return self.check(json.dumps(value) == text, where + ": list differs")
        return self.check(False, where + f": unsupported type {typ}")


def verify_dataset(dataset_dir, out_run_dir, manifest=None, part=None):
    """Compare every source file of the dataset with the Parquet tables.

    Checks that each source file is accounted for, that the tables hold exactly
    the source rows (no more, no fewer), and that every cell matches: text and
    ints exactly, floats bit for bit (NaN = NaN), lists by re-serializing them to
    the original JSON text, npz arrays by value, shape and dtype.
    """
    dataset_dir = os.path.normpath(dataset_dir)
    dataset = os.path.basename(dataset_dir)
    if manifest is None:
        with open(_manifest_path(out_run_dir, dataset, part), encoding="utf-8") as f:
            manifest = json.load(f)
    part = manifest.get("part")
    label_kind = manifest.get("multiclass_label_dtype")
    sources = classify_dataset_files(dataset_dir)
    chk = _Checker()
    tables = {}
    for table in SCHEMAS:
        path = _table_path(out_run_dir, table, dataset, part)
        if os.path.exists(path):
            t = pq.read_table(path)
            if t.schema.remove_metadata() != SCHEMAS[table]:
                chk.check(False, f"{table}: schema differs from SCHEMAS")
            tables[table] = t.to_pylist()
    consumed = {table: 0 for table in tables}

    for table, rels in sources.items():
        if table == "_extra":
            for rel in rels:
                copy = os.path.join(out_run_dir, "_extra", _stem(dataset, part), rel)
                same = os.path.exists(copy) and _same_bytes(os.path.join(dataset_dir, rel), copy)
                chk.check(same, f"_extra/{rel}: copy missing or different")
            continue
        if table not in tables:
            # Source files without data rows give no table; anything else is lost.
            with_rows = [rel for rel in rels if not _csv_without_rows(os.path.join(dataset_dir, rel))]
            chk.check(not with_rows, f"{table}: no Parquet file for {len(with_rows)} source files with rows")
            continue
        rows = tables[table]
        schema = SCHEMAS[table]

        if table == "results":
            header, body = _read_csv(os.path.join(dataset_dir, rels[0]))
            ids, classes = _results_layout(header, rels[0])
            k = len(classes)
            chk.check(len(rows) == len(body) * k, f"results: {len(rows)} rows, expected {len(body) * k}")
            for i, raw in enumerate(body):
                cells = dict(zip(header, raw))
                for j, cls in enumerate(classes):
                    pos = i * k + j
                    if pos >= len(rows):
                        break
                    row = rows[pos]
                    where = f"results row {i} class {cls}"
                    chk.check(row["class"] == cls, where + ": class")
                    for c in ids:
                        chk.text_cell(cells[c], row[c], schema.field(c).type, f"{where} {c}")
                    for c in _RESULTS_ID_COLUMNS:
                        if c not in ids:
                            chk.check(row[c] is None, f"{where}: {c} not in source but set")
                    for name, col in (("p", f"c{cls}_p"), ("p_normalized", f"c{cls}_p_normalized"), ("real", f"c{cls}_real")):
                        chk.text_cell(cells[col], row[name], F64, f"{where} {col}")
            consumed[table] = len(rows)
            continue

        if table in NPZ_KEYS:
            by_key = {}
            for row in rows:
                by_key[row.get("batch_index") if table == "ibdd_images" else None] = row
            chk.check(len(by_key) == len(rows), f"{table}: duplicated rows")
            for rel in rels:
                key = int(_IBDD_BATCH_RE.match(os.path.basename(rel)).group(1)) if table == "ibdd_images" else None
                row = by_key.get(key)
                if not chk.check(row is not None, f"{rel}: no Parquet row"):
                    continue
                with np.load(os.path.join(dataset_dir, rel), allow_pickle=False) as data:
                    for name, kind in NPZ_KEYS[table].items():
                        src = data[name]
                        where = f"{rel}:{name}"
                        if kind == "array":
                            back = np.frombuffer(row[name], dtype=np.dtype(row[f"{name}_dtype"])).reshape(row[f"{name}_shape"])
                            chk.check(back.dtype == src.dtype and back.shape == src.shape and np.array_equal(back, src), where)
                        elif kind == "str_list":
                            chk.check([str(v) for v in src.tolist()] == row[name], where)
                        elif kind == "float_list":
                            chk.check(np.array_equal(np.asarray(row[name], dtype=float), src.astype(float), equal_nan=True), where)
                        else:
                            v = src.item()
                            ok = _float_equal(float(v), float(row[name])) if isinstance(v, (int, float)) and not isinstance(v, bool) else v == row[name]
                            chk.check(ok, where)
            consumed[table] = len(rels)
            chk.check(len(rows) == len(rels), f"{table}: {len(rows)} rows for {len(rels)} files")
            continue

        # CSV tables whose columns map one to one.
        renames = RENAMES.get(table, {})
        if table in ("test_scores_binary", "test_scores_multiclass"):
            index = {(r["batch_index"], r["model_id"]): r for r in rows}
        elif table in ("training_binary", "training_multiclass"):
            index = {r["model_id"]: r for r in rows}
        else:
            index = None
        chk.check(index is None or len(index) == len(rows), f"{table}: duplicated keys")
        cursor = 0
        for rel in rels:
            header, body = _read_csv(os.path.join(dataset_dir, rel))
            targets = [renames.get(c, c) for c in header]
            detector = None
            if table == "detector_reference":
                detector = _DISTANCES_RE.match(os.path.basename(rel)).group(1) or "cdt"
            for i, raw in enumerate(body):
                cells = dict(zip(targets, raw))
                where = f"{rel} row {i}"
                if index is not None:
                    key = (int(cells["batch_index"]), cells["model_id"]) if "batch_index" in cells else cells["model_id"]
                    row = index.get(key)
                else:
                    row = rows[cursor] if cursor < len(rows) else None
                    cursor += 1
                if not chk.check(row is not None, where + ": no Parquet row"):
                    continue
                if detector is not None:
                    chk.check(row["detector"] == detector, where + ": detector")
                for col, text in cells.items():
                    chk.text_cell(text, row[col], schema.field(col).type, f"{where} {col}", label_kind)
                for col in schema.names:
                    if col not in cells and col not in ("dataset", "detector"):
                        chk.check(row[col] is None, f"{where}: {col} not in source but set")
                chk.check(row["dataset"] == dataset, where + ": dataset")
                consumed[table] += 1
        chk.check(consumed[table] == len(rows), f"{table}: Parquet has {len(rows)} rows, sources {consumed[table]}")

    for table in tables:
        if table not in sources:
            chk.check(False, f"{table}: Parquet file without source files")

    return {
        "ok": not chk.mismatches,
        "cells_checked": chk.cells,
        "source_files_checked": sum(len(r) for r in sources.values()),
        "mismatches": chk.mismatches,
    }


def _same_bytes(a, b):
    if os.path.getsize(a) != os.path.getsize(b):
        return False
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            x, y = fa.read(1 << 20), fb.read(1 << 20)
            if x != y:
                return False
            if not x:
                return True


def remove_sources(dataset_dir, manifest):
    """Delete the CSV/NPZ files a verified conversion replaced (not _extra files)."""
    if not manifest.get("verified"):
        raise ConversionError(f"{manifest['dataset']}: not verified, keeping the source files")
    for table, rels in classify_dataset_files(dataset_dir).items():
        if table == "_extra":
            continue
        for rel in rels:
            os.remove(os.path.join(dataset_dir, rel))
    for root, dirs, files in os.walk(dataset_dir, topdown=False):
        if root != dataset_dir and not dirs and not files:
            os.rmdir(root)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def datasets(run_dir):
    """Datasets of a converted run (from its manifests, parts included)."""
    folder = os.path.join(run_dir, "_manifest")
    if not os.path.isdir(folder):
        return []
    return sorted({f[:-5].split(PART_SEP)[0] for f in os.listdir(folder) if f.endswith(".json")})


def parts(run_dir, dataset):
    """Parts converted for a dataset (None is the run's own tables)."""
    folder = os.path.join(run_dir, "_manifest")
    found = []
    for f in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if f == f"{dataset}.json":
            found.insert(0, None)
        elif f.startswith(dataset + PART_SEP) and f.endswith(".json"):
            found.append(f[len(dataset) + 1:-5])
    return found


def manifest(run_dir, dataset, part=None):
    with open(_manifest_path(run_dir, dataset, part), encoding="utf-8") as f:
        return json.load(f)


# Table files of one dataset: its own and every part's, or those in wanted
# (part names, None for the run's own).
def _dataset_table_paths(run_dir, table, dataset, wanted=None):
    folder = os.path.join(run_dir, table)
    if not os.path.isdir(folder):
        return []
    paths = []
    for f in sorted(os.listdir(folder)):
        if f == f"{dataset}.parquet":
            part = None
        elif f.startswith(dataset + PART_SEP) and f.endswith(".parquet"):
            part = f[len(dataset) + 1:-len(".parquet")]
        else:
            continue
        if wanted is None or part in wanted:
            paths.append(os.path.join(folder, f))
    return paths


def load(run_dir, table, dataset=None, columns=None, filters=None, parts=None):
    """Load a table as a DataFrame: one dataset, a list of them, or all.

    filters are pyarrow row filters, e.g. [("qnt", "in", ["DyS", "DySyn"])].
    parts picks which parts to read (e.g. [None, "det"], None standing for the
    run's own tables); by default the run and all its parts.
    List columns come back as numpy arrays.
    """
    if table not in SCHEMAS:
        raise KeyError(f"unknown table {table!r}; tables: {sorted(SCHEMAS)}")
    names = datasets(run_dir) if dataset is None else [dataset] if isinstance(dataset, str) else list(dataset)
    wanted = None if parts is None else set(parts)
    paths = [p for d in names for p in _dataset_table_paths(run_dir, table, d, wanted)]
    if not paths:
        return SCHEMAS[table].empty_table().to_pandas()
    parts = [pq.read_table(p, columns=columns, filters=filters) for p in paths]
    return pa.concat_tables(parts).to_pandas()


def ibdd_image(row, prefix="image"):
    """The numpy image of an ibdd_images (or, with prefix="reference_image", ibdd_reference) row."""
    return np.frombuffer(row[prefix], dtype=np.dtype(row[f"{prefix}_dtype"])).reshape(row[f"{prefix}_shape"])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def default_out_dir(run_dir):
    return os.path.normpath(run_dir) + PARQUET_SUFFIX


def _dataset_dirs(run_dir, names):
    if names:
        return [os.path.join(run_dir, n) for n in names]
    return sorted(os.path.join(run_dir, n) for n in os.listdir(run_dir) if os.path.isdir(os.path.join(run_dir, n)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("convert", "verify"):
        p = sub.add_parser(name)
        p.add_argument("run_dir", help="ovr.py results folder, e.g. results/ovr_results_recommender")
        p.add_argument("--out", help=f"Parquet folder (default: <run_dir>{PARQUET_SUFFIX})")
        p.add_argument("--datasets", nargs="+", help="dataset folders to process (default: all)")
        p.add_argument("--part", help="store as this part of the run already in --out (see the module docstring)")
    sub.choices["convert"].add_argument("--include-incomplete", action="store_true", help="also convert datasets without a results CSV")
    sub.choices["convert"].add_argument("--no-verify", action="store_true")
    args = parser.parse_args(argv)

    out = args.out or default_out_dir(args.run_dir)
    failed = []
    for dataset_dir in _dataset_dirs(args.run_dir, args.datasets):
        name = os.path.basename(dataset_dir)
        try:
            if args.command == "convert":
                m = convert_dataset(dataset_dir, out, verify=not args.no_verify, include_incomplete=args.include_incomplete,
                                    part=args.part)
                ratio = m["source_bytes"] / max(m["parquet_bytes"], 1)
                files = sum(m["source_files"].values())
                checked = m.get("verification", {}).get("cells_checked")
                print(f"{name}: {files} files, {m['source_bytes'] / 1e6:.1f} MB -> {len(m['rows'])} tables, "
                      f"{m['parquet_bytes'] / 1e6:.1f} MB ({ratio:.1f}x); verified={m['verified']} ({checked} cells)")
            else:
                report = verify_dataset(dataset_dir, out, part=args.part)
                print(f"{name}: ok={report['ok']} ({report['cells_checked']} cells, {report['source_files_checked']} files)")
                if not report["ok"]:
                    failed.append(name)
                    for m in report["mismatches"]:
                        print("   ", m)
        except ConversionError as e:
            failed.append(name)
            print(f"{name}: FAILED: {e}")
    if failed:
        raise SystemExit(f"{len(failed)} dataset(s) failed: {failed}")


if __name__ == "__main__":
    main()
