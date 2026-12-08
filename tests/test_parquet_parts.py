"""results_parquet parts: a later run stored beside an existing run's tables."""
import json
import os

import pandas as pd
import pytest

import results_parquet as rp


def write_run(root, dataset, qnts, trace=False):
    folder = os.path.join(root, dataset)
    os.makedirs(folder)
    rows = [{"qnt": q, "batch_index": b, "c0_p": 0.25, "c1_p": 0.75, "c0_p_normalized": 0.25,
             "c1_p_normalized": 0.75, "c0_real": 0.3, "c1_real": 0.7} for q in qnts for b in range(2)]
    pd.DataFrame(rows).to_csv(os.path.join(folder, f"{dataset}_results.csv"), index=False)
    if trace:
        pd.DataFrame([{"batch_index": 0, "model_id": 1, "gate": "ibdd", "gate_statistic": 3.5, "drift": True,
                       "chosen_source": "synthetic", "param": 0.3, "alpha": 0.4, "distance": 0.01,
                       "p_scores": json.dumps([0.9, 0.8]), "n_scores": json.dumps([0.1])}]).to_csv(
            os.path.join(folder, "detector_qnt_trace.csv"), index=False)
    return folder


def test_part_leaves_the_run_alone_and_loads_with_it(tmp_path):
    out = str(tmp_path / "run_parquet")
    main = write_run(str(tmp_path / "run"), "wine", ["DyS", "DyS_rec"])
    part = write_run(str(tmp_path / "run_det"), "wine", ["DyS_det"], trace=True)

    m_main = rp.convert_dataset(main, out)
    main_file = os.path.join(out, "results", "wine.parquet")
    before = open(main_file, "rb").read()

    m_part = rp.convert_dataset(part, out, part="det")
    assert m_main["verified"] and m_part["verified"] and m_part["part"] == "det"
    assert open(main_file, "rb").read() == before
    assert os.path.exists(os.path.join(out, "results", "wine+det.parquet"))
    assert os.path.exists(os.path.join(out, "_manifest", "wine+det.json"))
    assert not os.path.exists(os.path.join(out, "detector_qnt_trace", "wine.parquet"))

    assert rp.datasets(out) == ["wine"]
    assert rp.parts(out, "wine") == [None, "det"]
    assert rp.manifest(out, "wine", "det")["part"] == "det"

    results = rp.load(out, "results", dataset="wine")
    assert set(results.qnt) == {"DyS", "DyS_rec", "DyS_det"}
    assert len(results) == 3 * 2 * 2  # qnts x batches x classes
    assert set(rp.load(out, "results", parts=[None]).qnt) == {"DyS", "DyS_rec"}
    assert set(rp.load(out, "results", parts=["det"]).qnt) == {"DyS_det"}
    trace = rp.load(out, "detector_qnt_trace")
    assert list(trace.p_scores.iloc[0]) == [0.9, 0.8] and bool(trace.drift.iloc[0])

    assert rp.verify_dataset(part, out, part="det")["ok"]
    assert rp.verify_dataset(main, out)["ok"]

    # Reconverting the part replaces only the part.
    rp.convert_dataset(part, out, part="det")
    assert open(main_file, "rb").read() == before


def test_dataset_name_prefix_is_not_a_part(tmp_path):
    out = str(tmp_path / "run_parquet")
    rp.convert_dataset(write_run(str(tmp_path / "run"), "wine", ["DyS"]), out)
    rp.convert_dataset(write_run(str(tmp_path / "run"), "wine-quality", ["DyS"]), out)
    assert rp.datasets(out) == ["wine", "wine-quality"]
    assert len(rp.load(out, "results", dataset="wine")) == 4


@pytest.mark.parametrize("bad", ["", "a+b", "a/b"])
def test_invalid_part_names(bad):
    with pytest.raises(ValueError):
        rp._stem("wine", bad)
