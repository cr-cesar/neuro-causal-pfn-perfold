"""Which images each read used (César, 22 Dec 2026), and O11, the base
encoder's twin: V1's recipe (E13a) on exactly the maps V6 trains on.
CPU, synthetic names and maps only; nothing here is real data."""
import json
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

import ncpfold.perfold as perfold
from ncpfold import clinical_baseline as cbl
from ncpfold import score
from ncpfold.catalogue import PHASE1B_EIDS, find_run
from ncpfold.folds import load_fold_table
from ncpfold.image_log import id_record
from tests.conftest import SMOKE_OVERRIDES
from tests.test_clinical_validation_sites import N_FOLDS, _inputs
from tests.test_phase1b_addon_runs import _labels, _setup
from tests.test_score_validation import _patch, sk_test  # noqa: F401  (fixture)


def _log(npz, k):
    return json.load(open(os.path.join(os.path.dirname(npz), f"images_fold{k}.json")))


def _used(log):
    return set(log["trainers"][0]["used"]["ids"])


def test_id_record_is_sorted_and_hashed():
    import hashlib
    r = id_record(["b.nii.gz", "/x/a.nii.gz"])
    assert r["ids"] == ["a.nii.gz", "b.nii.gz"] and r["n"] == 2
    assert r["sha1"] == hashlib.sha1(b"a.nii.gz\nb.nii.gz").hexdigest()


def test_o11_trains_on_exactly_v6s_maps_and_every_run_logs_its_images(tiny_data, tmp_path):
    assert "O11" in PHASE1B_EIDS and find_run("O11").kind == find_run("E13a").kind == "fusion_vae"
    names, table_csv, scored, k = _setup(tiny_data, tmp_path)
    labels = _labels(tmp_path / "labels.csv")              # image 0003 has no NIHSS
    out = str(tmp_path / "out")
    run = lambda eid, **o: perfold.run_fold(eid, None, None, seed=0, fold=k, data_dir=tiny_data,
                                            out_root=out, n_folds=3, overrides=dict(SMOKE_OVERRIDES),
                                            device="cpu", fold_table_csv=table_csv, options=o)
    v6 = _log(run("V6", label_csv=labels), k)
    o11 = _log(run("O11", label_csv=labels), k)
    v1 = _log(run("E13a"), k)
    # the twin's training images are V6's, to the image
    assert _used(o11) == _used(v6)
    assert o11["trainers"][0]["used"]["sha1"] == v6["trainers"][0]["used"]["sha1"]
    # ... while V1 also trains on the unlabelled map(s) of the same folder
    assert _used(o11) < _used(v1)
    assert all("lesion0003" not in n for n in _used(o11)) and any("lesion0003" in n for n in _used(v1))
    assert _used(v1) == set(v1["encoder_training_folder"]["ids"])
    sub = o11["train_subset"]
    assert sub["labels_of"] == "V6" and sub["label_columns"] == ["nihss"]
    assert sub["n_kept"] == len(_used(o11)) and sub["kept_sha1"] == id_record(_used(o11))["sha1"]
    # A5: the held-out validation images are in no run's training set
    for log in (v6, o11, v1):
        held = set(log["held_out_a5"]["ids"])
        assert held == scored[k] and not held & _used(log)
        assert not held & set(log["encoder_training_folder"]["ids"])
    # the stored fold's two sides, as in the npz
    npz = np.load(os.path.join(out, "O11", "O11", "seed0", "folds", f"fold{k}.npz"))
    files = [str(f) for f in npz["files"]]
    assert o11["stored_fold"]["test_side"]["ids"] == sorted(files[i] for i in npz["te_idx"])
    assert o11["stored_fold"]["train_side"]["ids"] == sorted(files[i] for i in npz["tr_idx"])
    assert o11["encoded"]["n"] == len(names)


def test_label_file_is_refused_where_it_would_be_ignored(tiny_data, tmp_path):
    _, table_csv, _, k = _setup(tiny_data, tmp_path)
    with pytest.raises(ValueError, match="label-csv"):
        perfold.run_fold("E13a", None, None, seed=0, fold=k, data_dir=tiny_data,
                         out_root=str(tmp_path / "o"), n_folds=3, overrides=SMOKE_OVERRIDES,
                         device="cpu", fold_table_csv=table_csv,
                         options={"label_csv": _labels(tmp_path / "labels.csv")})


def test_scoring_reads_log_their_images(tmp_path, monkeypatch, sk_test):  # noqa: F811
    data_dir, rep, (ft, vt), names, kind, labels, clin, pf = _inputs(str(tmp_path))
    seen = []
    _patch(monkeypatch, labels, sk_test, seen)
    out = tmp_path / "out"
    score.score_reps([rep], data_dir, "unused", str(out), deficits=[1], fold_table_csv=ft,
                     score_on="validation", validation_table_csv=vt, n_validation=100)
    log = json.load(open(out / "replica" / "V1" / "V1" / "seed0" / "primary-validation" / "images_scored.json"))
    assert log["protocol"] == "table-validation" and len(log["folds"]) == N_FOLDS
    for k, (tr, te) in enumerate(seen):
        assert log["folds"][k]["evaluation"]["ids"] == sorted(names[i] for i in te)
        assert log["folds"][k]["context"]["ids"] == sorted(names[i] for i in tr)
    assert log["evaluation_all_folds"]["n"] == 100
    assert set(log["evaluation_all_folds"]["ids"]) == {names[i] for i in np.flatnonzero(pf >= 0)}


def test_clinical_baseline_logs_its_kept_images(tmp_path, monkeypatch, sk_test):  # noqa: F811
    from neurocausalpfn.prior import clinical_baseline as cb

    data_dir, rep, (ft, vt), names, kind, labels, clin, pf = _inputs(str(tmp_path))
    monkeypatch.setattr(cbl.gr, "load_atlas_pairs", lambda atlas_dir, modality: __import__(
        "tests.test_secondary_common", fromlist=["fake_pairs"]).fake_pairs())
    monkeypatch.setattr(cbl, "cached_labels", lambda *a, **k: labels)
    out = tmp_path / "out"
    cbl.run(rep, data_dir, "unused", clin, str(out), deficits=[1], classifier=sk_test, register=False,
            allow_missing=True, fold_table_csv=ft, score_on="validation", validation_table_csv=vt,
            n_validation=100)
    path = [os.path.join(r, f) for r, _, fs in os.walk(out) for f in fs if f == "images_scored.json"]
    assert len(path) == 1
    log = json.load(open(path[0]))
    clinical = cb.CLINICAL_SOURCES["table"](clin, names)
    for row in log["folds"]:
        ev, kept = set(row["evaluation"]["ids"]), set(row["evaluation_kept"]["ids"])
        assert kept <= ev and kept
        assert {n for n in ev if n in set(row["context"]["ids"])} == set()
    assert "nihss" in log["require"]
    keep = cb.keep_mask(clinical, log["require"])
    for row in log["folds"]:
        assert set(row["evaluation_kept"]["ids"]) == {n for n in row["evaluation"]["ids"]
                                                      if keep[names.index(n)]}
