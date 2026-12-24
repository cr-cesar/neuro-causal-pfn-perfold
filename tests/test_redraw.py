"""Monte Carlo redraws of the virtual trials (24 Dec 2026, design Section 8.5).
Synthetic names and values only; nothing here is real data. ``sk_test`` (a
small sklearn forest) stands in for TabPFN, as in test_score_validation."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from ncpfold import score
from tests.test_clinical_validation_sites import N_FOLDS, _inputs
from tests.test_score_validation import _patch, sk_test  # noqa: F401  (fixture)


def _setup(tmp_path, monkeypatch, sk_test):  # noqa: F811
    """Inputs and patches once; returns a scorer that records each call's folds."""
    data_dir, rep, (ft, vt), names, kind, labels, clin, pf = _inputs(str(tmp_path))
    seen = []
    _patch(monkeypatch, labels, sk_test, seen)

    def run(out, **kw):
        start = len(seen)
        rows = score.score_reps([rep], data_dir, "unused", str(out), deficits=[1],
                                fold_table_csv=ft, score_on="validation",
                                validation_table_csv=vt, n_validation=100, **kw)
        return rows, seen[start:]
    return run, kind, pf, rep


def test_redraw_validation_read(tmp_path, monkeypatch, sk_test):  # noqa: F811
    out = tmp_path / "out"
    run, kind, pf, rep = _setup(tmp_path, monkeypatch, sk_test)
    base, seen0 = run(out)
    r1, seen1 = run(out, redraw=1)
    assert r1[0]["protocol"] == "table-validation+redraw1"
    assert r1[0]["redraw"] == 1 and r1[0]["redraw_subset"] == 1.0
    assert "redraw" not in base[0]                                  # the original read unchanged
    seed_dir = out / "replica" / "V1" / "V1" / "seed0"
    assert (seed_dir / "primary-validation" / "replica_results.csv").is_file()
    assert (seed_dir / "primary-redraw1-validation" / "replica_results.csv").is_file()
    assert not (seed_dir / "primary-redraw1").exists()               # no test read
    res0 = pd.read_csv(seed_dir / "primary-validation" / "replica_results.csv")
    res1 = pd.read_csv(seed_dir / "primary-redraw1-validation" / "replica_results.csv")
    assert (res1["redraw"] == 1).all()
    assert list(res1["n_train"]) == list(res0["n_train"])            # same trials, same patients
    assert list(res1["n_test"]) == list(res0["n_test"])
    assert not np.allclose(res1["pehe"], res0["pehe"])               # a new allocation
    log = json.load(open(seed_dir / "primary-redraw1-validation" / "images_scored.json"))
    assert log["redraw"] == 1 and log["redraw_subset"] == 1.0
    test_idx = set(np.flatnonzero(kind == "test").tolist())
    assert len(seen1) == N_FOLDS
    for k, ((tr0, te0), (tr1, te1)) in enumerate(zip(seen0, seen1)):  # same folds as the original
        assert set(te1.tolist()) == set(te0.tolist()) == set(np.flatnonzero(pf == k).tolist())
        assert set(tr1.tolist()) == set(tr0.tolist())
        assert not set(te1.tolist()) & test_idx
        fold_k = set(np.load(os.path.join(rep, f"fold{k}.npz"))["te_idx"].tolist())
        assert not set(tr1.tolist()) & fold_k


def test_redraw_subset_enrols_a_fraction(tmp_path, monkeypatch, sk_test):  # noqa: F811
    out = tmp_path / "out"
    run, *_ = _setup(tmp_path, monkeypatch, sk_test)
    run(out)
    rows, _ = run(out, redraw=2, redraw_subset=0.75)
    assert rows[0]["protocol"] == "table-validation+redraw2x0.75"
    seed_dir = out / "replica" / "V1" / "V1" / "seed0"
    res0 = pd.read_csv(seed_dir / "primary-validation" / "replica_results.csv")
    res = pd.read_csv(seed_dir / "primary-redraw2-sub75-validation" / "replica_results.csv")
    assert list(res["n_train"]) == list((0.75 * res0["n_train"]).round().astype(int))
    assert list(res["n_test"]) == list(res0["n_test"])               # scored images unchanged


def test_redraw_argument_checks(tmp_path):
    data_dir, rep, (ft, vt), *_ = _inputs(str(tmp_path))
    call = lambda **k: score.score_reps([rep], data_dir, "unused", str(tmp_path / "o"),  # noqa: E731
                                        fold_table_csv=ft, **k)
    with pytest.raises(SystemExit, match="needs --redraw"):
        call(redraw_subset=0.5)
    with pytest.raises(SystemExit, match=r"in \(0, 1\]"):
        call(redraw=1, redraw_subset=1.5)
    with pytest.raises(SystemExit, match=">= 0"):
        call(redraw=-1)
    with pytest.raises(SystemExit, match="with-volume"):
        call(redraw=1, with_volume=True)


def test_redraw_never_reads_the_test_folds(tmp_path, monkeypatch):
    data_dir, rep, (ft, vt), *_ = _inputs(str(tmp_path))
    monkeypatch.setattr(score.gr, "evaluate_representation",
                        lambda *a, **k: pytest.fail("must not score"))
    for kw in ({}, {"score_on": "test"}):                  # the default reads the test folds
        with pytest.raises(SystemExit, match="needs --score-on validation"):
            score.score_reps([rep], data_dir, "unused", str(tmp_path / "o"),
                             fold_table_csv=ft, redraw=1, **kw)


def test_cli_passes_redraw(monkeypatch):
    got = {}
    monkeypatch.setattr(score, "score_reps", lambda *a, **k: got.update(k))
    score.main(["--reps", "r", "--data-dir", "d", "--atlas-dir", "a", "--redraw", "3",
                "--redraw-subset", "0.8"])
    assert got["redraw"] == 3 and got["redraw_subset"] == 0.8


def test_redraw_refuses_an_old_core(tmp_path, monkeypatch):
    data_dir, rep, (ft, vt), *_ = _inputs(str(tmp_path))

    def old_eval(Z, labels_df, pairs, scenario, n_folds=10, deficits=None, classifiers=(),
                 learners=(), collect_sims=None, folds=None, dr_folds=5, dr_seed=0):
        raise AssertionError("must not be called")

    monkeypatch.setattr(score.gr, "evaluate_representation", old_eval)
    with pytest.raises(SystemExit, match="update neuro-causal-pfn"):
        score.score_reps([rep], data_dir, "unused", str(tmp_path / "o"), fold_table_csv=ft,
                         redraw=1)
