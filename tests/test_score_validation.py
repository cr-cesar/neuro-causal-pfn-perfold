"""Primary scoring on the validation images (15 Dec): ``score --score-on
validation`` scores the same validation pseudo-folds as the clinical baseline,
never touches the test folds, and writes beside the test read, not over it.
Synthetic names and values only; nothing here is real data.

``sk_test`` is a small sklearn random forest registered as a replica
classifier and regressor. TEST-ONLY: it stands in for TabPFN, whose weights
are not available offline; the real run uses ``--panel tabpfn --dr``."""
import os

import numpy as np
import pandas as pd
import pytest

from ncpfold import clinical_baseline as cbl
from ncpfold import score
from tests.test_clinical_validation_sites import N_FOLDS, _inputs
from tests.test_secondary_common import fake_pairs


@pytest.fixture
def sk_test(monkeypatch):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    from neurocausalpfn.prior import giles_replica as gr
    monkeypatch.setattr(gr, "CLASSIFIERS", {})
    monkeypatch.setattr(gr, "REGRESSORS", {})
    gr.register_classifier("sk_test", lambda: RandomForestClassifier(
        n_estimators=40, min_samples_leaf=3, random_state=0))
    gr.register_regressor("sk_test", lambda: RandomForestRegressor(
        n_estimators=60, min_samples_leaf=5, random_state=0))
    return "sk_test"


def _patch(monkeypatch, labels, sk_test, seen):
    monkeypatch.setattr(score.gr, "load_atlas_pairs", lambda atlas_dir, modality: fake_pairs())
    monkeypatch.setattr(score, "cached_labels", lambda *a, **k: labels)
    real_eval = score.gr.evaluate_representation

    def _eval(*a, **k):
        k["classifiers"] = list(k["classifiers"]) + [sk_test]
        seen.extend(k["folds"])
        return real_eval(*a, **k)

    monkeypatch.setattr(score.gr, "evaluate_representation", _eval)


def test_validation_read_with_dr(tmp_path, monkeypatch, sk_test):
    data_dir, rep, (ft, vt), names, kind, labels, clin, pf = _inputs(str(tmp_path))
    seen = []
    _patch(monkeypatch, labels, sk_test, seen)
    out = tmp_path / "out"
    rows = score.score_reps([rep], data_dir, "unused", str(out), deficits=[1], dr=True,
                            fold_table_csv=ft, score_on="validation", validation_table_csv=vt,
                            n_validation=100)
    test_idx = set(np.flatnonzero(kind == "test").tolist())
    assert len(seen) == N_FOLDS
    for k, (tr, te) in enumerate(seen):
        assert set(te.tolist()) == set(np.flatnonzero(pf == k).tolist())
        assert not set(te.tolist()) & test_idx                # no tested patient is scored
        fold_k = set(np.load(os.path.join(rep, f"fold{k}.npz"))["te_idx"].tolist())
        assert not set(tr.tolist()) & fold_k                  # fold k's test images on neither side
        assert not set(tr.tolist()) & set(te.tolist())
    assert rows[0]["protocol"] == "table-validation"
    res_dir = out / "replica" / "V1" / "V1" / "seed0" / "primary-validation"
    res = pd.read_csv(res_dir / "replica_results.csv")
    assert {"one", "dr"} <= set(res["learner"])
    assert (res[res["learner"] == "dr"]["analysis"] == "secondary").all()
    assert not (out / "replica" / "V1" / "V1" / "seed0" / "primary").exists()   # test read untouched


def test_same_folds_as_the_clinical_baseline(tmp_path, monkeypatch, sk_test):
    data_dir, rep, (ft, vt), names, kind, labels, clin, pf = _inputs(str(tmp_path))
    meta = score.rep_meta(rep)
    from ncpfold.folds import load_fold_table
    f_score, _ = score.validation_folds(rep, names, load_fold_table(vt), 100, meta)
    f_clin, _ = cbl.validation_folds(rep, names, load_fold_table(vt), 100, meta)
    assert len(f_score) == len(f_clin) == N_FOLDS
    for (a, b), (c, d) in zip(f_score, f_clin):
        assert np.array_equal(a, c) and np.array_equal(b, d)


def test_test_read_unchanged_by_default(tmp_path, monkeypatch, sk_test):
    data_dir, rep, (ft, vt), names, kind, labels, clin, pf = _inputs(str(tmp_path))
    seen = []
    _patch(monkeypatch, labels, sk_test, seen)
    out = tmp_path / "out"
    rows = score.score_reps([rep], data_dir, "unused", str(out), deficits=[1], fold_table_csv=ft)
    assert rows[0]["protocol"] == "table"
    for k, (tr, te) in enumerate(seen):
        stored = np.load(os.path.join(rep, f"fold{k}.npz"))
        assert np.array_equal(te, stored["te_idx"]) and np.array_equal(tr, stored["tr_idx"])
    assert (out / "replica" / "V1" / "V1" / "seed0" / "primary" / "replica_results.csv").is_file()


@pytest.mark.parametrize("kw, msg", [
    ({}, "validation-table"),
    ({"validation_table_csv": "VT", "test_singles": True}, "test-singles"),
    ({"validation_table_csv": "VT", "ensemble": True}, "ensemble"),
    ({"validation_table_csv": "VT", "with_volume": True}, "with-volume"),
])
def test_validation_refusals(tmp_path, kw, msg):
    data_dir, rep, (ft, vt), names, kind, labels, clin, pf = _inputs(str(tmp_path))
    if kw.get("validation_table_csv") == "VT":
        kw["validation_table_csv"] = vt
    with pytest.raises(SystemExit, match=msg):
        score.score_reps([rep], data_dir, "unused", str(tmp_path / "out"), fold_table_csv=ft,
                         score_on="validation", **kw)


def test_validation_needs_the_a5_record(tmp_path, monkeypatch, sk_test):
    data_dir, rep, (ft, vt), names, kind, labels, clin, pf = _inputs(str(tmp_path), a5=False)
    _patch(monkeypatch, labels, sk_test, [])
    with pytest.raises(SystemExit, match="A5"):
        score.score_reps([rep], data_dir, "unused", str(tmp_path / "out"), deficits=[1],
                         fold_table_csv=ft, score_on="validation", validation_table_csv=vt,
                         n_validation=100)


def test_cli_passes_the_validation_options(monkeypatch):
    got = {}
    monkeypatch.setattr(score, "score_reps", lambda *a, **k: got.update(k))
    score.main(["--reps", "r", "--data-dir", "d", "--atlas-dir", "a", "--score-on", "validation",
                "--validation-table", "vt.csv", "--n-validation", "7", "--panel", "tabpfn", "--dr"])
    assert got["score_on"] == "validation" and got["validation_table_csv"] == "vt.csv"
    assert got["n_validation"] == 7 and got["dr"] is True
