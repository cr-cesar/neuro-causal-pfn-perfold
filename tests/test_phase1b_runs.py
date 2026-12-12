"""Per-fold smokes of the Phase 1b runs V6, V7, V8 and V9 on the tiny
synthetic cohort (CPU): labels from a file and required, the fold's train
side only, epochs from the registry, trained exports, provenance in
meta.json, and V9's PCA fitted on the training side only."""
import csv
import json
import os

import numpy as np
import pytest

from ncpfold.catalogue import PHASE1B_EIDS, STUDY_EIDS, find_run
from ncpfold.folds import fold_indices
import functools

from ncpfold.perfold import run_fold as _run_fold

# These smokes test the trainers on image-level folds, which have no
# validation pseudo-folds; amendment A5 (on by default for the Phase 1b runs,
# and refused without a fold table) is tested in test_a5_holdout.py.
run_fold = functools.partial(_run_fold, hold_out_validation=False)
from tests.conftest import N_IMAGES, SMOKE_OVERRIDES

pytest.importorskip("torch")

MAE_SMOKE = dict(SMOKE_OVERRIDES, pca_components=3,
                 model={"patch": 4, "embed_dim": 16, "depth": 1, "heads": 2, "decoder_dim": 8,
                        "decoder_depth": 1, "decoder_heads": 2})


def _labels(path, missing_nihss=(3,)):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "nihss", "age"])
        for i in range(N_IMAGES):
            w.writerow([f"{i:04d}", "" if i in missing_nihss else 2 + i % 5, 50 + i])
    return str(path)


def _meta(path):
    return json.load(open(os.path.join(os.path.dirname(path), "meta.json")))


def _check(path, fold, dim):
    z = np.load(path, allow_pickle=False)
    tr, te = fold_indices(N_IMAGES, fold, 3)
    assert np.array_equal(z["tr_idx"], tr) and np.array_equal(z["te_idx"], te)
    assert z["Ztr"].shape == (len(tr), dim) and np.isfinite(z["Ztr"]).all()
    assert str(z["channel"]) == "disconnectome"


def test_ids_are_registered_apart_from_phase1():
    assert PHASE1B_EIDS[:5] == ["E13a", "V6", "V7", "V8", "V9"]
    assert not set(PHASE1B_EIDS) & set(STUDY_EIDS)
    assert [find_run(e).kind for e in ("V6", "V7", "V8", "V9")] == ["predict", "yaware", "yaware", "mae_pca"]


def test_v6_needs_its_label_file(tiny_data, tmp_path):
    from neurocausalpfn.data.nifti_dataset import MissingLabelError

    with pytest.raises(MissingLabelError):
        run_fold("V6", None, None, seed=0, fold=0, data_dir=tiny_data, out_root=str(tmp_path / "o"),
                 n_folds=3, overrides=SMOKE_OVERRIDES, device="cpu")


def _check_rule(enc, epochs):
    """The Phase 1b checkpoint rule's record in meta.json."""
    rule = enc["checkpoint_rule"]
    assert len(rule["inner_losses"]) == epochs
    assert rule["best_epoch"] == int(np.argmin(rule["inner_losses"])) + 1
    split = rule["inner_split"]
    assert split["n_inner"] >= 1 and split["n_train"] + split["n_inner"] == split["n_maps"]


def test_v6_fold(tiny_data, tmp_path):
    out = str(tmp_path / "out")
    path = run_fold("V6", None, None, seed=0, fold=1, data_dir=tiny_data, out_root=out, n_folds=3,
                    overrides=dict(SMOKE_OVERRIDES, epochs=2), device="cpu",
                    options={"label_csv": _labels(tmp_path / "labels.csv")})
    _check(path, 1, 50)
    enc = _meta(path)["training"]["encoders"][0]
    assert enc["checkpoint"] == "predict.pt" and enc["export_path_trained"]
    assert enc["epochs_planned"] == 2 and enc["label_files"]["outcome_csv"]["md5"]
    _check_rule(enc, 2)


def test_v6_epochs_come_from_the_registry_not_the_budget(tmp_path):
    from neurocausalpfn.phase1b.train_predict import full_config
    from ncpfold.encoders import _phase1b_epochs

    cfg = full_config()
    cfg["train"]["epochs"] = 7
    _phase1b_epochs(cfg, find_run("V6").meta, None)
    assert cfg["train"]["epochs"] == 32


def test_v7_and_v8_folds(tiny_data, tmp_path):
    labels = _labels(tmp_path / "labels.csv")
    for eid in ("V7", "V8"):
        out = str(tmp_path / eid)
        path = run_fold(eid, None, None, seed=0, fold=2, data_dir=tiny_data, out_root=out, n_folds=3,
                        overrides=dict(SMOKE_OVERRIDES, epochs=2), device="cpu",
                        options={"label_csv": labels})
        _check(path, 2, 50)
        meta = _meta(path)
        assert meta["training"]["encoders"][0]["export_path_trained"]
        _check_rule(meta["training"]["encoders"][0], 2)
        if eid == "V8":
            tw = meta["training"]["term_weights"]
            assert abs(tw["rebuild_weight"] * tw["rebuild_init"] - tw["yaware_init"]) < 1e-6 * tw["yaware_init"]
    # the pilot's frozen weight is passed as given; V7 refuses it
    out = str(tmp_path / "V8b")
    path = run_fold("V8", None, None, seed=0, fold=0, data_dir=tiny_data, out_root=out, n_folds=3,
                    overrides=dict(SMOKE_OVERRIDES, epochs=1), device="cpu",
                    options={"label_csv": labels, "rebuild_weight": "0.25"})
    assert _meta(path)["training"]["term_weights"]["rebuild_weight"] == 0.25
    with pytest.raises(ValueError):
        run_fold("V7", None, None, seed=0, fold=0, data_dir=tiny_data, out_root=str(tmp_path / "V7b"),
                 n_folds=3, overrides=SMOKE_OVERRIDES, device="cpu",
                 options={"label_csv": labels, "rebuild_weight": "0.25"})


def test_v6b_fold_is_v7s_twin(tiny_data, tmp_path):
    """V6b (amendment A2): V7's adapter and trainer with the regression
    objective; same exported code width, channel and checkpoint rule."""
    v6b, v7 = find_run("V6b"), find_run("V7")
    assert "V6b" in PHASE1B_EIDS and v6b.kind == v7.kind == "yaware"
    assert v6b.meta["objective"] == "regression" and v6b.meta["rebuild"] is False
    labels = _labels(tmp_path / "labels.csv")
    path = run_fold("V6b", None, None, seed=0, fold=1, data_dir=tiny_data, out_root=str(tmp_path / "V6b"),
                    n_folds=3, overrides=dict(SMOKE_OVERRIDES, epochs=1), device="cpu",
                    options={"label_csv": labels})
    _check(path, 1, 50)                                   # V7's code: 50-d disconnectome
    enc = _meta(path)["training"]["encoders"][0]
    assert enc["export_path_trained"]
    found = [f for _, _, fs in os.walk(str(tmp_path / "V6b")) for f in fs]
    assert "regression.pt" in found and "history_regression.json" in found
    # V6b has no rebuild term, so the pilot weight option is refused, as for V7
    with pytest.raises(ValueError):
        run_fold("V6b", None, None, seed=0, fold=0, data_dir=tiny_data, out_root=str(tmp_path / "V6bb"),
                 n_folds=3, overrides=SMOKE_OVERRIDES, device="cpu",
                 options={"label_csv": labels, "rebuild_weight": "0.25"})


def test_v9_fold_pca_on_the_training_side(tiny_data, tmp_path):
    out = str(tmp_path / "out")
    path = run_fold("V9", None, None, seed=0, fold=0, data_dir=tiny_data, out_root=out, n_folds=3,
                    overrides=dict(MAE_SMOKE, epochs=2), device="cpu")
    _check(path, 0, 3)
    meta = _meta(path)
    _check_rule(meta["training"]["encoders"][0], 2)
    ro = meta["training"]["readout"]
    tr, _ = fold_indices(N_IMAGES, 0, 3)
    assert ro["kind"] == "pca" and ro["fitted_on"] == len(tr) and ro["components"] == 3
    assert ro["patch_code_dim"] == 6 * 7 * 6 * 16                     # 252 patches x 16, position kept
    fold_dir = os.path.join(out, "V9", "V9", "seed0", "fold0")
    pca = np.load(os.path.join(fold_dir, "pca_readout.npz"))
    assert int(pca["n_train"]) == len(tr)
    z = np.load(path)
    # the readout is centred on the training side: its mean there is zero
    assert np.allclose(z["Ztr"].mean(0), 0.0, atol=1e-3)
    hist = json.load(open(os.path.join(fold_dir, "history_mae.json")))
    assert all(h["loss"] == "mse" for h in hist)
