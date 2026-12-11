"""End-to-end smokes on the tiny synthetic cohort (CPU, seconds): one fold of a
two-modality VAE variant (E1), of the early-fusion VAE (E7a) and of the DMVAE
(E7b). They prove the fold folders, the trainers' data-root redirection, the
full-listing encoding and the fold npz layout, not convergence."""
import json
import os

import numpy as np
import pytest

from ncpfold.folds import fold_indices, list_images, modality_dirs
import functools

from ncpfold.perfold import run_fold as _run_fold

# These smokes test the trainers on image-level folds, which have no
# validation pseudo-folds; amendment A5 (on by default for the Phase 1b runs,
# and refused without a fold table) is tested in test_a5_holdout.py.
run_fold = functools.partial(_run_fold, hold_out_validation=False)
from tests.conftest import N_IMAGES, SMOKE_OVERRIDES

pytest.importorskip("torch")


def _check(npz_path, n_folds, fold, dim, channel):
    z = np.load(npz_path, allow_pickle=False)
    tr, te = fold_indices(N_IMAGES, fold, n_folds)
    assert np.array_equal(z["tr_idx"], tr) and np.array_equal(z["te_idx"], te)
    assert z["Ztr"].shape == (len(tr), dim) and z["Zte"].shape == (len(te), dim)
    assert np.isfinite(z["Ztr"]).all() and np.isfinite(z["Zte"]).all()
    assert len(z["files"]) == N_IMAGES and str(z["channel"]) == channel
    meta = json.load(open(os.path.join(os.path.dirname(npz_path), "meta.json")))
    assert meta["dim"] == dim and meta["n_folds"] == n_folds and meta["channel"] == channel


def test_e1_fold_end_to_end(tiny_data, tmp_path):
    out = str(tmp_path / "out")
    path = run_fold("E1", None, None, seed=0, fold=1, data_dir=tiny_data, out_root=out,
                    n_folds=3, overrides=SMOKE_OVERRIDES, device="cpu")
    var = os.path.join(out, "E1", "E1", "seed0")
    assert path == os.path.join(var, "folds", "fold1.npz")
    _check(path, 3, 1, dim=50, channel="disconnectome")            # primary = disco channel
    _check(os.path.join(var, "folds_disco", "fold1.npz"), 3, 1, 50, "disconnectome")
    _check(os.path.join(var, "folds_lesion", "fold1.npz"), 3, 1, 50, "lesion")
    _check(os.path.join(var, "folds_both", "fold1.npz"), 3, 1, 100, "both")   # lesion 50 + disco 50
    both = np.load(os.path.join(var, "folds_both", "fold1.npz"))
    les = np.load(os.path.join(var, "folds_lesion", "fold1.npz"))
    assert np.allclose(both["Zte"][:, :50], les["Zte"])                       # lesion first
    # both trainers ran on the fold's train side only
    dirs = modality_dirs(tiny_data)
    canonical = list_images(dirs["disconnectomes"])
    tr, _ = fold_indices(len(canonical), 1, 3)
    linked = sorted(os.listdir(os.path.join(out, "folds", "fold1", "lesions")))
    assert len(linked) == len(tr)
    assert os.path.exists(os.path.join(out, "E1", "E1", "seed0", "fold1", "lesion", "vae_lesion.pt"))
    assert os.path.exists(os.path.join(out, "E1", "E1", "seed0", "fold1", "disco", "vae_disconnectome.pt"))
    # a second call is a no-op (the fold is done)
    assert run_fold("E1", None, None, seed=0, fold=1, data_dir=tiny_data, out_root=out,
                    n_folds=3, overrides=SMOKE_OVERRIDES, device="cpu") == path


def test_e7a_early_fusion_fold(tiny_data, tmp_path):
    out = str(tmp_path / "out")
    path = run_fold("E7a", None, None, seed=0, fold=0, data_dir=tiny_data, out_root=out,
                    n_folds=3, overrides=SMOKE_OVERRIDES, device="cpu")
    _check(path, 3, 0, dim=100, channel="both")       # one 2-channel VAE, ctx dims[0] = 100
    assert not os.path.exists(os.path.join(out, "E7a", "E7a", "seed0", "folds_lesion"))


def test_e7b_dmvae_fold(tiny_data, tmp_path):
    out = str(tmp_path / "out")
    path = run_fold("E7b", None, None, seed=0, fold=2, data_dir=tiny_data, out_root=out,
                    n_folds=3, overrides=SMOKE_OVERRIDES, device="cpu")
    _check(path, 3, 2, dim=50 + 2 * 25, channel="both")   # shared 50 + private 25 x 2


def test_e13a_e1bin_fold_v1(tiny_data, tmp_path):
    """V1 (E13a, E1-bin): disconnectome channel only, the contour term and the
    Phase 1b checkpoint rule reach the trainer; E1's config is unchanged."""
    from ncpfold.catalogue import PHASE1B_EIDS, STUDY_EIDS, find_run
    from ncpfold.encoders import _vae_cfg

    assert "E13a" in PHASE1B_EIDS and "E13a" not in STUDY_EIDS
    roots = {"disconnectomes": "x", "lesions": "y"}
    cfg = _vae_cfg(find_run("E13a").meta, "disconnectome", 50, 0, str(tmp_path / "c"), roots,
                   "published", None, "cpu")
    assert cfg["vae"]["disco_contour"] == 1.0 and cfg["vae"]["select_after_warmup"] is True
    assert cfg["vae"]["epochs"] == 32 and cfg["vae"]["beta_max"] == 1.0
    assert cfg["checkpoint_rule"] == "inner_split"           # the Phase 1b rule (11 Dec 2026)
    e1 = _vae_cfg(find_run("E1").meta, "disconnectome", 50, 0, str(tmp_path / "d"), roots,
                  "published", None, "cpu")["vae"]
    assert "disco_contour" not in e1 and "select_after_warmup" not in e1
    assert "checkpoint_rule" not in _vae_cfg(find_run("E1").meta, "disconnectome", 50, 0,
                                             str(tmp_path / "e"), roots, "published", None, "cpu")
    out = str(tmp_path / "out")
    over = dict(SMOKE_OVERRIDES, epochs=2)
    path = run_fold("E13a", None, None, seed=0, fold=0, data_dir=tiny_data, out_root=out,
                    n_folds=3, overrides=over, device="cpu")
    _check(path, 3, 0, dim=50, channel="disconnectome")
    m = json.load(open(os.path.join(os.path.dirname(path), "meta.json")))
    assert m["meta"]["disco_contour"] == 1.0
    fold_dir = os.path.join(out, "E13a", "E13a", "seed0", "fold0")
    assert not os.path.exists(os.path.join(fold_dir, "lesion"))              # one channel
    hist = json.load(open(os.path.join(fold_dir, "disco", "history_disconnectome.json")))
    assert all("contour" in h and "contour" in h["val"] for h in hist)
    rule = m["training"]["encoders"][0]["checkpoint_rule"]         # V1 under the Phase 1b rule
    assert rule["best_epoch"] == int(np.argmin(rule["inner_losses"])) + 1
    assert rule["inner_split"]["n_inner"] >= 1
