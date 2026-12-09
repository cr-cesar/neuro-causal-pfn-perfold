"""Phase 1b, F6, through the per-fold runner: label and environment files
reach the trainers (and are required), the masked autoencoder cannot export
through its untrained projection, the input and pooling switches, and the
provenance written to meta.json. Tiny synthetic cohort, CPU, one epoch."""
import hashlib
import json
import os

import numpy as np
import pytest

from ncpfold.encoders import check_options
from ncpfold.perfold import run_fold
from tests.conftest import N_IMAGES, SMOKE_OVERRIDES

pytest.importorskip("torch")
from neurocausalpfn.data.nifti_dataset import MissingLabelError  # noqa: E402
from neurocausalpfn.utils.trained_check import UntrainedExportError  # noqa: E402

MAE_SMALL = dict(SMOKE_OVERRIDES, model={"patch": 4, "embed_dim": 16, "depth": 1, "heads": 2,
                                         "decoder_dim": 8, "decoder_depth": 1, "decoder_heads": 2})
IDS = [f"{i:04d}" for i in range(N_IMAGES)]


def _csv(path, header, rows):
    with open(path, "w") as f:
        f.write(header + "\n")
        for r in rows:
            f.write(",".join(str(v) for v in r) + "\n")
    return str(path)


def _meta(npz_path):
    return json.load(open(os.path.join(os.path.dirname(npz_path), "meta.json")))


def test_options_that_do_not_apply_are_refused():
    with pytest.raises(ValueError, match="pooling"):
        check_options("fusion_vae", {"pooling": "flatten"})
    with pytest.raises(ValueError, match="input"):
        check_options("fusion_vae", {"input": "disconnectome"})
    with pytest.raises(ValueError, match="input must be"):
        check_options("mae", {"input": "flair"})
    assert check_options("mae", {"pooling": None, "outcome_csv": "y.csv"}) == {"outcome_csv": "y.csv"}


def test_e5b_needs_its_label_file_and_records_it(tiny_data, tmp_path):
    out = str(tmp_path / "out")
    kw = dict(seed=0, fold=1, data_dir=tiny_data, out_root=out, n_folds=3,
              overrides=SMOKE_OVERRIDES, device="cpu")
    with pytest.raises(MissingLabelError):
        run_fold("E5b", 0, None, **kw)
    labels = _csv(tmp_path / "y.csv", "id,outcome", [(i, k % 2) for k, i in enumerate(IDS)])
    path = run_fold("E5b", 0, None, options={"outcome_csv": labels}, force=True, **kw)
    train = _meta(path)["training"]
    assert train["trainer_seed"] == 1 and train["options"] == {"outcome_csv": labels}
    assert train["runner"]["name"] == "ncpfold" and "git_commit" in train["runner"]
    md5 = hashlib.md5(open(labels, "rb").read()).hexdigest()
    assert len(train["encoders"]) == 2                      # lesion and disconnectome VAEs
    for enc in train["encoders"]:
        assert enc["label_files"]["outcome_csv"]["md5"] == md5
        assert enc["epochs_planned"] == 1 and enc["epochs_completed"] >= 1
        assert enc["trainer_seed"] == 1 and enc["export_path_trained"] is True
        assert "git_commit" in enc and "git_dirty" in enc


def test_e1_meta_records_provenance_without_labels(tiny_data, tmp_path):
    path = run_fold("E1", None, None, seed=0, fold=0, data_dir=tiny_data, out_root=str(tmp_path),
                    n_folds=3, overrides=SMOKE_OVERRIDES, device="cpu")
    train = _meta(path)["training"]
    assert [e["checkpoint"] for e in train["encoders"]] == ["lesion/vae_lesion.pt",
                                                            "disco/vae_disconnectome.pt"]
    assert all(e["label_files"] == {} for e in train["encoders"])


def test_e9a_needs_its_label_file(tiny_data, tmp_path):
    kw = dict(seed=0, fold=0, data_dir=tiny_data, out_root=str(tmp_path), n_folds=3,
              overrides=SMOKE_OVERRIDES, device="cpu")
    with pytest.raises(MissingLabelError):
        run_fold("E9a", None, None, **kw)
    labels = _csv(tmp_path / "y.csv", "id,outcome", [(i, k % 2) for k, i in enumerate(IDS)])
    path = run_fold("E9a", None, None, options={"outcome_csv": labels}, force=True, **kw)
    assert np.load(path)["Ztr"].shape[1] == 50


def test_e10b_needs_its_environment_file(tiny_data, tmp_path):
    kw = dict(seed=0, fold=2, data_dir=tiny_data, out_root=str(tmp_path), n_folds=3,
              overrides=SMOKE_OVERRIDES, device="cpu")
    with pytest.raises(MissingLabelError):
        run_fold("E10b", None, None, **kw)
    env = _csv(tmp_path / "env.csv", "id,env", [(i, "A" if k < 6 else "B") for k, i in enumerate(IDS)])
    path = run_fold("E10b", None, None, options={"env_csv": env}, force=True, **kw)
    enc = _meta(path)["training"]["encoders"][0]
    assert enc["label_files"]["env_csv"]["path"] == env


def test_e9c_refuses_the_untrained_projection_and_exports_pooled_tokens(tiny_data, tmp_path):
    kw = dict(seed=0, fold=0, data_dir=tiny_data, out_root=str(tmp_path), n_folds=3,
              overrides=MAE_SMALL, device="cpu")
    with pytest.raises(UntrainedExportError, match="to_latent"):
        run_fold("E9c", None, None, **kw)
    path = run_fold("E9c", None, None, options={"latent_projection": False}, force=True, **kw)
    z = np.load(path)
    assert z["Ztr"].shape[1] == 16 and str(z["channel"]) == "lesion"     # mean token
    flat = run_fold("E9c", None, None, options={"latent_projection": False, "pooling": "flatten",
                                                "input": "disconnectome"}, force=True, **kw)
    z = np.load(flat)
    assert z["Ztr"].shape[1] == 6 * 7 * 6 * 16 and str(z["channel"]) == "disconnectome"
    assert _meta(flat)["training"]["options"]["input"] == "disconnectome"
