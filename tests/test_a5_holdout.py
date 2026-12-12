"""Amendment A5: validation pseudo-fold k never reaches fold k's encoder
training set; everything else in the training set is unchanged; the stored
fold (the scorer's split) is unchanged; the held-out images are in every
checkpoint's provenance (CPU, synthetic names)."""
import csv
import hashlib
import json
import os
import random

import numpy as np
import pytest
import torch

from ncpfold.folds import (all_folds, list_images, load_fold_table, load_groups, make_fold_dirs,
                           modality_dirs, validation_images, validation_pseudo_folds)
from ncpfold.perfold import run_fold
from tests.conftest import N_IMAGES, SMOKE_OVERRIDES


def _rows(names, n_folds, seed=0):
    """Shaped like fold_table.csv: single-acquisition patients tested once
    (rank 0, fold 0..n-1); multi-acquisition patients never tested (ranks 1..,
    fold -1), two images each."""
    rng = random.Random(seed)
    names = list(names)
    rng.shuffle(names)
    rows, i, p, single = [], 0, 0, 0
    while i < len(names):
        if p % 3 == 0 and i + 1 < len(names):
            rows += [(names[i], f"P{p}", 1, -1), (names[i + 1], f"P{p}", 2, -1)]
            i += 2
        else:
            rows.append((names[i], f"P{p}", 0, single % n_folds))
            single += 1
            i += 1
        p += 1
    return rows


def _write(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "group", "rank", "fold"])
        w.writerows(rows)
    return str(path)


def _pseudo(group, n_folds):
    return int(hashlib.sha1(group.encode()).hexdigest(), 16) % n_folds


def test_pseudo_folds_follow_the_validation_scorer(tmp_path):
    rng = random.Random(1)
    names = sorted(f"{rng.getrandbits(64):016x}.nii.gz" for _ in range(300))
    rows = _rows(names, 10)
    path = _write(rows, tmp_path / "fold_table.csv")
    by = {r[0]: r for r in rows}
    for table in ({"fold_table": load_fold_table(path)}, {"groups": load_groups(path)}):
        pf = validation_pseudo_folds(names, 10, **table)
        for nm, k in zip(names, pf):
            assert k == (_pseudo(by[nm][1], 10) if by[nm][3] == -1 else -1)
    # a patient's images share one pseudo-fold
    pf = validation_pseudo_folds(names, 10, fold_table=load_fold_table(path))
    for g in {r[1] for r in rows if r[3] == -1}:
        assert len({pf[i] for i, nm in enumerate(names) if by[nm][1] == g}) == 1
    # a plain group table (no fold column) finds the same validation images
    plain = tmp_path / "groups.csv"
    with open(plain, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "group", "rank"])
        w.writerows(r[:3] for r in rows)
    assert np.array_equal(validation_images(names, groups=load_groups(str(plain))),
                          validation_images(names, fold_table=load_fold_table(path)))


def test_no_validation_image_of_pseudo_fold_k_reaches_fold_k_encoder(tiny_data, tmp_path):
    dirs = modality_dirs(tiny_data)
    canonical = list_images(dirs["disconnectomes"])
    names = [os.path.basename(p) for p in canonical]
    rows = _rows(names, 3)
    table = load_fold_table(_write(rows, tmp_path / "fold_table.csv"))
    pf = validation_pseudo_folds(names, 3, fold_table=table)
    assert (pf >= 0).sum() > 0
    folds = all_folds(len(names), 3, names=names, fold_table=table)
    for k in range(3):
        on = make_fold_dirs(str(tmp_path / "a5"), dirs, canonical, k, 3, fold_table=table,
                            hold_out_validation=True)
        off = make_fold_dirs(str(tmp_path / "plain"), dirs, canonical, k, 3, fold_table=table)
        for kind in ("lesions", "disconnectomes"):
            linked = set(os.listdir(on["dirs"][kind]))
            pseudo_k = {names[i] for i in np.flatnonzero(pf == k)}
            assert not linked & pseudo_k                                    # the A5 guarantee
            assert linked == set(os.listdir(off["dirs"][kind])) - pseudo_k  # nothing else changes
        # the stored fold, i.e. the scorer's split, is unchanged
        assert np.array_equal(on["tr_idx"], folds[k][0]) and np.array_equal(on["te_idx"], folds[k][1])
        assert on["held_out"]["files"] == sorted(names[i] for i in np.flatnonzero(pf == k))
        assert off["held_out"] is None
        man = json.load(open(tmp_path / "a5" / f"fold{k}" / "manifest.json"))
        assert man["held_out"]["n"] == len(on["held_out"]["files"]) and "files" not in man["held_out"]


def _safe(n_train, batch=4, val_frac=0.1):
    """The VAE trainer splits off max(1, int(val_frac * n)) for its inner
    split (the checkpoint rule); a last training batch of one image cannot
    pass batch normalisation."""
    return (n_train - max(1, int(val_frac * n_train))) % batch != 1


def _fold_with_safe_batches(names, rows, table, n_folds):
    """A fold whose A5 training side does not leave a batch of one (batch norm)."""
    pf = validation_pseudo_folds(names, n_folds, fold_table=table)
    for k, (tr, _) in enumerate(all_folds(len(names), n_folds, names=names, fold_table=table)):
        n = sum(1 for i in tr if pf[i] != k)
        if (pf == k).any() and _safe(n):
            return k
    pytest.skip("no fold with a usable batch layout in this synthetic table")


def test_phase1b_runs_apply_a5_by_default_and_record_it(tiny_data, tmp_path):
    dirs = modality_dirs(tiny_data)
    names = [os.path.basename(p) for p in list_images(dirs["disconnectomes"])]
    rows = _rows(names, 3)
    path = _write(rows, tmp_path / "fold_table.csv")
    table = load_fold_table(path)
    k = _fold_with_safe_batches(names, rows, table, 3)
    out = str(tmp_path / "out")
    npz = run_fold("E13a", None, None, seed=0, fold=k, data_dir=tiny_data, out_root=out, n_folds=3,
                   overrides=dict(SMOKE_OVERRIDES, epochs=2), device="cpu", fold_table_csv=path)
    pf = validation_pseudo_folds(names, 3, fold_table=table)
    held = sorted(names[i] for i in np.flatnonzero(pf == k))
    linked = set(os.listdir(os.path.join(out, "folds_table_a5", f"fold{k}", "disconnectomes")))
    assert not linked & set(held)
    ck = torch.load(os.path.join(out, "E13a", "E13a", "seed0", f"fold{k}", "disco", "vae_disconnectome.pt"),
                    map_location="cpu", weights_only=False)
    prov = ck["provenance"]
    assert prov["held_out"]["files"] == held and prov["held_out"]["fold"] == k
    assert "git_commit" in prov and prov["epochs_planned"] == 2
    meta = json.load(open(os.path.join(os.path.dirname(npz), "meta.json")))
    assert meta["training"]["held_out"]["n"] == len(held)
    assert meta["training"]["encoders"][0]["held_out_in_checkpoint"] == len(held)
    # the checkpoint rule's inner split was checked against the held-out list
    # and covers exactly the encoder's training folder
    split = meta["training"]["encoders"][0]["checkpoint_rule"]["inner_split"]
    assert split["held_out_checked"] is True and split["n_maps"] == len(linked)


def test_phase1_study_is_unchanged_and_a5_needs_a_table(tiny_data, tmp_path):
    dirs = modality_dirs(tiny_data)
    names = [os.path.basename(p) for p in list_images(dirs["disconnectomes"])]
    path = _write(_rows(names, 3), tmp_path / "fold_table.csv")
    folds = all_folds(len(names), 3, names=names, fold_table=load_fold_table(path))
    assert _safe(len(folds[1][0]), batch=3)                              # no batch of one
    out = str(tmp_path / "out")
    npz = run_fold("E1", None, None, seed=0, fold=1, data_dir=tiny_data, out_root=out, n_folds=3,
                   overrides=dict(SMOKE_OVERRIDES, batch_size=3), device="cpu", fold_table_csv=path)
    assert json.load(open(os.path.join(os.path.dirname(npz), "meta.json")))["training"]["held_out"] is None
    assert not os.path.exists(os.path.join(out, "folds_table_a5"))
    with pytest.raises(SystemExit):
        run_fold("E13a", None, None, seed=0, fold=0, data_dir=tiny_data, out_root=str(tmp_path / "o2"),
                 n_folds=3, overrides=SMOKE_OVERRIDES, device="cpu")
