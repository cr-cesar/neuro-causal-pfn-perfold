"""Folds read from fold_table.csv (filename, group, rank, fold), on synthetic names.

The per-fold code must reproduce the table, not recompute KFold over the
sorted listing: fold K's encoder trains on every image except those of fold
K's test patients, and the never-tested rows (fold -1) train in every fold."""
import csv
import json
import os
import random

import numpy as np
import pytest

from ncpfold.folds import all_folds, list_images, load_fold_table, make_fold_dirs, modality_dirs
from tests.conftest import N_IMAGES, SMOKE_OVERRIDES


def _table_rows(names, n_folds, seed=0):
    """A table with the real table's shape: a few multi-acquisition patients
    never tested (fold -1, ranks 0..), the rest single-acquisition, one fold
    each, folds assigned in a random order unrelated to the names."""
    rng = random.Random(seed)
    names = list(names)
    rng.shuffle(names)
    rows, i, p = [], 0, 0
    while i < len(names):
        if p % 4 == 0 and i + 1 < len(names):          # a two-image patient, never tested
            rows += [(names[i], f"P{p}", 0, -1), (names[i + 1], f"P{p}", 1, -1)]
            i += 2
        else:
            rows.append((names[i], f"P{p}", 0, p % n_folds))
            i += 1
        p += 1
    return rows


def _write(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "group", "rank", "fold"])
        w.writerows(rows)
    return str(path)


def _expected(names, rows, k):
    by = {r[0]: r for r in rows}
    te = [i for i, nm in enumerate(names) if by[nm][3] == k]
    tg = {by[names[i]][1] for i in te}
    tr = [i for i, nm in enumerate(names) if by[nm][3] != k and by[nm][1] not in tg]
    return tr, te


def test_all_folds_follow_the_table_on_hashed_names(tmp_path):
    rng = random.Random(1)
    names = sorted(f"{rng.getrandbits(64):016x}.nii.gz" for _ in range(200))
    rows = _table_rows(names, 10)
    table = load_fold_table(_write(rows, tmp_path / "fold_table.csv"))
    folds = all_folds(len(names), 10, names=names, fold_table=table)
    for k, (tr, te) in enumerate(folds):
        want_tr, want_te = _expected(names, rows, k)
        assert tr.tolist() == want_tr and te.tolist() == want_te
    # each tested image is tested exactly once; fold -1 images train in every fold
    tested = np.concatenate([te for _, te in folds]).tolist()
    assert len(tested) == len(set(tested)) == sum(r[3] >= 0 for r in rows)
    never = {i for i, nm in enumerate(names) if table[nm][2] == -1}
    assert all(never <= set(tr.tolist()) for tr, _ in folds)
    with pytest.raises(ValueError):
        all_folds(len(names), 10, names=names, fold_table=table, groups={})


def test_fold_dirs_hold_the_tables_train_side(tiny_data, tmp_path):
    dirs = modality_dirs(tiny_data)
    canonical = list_images(dirs["disconnectomes"])
    names = [os.path.basename(p) for p in canonical]
    rows = _table_rows(names, 3)
    table = load_fold_table(_write(rows, tmp_path / "fold_table.csv"))
    for k in range(3):
        info = make_fold_dirs(str(tmp_path / "folds_table"), dirs, canonical, fold=k, n_folds=3,
                              fold_table=table, fold_table_md5="abc")
        want_tr, want_te = _expected(names, rows, k)
        assert info["te_idx"].tolist() == want_te
        for kind in ("lesions", "disconnectomes"):
            assert sorted(os.listdir(info["dirs"][kind])) == sorted(names[i] for i in want_tr)
        man = json.load(open(tmp_path / "folds_table" / f"fold{k}" / "manifest.json"))
        assert man["fold_source"] == "table" and man["fold_table_md5"] == "abc"


def test_image_missing_from_table_is_an_error(tiny_data, tmp_path):
    dirs = modality_dirs(tiny_data)
    canonical = list_images(dirs["disconnectomes"])
    names = [os.path.basename(p) for p in canonical]
    rows = _table_rows(names[1:], 3)                    # first image not in the table
    table = load_fold_table(_write(rows, tmp_path / "fold_table.csv"))
    with pytest.raises(KeyError):
        make_fold_dirs(str(tmp_path / "f"), dirs, canonical, fold=0, n_folds=3, fold_table=table)


def test_run_fold_records_the_table(tiny_data, tmp_path):
    pytest.importorskip("torch")
    from ncpfold.perfold import run_fold
    from ncpfold.folds import file_md5

    dirs = modality_dirs(tiny_data)
    names = [os.path.basename(p) for p in list_images(dirs["disconnectomes"])]
    rows = _table_rows(names, 2)          # fold 1 trains on 8 images (no batch of 1)
    csv_path = _write(rows, tmp_path / "fold_table.csv")
    out = str(tmp_path / "out")
    path = run_fold("E1", None, None, seed=0, fold=1, data_dir=tiny_data, out_root=out,
                    n_folds=2, overrides=SMOKE_OVERRIDES, device="cpu", fold_table_csv=csv_path)
    z = np.load(path, allow_pickle=False)
    want_tr, want_te = _expected(names, rows, 1)
    assert z["tr_idx"].tolist() == want_tr and z["te_idx"].tolist() == want_te
    assert str(z["fold_source"]) == "table" and str(z["fold_table_md5"]) == file_md5(csv_path)
    meta = json.load(open(os.path.join(os.path.dirname(path), "meta.json")))
    assert meta["fold_source"] == "table" and meta["fold_table_md5"] == file_md5(csv_path)
    assert len(os.listdir(os.path.join(out, "folds_table", "fold1", "lesions"))) == len(want_tr)
    with pytest.raises(SystemExit):
        run_fold("E1", None, None, seed=0, fold=1, data_dir=tiny_data, out_root=out, n_folds=2,
                 overrides=SMOKE_OVERRIDES, device="cpu", force=True,
                 fold_table_csv=csv_path, groups_csv=csv_path)


def test_groups_with_a_fold_column_pin_the_folds_as_phase1(tmp_path):
    """--groups fold_table.csv (fixed_folds, restored from 6bf85f5, the code
    Phase 1 and siena's scorer ran) and --fold-table give the same folds on a
    table where no group straddles the split, whatever the file names."""
    from ncpfold.folds import GroupTable, fixed_folds, load_groups

    rng = random.Random(3)
    names = sorted(f"{rng.getrandbits(64):016x}.nii.gz" for _ in range(120))
    # as in fold_table.csv: never-tested patients carry ranks 1.. only (their
    # earliest scan is not public), which fixed_folds checks
    rows = [(n, g, (1 + r) if f == -1 else r, f) for n, g, r, f in _table_rows(names, 10)]
    path = _write(rows, tmp_path / "fold_table.csv")
    groups = load_groups(path)
    assert isinstance(groups, GroupTable) and groups.folds is not None
    via_groups = all_folds(len(names), 10, names=names, groups=groups, mode="giles")
    via_table = all_folds(len(names), 10, names=names, fold_table=load_fold_table(path))
    for (a, b), (c, d) in zip(via_groups, via_table):
        assert np.array_equal(a, c) and np.array_equal(b, d)
    for k, (tr, te) in enumerate(via_groups):
        assert (tr.tolist(), te.tolist()) == _expected(names, rows, k)
    assert fixed_folds(names, groups, 10, mode="strict")[0][1].tolist() == via_groups[0][1].tolist()
    # a table without a fold column keeps the recomputed group folds
    plain = tmp_path / "groups.csv"
    with open(plain, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "group", "rank"])
        w.writerows(r[:3] for r in rows)
    assert load_groups(str(plain)).folds is None
