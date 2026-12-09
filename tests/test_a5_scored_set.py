"""Amendment A5 holds out exactly the images the validation scorer scores.

The all-site fold table keeps Phase 1's rows unchanged and adds the new maps
(KCH, new UCLH) at fold -1, rank 0: they train in every fold and are never
scored. The validation scorer scores Phase 1's never-tested rows only
(``extras_mask`` / ``extras_folds`` on Phase 1's table: fold -1, pseudo-fold
= sha1 of the patient id mod the number of folds). A5 must hold out that set,
pseudo-fold by pseudo-fold, and nothing else (CPU, synthetic names)."""
import hashlib
import json
import os
import random

import numpy as np

from ncpfold.folds import (list_images, load_fold_table, make_fold_dirs, modality_dirs,
                           validation_pseudo_folds)
from tests.test_a5_holdout import _rows, _write


def _allsite(phase1_rows, new_names):
    """Phase 1's rows unchanged, plus the new maps at fold -1, rank 0, one
    group per participant (some participants with two maps)."""
    rows = list(phase1_rows)
    for j, nm in enumerate(new_names):
        rows.append((nm, f"K{j // 2 if j % 5 == 0 else j}", 0, -1))
    return rows


def _scored(phase1_rows, n_folds):
    """The validation scorer's pseudo-folds, written independently: on
    Phase 1's table, the fold -1 rows, bucketed by sha1 of the patient id."""
    out = {k: set() for k in range(n_folds)}
    for nm, g, _rank, fold in phase1_rows:
        if fold < 0:
            out[int(hashlib.sha1(str(g).encode()).hexdigest(), 16) % n_folds].add(nm)
    return out


def test_pseudo_folds_on_the_allsite_table_are_the_scored_set(tmp_path):
    rng = random.Random(3)
    names = sorted(f"{rng.getrandbits(64):016x}.nii.gz" for _ in range(900))
    phase1, new = names[:500], names[500:]
    p1_rows = _rows(phase1, 10)
    rows = _allsite(p1_rows, new)
    allsite = load_fold_table(_write(rows, tmp_path / "fold_table_allsite.csv"))
    phase1_table = load_fold_table(_write(p1_rows, tmp_path / "fold_table.csv"))
    scored = _scored(p1_rows, 10)
    n_scored = sum(len(v) for v in scored.values())
    n_never = sum(1 for r in rows if r[3] < 0)
    assert n_never > n_scored                     # the new maps are never tested but never scored
    for kw in ({"fold_table": allsite},
               {"fold_table": allsite, "validation_table": phase1_table}):
        pf = validation_pseudo_folds(names, 10, **kw)
        assert int((pf >= 0).sum()) == n_scored
        for k in range(10):
            assert {names[i] for i in np.flatnonzero(pf == k)} == scored[k]
        assert not {names[i] for i in np.flatnonzero(pf >= 0)} & set(new)
    # on Phase 1's own table nothing changes: every fold -1 row is scored
    pf = validation_pseudo_folds(phase1, 10, fold_table=phase1_table)
    for k in range(10):
        assert {phase1[i] for i in np.flatnonzero(pf == k)} == scored[k]


def test_a5_held_out_count_is_the_scored_pseudo_fold(tiny_data, tmp_path):
    """Fold k's encoder loses exactly the scorer's pseudo-fold k; the new maps
    at fold -1 stay in every fold's encoder training set."""
    dirs = modality_dirs(tiny_data)
    canonical = list_images(dirs["disconnectomes"])
    names = [os.path.basename(p) for p in canonical]
    phase1, new = names[:8], names[8:]
    p1_rows = _rows(phase1, 3)
    rows = _allsite(p1_rows, new)
    allsite_csv = _write(rows, tmp_path / "fold_table_allsite.csv")
    phase1_csv = _write(p1_rows, tmp_path / "fold_table.csv")
    table, vtable = load_fold_table(allsite_csv), load_fold_table(phase1_csv)
    scored = _scored(p1_rows, 3)
    assert sum(len(v) for v in scored.values()) > 0
    for k in range(3):
        off = make_fold_dirs(str(tmp_path / "plain"), dirs, canonical, k, 3, fold_table=table)
        for root, kw in (("a5", {}), ("a5v", {"validation_table": vtable})):
            on = make_fold_dirs(str(tmp_path / root), dirs, canonical, k, 3, fold_table=table,
                                hold_out_validation=True, **kw)
            assert on["held_out"]["n"] == len(scored[k])                   # pinned to the scored set
            assert set(on["held_out"]["files"]) == scored[k]
            assert on["held_out"]["n_validation"] == sum(len(v) for v in scored.values())
            linked = set(os.listdir(on["dirs"]["disconnectomes"]))
            assert linked == set(os.listdir(off["dirs"]["disconnectomes"])) - scored[k]
            assert set(new) <= linked                                        # new maps always train
            man = json.load(open(tmp_path / root / f"fold{k}" / "manifest.json"))
            assert man["held_out"]["n"] == len(scored[k])
