"""Fold definition and per-fold training directories.

The folds are exactly the replica's: ``KFold(10, shuffle=True, random_state=0)``
over the SORTED file listing of the task modality's directory (the same call
``scripts/run_giles_replica.py`` and ``scripts/train_giles_style_vae50.py`` make
in the main repository). The split is therefore fixed before any model is
fitted, as the paper's Methods require.

With a fold table (``--fold-table``: filename, group, rank, fold) the folds are
not recomputed: fold K tests the images whose ``fold`` is K, and every other
image trains (``-1`` = never tested) unless its group is tested in K. This is
the only way to get the stored Phase 1 folds on a machine whose files carry
other names (the KFold above depends on the sorted listing).

``--groups fold_table.csv`` does the same when the table has a ``fold`` column
(``fixed_folds``, restored from 6bf85f5: what Phase 1 and siena's scorer ran).
On fold_table.csv both give identical folds, because no group has images on
both sides; ``--fold-table`` also records the table's md5.

A fold's training directory is a folder of symlinks to the train-side files of
each modality. Every trainer of the main package takes its data root from its
config, so pointing that root at the symlink folder restricts training to the
fold's train side without touching the trainers.
"""
from __future__ import annotations

import glob
import json
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np

N_FOLDS = 10
FOLD_SEED = 0          # the replica's KFold random_state
MODALITIES = ("lesions", "disconnectomes")


def list_images(directory: str) -> List[str]:
    """The replica's listing: sorted ``*.nii*`` paths of one directory."""
    return sorted(glob.glob(os.path.join(glob.escape(directory), "*.nii*")))


def basenames(paths: Sequence[str]) -> List[str]:
    return [os.path.basename(p) for p in paths]


class GroupTable(dict):
    """``filename -> (group, rank)``; ``folds`` is ``filename -> fold`` when the
    CSV also carries a ``fold`` column (a fold table exported with
    ``ncpfold.export_hashed``: membership is then fixed by name, so a listing
    under other names, e.g. hashed ones on another machine, keeps the exact
    folds of the cluster; -1 marks an image that is never tested)."""
    folds: Optional[Dict[str, int]] = None


# GroupTable and fixed_folds are restored unchanged from 6bf85f5 (21 Oct,
# "Hashed cohort export with pinned folds"): the code Phase 1 and siena's
# scorer ran (siena 8c2203a). They never reached main, so on main
# ``--groups fold_table.csv`` silently recomputed the folds (9 Dec check).
def fixed_folds(names: Sequence[str], groups: GroupTable, n_folds: int = N_FOLDS,
                mode: str = "giles") -> List[Tuple[np.ndarray, np.ndarray]]:
    """Folds read from the table's ``fold`` column (test side = the images of
    fold k); the training side follows ``mode`` exactly as ``group_folds``:
    'giles' trains every other image, 'strict' keeps a later acquisition out
    of the fold that tests its group's earliest image."""
    if mode not in ("giles", "strict"):
        raise ValueError("mode must be 'giles' or 'strict'")
    fold_of = groups.folds or {}
    missing = [nm for nm in names if nm not in fold_of]
    if missing:
        raise KeyError(f"{len(missing)} files missing from the fold table")
    primary_fold, extras = {}, {}
    for i, nm in enumerate(names):
        g, rank = groups[nm]
        k = fold_of[nm]
        if (rank == 0) != (k >= 0):
            raise ValueError(f"fold table inconsistent at row {i}: rank {rank} with fold {k}")
        if k >= n_folds:
            raise ValueError(f"fold table has fold {k} but {n_folds} folds were requested")
        if k >= 0:
            primary_fold[i] = (g, k)
        else:
            extras.setdefault(g, []).append(i)
    tested_fold = {g: k for g, k in primary_fold.values()}
    folds = []
    for k in range(n_folds):
        te = [i for i, (_, kk) in primary_fold.items() if kk == k]
        if not te:
            raise ValueError(f"fold table has no test image for fold {k}")
        tr = [i for i, (_, kk) in primary_fold.items() if kk != k]
        for g, lst in extras.items():
            if mode == "giles" or tested_fold.get(g, -1) != k:
                tr += lst
        folds.append((np.array(sorted(tr)), np.array(sorted(te))))
    return folds


def all_folds(n: int, n_folds: int = N_FOLDS, names: Optional[Sequence[str]] = None,
              groups: Optional[Dict[str, Tuple[str, int]]] = None,
              mode: str = "giles",
              fold_table: Optional[Dict[str, Tuple[str, int, int]]] = None
              ) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Image-level folds (replica default) or, with a group table, the
    group-aware folds of ``neurocausalpfn.prior.giles_replica.group_folds``
    (only each group's earliest image is tested; ``mode`` places the later
    acquisitions: 'giles' = train in every fold, 'strict' = follow their
    group). One definition shared with the replica scorer."""
    from neurocausalpfn.prior.giles_replica import group_folds, image_folds, table_folds

    if fold_table is not None:
        if groups is not None:
            raise ValueError("a fold table and a group table are exclusive")
        if names is None or len(names) != n:
            raise ValueError("folds from a table need the file names of the listing")
        return table_folds(list(names), fold_table, n_folds=n_folds)
    if groups is None:
        return image_folds(n, n_folds, seed=FOLD_SEED)
    if names is None or len(names) != n:
        raise ValueError("group-aware folds need the file names of the listing")
    if getattr(groups, "folds", None) is not None:
        # a group table with a fold column pins the folds by name (6bf85f5)
        return fixed_folds(list(names), groups, n_folds=n_folds, mode=mode)
    return group_folds(list(names), groups, n_folds=n_folds, seed=FOLD_SEED, mode=mode)


def fold_indices(n: int, fold: int, n_folds: int = N_FOLDS, names=None, groups=None,
                 mode: str = "giles", fold_table=None) -> Tuple[np.ndarray, np.ndarray]:
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold {fold} out of range for {n_folds} folds")
    return all_folds(n, n_folds, names=names, groups=groups, mode=mode,
                     fold_table=fold_table)[fold]


def load_groups(path: Optional[str]) -> Optional["GroupTable"]:
    """``filename -> (group, rank)`` from a filename,group,rank CSV, or None.
    A ``fold`` column, when present, is kept as ``.folds`` (fixed membership;
    restored from 6bf85f5)."""
    if not path:
        return None
    import csv

    from neurocausalpfn.prior.giles_replica import load_group_table

    table = GroupTable(load_group_table(path))
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames and "fold" in reader.fieldnames:
            table.folds = {os.path.basename(r["filename"]): int(r["fold"]) for r in reader}
    return table


def load_fold_table(path: Optional[str]):
    """``filename -> (group, rank, fold)`` from a filename,group,rank,fold CSV, or None."""
    if not path:
        return None
    from neurocausalpfn.prior.giles_replica import load_fold_table as _load

    return _load(path)


def file_md5(path: str) -> str:
    import hashlib

    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Amendment A5 (Phase 1b): validation pseudo-fold k is kept out of fold k's
# encoder training set, so validation latents are out of sample.
# --------------------------------------------------------------------------- #
A5_RULE = ("validation pseudo-fold k (the images the validation scorer scores: never-tested "
           "later acquisitions, fold -1 and rank > 0; patient id sha1 mod n_folds = k, as the "
           "scorer's extras_folds) removed from fold k's encoder training set")


def validation_images(names: Sequence[str], groups=None, fold_table=None,
                      validation_table=None) -> np.ndarray:
    """True for the validation images, the ones the validation scorer scores.

    With ``validation_table`` (the fold table the scorer reads, e.g. Phase 1's
    ``fold_table.csv``): exactly its fold -1 rows. Otherwise, with a fold
    table: the rows with fold -1 AND rank > 0. In Phase 1's table every
    never-tested row is a later acquisition (rank > 0; ``fixed_folds``
    enforces it), so this is the scorer's set; a never-tested row at rank 0 is
    a map added to train in every fold (the all-site table's KCH and new UCLH
    maps), which the scorer never scores and A5 must not hold out. With a
    plain group table: a later acquisition or a member of a group without a
    rank-0 image (the scorer's ``extras_mask``)."""
    if validation_table is not None:
        return np.array([nm in validation_table and validation_table[nm][2] < 0 for nm in names],
                        dtype=bool)
    if fold_table is not None:
        return np.array([fold_table[nm][2] < 0 and fold_table[nm][1] > 0 for nm in names], dtype=bool)
    if groups is None:
        raise ValueError("the validation images need a group table or a fold table")
    fold_of = getattr(groups, "folds", None)
    if fold_of is not None:
        return np.array([fold_of.get(nm, 0) < 0 and groups[nm][1] > 0 for nm in names], dtype=bool)
    has_rank0: Dict[str, bool] = {}
    for nm in names:
        g, rank = groups.get(nm, (f"__solo__{nm}", 0))
        has_rank0[g] = has_rank0.get(g, False) or rank == 0
    return np.array([groups.get(nm, (f"__solo__{nm}", 0))[1] > 0
                     or not has_rank0[groups.get(nm, (f"__solo__{nm}", 0))[0]] for nm in names], dtype=bool)


def validation_pseudo_folds(names: Sequence[str], n_folds: int = N_FOLDS, groups=None,
                            fold_table=None, validation_table=None) -> np.ndarray:
    """Pseudo-fold of every image (-1 = not a validation image). Pseudo-fold
    k holds the validation images whose patient (group) id hashes to k, the
    rule of the validation scorer (``extras_folds``: sha1 of the group id, mod
    the number of folds), so a patient's images share one pseudo-fold."""
    import hashlib

    mask = validation_images(names, groups=groups, fold_table=fold_table,
                             validation_table=validation_table)
    table = (validation_table if validation_table is not None
             else fold_table if fold_table is not None else groups)

    def unit(nm):
        return str(table[nm][0]) if table is not None and nm in table else nm

    out = np.full(len(names), -1, dtype=int)
    for i in np.flatnonzero(mask):
        out[i] = int(hashlib.sha1(unit(names[i]).encode()).hexdigest(), 16) % n_folds
    return out


def held_out_record(names: Sequence[str], held_idx: Sequence[int], fold: int,
                    n_validation: Optional[int] = None, validation_source: Optional[str] = None) -> Dict:
    """What every checkpoint's provenance keeps about the A5 hold-out."""
    import hashlib

    files = sorted(names[i] for i in held_idx)
    return {"amendment": "A5", "rule": A5_RULE, "fold": int(fold), "n": len(files),
            "n_validation": n_validation, "validation_source": validation_source,
            "files_sha1": hashlib.sha1("\n".join(files).encode()).hexdigest(), "files": files}


def modality_dirs(data_dir: str) -> Dict[str, str]:
    """``{"lesions": <dir>, "disconnectomes": <dir>}`` under a tier folder such
    as ``data/Full data``."""
    out = {}
    for kind in MODALITIES:
        d = os.path.join(data_dir, kind)
        if not os.path.isdir(d):
            raise FileNotFoundError(f"missing modality folder {d}")
        out[kind] = d
    return out


def task_dir(dirs: Dict[str, str], task: str) -> str:
    """The replica's ``--images-dir`` for a task ('disconnectome' or 'lesion')."""
    return dirs["disconnectomes" if task.startswith("disc") else "lesions"]


def _relink(dst: str, src_by_name: Dict[str, str], names: Sequence[str]) -> None:
    """Make ``dst`` hold exactly the symlinks ``names`` -> sources. Tolerant to
    concurrent callers (several array jobs build the same fold at once): a
    link another process just created or removed is not an error."""
    os.makedirs(dst, exist_ok=True)
    wanted = set(names)
    for existing in os.listdir(dst):
        if existing not in wanted:
            try:
                os.remove(os.path.join(dst, existing))
            except FileNotFoundError:
                pass
    for name in names:
        link = os.path.join(dst, name)
        target = os.path.abspath(src_by_name[name])
        for _attempt in range(3):
            try:
                if os.path.islink(link):
                    if os.readlink(link) == target:
                        break
                    os.remove(link)
                elif os.path.exists(link):
                    os.remove(link)
                os.symlink(target, link)
                break
            except FileExistsError:
                continue                      # created by a concurrent job; re-check
            except FileNotFoundError:
                continue                      # removed by a concurrent job; re-create
        else:
            raise RuntimeError(f"could not create symlink {link}")


def make_fold_dirs(fold_root: str, dirs: Dict[str, str], canonical: Sequence[str],
                   fold: int, n_folds: int = N_FOLDS, groups=None,
                   mode: str = "giles", fold_table=None,
                   fold_table_md5: Optional[str] = None,
                   hold_out_validation: bool = False, validation_table=None,
                   validation_table_md5: Optional[str] = None) -> Dict[str, object]:
    """Create (idempotently) ``fold_root/fold{K}/{lesions,disconnectomes}`` with
    symlinks to the train-side files of fold K, for both modalities.

    ``canonical`` is the task modality's sorted listing; the train side is
    chosen by basename, so both modality folders hold the same ids. A file of
    the canonical listing missing from the other modality is an error: the
    paired trainers would silently drop it.
    """
    names = basenames(canonical)
    if len(set(names)) != len(names):
        raise ValueError("duplicate basenames in the canonical listing")
    tr_idx, te_idx = fold_indices(len(names), fold, n_folds, names=names, groups=groups, mode=mode,
                                  fold_table=fold_table)
    train_names = [names[i] for i in tr_idx]
    held_out = None
    if hold_out_validation:
        # amendment A5: the encoder of fold K does not train on pseudo-fold K;
        # the stored fold (tr_idx/te_idx, what the scorer uses) is unchanged
        pseudo = validation_pseudo_folds(names, n_folds, groups=groups, fold_table=fold_table,
                                         validation_table=validation_table)
        if validation_table is not None:
            listed = set(names)
            unseen = [nm for nm, row in validation_table.items() if row[2] < 0 and nm not in listed]
            if unseen:
                raise ValueError(f"{len(unseen)} validation images of the validation table are not "
                                 "in the image listing")
        held = [int(i) for i in tr_idx if pseudo[i] == fold]
        absent = [int(i) for i in np.flatnonzero(pseudo == fold) if int(i) not in set(tr_idx.tolist())]
        if absent:
            raise ValueError(f"{len(absent)} images of pseudo-fold {fold} are not on fold {fold}'s training side")
        held_set = set(held)
        train_names = [names[i] for i in tr_idx if int(i) not in held_set]
        source = (f"validation table (md5 {validation_table_md5})" if validation_table is not None
                  else "fold -1 and rank > 0 of the fold table" if (fold_table is not None
                       or getattr(groups, "folds", None) is not None)
                  else "group table (rank > 0 or no rank-0 image)")
        held_out = held_out_record(names, held, fold, n_validation=int((pseudo >= 0).sum()),
                                   validation_source=source)

    made = {}
    for kind, src in dirs.items():
        src_by_name = {os.path.basename(p): p for p in list_images(src)}
        missing = [n for n in train_names if n not in src_by_name]
        if missing:
            raise FileNotFoundError(f"{len(missing)} canonical files missing from {src}, "
                                    f"e.g. {missing[:3]}")
        dst = os.path.join(fold_root, f"fold{fold}", kind)
        _relink(dst, src_by_name, train_names)
        made[kind] = dst

    manifest = {"fold": fold, "n_folds": n_folds, "n": len(names),
                "n_train": int(len(tr_idx)), "n_test": int(len(te_idx)),
                "te_idx": [int(i) for i in te_idx], "kfold_seed": FOLD_SEED,
                "grouped": groups is not None or fold_table is not None,
                "group_mode": mode if groups is not None else None,
                "fold_source": fold_source(groups, fold_table),
                "fold_table_md5": fold_table_md5,
                "encoder_train": len(train_names),
                "held_out": ({k: v for k, v in held_out.items() if k != "files"}
                             if held_out is not None else None)}
    with open(os.path.join(fold_root, f"fold{fold}", "manifest.json"), "w") as f:
        json.dump(manifest, f)
    return {"dirs": made, "tr_idx": tr_idx, "te_idx": te_idx, "files": names,
            "held_out": held_out, "encoder_train_names": train_names}


def fold_source(groups=None, fold_table=None) -> str:
    """How the folds were made: 'table' (read from the fold table), 'groups'
    (group-aware KFold) or 'kfold' (image-level KFold)."""
    if fold_table is not None:
        return "table"
    return "groups" if groups is not None else "kfold"


def align_to_canonical(Z: np.ndarray, names: Sequence[str], canonical_names: Sequence[str]) -> np.ndarray:
    """Reorder rows of ``Z`` (one per ``names``) into the canonical order. Every
    canonical file must be present exactly once."""
    index = {n: i for i, n in enumerate(canonical_names)}
    out = np.full((len(canonical_names), Z.shape[1]), np.nan, dtype=np.float32)
    seen = np.zeros(len(canonical_names), dtype=bool)
    for z, n in zip(Z, names):
        i = index.get(n)
        if i is None:
            raise KeyError(f"encoded file {n} is not in the canonical listing")
        out[i] = z
        seen[i] = True
    if not seen.all():
        missing = [canonical_names[i] for i in np.flatnonzero(~seen)[:3]]
        raise ValueError(f"{int((~seen).sum())} canonical files were not encoded, e.g. {missing}")
    return out
