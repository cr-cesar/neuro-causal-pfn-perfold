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
    return group_folds(list(names), groups, n_folds=n_folds, seed=FOLD_SEED, mode=mode)


def fold_indices(n: int, fold: int, n_folds: int = N_FOLDS, names=None, groups=None,
                 mode: str = "giles", fold_table=None) -> Tuple[np.ndarray, np.ndarray]:
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold {fold} out of range for {n_folds} folds")
    return all_folds(n, n_folds, names=names, groups=groups, mode=mode,
                     fold_table=fold_table)[fold]


def load_groups(path: Optional[str]):
    """``filename -> (group, rank)`` from a filename,group,rank CSV, or None."""
    if not path:
        return None
    from neurocausalpfn.prior.giles_replica import load_group_table

    return load_group_table(path)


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
                   fold_table_md5: Optional[str] = None) -> Dict[str, object]:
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
                "fold_table_md5": fold_table_md5}
    with open(os.path.join(fold_root, f"fold{fold}", "manifest.json"), "w") as f:
        json.dump(manifest, f)
    return {"dirs": made, "tr_idx": tr_idx, "te_idx": te_idx, "files": names}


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
