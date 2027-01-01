"""Paper B, H2 in three parts (1 Jan 2027; BOARD 2, 05:56): each trial's own two true half coverages as a
representation, so that the merged scorer fits TabPFN-3.5 as S-learner and the fit to the true effects on them.

The same construction as Paper A's ceiling ``CEIL_truecov2_<split>_<k>`` (28 Dec; built on Myriad with core e8c3957),
written again where the scorings run, from the maps already there, so that no map or feature is copied between
machines. For every split and trial k (the core's DEFICIT_NAMES order, 1-based, as ``score --deficits k``), a folder
in the stored format (fold*.npz + meta.json), row-aligned with the base encoder's folder (same image listing, folds
and A5 record), whose latents are the trial's two half coverages (core ``label_images(..., coverage=True)``, columns
``<deficit>_cov_W0`` and ``<deficit>_cov_W1``). Coverages are fixed functions of each map, so the base encoder's A5
record holds for them trivially.

    python build_truecov2.py --base <base folds dir> --maps <dir with disconnectomes/> --atlas-dir <atlases> --out <root>
    python build_truecov2.py --hash-only <root>      # one line per folder: name, sha256 of its arrays

The hash covers, for folds 0-9 in order, the bytes of tr_idx, te_idx, Ztr and Zte, so the folders built here can be
compared with Paper A's on Myriad without copying either. Prints no image names or values.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

SPLITS = ("receptor", "genetics")


def folder_hash(folds_dir: str) -> str:
    h = hashlib.sha256()
    for k in range(10):
        f = np.load(os.path.join(folds_dir, f"fold{k}.npz"), allow_pickle=False)
        for key in ("tr_idx", "te_idx", "Ztr", "Zte"):
            a = np.ascontiguousarray(f[key])
            h.update(key.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode())
            h.update(a.tobytes())
    return h.hexdigest()


def hash_all(root: str) -> list:
    out = []
    for d in sorted(glob.glob(os.path.join(glob.escape(root), "CEIL_truecov2_*"))):
        name = os.path.basename(d)
        out.append((name, folder_hash(os.path.join(d, name, "seed0", "folds"))))
    return out


def write_rep(out_root: str, eid: str, base_folds: list, meta0: dict, Z: np.ndarray, desc: str) -> str:
    """One representation folder: base fold files with Ztr/Zte replaced by rows of Z (n x d, files order)."""
    root = os.path.join(out_root, eid, eid, "seed0", "folds")
    os.makedirs(root, exist_ok=True)
    Z = np.asarray(Z, dtype=np.float32)
    n, d = Z.shape
    for k, f0 in enumerate(base_folds):
        f = dict(f0)
        tr, te = f["tr_idx"], f["te_idx"]
        f.update(Ztr=Z[tr], Zte=Z[te], dim=np.int64(d), eid=np.str_(eid), label=np.str_(eid),
                 seed=np.int64(0), budget=np.str_("feature"))
        np.savez(os.path.join(root, f"fold{k}.npz"), **f)
    m = json.loads(json.dumps(meta0))
    m.update(eid=eid, label=eid, kind="feature", seed=0, budget="feature", dim=int(d),
             meta={"representation": desc, "built_by": "build_truecov2.py (Paper B, 1 Jan 2027)", "eid": eid})
    m["training"] = {"held_out": meta0["training"]["held_out"],
                     "note": "not an encoder: a fixed function of each map; the A5 record is the base encoder's, "
                             "which holds for this representation"}
    with open(os.path.join(root, "meta.json"), "w") as fh:
        json.dump(m, fh, indent=1)
    return root


def load_base(base: str):
    meta0 = json.load(open(os.path.join(base, "meta.json")))
    F = [dict(np.load(os.path.join(base, f"fold{k}.npz"), allow_pickle=False)) for k in range(10)]
    files = [str(x) for x in F[0]["files"]]
    if not all([str(x) for x in f["files"]] == files for f in F):
        raise SystemExit("the base folds do not share one image listing")
    if not all(int(F[k]["fold"]) == k for k in range(10)):
        raise SystemExit("the base folds are not folds 0-9 in order")
    if "held_out" not in meta0.get("training", {}):
        raise SystemExit("the base folder has no A5 record (meta.json training.held_out)")
    return meta0, F, files


def build(base: str, maps: str, atlas_dir: str, out_root: str, gr=None, splits=SPLITS) -> list:
    """Write the 16 folders of each split; returns [(name, sha256)]. ``gr``: the core's giles_replica (injectable
    for tests)."""
    if gr is None:
        from neurocausalpfn.prior import giles_replica as gr
    t0 = time.time()
    meta0, F, files = load_base(base)
    names = [os.path.basename(f) for f in files]
    paths = [os.path.join(maps, "disconnectomes", nm) for nm in names]
    missing = sum(not os.path.exists(p) for p in paths)
    if missing:
        raise SystemExit(f"{missing} of {len(paths)} disconnectome maps are missing")
    print(json.dumps(dict(n_images=len(names))), flush=True)
    out = []
    for sp in splits:
        lab = gr.label_images(paths, gr.load_atlas_pairs(atlas_dir, sp), coverage=True)
        if len(lab) != len(names):
            raise SystemExit(f"{sp}: {len(lab)} label rows for {len(names)} images")
        for k, dn in enumerate(gr.DEFICIT_NAMES, start=1):
            Z = np.column_stack([lab[f"{dn}_cov_W0"].to_numpy(dtype=float), lab[f"{dn}_cov_W1"].to_numpy(dtype=float)])
            if not np.isfinite(Z).all():
                raise SystemExit(f"{sp} {dn}: non-finite coverages")
            eid = f"CEIL_truecov2_{sp}_{k:02d}"
            root = write_rep(out_root, eid, F, meta0, Z,
                             f"trial {dn} ({sp}): its own two half coverages; score with --modality {sp} --deficits {k}")
            out.append((eid, folder_hash(root)))
        print(json.dumps(dict(split=sp, trials=len(gr.DEFICIT_NAMES), seconds=round(time.time() - t0))), flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", help="the base encoder's folds folder (fold0-9.npz + meta.json)")
    ap.add_argument("--maps", help="folder holding disconnectomes/")
    ap.add_argument("--atlas-dir")
    ap.add_argument("--out", help="root for the 32 folders")
    ap.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS),
                    help="build only these splits (two processes can build the two splits side by side)")
    ap.add_argument("--hash-only", metavar="ROOT", help="only print the hashes of the folders under ROOT")
    a = ap.parse_args(argv)
    if a.hash_only:
        rows, want = hash_all(a.hash_only), 32
    else:
        if not all([a.base, a.maps, a.atlas_dir, a.out]):
            ap.error("--base, --maps, --atlas-dir and --out are needed to build")
        rows, want = build(a.base, a.maps, a.atlas_dir, a.out, splits=a.splits), 16 * len(a.splits)
    if len(rows) != want:
        print(f"{len(rows)} folders, expected {want}", file=sys.stderr)
    for name, h in rows:
        print(f"{name}\t{h}")
    sys.exit(0 if len(rows) == want else 1)


if __name__ == "__main__":
    main()
