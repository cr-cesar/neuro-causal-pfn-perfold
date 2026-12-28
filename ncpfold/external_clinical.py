"""The clinical baseline on the external read (Paper A, 28 Dec 2026): the
external part of the clinical comparison (Board, 21 Dec, rev 8150: "fitted ...
on the external read trained on UCLH and KCH; applied to the SOOP patients who
have all three variables"; registration Section 3: NIHSS and the clinical
baseline use SOOP and ISLES-24).

    python -m ncpfold.external_clinical --reps <out>/E13a/E13a/seed<S>/folds \\
        --latents-from <the external read's --out for this encoder-seed> \\
        --pool external_pool.tsv --data-dir "Full data" --atlas-dir data/atlases \\
        --fold-table fold_table_allsite.csv --labels-cache <dir> \\
        --clinical clinical_allsite_d08.csv \\
        --ext-clinical soop=<manifest.tsv> --ext-clinical isles24=<manifest.tsv> \\
        --ext-clinical isles22=<manifest.tsv> --learner one --out <dir>

One encoder-seed and one learner per call; CPU only (nothing is encoded).

- The trial of fold k is the external read's (``external.score_pool``): the
  stored training side of the UCLH test read's fold k with its stored latents,
  the same seeded allocation and outcomes; the evaluation side is every scored
  external map, with the latents fold k's encoder gave it in the external read
  (``--latents-from``, checked against the pool).
- On that trial the clinical baseline of the validation read is fitted
  (``neurocausalpfn.prior.clinical_baseline.evaluate_clinical_baseline``):
  the patients with an NIHSS are kept on both sides, and the same learner is
  fitted three times on them: latents alone, NIHSS, age and sex alone, and
  both. A missing age or sex is passed as missing (TabPFN-3.5 takes missing
  values), as on validation.
- Clinical values: the training side's from ``--clinical`` (the table the
  validation read used, keyed by file name); the external maps' from each
  source's manifest (``--ext-clinical source=manifest.tsv``, the files the
  pool was built from: columns case, nihss, age, sex), matched by source and
  case number. Ages follow the pool's rule (SOOP "89+" is 89; ISLES 2022
  "088Y" is 88).
- Sets: from the per-patient predictions, for every set of the pool
  (``in_<set>``), pooled and by source, per split, network and feature set:
  the mean over folds of the fold's effect error on the set's kept patients,
  as ``external.set_table`` does for the encoders. ISLES 2022 has no NIHSS,
  so it keeps no patient.

Outputs in ``--out``: ``ext_clinical_results.csv`` (one row per split,
network, fold and feature set over every kept external patient),
``ext_clinical_sets.csv`` (the sets) and ``ext_clinical_record.json`` (counts
and input digests). Only counts are printed; no image name, no clinical value.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Dict, Optional, Sequence

import numpy as np

from .external import (SPLITS, labels_cached, pool_digest, pool_sets, read_pool, stage,
                       stored_external_latents, stored_folds)

LEARNER_NAMES = {"one": "S", "two": "T", "dr": "DR"}


def ext_clinical_values(pool, manifests: Dict[str, str]) -> np.ndarray:
    """``[n, 3]`` (nihss, age, sex; nan = missing) for the pool's scored maps,
    in the pool's order, from each source's manifest, matched by source and
    case number. A source without a manifest, or a case its manifest lacks,
    is missing on all three."""
    from neurocausalpfn.prior import clinical_baseline as cb

    from .external_pool import _float, _read_tsv, case_number, parse_age

    by = {}
    for src, path in manifests.items():
        for r in _read_tsv(path):
            key = (src, case_number(r["case"]))
            if key in by:
                sys.exit(f"--ext-clinical {src}: a case is listed twice")
            by[key] = (_float(r.get("nihss", "")), parse_age(r.get("age", "")), cb._sex(r.get("sex", "")))
    nan3 = (float("nan"),) * 3
    scored = pool[pool["scored"] == 1]
    return np.array([by.get((str(s), int(c)), nan3) for s, c in zip(scored["source"], scored["case"])],
                    dtype=float).reshape(-1, 3)


def clinical_set_table(preds, pool, metric: str = "pehe_paper"):
    """One row per (set, source, split, deficit, feature set): kept patients,
    folds and the effect error, the mean over folds of the fold's value on the
    set's kept patients (``external.set_table``'s rule)."""
    import pandas as pd

    from neurocausalpfn.prior import giles_replica as gr

    sources = ["pooled"] + sorted(pool["source"].unique())
    rows = []
    for sname in pool_sets(pool):
        members = pool[(pool[f"in_{sname}"] == 1) & (pool["scored"] == 1)]
        for src in sources:
            keep = set(members["name"] if src == "pooled" else members.loc[members["source"] == src, "name"])
            Q = preds[preds["filename"].isin(keep)]
            for (split, deficit, which), g in Q.groupby(["split", "deficit", "features"], sort=False):
                per_fold = [float(gr.score_predictions(c["p1"].to_numpy(float), c["p0"].to_numpy(float),
                                                       c["y_true"].to_numpy(float))[metric])
                            for _f, c in g.groupby("fold")]
                rows.append({"set": sname, "source": src, "split": split, "deficit": deficit,
                             "features": which, "n_patients": int(g["filename"].nunique()),
                             "n_set": len(keep), "n_folds": len(per_fold), metric: float(np.mean(per_fold))})
    return pd.DataFrame(rows)


def run(rep_dir: str, latents_from: str, pool_tsv: str, data_dir: str, atlas_dir: str,
        fold_table_csv: str, labels_cache: str, clinical_csv: str, ext_manifests: Dict[str, str],
        out: str, learner: str = "one", modalities: Sequence[str] = SPLITS,
        classifier: str = "tabpfn", dr_folds: int = 5, dr_seed: int = 0, scenario_name: str = "ideal",
        deficits: Optional[Sequence[int]] = None, register: bool = True,
        allow_missing: Optional[bool] = None) -> Dict:
    import pandas as pd

    from neurocausalpfn.prior import clinical_baseline as cb
    from neurocausalpfn.prior import giles_replica as gr

    from .folds import file_md5, list_images, load_fold_table, modality_dirs, task_dir
    from .score import rep_meta

    if learner not in cb.LEARNERS:
        sys.exit(f"--learner must be one of {cb.LEARNERS}")
    if "collect_preds" not in cb.evaluate_clinical_baseline.__code__.co_varnames:
        sys.exit("the installed neurocausalpfn's clinical baseline cannot collect predictions "
                 "(needs the 28 Dec change); update it first")
    if os.path.realpath(latents_from) == os.path.realpath(out):
        sys.exit("--out must be another folder than --latents-from: that read's files are only read")
    dr = learner == "dr"
    if register and classifier not in gr.BUILTIN_CLASSIFIERS and (
            classifier not in gr.CLASSIFIERS or (dr and classifier not in gr.REGRESSORS)):
        from neurocausalpfn.pfn.panel import register_panel
        register_panel([classifier], warm_up=True, regressors=dr)
    if dr and classifier not in gr.REGRESSORS:
        sys.exit(f"--learner dr needs a regressor for {classifier!r}: use --classifier tabpfn")

    meta = rep_meta(rep_dir)
    n_folds = int(meta.get("n_folds", 10))
    os.makedirs(out, exist_ok=True)
    pool = read_pool(pool_tsv)
    scored = pool[pool["scored"] == 1].reset_index(drop=True)
    digest = pool_digest(pool)
    ext_root = stage(os.path.join(out, "stage", "external"), dict(zip(scored["name"], scored["disco"])))
    ext_names = list(scored["name"])
    ext_files = [os.path.join(ext_root, n) for n in ext_names]
    dev_files = list_images(task_dir(modality_dirs(data_dir), meta.get("task", "disconnectome")))
    dev_names = [os.path.basename(f) for f in dev_files]
    fold_table = load_fold_table(fold_table_csv)
    table_md5 = file_md5(fold_table_csv)
    folds = stored_folds(rep_dir, meta, dev_files, fold_table, table_md5)
    if len(folds) != n_folds:
        sys.exit(f"{rep_dir}: {len(folds)} folds, meta says {n_folds}")
    Zext, lat_sha = stored_external_latents(latents_from, n_folds, digest, ext_names)

    C_dev = cb.load_clinical_table(clinical_csv, dev_names)
    C_ext = ext_clinical_values(pool, ext_manifests)
    clinical = np.vstack([C_dev, C_ext])
    require = ("nihss",)                               # the validation read's rule (12 Dec)
    if allow_missing is None:
        allow_missing = classifier in cb.NAN_NATIVE
    kept_ext = cb.keep_mask(C_ext, require)
    counts = {"n_dev": len(dev_files), "n_dev_with_nihss": int(cb.keep_mask(C_dev, require).sum()),
              "n_ext_scored": len(ext_names), "n_ext_with_nihss": int(kept_ext.sum()),
              "ext_with_nihss_by_source": {s: int(kept_ext[(scored["source"] == s).to_numpy()].sum())
                                           for s in sorted(scored["source"].unique())},
              "ext_with_nihss_missing_age": int((kept_ext & ~np.isfinite(C_ext[:, 1])).sum()),
              "ext_with_nihss_missing_sex": int((kept_ext & ~np.isfinite(C_ext[:, 2])).sum())}
    print("clinical: " + ", ".join(f"{k} {v}" for k, v in counts.items()), flush=True)

    n_dev, n_ext = len(dev_files), len(ext_names)
    ext_rows = np.arange(n_dev, n_dev + n_ext)
    by_key = {hashlib.sha1(np.asarray(tr, dtype=np.int64).tobytes()).hexdigest(): (k, Ztr, Zext[k])
              for k, (tr, _te, Ztr) in enumerate(folds)}
    if len(by_key) != len(folds):
        sys.exit("two folds share a training side")

    def lookup(tr_idx, te_idx):
        hit = by_key.get(hashlib.sha1(np.asarray(tr_idx, dtype=np.int64).tobytes()).hexdigest())
        if hit is None or not np.array_equal(te_idx, ext_rows):
            sys.exit("requested split is not an external fold")
        return hit[1], hit[2]

    ext_folds = [(tr, ext_rows) for tr, _te, _Z in folds]
    scenario = dict(gr.HEADLINE_SCENARIOS[scenario_name])
    results, preds = [], []
    for modality in modalities:
        pairs = gr.load_atlas_pairs(atlas_dir, modality)
        labels = pd.concat([labels_cached(dev_files, pairs, modality, labels_cache, "dev"),
                            labels_cached(ext_files, pairs, modality, labels_cache, "ext")], ignore_index=True)
        print(f"{modality}: clinical baseline on {n_ext} external maps, {n_folds} folds, "
              f"learner {LEARNER_NAMES[learner]} ...", flush=True)
        got = []
        res = cb.evaluate_clinical_baseline(lookup, clinical, labels, pairs, scenario, ext_folds,
                                            deficits=deficits, classifier=classifier, learner=learner,
                                            require=require, drop=(), allow_missing=allow_missing,
                                            collect_preds=got,
                                            **({"dr_folds": dr_folds, "dr_seed": dr_seed} if dr else {}))
        res.insert(0, "split", modality)
        results.append(res)
        P = pd.DataFrame(got)
        P.insert(0, "split", modality)
        preds.append(P)
        print(f"{modality}: {len(res)} result rows", flush=True)
    res = pd.concat(results, ignore_index=True)
    res.insert(0, "representation", f"{meta['eid']}|{meta['label']}|seed{meta['seed']}|external")
    res.insert(1, "analysis", "secondary: clinical baseline (external)")
    P = pd.concat(preds, ignore_index=True)
    table = clinical_set_table(P, pool)
    table.insert(0, "encoder", meta["eid"])
    table.insert(1, "seed", int(meta["seed"]))
    table.insert(2, "learner", learner)
    res.to_csv(os.path.join(out, "ext_clinical_results.csv"), index=False)
    table.to_csv(os.path.join(out, "ext_clinical_sets.csv"), index=False)
    record = {"eid": meta["eid"], "label": meta["label"], "seed": int(meta["seed"]), "learner": learner,
              "classifier": classifier, "pool_sha1": digest, "fold_table_md5": table_md5,
              "clinical_md5": file_md5(clinical_csv),
              "ext_clinical_md5": {s: file_md5(p) for s, p in ext_manifests.items()},
              "latents_from_sha256": lat_sha, "require": list(require), "counts": counts,
              "dr_folds": int(dr_folds) if dr else None, "dr_seed": int(dr_seed) if dr else None}
    with open(os.path.join(out, "ext_clinical_record.json"), "w") as f:
        json.dump(record, f, indent=1, default=str)
    main = table[(table["set"] == pool_sets(pool)[0]) & (table["source"] == "pooled")]
    if not main.empty:
        m = main.groupby("features")["pehe_paper"].mean()
        print("first set pooled, mean effect error: " + ", ".join(f"{w} {m[w]:.4f}" for w in m.index), flush=True)
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", required=True, help="the encoder-seed's folds/ folder (fold*.npz + meta.json)")
    ap.add_argument("--latents-from", required=True,
                    help="the external read's --out for this encoder-seed (its latents/ are read, checked)")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--atlas-dir", required=True)
    ap.add_argument("--fold-table", required=True)
    ap.add_argument("--labels-cache", required=True)
    ap.add_argument("--clinical", required=True, help="the training side's clinical table (nihss, age, sex)")
    ap.add_argument("--ext-clinical", action="append", default=[],
                    help="source=manifest.tsv (columns case, nihss, age, sex); repeat per source")
    ap.add_argument("--learner", default="one", choices=["one", "two", "dr"])
    ap.add_argument("--modality", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    ap.add_argument("--classifier", default="tabpfn")
    ap.add_argument("--dr-folds", type=int, default=5)
    ap.add_argument("--dr-seed", type=int, default=0)
    ap.add_argument("--deficits", type=int, nargs="*", default=None,
                    help="dry runs only: these networks (1..16) instead of all 16")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    manifests = {}
    for s in a.ext_clinical:
        name, sep, path = s.partition("=")
        if not sep or not path:
            ap.error(f"--ext-clinical {s!r}: write source=manifest.tsv")
        manifests[name.strip().lower()] = path
    run(a.reps, a.latents_from, a.pool, a.data_dir, a.atlas_dir, a.fold_table, a.labels_cache, a.clinical,
        manifests, a.out, learner=a.learner, modalities=a.modality, classifier=a.classifier,
        dr_folds=a.dr_folds, dr_seed=a.dr_seed, deficits=a.deficits)


if __name__ == "__main__":
    main()
