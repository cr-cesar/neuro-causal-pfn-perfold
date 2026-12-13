"""Clinical baseline on the 32 virtual trials (secondary analysis, 11 Dec 2026).

    python -m ncpfold.clinical_baseline --rep outputs_perfold/V1/V1/seed0/folds \\
        --data-dir "data/Full data" --atlas-dir data/atlases --clinical <clinical.csv> \\
        --fold-table <fold_table.csv> --test-singles --out-root outputs_perfold

Secondary, not decisive. On one representation (V1's per-fold latents), in
each of the 32 trials (16 networks x the receptor and genetics splits), the
patients with NIHSS recorded are kept (rule of 12 Dec 2026: NIHSS required;
a missing age or sex is passed as missing, since TabPFN-3.5 takes missing
values; see ``neurocausalpfn.prior.clinical_baseline``), and the fixed
estimator of the primary scoring (TabPFN as an S-learner: classifier
``tabpfn``, one-model learner, the panel's settings) is fitted three times on
that same subset: latents alone, clinical variables alone, latents plus
clinical variables. The trial, folds and evaluation set are the primary
scoring's (``score.unit_folds``: same fold source checks, same
``--test-singles`` rule); see ``neurocausalpfn.prior.clinical_baseline`` for
how the subset is cut from the trial.

Inputs: the representation folder, the image and atlas folders, the clinical
table (an argument, never stored in the repository: CSV with nihss, age, sex
and a ``filename`` or ``id`` key column) and the same fold source the encoder
was trained with. ``--clinical-source soop`` is the hook for the SOOP cohort
(same three fits; its loader is not written yet).

Outputs under ``<out-root>/secondary/clinical_baseline/<eid>/<label>/seed<S>/``:

- ``clinical_results.csv``: one row per (split, network, fold, feature set),
  counts and every PEHE column;
- ``clinical_trials.csv``: one row per trial: patients enrolled on the
  evaluation side, kept, dropped, and kept with age or sex missing; the mean training
  count per fold, overall and per arm; PEHE (paper scale) of the three fits;
- ``clinical_paired.csv``: the primary scoring's paired interval
  (``neurocausalpfn.eval.paired``) for latents vs clinical, latents+clinical
  vs latents and latents+clinical vs clinical, over the 32 trials and over the
  16 split means.

Cost: 3 estimator fits per trial and fold (960 for 32 trials x 10 folds), on
one representation only.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Optional, Sequence

from neurocausalpfn.prior import clinical_baseline as cb
from neurocausalpfn.prior import giles_replica as gr

from .folds import file_md5, list_images, load_fold_table, load_groups, modality_dirs, task_dir
from .score import cached_labels, fold_lookup, rep_meta, unit_folds


def run(rep_dir: str, data_dir: str, atlas_dir: str, clinical_path: str, out_root: str,
        clinical_source: str = "table", modalities: Sequence[str] = ("receptor", "genetics"),
        scenario_name: str = "ideal", deficits=None, groups_csv: Optional[str] = None,
        fold_table_csv: Optional[str] = None, test_singles: bool = False,
        classifier: str = "tabpfn", learner: str = "one", register: bool = True,
        require: Optional[Sequence[str]] = None, drop: Optional[Sequence[str]] = None,
        allow_missing: Optional[bool] = None):
    """``require`` / ``drop`` None: the rule is chosen from the counts alone
    (``cb.choose_rule``): NIHSS only when the estimator takes missing values,
    otherwise César's 5 % / 20 % fallback."""
    import pandas as pd

    if groups_csv and fold_table_csv:
        sys.exit("--groups and --fold-table are exclusive: the table already fixes the folds")
    if clinical_source not in cb.CLINICAL_SOURCES:
        sys.exit(f"unknown clinical source {clinical_source!r}; choose from {sorted(cb.CLINICAL_SOURCES)}")
    if register and classifier not in gr.BUILTIN_CLASSIFIERS and classifier not in gr.CLASSIFIERS:
        from neurocausalpfn.pfn.panel import register_panel
        register_panel([classifier], warm_up=True)

    meta = rep_meta(rep_dir)
    task = meta.get("task", "disconnectome")
    images_dir = task_dir(modality_dirs(data_dir), task)
    files = list_images(images_dir)
    if not files:
        sys.exit(f"no images under {images_dir}")
    names = [os.path.basename(f) for f in files]
    clinical = cb.CLINICAL_SOURCES[clinical_source](clinical_path, names)
    counts = cb.option_counts(clinical)
    print(f"clinical, of {len(files)} images: " + ", ".join(f"{k} {v}" for k, v in counts.items()),
          flush=True)
    if allow_missing is None:
        allow_missing = classifier in cb.NAN_NATIVE
    if require is None:
        require, auto_drop, reason = cb.choose_rule(counts, nan_native=allow_missing)
        drop = auto_drop if drop is None else drop
        print(f"keep rule: require {'+'.join(require)}; drop {'+'.join(drop) or 'nothing'} ({reason})",
              flush=True)
    drop = tuple(drop or ())

    groups = load_groups(groups_csv)
    fold_table = load_fold_table(fold_table_csv)
    table_md5 = file_md5(fold_table_csv) if fold_table_csv else None
    group_of = groups if fold_table is None else {k: (g, r) for k, (g, r, _f) in fold_table.items()}
    lookup = fold_lookup(rep_dir, len(files))
    folds, protocol = unit_folds(meta, rep_dir, files, groups, fold_table, table_md5,
                                 test_singles, group_of)
    scenario = dict(gr.HEADLINE_SCENARIOS[scenario_name])

    results, trials = [], []
    for modality in modalities:
        pairs = gr.load_atlas_pairs(atlas_dir, modality)
        labels = cached_labels(files, pairs, images_dir, modality, os.path.join(out_root, "labels"))
        print(f"clinical baseline: {meta['eid']}|{meta['label']}|seed{meta['seed']} "
              f"({modality}, {scenario_name}, {protocol}) ...", flush=True)
        res = cb.evaluate_clinical_baseline(lookup, clinical, labels, pairs, scenario, folds,
                                            deficits=deficits, classifier=classifier, learner=learner,
                                            require=require, drop=drop, allow_missing=allow_missing)
        res.insert(0, "split", modality)
        results.append(res)
        trials.append(cb.per_trial(res, modality))
    res = pd.concat(results, ignore_index=True)
    tri = pd.concat(trials, ignore_index=True)
    for df in (res, tri):
        df.insert(0, "representation", f"{meta['eid']}|{meta['label']}|seed{meta['seed']}|{protocol}")
        df.insert(1, "analysis", "secondary: clinical baseline")
    paired = cb.paired_comparisons(tri)
    paired.insert(0, "analysis", "secondary: clinical baseline")

    out_dir = os.path.join(out_root, "secondary", "clinical_baseline", str(meta["eid"]),
                           str(meta["label"]).replace("/", "_"), f"seed{meta['seed']}",
                           protocol)
    os.makedirs(out_dir, exist_ok=True)
    res.to_csv(os.path.join(out_dir, "clinical_results.csv"), index=False)
    tri.to_csv(os.path.join(out_dir, "clinical_trials.csv"), index=False)
    paired.to_csv(os.path.join(out_dir, "clinical_paired.csv"), index=False)
    print(f"  {len(tri)} trials -> {out_dir}")
    return res, tri, paired


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rep", required=True, help="V1's representation folder (fold*.npz + meta.json)")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--atlas-dir", required=True, help="dir containing 2mm_parcellations/")
    ap.add_argument("--clinical", required=True,
                    help="clinical CSV: nihss, age, sex and a filename or id column (never committed)")
    ap.add_argument("--clinical-source", default="table", choices=sorted(cb.CLINICAL_SOURCES),
                    help="'table' (the CSV above) or 'soop' (hook, not implemented yet)")
    ap.add_argument("--modalities", nargs="+", default=["receptor", "genetics"],
                    choices=["receptor", "genetics"])
    ap.add_argument("--scenario", default="ideal", choices=sorted(gr.HEADLINE_SCENARIOS))
    ap.add_argument("--deficits", type=int, nargs="*", default=None)
    ap.add_argument("--groups", default=None)
    ap.add_argument("--fold-table", default=None)
    ap.add_argument("--test-singles", action="store_true")
    ap.add_argument("--classifier", default="tabpfn",
                    help="the primary scoring's fixed estimator (default tabpfn)")
    ap.add_argument("--learner", default="one", choices=["one", "two"],
                    help="one = S-learner (primary), two = T-learner")
    ap.add_argument("--require", nargs="+", default=None, choices=list(cb.CLINICAL_COLUMNS),
                    help="variables a patient must have (must include nihss); default: chosen "
                         "from the counts (nihss only with TabPFN-3.5)")
    ap.add_argument("--drop", nargs="*", default=None, choices=["age", "sex"],
                    help="clinical variables left out of the features")
    ap.add_argument("--out-root", default="outputs_perfold")
    args = ap.parse_args(argv)
    run(args.rep, args.data_dir, args.atlas_dir, args.clinical, args.out_root,
        clinical_source=args.clinical_source, modalities=args.modalities,
        scenario_name=args.scenario, deficits=args.deficits, groups_csv=args.groups,
        fold_table_csv=args.fold_table, test_singles=args.test_singles,
        classifier=args.classifier, learner=args.learner, require=args.require, drop=args.drop)


if __name__ == "__main__":
    main()
