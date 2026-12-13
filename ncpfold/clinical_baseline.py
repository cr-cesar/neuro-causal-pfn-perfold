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

Evaluation set (César, 13 Dec 2026). ``--score-on validation`` scores the
three fits on the validation images (the fold -1 rows of
``--validation-table``, 1,291 in Phase 1's table) and never touches the
test folds: in fold k the evaluation side is validation pseudo-fold k (the
images amendment A5 kept out of fold k's encoder), the training side is
fold k's stored training side without them, and fold k's test images are
used on neither side. The run stops unless the representation was trained
with A5 on the same validation set. ``--score-on test`` (the default) keeps
the primary scoring's test folds; the decisive block alone uses them.

Counts by site (César, 12 Dec 23:38). ``clinical_trials.csv`` also gives,
per trial and per site (UCLH, KCH; ``site_of``), the enrolled patients on
the evaluation side, those kept, those kept with age or sex missing, and the
mean kept training count per fold. Each site pair adds up to the overall
column, which the run checks.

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

from .folds import (file_md5, list_images, load_fold_table, load_groups, modality_dirs, task_dir,
                    validation_pseudo_folds)
from .score import cached_labels, fold_lookup, rep_meta, unit_folds

SITES = ("UCLH", "KCH")
SCORE_ON = ("test", "validation")


def site_of(name: str) -> str:
    """The site of a map from its file name: the KCH maps are the BIDS-named
    ones (``sub-...``); every other map is UCLH."""
    return "KCH" if os.path.basename(str(name)).startswith("sub-") else "UCLH"


def validation_folds(rep_dir: str, names: Sequence[str], validation_table, n_validation: int,
                     meta: dict):
    """Folds and latent lookup for scoring on the validation images.

    Fold k: evaluation side = validation pseudo-fold k, training side = the
    stored fold k's training side without pseudo-fold k; fold k's test images
    are on neither side. Every latent comes from the stored ``Ztr`` of fold k,
    computed by an encoder that, under amendment A5, never trained on
    pseudo-fold k. Stops if the validation count is not ``n_validation``, if
    a pseudo-fold is not inside its fold's training side, or if the folder's
    A5 record (``meta.json``: ``training.held_out``) is absent or does not
    match the pseudo-fold computed now."""
    import glob
    import hashlib

    import numpy as np

    n = len(names)
    n_folds = int(meta.get("n_folds", 10))
    pf = validation_pseudo_folds(names, n_folds, validation_table=validation_table)
    if int((pf >= 0).sum()) != n_validation:
        sys.exit(f"the validation table gives {int((pf >= 0).sum())} validation images, "
                 f"expected {n_validation}: wrong table?")
    held = (meta.get("training") or {}).get("held_out")
    if not held:
        sys.exit(f"{rep_dir} carries no amendment A5 record: its encoder may have trained on the "
                 "validation images, which cannot then be scored")
    stored = {}
    for path in sorted(glob.glob(os.path.join(glob.escape(rep_dir), "fold*.npz"))):
        with np.load(path, allow_pickle=False) as z:
            tr, te = z["tr_idx"].copy(), z["te_idx"].copy()
            k = int(z["fold"]) if "fold" in z.files else int(os.path.basename(path)[4:-4])
            if len(tr) + len(te) != n:
                sys.exit(f"{path}: covers {len(tr) + len(te)} images, expected {n}")
            stored[k] = (tr, z["Ztr"].copy())
    if sorted(stored) != list(range(n_folds)):
        sys.exit(f"{rep_dir}: folds {sorted(stored)} stored, expected 0..{n_folds - 1}")
    k_rec = int(held["fold"])
    rec_idx = np.flatnonzero(pf == k_rec)
    rec_sha = hashlib.sha1("\n".join(sorted(names[i] for i in rec_idx)).encode()).hexdigest()
    if int(held["n"]) != len(rec_idx) or held.get("files_sha1") != rec_sha:
        sys.exit(f"{rep_dir}: the A5 record of fold {k_rec} ({held['n']} images) does not match "
                 f"validation pseudo-fold {k_rec} of this table ({len(rec_idx)} images)")
    folds, by_first = [], {}
    for k in range(n_folds):
        tr, Ztr = stored[k]
        te_k = np.flatnonzero(pf == k)
        if not len(te_k):
            sys.exit(f"validation pseudo-fold {k} is empty")
        if not np.isin(te_k, tr).all():
            sys.exit(f"{rep_dir}: validation pseudo-fold {k} is not inside fold {k}'s training side")
        tr_k = tr[~np.isin(tr, te_k)]
        folds.append((tr_k, te_k))
        by_first[int(te_k[0])] = (tr_k, te_k, {int(i): p for p, i in enumerate(tr)}, Ztr)

    def _lookup(tr_idx, te_idx):
        hit = by_first.get(int(te_idx[0]))
        if hit is None or not (np.array_equal(hit[0], tr_idx) and np.array_equal(hit[1], te_idx)):
            sys.exit(f"{rep_dir}: requested split is not a validation fold")
        pos, Ztr = hit[2], hit[3]
        return Ztr[[pos[int(i)] for i in tr_idx]], Ztr[[pos[int(i)] for i in te_idx]]

    _lookup.n_folds = n_folds
    return folds, _lookup


def site_counts(res, clinical, labels, folds, require, split: str, names: Sequence[str]):
    """Per deficit of one split, the counts of ``per_trial`` by site, over the
    same (deficit, fold) pairs the results hold."""
    import numpy as np
    import pandas as pd

    if res.empty:
        return pd.DataFrame()
    site = np.array([site_of(nm) for nm in names])
    ok = cb.keep_mask(clinical, require)
    i_age, i_sex = cb.CLINICAL_COLUMNS.index("age"), cb.CLINICAL_COLUMNS.index("sex")
    out = []
    for name, sub in res.groupby("deficit", sort=False):
        enrolled = ((labels[f"{name}_W0"] == 1) | (labels[f"{name}_W1"] == 1)).to_numpy()
        row = {"split": split, "deficit": name}
        for s in SITES:
            ev = {"n_enrolled": 0, "n_kept": 0, "n_kept_missing_age": 0, "n_kept_missing_sex": 0}
            train = []
            for k in sorted(sub["fold"].unique()):
                tr, te = folds[int(k)]
                e = te[enrolled[te] & (site[te] == s)]
                kept = e[ok[e]]
                ev["n_enrolled"] += len(e)
                ev["n_kept"] += len(kept)
                ev["n_kept_missing_age"] += int((~np.isfinite(clinical[kept, i_age])).sum())
                ev["n_kept_missing_sex"] += int((~np.isfinite(clinical[kept, i_sex])).sum())
                t = tr[enrolled[tr] & (site[tr] == s)]
                train.append(int(ok[t].sum()))
            row.update({f"{c}_{s}": v for c, v in ev.items()})
            row[f"train_n_kept_per_fold_{s}"] = float(np.mean(train))
        out.append(row)
    return pd.DataFrame(out)


def _check_sites(tri):
    """Each site pair adds up to the overall count."""
    for c in ("n_enrolled", "n_kept", "n_kept_missing_age", "n_kept_missing_sex"):
        if not (tri[f"{c}_UCLH"] + tri[f"{c}_KCH"] == tri[c]).all():
            sys.exit(f"counts by site do not add up to {c}")
    tot = tri["train_n_kept_per_fold_UCLH"] + tri["train_n_kept_per_fold_KCH"]
    if not ((tot - tri["train_n_kept_per_fold"]).abs() < 1e-9).all():
        sys.exit("training counts by site do not add up")


def run(rep_dir: str, data_dir: str, atlas_dir: str, clinical_path: str, out_root: str,
        clinical_source: str = "table", modalities: Sequence[str] = ("receptor", "genetics"),
        scenario_name: str = "ideal", deficits=None, groups_csv: Optional[str] = None,
        fold_table_csv: Optional[str] = None, test_singles: bool = False,
        classifier: str = "tabpfn", learner: str = "one", register: bool = True,
        require: Optional[Sequence[str]] = None, drop: Optional[Sequence[str]] = None,
        allow_missing: Optional[bool] = None, score_on: str = "test",
        validation_table_csv: Optional[str] = None, n_validation: int = 1291):
    """``score_on``: 'test' (the primary scoring's test folds) or 'validation'
    (the validation images of ``validation_table_csv``; see the module
    docstring). ``require`` / ``drop`` None: the rule is chosen from the counts alone
    (``cb.choose_rule``): NIHSS only when the estimator takes missing values,
    otherwise César's 5 % / 20 % fallback."""
    import pandas as pd

    if groups_csv and fold_table_csv:
        sys.exit("--groups and --fold-table are exclusive: the table already fixes the folds")
    if score_on not in SCORE_ON:
        sys.exit(f"--score-on must be one of {SCORE_ON}")
    if score_on == "validation" and not validation_table_csv:
        sys.exit("--score-on validation needs --validation-table")
    if score_on == "validation" and test_singles:
        sys.exit("--test-singles applies to the test folds; drop it with --score-on validation")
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
    folds, protocol = unit_folds(meta, rep_dir, files, groups, fold_table, table_md5,
                                 test_singles, group_of)
    if score_on == "validation":
        folds, lookup = validation_folds(rep_dir, names, load_fold_table(validation_table_csv),
                                         n_validation, meta)
        protocol += "-validation"
        print(f"scored on the validation images: {sum(len(te) for _, te in folds)} over "
              f"{len(folds)} pseudo-folds; the test folds are used on neither side", flush=True)
    else:
        lookup = fold_lookup(rep_dir, len(files))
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
        tri_m = cb.per_trial(res, modality)
        if not tri_m.empty:
            tri_m = tri_m.merge(site_counts(res, clinical, labels, folds, require, modality, names),
                                on=["split", "deficit"], how="left", validate="one_to_one")
            _check_sites(tri_m)
        trials.append(tri_m)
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
    ap.add_argument("--score-on", default="test", choices=list(SCORE_ON),
                    help="test: the primary scoring's test folds; validation: the validation "
                         "images of --validation-table (César, 13 Dec), test folds untouched")
    ap.add_argument("--validation-table", default=None,
                    help="the fold table whose fold -1 rows are the validation images")
    ap.add_argument("--n-validation", type=int, default=1291,
                    help="expected number of validation images (the run stops otherwise)")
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
        classifier=args.classifier, learner=args.learner, require=args.require, drop=args.drop,
        score_on=args.score_on, validation_table_csv=args.validation_table,
        n_validation=args.n_validation)


if __name__ == "__main__":
    main()
