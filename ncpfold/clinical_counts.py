"""Counts for the clinical baseline's keep rule (César, 12 Dec 2026). Counts
only: no fit, no effect error, no row of any table is printed.

    python -m ncpfold.clinical_counts --data-dir "data/Full data" --atlas-dir data/atlases \\
        --validation-table <fold_table.csv with 1,291 rows at fold -1> \\
        --clinical <UCLH clinical CSV: nihss, age, sex, filename or id> \\
        --soop <SOOP participants.tsv> --out counts.json

Virtual trials. The validation images are the validation scorer's set: the
rows of ``--validation-table`` at fold -1 (1,291 in Phase 1's table; the
script stops if the table gives another number, unless ``--n-validation``
says otherwise). Among those with NIHSS: how many lack age, how many lack
sex. Then for each of the 32 trials (16 networks x the receptor and
genetics splits) the validation patients enrolled in the trial (the
network's susceptible slice, W0 or W1) and how many are kept under each
option of ``clinical_baseline.KEEP_OPTIONS``; smallest, median and largest
over the 32 trials.

SOOP. The participants table's rows with clinical data (any clinical cell
recorded; 1,106 expected). Among them: with NIHSS, lacking age, lacking
sex, kept under each option, and missingness against outcome (the Rankin
score, ``gs_rankin_6isdeath``): for patients with NIHSS, the outcome's
recorded share and median by age-missing and by sex-missing.

The rule that follows from the counts is printed with
``clinical_baseline.choose_rule`` (TabPFN-3.5 takes missing values, so it is
NIHSS only; the 5 % / 20 % fallback is shown next to it for the record).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, Optional

import numpy as np

from neurocausalpfn.prior import clinical_baseline as cb
from neurocausalpfn.prior import giles_replica as gr

from .folds import file_md5, list_images, load_fold_table, modality_dirs, task_dir

SOOP_CLINICAL = ("sex", "age", "race", "acuteischaemicstroke", "priorstroke", "bmi", "nihss",
                 "gs_rankin_6isdeath", "etiology")
_NA = {"", "n/a", "na", "nan", "none", "null", "."}


def _spread(values) -> Dict[str, float]:
    v = np.asarray(values, dtype=float)
    return {"min": int(v.min()), "median": float(np.median(v)), "max": int(v.max())}


def trial_counts(clinical: np.ndarray, labels, val_mask: np.ndarray, split: str):
    """One dict per network: validation patients enrolled and kept per option."""
    out = []
    for d in range(1, 17):
        name = gr.DEFICIT_NAMES[d - 1]
        enrolled = ((labels[f"{name}_W0"] == 1) | (labels[f"{name}_W1"] == 1)).to_numpy() & val_mask
        out.append({"split": split, "network": name, "enrolled": int(enrolled.sum()),
                    **cb.option_counts(clinical, enrolled)})
    return out


def soop_counts(path: str) -> Dict:
    import pandas as pd

    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    cols = {c.strip().lower(): c for c in df.columns}
    absent = [c for c in ("sex", "age", "nihss", "gs_rankin_6isdeath") if c not in cols]
    if absent:
        sys.exit(f"SOOP table lacks column(s) {absent}")
    rec = df.apply(lambda col: ~col.astype(str).str.strip().str.lower().isin(_NA))
    clin_cols = [cols[c] for c in SOOP_CLINICAL if c in cols]
    has_clin = rec[clin_cols].any(axis=1).to_numpy()
    num = lambda c: pd.to_numeric(df[cols[c]].where(rec[cols[c]]), errors="coerce").to_numpy(float)  # noqa: E731
    sex = df[cols["sex"]].astype(str).str.strip().map(cb._sex).to_numpy(float)
    C = np.stack([num("nihss"), num("age"), sex], axis=1)
    C = C[has_clin]
    rankin = num("gs_rankin_6isdeath")[has_clin]
    has_n = np.isfinite(C[:, 0])
    out = {"rows": int(len(df)), "with_clinical_data": int(has_clin.sum()),
           "with_nihss": int(has_n.sum()),
           "with_nihss_lacking_age": int((has_n & ~np.isfinite(C[:, 1])).sum()),
           "with_nihss_lacking_sex": int((has_n & ~np.isfinite(C[:, 2])).sum()),
           "kept": cb.option_counts(C),
           "with_rankin": int(np.isfinite(rankin).sum()),
           "with_nihss_and_rankin": cb.option_counts(C, np.isfinite(rankin))}
    vs = {}
    for var, j in (("age", 1), ("sex", 2)):
        for miss in (False, True):
            m = has_n & (~np.isfinite(C[:, j]) if miss else np.isfinite(C[:, j]))
            r = rankin[m]
            fin = r[np.isfinite(r)]
            vs[f"{var}_{'missing' if miss else 'recorded'}"] = {
                "n": int(m.sum()), "rankin_recorded": int(len(fin)),
                "rankin_median": float(np.median(fin)) if len(fin) else None,
                "rankin_3_to_6": int((fin >= 3).sum())}
    out["missingness_vs_outcome"] = vs
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--atlas-dir", required=True)
    ap.add_argument("--validation-table", required=True)
    ap.add_argument("--n-validation", type=int, default=1291)
    ap.add_argument("--clinical", required=True, help="UCLH clinical CSV (never committed)")
    ap.add_argument("--soop", default=None, help="SOOP participants.tsv")
    ap.add_argument("--labels-cache", default="outputs_perfold/labels")
    ap.add_argument("--out", required=True, help="JSON of the counts")
    args = ap.parse_args(argv)

    from .score import cached_labels

    images_dir = task_dir(modality_dirs(args.data_dir), "disconnectome")
    files = list_images(images_dir)
    names = [os.path.basename(f) for f in files]
    table = load_fold_table(args.validation_table)
    missing = sum(nm not in table for nm in names)
    if missing:
        sys.exit(f"{missing} images are not in the validation table")
    val = np.array([table[nm][2] < 0 for nm in names], dtype=bool)
    if int(val.sum()) != args.n_validation:
        sys.exit(f"the validation table gives {int(val.sum())} validation images, "
                 f"expected {args.n_validation}: wrong table?")
    clinical = cb.CLINICAL_SOURCES["table"](args.clinical, names)
    has_n = np.isfinite(clinical[:, 0])
    vc = clinical[val]
    vn = has_n[val]
    res: Dict = {"validation_table_md5": file_md5(args.validation_table),
                 "clinical_md5": file_md5(args.clinical),
                 "images": len(names), "validation": int(val.sum()),
                 "validation_with_nihss": int(vn.sum()),
                 "validation_with_nihss_lacking_age": int((vn & ~np.isfinite(vc[:, 1])).sum()),
                 "validation_with_nihss_lacking_sex": int((vn & ~np.isfinite(vc[:, 2])).sum()),
                 "validation_kept": cb.option_counts(clinical, val)}
    trials = []
    for modality in ("receptor", "genetics"):
        pairs = gr.load_atlas_pairs(args.atlas_dir, modality)
        labels = cached_labels(files, pairs, images_dir, modality, args.labels_cache)
        if list(labels["filename"].map(os.path.basename)) != names:
            sys.exit("label table is not row-aligned with the image listing")
        trials += trial_counts(clinical, labels, val, modality)
    res["trials"] = {"n": len(trials), "enrolled": _spread([t["enrolled"] for t in trials]),
                     **{k: _spread([t[k] for t in trials]) for k in res["validation_kept"]}}
    res["trial_rows"] = trials
    res["rule_tabpfn"] = cb.choose_rule(res["validation_kept"], nan_native=True)
    res["rule_fallback"] = cb.choose_rule(res["validation_kept"], nan_native=False)
    if args.soop:
        res["soop"] = soop_counts(args.soop)
        res["soop"]["rule_fallback"] = cb.choose_rule(res["soop"]["kept"], nan_native=False)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1, default=list)
    show = {k: v for k, v in res.items() if k != "trial_rows"}
    print(json.dumps(show, indent=1, default=list))


if __name__ == "__main__":
    main()
