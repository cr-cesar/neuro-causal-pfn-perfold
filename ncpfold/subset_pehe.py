"""An encoder's scoring recomputed on a subset of its scored images, paired
with the full set, from the stored per-image predictions (no refitting).

    python -m ncpfold.subset_pehe \\
        --receptor <out-root>/replica/V1/V1/seed0/primary-validation/replica_predictions.csv.gz \\
        --genetics <out-root genetics>/replica/V1/V1/seed0/primary-validation/replica_predictions.csv.gz \\
        --subset linked_d08.txt --label d08 --out V1_s0_d08.csv

Addition 2 of the clinical baseline's NIHSS link (21 Dec 2026): the encoders
are scored on exactly the images the clinical baseline is scored on, beside
their full-set results. ``--subset`` lists those images, one file name per
line (or a CSV with a ``filename`` column). For each trial (network x split),
learner and classifier, the metric is computed per fold on the fold's scored
images that are in the subset, then averaged over folds, as the primary
scoring's per-trial value (``clinical_baseline.per_trial``); the full-set
value is recomputed the same way from the same predictions. A fold with no
subset image is left out of the subset mean and counted.

``*_paired.csv`` gives the primary scoring's paired interval
(``neurocausalpfn.eval.paired``) of subset minus full set over the 32 trials
and over the 16 split means, per learner.
"""
from __future__ import annotations

import argparse
import os
from typing import Dict, Iterable

import numpy as np

METRICS = ("pehe_paper",)


def read_subset(path: str) -> set:
    import pandas as pd

    if path.lower().endswith(".csv"):
        df = pd.read_csv(path, dtype=str)
        if "filename" not in df.columns:
            raise ValueError(f"{path}: needs a 'filename' column")
        names = df["filename"]
    else:
        with open(path, encoding="utf-8") as f:
            names = [ln for ln in f.read().splitlines()]
    keep = {os.path.basename(str(n).strip()) for n in names if str(n).strip()}
    if not keep:
        raise ValueError(f"{path}: the subset is empty")
    return keep


def _cell_scores(cell) -> Dict[str, float]:
    from neurocausalpfn.prior import giles_replica as gr

    s = gr.score_predictions(cell["p1"].to_numpy(float), cell["p0"].to_numpy(float),
                             cell["y_true"].to_numpy(float))
    return {m: float(s[m]) for m in METRICS}


def subset_trials(preds_by_split: Dict[str, "object"], keep: Iterable[str]):
    """One row per (split, deficit, classifier, learner): images and folds
    scored on the full set and on the subset, and each metric on both."""
    import pandas as pd

    keep = set(keep)
    rows = []
    for split, P in preds_by_split.items():
        P = P.assign(_in=P["filename"].map(lambda f: os.path.basename(str(f)) in keep))
        for (deficit, cname, learner), sub in P.groupby(["deficit", "classifier", "learner"],
                                                        sort=False):
            per_fold = []
            for k, cell in sub.groupby("fold", sort=True):
                full = _cell_scores(cell)
                part = cell[cell["_in"]]
                sc = _cell_scores(part) if len(part) else {m: float("nan") for m in METRICS}
                per_fold.append((k, len(cell), len(part), full, sc))
            row = {"split": split, "deficit": deficit, "classifier": cname, "learner": learner,
                   "analysis": str(sub["analysis"].iloc[0]) if "analysis" in sub else "",
                   "n_full": int(sum(f[1] for f in per_fold)),
                   "n_subset": int(sum(f[2] for f in per_fold)),
                   "folds_full": len(per_fold),
                   "folds_subset": int(sum(1 for f in per_fold if f[2]))}
            for m in METRICS:
                row[f"{m}_full"] = float(np.mean([f[3][m] for f in per_fold]))
                vals = [f[4][m] for f in per_fold if f[2]]
                row[f"{m}_subset"] = float(np.mean(vals)) if vals else float("nan")
            rows.append(row)
    return pd.DataFrame(rows)


def paired(trials, metric: str = "pehe_paper"):
    """Subset minus full set, per classifier and learner, with the primary
    scoring's paired interval over the trials and over the 16 split means."""
    import pandas as pd

    from neurocausalpfn.eval.paired import paired_summary, split_mean

    rows = []
    for (cname, learner), t in trials.groupby(["classifier", "learner"], sort=False):
        t = t.reset_index(drop=True)
        key = t["split"].astype(str) + "|" + t["deficit"].astype(str)
        a, b = f"{metric}_subset", f"{metric}_full"
        for over, sa, sb in (("trials", pd.Series(t[a].to_numpy(), index=key),
                              pd.Series(t[b].to_numpy(), index=key)),
                             ("split_mean", split_mean(t, a), split_mean(t, b))):
            try:
                s = paired_summary(sa, sb, "subset", "full")
            except ValueError as e:              # fewer than two finite trials
                s = {"label_a": "subset", "label_b": "full", "error": str(e)}
            rows.append({"classifier": cname, "learner": learner, "over": over,
                         "metric": metric, **s})
    return pd.DataFrame(rows)


def main(argv=None):
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--receptor", required=True, help="replica_predictions.csv.gz, receptor split")
    ap.add_argument("--genetics", required=True, help="replica_predictions.csv.gz, genetics split")
    ap.add_argument("--subset", required=True,
                    help="the images to keep: one file name per line, or a CSV with 'filename'")
    ap.add_argument("--label", required=True, help="name of the subset, e.g. d08")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    keep = read_subset(args.subset)
    preds = {"receptor": pd.read_csv(args.receptor), "genetics": pd.read_csv(args.genetics)}
    reps = {str(r) for P in preds.values() for r in P.get("representation", pd.Series()).unique()}
    scored = {os.path.basename(str(f)) for P in preds.values() for f in P["filename"]}
    tri = subset_trials(preds, keep)
    tri.insert(0, "subset", args.label)
    tri.insert(0, "representation", " / ".join(sorted(reps)))
    out_paired = paired(tri)
    out_paired.insert(0, "subset", args.label)
    tri.to_csv(args.out, index=False)
    root, ext = os.path.splitext(args.out)
    out_paired.to_csv(f"{root}_paired{ext or '.csv'}", index=False)
    print(f"subset {args.label}: {len(keep & scored)} of {len(scored)} scored images "
          f"({len(keep - scored)} listed images not scored); {len(tri)} rows -> {args.out}")


if __name__ == "__main__":
    main()
