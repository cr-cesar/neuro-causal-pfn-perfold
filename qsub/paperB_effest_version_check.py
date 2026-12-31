"""Paper B's further estimators (31 Dec 2026): the version check of the effest venv (scikit-learn 1.6.1) against the
stored 28 Dec Paper B values (panel venv, scikit-learn 1.4.2). Compares two ``replica_results.csv`` of the same
trials row by row (deficit, fold, classifier, learner) and reports the largest absolute difference: of the effect
error ``pehe_paper`` and of every numeric column, overall and per classifier and learner. Aggregates only.
A value that is NaN in one file and not in the other is a mismatch: its difference counts as infinite and the rows
are counted (``rows_nan_one_side_*``); NaN in both files is a match (audit of #37, 31 Dec, finding 2).
Also compares the tuned logistic regression of the effest venv with the same scoring in the panel venv.

    python qsub/paperB_effest_version_check.py --stored <28 Dec replica_results.csv> --new <re-scored one> \
        [--learners one] --json <out.json>
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

KEY = ["deficit", "fold", "classifier", "learner"]


def _absdiff(a, b) -> np.ndarray:
    """|a - b| per row: 0 where both are NaN, inf where only one is."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = np.isnan(a), np.isnan(b)
    with np.errstate(invalid="ignore"):
        d = np.abs(a - b)
    d[na & nb] = 0.0
    d[na ^ nb] = np.inf
    return d


def _max(d) -> float:
    return float(d.max()) if len(d) else 0.0


def compare(stored: pd.DataFrame, new: pd.DataFrame, learners=None) -> dict:
    if learners:
        stored = stored[stored["learner"].isin(learners)]
        new = new[new["learner"].isin(learners)]
    for name, d in (("stored", stored), ("new", new)):
        if d.duplicated(KEY).any():
            raise SystemExit(f"{name}: duplicated rows for {KEY}")
    m = stored.merge(new, on=KEY, how="outer", suffixes=("_stored", "_new"), indicator=True)
    only = m["_merge"].value_counts().to_dict()
    both = m[m["_merge"] == "both"]
    num = [c for c in stored.columns if c not in KEY and pd.api.types.is_numeric_dtype(stored[c])
           and c in new.columns]
    out = {"rows_stored": int(len(stored)), "rows_new": int(len(new)), "rows_compared": int(len(both)),
           "rows_only_stored": int(only.get("left_only", 0)), "rows_only_new": int(only.get("right_only", 0))}
    diffs, nan_one = {}, {}
    for c in num:
        d = _absdiff(both[f"{c}_stored"], both[f"{c}_new"])
        diffs[c] = _max(d)
        nan_one[c] = int(np.isinf(d).sum())
    out["max_abs_diff_pehe_paper"] = diffs.get("pehe_paper", float("nan"))
    out["max_abs_diff_any_column"] = max(diffs.values()) if diffs else float("nan")
    out["column_with_max_diff"] = max(diffs, key=diffs.get) if diffs else ""
    out["rows_nan_one_side_pehe_paper"] = nan_one.get("pehe_paper", 0)
    out["rows_nan_one_side_any_column"] = int(sum(nan_one.values()))
    out["columns_nan_one_side"] = sorted(c for c, k in nan_one.items() if k)
    out["rows_pehe_paper_identical"] = int((_absdiff(both["pehe_paper_stored"], both["pehe_paper_new"]) == 0).sum())
    per = {}
    for (c, lr), g in both.groupby(["classifier", "learner"]):
        d = _absdiff(g["pehe_paper_stored"], g["pehe_paper_new"])
        per[f"{c}/{lr}"] = {"rows": int(len(g)), "max_abs_diff_pehe_paper": _max(d),
                            "rows_nan_one_side_pehe_paper": int(np.isinf(d).sum()),
                            "mean_pehe_paper_stored": float(g["pehe_paper_stored"].mean()),
                            "mean_pehe_paper_new": float(g["pehe_paper_new"].mean())}
    out["per_classifier_learner"] = per
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stored", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--learners", nargs="*", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    res = compare(pd.read_csv(a.stored), pd.read_csv(a.new), a.learners)
    print(json.dumps(res, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    if res["rows_only_stored"] or res["rows_only_new"]:
        sys.exit("the two files do not score the same trials and folds")


if __name__ == "__main__":
    main()
