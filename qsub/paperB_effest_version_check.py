"""Paper B's further estimators (31 Dec 2026): the version check of the effest venv (scikit-learn 1.6.1) against the
stored 28 Dec Paper B values (panel venv, scikit-learn 1.4.2). Compares two ``replica_results.csv`` of the same
trials row by row (deficit, fold, classifier, learner) and reports the largest absolute difference: of the effect
error ``pehe_paper`` and of every numeric column, overall and per classifier and learner. Aggregates only.

    python qsub/paperB_effest_version_check.py --stored <28 Dec replica_results.csv> --new <re-scored one> \
        [--learners one] --json <out.json>
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

KEY = ["deficit", "fold", "classifier", "learner"]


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
    diffs = {}
    for c in num:
        a, b = both[f"{c}_stored"].to_numpy(float), both[f"{c}_new"].to_numpy(float)
        same_nan = np.isnan(a) & np.isnan(b)
        d = np.where(same_nan, 0.0, np.abs(a - b))
        diffs[c] = float(np.nanmax(d)) if len(d) else 0.0
    out["max_abs_diff_pehe_paper"] = diffs.get("pehe_paper", float("nan"))
    out["max_abs_diff_any_column"] = max(diffs.values()) if diffs else float("nan")
    out["column_with_max_diff"] = max(diffs, key=diffs.get) if diffs else ""
    out["rows_pehe_paper_identical"] = int((both["pehe_paper_stored"] == both["pehe_paper_new"]).sum())
    per = {}
    for (c, lr), g in both.groupby(["classifier", "learner"]):
        per[f"{c}/{lr}"] = {"rows": int(len(g)),
                            "max_abs_diff_pehe_paper": float(np.abs(g["pehe_paper_stored"] - g["pehe_paper_new"]).max()),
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
