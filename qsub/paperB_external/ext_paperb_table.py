"""Paper B external read (31 Dec 2026): the comparison table, as the read rules posted before any value is opened.

    python ext_paperb_table.py --out-root ~/Scratch/paperB_31dec/external/out --table <dir>

Input: the long sets tables (``ext_sets_all*.csv``) that ``ncpfold.external`` writes per part and encoder seed.
For each rule (sharp; linear = coverage_s4), set (``main`` first), source (SOOP first, then ISLES 2022, ISLES-24,
pooled) and estimator X other than the reference (TabPFN-3.5 as S-learner, ``tabpfn/one``):

- per deficit: PEHE(X) - PEHE(reference), each paired on the same split, seed, deficit, set and patients, then
  averaged over the two splits and the seeds X has (three; the retrained networks one, seed 0);
- reported: the mean over the 16 deficits and its 95 % t interval (df = deficits - 1), the mean PEHE of X, and
  the per-split means. Negative = X has the lower effect error. ``where`` says only where the interval lies
  (below zero, contains zero, above zero): there is no pass mark and nothing is chosen on the external patients.

The representation part (``tabpfn/oracle``) and predicting no effect (``none/no_effect``) are rows like the
estimators. Aggregates only; prints counts and file names.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

REF = ("tabpfn", "one")
RULES = {"": "sharp", "+coverage_s4": "linear"}
SOURCE_ORDER = ["soop", "isles22", "isles2022", "isles24", "isles2024", "pooled"]


def load(out_root):
    parts = []
    for f in sorted(glob.glob(os.path.join(out_root, "*", "E13a_s*", "ext_sets_all*.csv"))):
        tag = os.path.basename(f)[len("ext_sets_all"):-len(".csv")]
        if tag not in RULES:
            sys.exit(f"{f}: unknown tag {tag!r}")
        d = pd.read_csv(f)
        d["rule"] = RULES[tag]
        d["part"] = os.path.basename(os.path.dirname(os.path.dirname(f)))
        parts.append(d)
    if not parts:
        sys.exit(f"no ext_sets_all*.csv under {out_root}")
    d = pd.concat(parts, ignore_index=True)
    # no effect and duplicates across parts (same estimator scored twice) are kept once, from the first part
    d["estimator"] = d["classifier"] + "/" + d["learner"]
    key = ["rule", "seed", "set", "source", "split", "deficit", "estimator"]
    d = d.sort_values(["part"]).drop_duplicates(key, keep="first")
    return d


def compare(d):
    rows = []
    key = ["rule", "seed", "set", "source", "split", "deficit"]
    ref = d[d["estimator"] == "/".join(REF)][key + ["pehe_paper", "n_patients"]].rename(
        columns={"pehe_paper": "ref", "n_patients": "n_ref"})
    for (rule, sname, src, est), g in d[d["estimator"] != "/".join(REF)].groupby(["rule", "set", "source", "estimator"]):
        m = g.merge(ref, on=key)
        if m.empty:
            continue
        if (m["n_patients"] != m["n_ref"]).any():
            sys.exit(f"{rule}/{sname}/{src}/{est}: not the reference's patients")
        m["diff"] = m["pehe_paper"] - m["ref"]
        per_def = m.groupby("deficit")["diff"].mean()
        n = len(per_def)
        mean = float(per_def.mean())
        half = float(stats.t.ppf(0.975, n - 1) * per_def.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        lo, hi = mean - half, mean + half
        split = m.groupby("split")["diff"].mean()
        rows.append({"rule": rule, "set": sname, "source": src, "estimator": est,
                     "analysis": g["analysis"].iloc[0], "pehe_mean": float(g["pehe_paper"].mean()),
                     "ref_pehe_mean": float(m["ref"].mean()), "diff_mean": mean, "lo95": lo, "hi95": hi,
                     "where": "below zero" if hi < 0 else ("above zero" if lo > 0 else "contains zero"),
                     "n_deficits": n, "n_seeds": int(m["seed"].nunique()),
                     "receptor": float(split.get("receptor", np.nan)),
                     "genetics": float(split.get("genetics", np.nan)),
                     "n_patients_mean": float(g["n_patients"].mean())})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    srank = {s: i for i, s in enumerate(SOURCE_ORDER)}
    t["_r"] = t["rule"].map({"sharp": 0, "linear": 1})
    t["_s"] = t["set"].map(lambda s: 0 if s == "main" else 1)
    t["_o"] = t["source"].map(lambda s: srank.get(str(s).lower(), 50))
    return t.sort_values(["_r", "_s", "set", "_o", "source", "diff_mean"]).drop(columns=["_r", "_s", "_o"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--table", required=True)
    a = ap.parse_args(argv)
    d = load(a.out_root)
    t = compare(d)
    os.makedirs(a.table, exist_ok=True)
    path = os.path.join(a.table, "external_paperB.csv")
    t.to_csv(path, index=False)
    print(f"{len(t)} comparisons ({t['estimator'].nunique() if len(t) else 0} estimators) -> {path}")
    main_soop = t[(t["set"] == "main") & (t["source"].str.lower() == "soop")] if len(t) else t
    print(f"main / SOOP rows: {len(main_soop)}")


if __name__ == "__main__":
    main()
