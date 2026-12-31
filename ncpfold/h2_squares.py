"""Paper B, H2 counted in squares (31 Dec 2026): a second reading of the 18 stored H2 runs.

    python -m ncpfold.h2_squares [--root R] [--out O] [--patients T] [--root-table H] [--boot B] [--check-only]

H2 was read on 30 Dec by a rule fixed in advance (pb_h2_read_30dec.py: per trial, the root effect errors of TabPFN-3.5
as S-learner, S, and of TabPFN's regressor fitted to the true effects, R; outcomes = S - R). That reading stands. This
module reads the same runs again in squares, by the rule posted on BOARD 2 before any number of it was opened:

- Runs: 6 rules (default = the sharp 5 % rule, coverage_s1 to coverage_s3, coverage_s4 = linear, null) x encoder E13a
  seeds 0-2 x both splits, the per-image predictions saved with ``--save-predictions`` (validation images only). Nothing
  is re-run, refitted or re-scored.
- Per rule, ``ncpfold.decomposition`` with ``--distance --share-over-f1`` (M-e = tabpfn:oracle, M-f1 = tabpfn:one):
  per trial (split x deficit), pseudo-folds pooled, seeds averaged, the MSEs of S, R and of predicting no effect; the
  outcomes part O2 = MSE(S) - MSE(R); the distance mean (tau_hat_S - tau_hat_R)^2; the left-over O2 - distance; the
  gap in squares MSE(R) - O2. Pooled over the 16 networks of each split, then the two splits. Shares of the no-effect
  error and of the S-learner's squared error, with absolute values. 95 % percentile intervals, B = 10,000, seed
  20261218: over the networks (stratified by split) and over patients (all images of a patient, from the validation
  fold table's group column).
- Counts: in how many of the 32 trials O2 > MSE(R) (outcomes larger in squares); the same count by the 30 Dec root
  subtraction (S - R > R, per trial on the mean over folds and seeds of the root errors), from the same files.
- Wording only, no pass mark: per rule, "representation larger" if the gap's interval lies above zero in both
  bootstraps, "outcomes larger" if below zero in both, else "no difference shown". No verdict is drawn for the null
  rule (no effect to share): its wording reads "not read"; its absolute values are the floors.
- The order of counting (BOARD 2, 31 Dec, amendment before any number was opened): in squares the split depends on
  which part is counted first. These runs hold two of the four fits a trial needs for the three parts (the
  description alone, outcomes alone, the two together): the S-learner and the fit to the true effects on the 50
  latent variables, not the two on the trial's true coverages. So every part, count and wording here is "with the
  representation (the description) counted first" (columns verdict_representation_first and
  trials_outcomes_larger_squares_representation_first), and no conclusion that one part is larger rests on it alone;
  the three parts need the scoring proposed on the Board.
- Checks first (``--check-only`` stops after them; nothing is printed of the values): 36 prediction files, one per
  rule x seed x split, each run DONE; exactly the estimators tabpfn:one and tabpfn:oracle; 16 deficits x 10 folds per
  split; the same images per (seed, split, deficit, fold) under every rule; the root error recomputed per fold from the
  predictions equals the stored pehe_paper within 1e-9; and the pooled root errors per rule (R, S and O = S - R, as
  root_counts pools them from these files) reproduce the 30 Dec reading's table (h2_rules.csv) within 1e-9, and, for
  the sharp rule, the values posted on BOARD 2 on 30 Dec at 06:26 to their four decimals (R 0.2276, O 0.0281,
  S 0.2556). Exits 1 if any check fails.

Writes aggregates only (no image names, no per-image values) to --out: h2_squares_absolute.csv, h2_squares_shares.csv,
h2_squares_counts.csv, h2_squares_by_trial.csv (per trial, no image rows) and provenance_h2_squares.json.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
from typing import Dict, List, Tuple

import numpy as np

from ncpfold import decomposition as dc

RULES = ["default", "coverage_s1", "coverage_s2", "coverage_s3", "coverage_s4", "null"]
NAME = {"default": "sharp 5 % rule", "coverage_s1": "gradual, width 0.625 points",
        "coverage_s2": "gradual, width 2.5 points", "coverage_s3": "gradual, width 5 points",
        "coverage_s4": "linear", "null": "no effect"}
SEEDS = [0, 1, 2]
SPLITS = ["receptor", "genetics"]
N_DEFICITS, N_FOLDS = 16, 10
REP, F1 = "tabpfn:oracle", "tabpfn:one"
ROOT_TOL = 1e-9
POSTED_SHARP = {"R": 0.2276, "O": 0.0281, "S": 0.2556}   # BOARD 2, 30 Dec, 06:26 (four decimals)


def run_files(root: str, rule: str) -> Tuple[List[str], List[str]]:
    """(the rule's 6 prediction files, problems)."""
    files, problems = [], []
    sub = "disconnectome-validation" if rule == "default" else f"disconnectome+{rule}-validation"
    for s in SEEDS:
        run = os.path.join(root, rule, f"E13a_s{s}")
        if not os.path.exists(os.path.join(run, "DONE")):
            problems.append(f"{rule} seed {s}: not done")
            continue
        for sp in SPLITS:
            f = glob.glob(os.path.join(glob.escape(run), sp, "replica", "*", "*", f"seed{s}", sub,
                                       "replica_predictions.csv.gz"))
            if len(f) != 1:
                problems.append(f"{rule} seed {s} {sp}: {len(f)} prediction files")
            else:
                files.append(f[0])
    return sorted(files), problems


def check_rule(d, files: List[str]) -> List[str]:
    """Checks on one rule's prediction rows ``d`` (dc.read_predictions)."""
    import pandas as pd

    problems = []
    ests = sorted(d["estimator"].unique())
    if ests != sorted([F1, REP]):
        problems.append(f"estimators {ests}, expected {sorted([F1, REP])}")
    for sp in SPLITS:
        x = d[d["modality"] == sp]
        if x["deficit"].nunique() != N_DEFICITS or x["fold"].nunique() != N_FOLDS:
            problems.append(f"{sp}: {x['deficit'].nunique()} deficits, {x['fold'].nunique()} folds")
    if sorted(d["seed"].unique().tolist()) != SEEDS:
        problems.append(f"seeds {sorted(d['seed'].unique().tolist())}")
    # the root effect error per fold, recomputed from the predictions, equals the stored pehe_paper
    worst = 0.0
    for f in files:
        r = pd.read_csv(os.path.join(os.path.dirname(f), "replica_results.csv"))
        r = r[(r["classifier"] == "tabpfn") & r["learner"].isin(["one", "oracle"])]
        p = pd.read_csv(f)
        p["se"] = (p["tau_hat"] - (2.0 * p["y_true"] - 1.0)) ** 2
        g = p.groupby(["deficit", "fold", "learner"])["se"].mean().pow(0.5).rename("root").reset_index()
        m = g.merge(r[["deficit", "fold", "learner", "pehe_paper"]], on=["deficit", "fold", "learner"], how="outer")
        if m.isna().any(axis=1).any() or len(m) != 2 * N_DEFICITS * N_FOLDS:
            problems.append(f"{os.path.basename(os.path.dirname(f))}: predictions and results do not pair "
                            f"({len(m)} rows, {int(m.isna().any(axis=1).sum())} unpaired)")
            continue
        worst = max(worst, float((m["root"] - m["pehe_paper"]).abs().max()))
    if worst > ROOT_TOL:
        problems.append(f"root error from the predictions differs from pehe_paper by up to {worst:.2e}")
    return problems


def image_keys(d) -> set:
    return set(map(tuple, d.loc[d["estimator"] == F1, ["modality", "seed", "deficit", "fold", "filename"]]
                   .astype(str).to_numpy()))


def root_counts(d) -> Dict[str, float]:
    """The 30 Dec root subtraction, per trial: R and S as the mean over seeds and folds of each fold's root error;
    O = S - R. Returns the number of trials with O > R and the pooled R and O (networks, then splits)."""
    x = d.copy()
    x["se"] = (x["tau_hat"] - (2.0 * x["y_true"] - 1.0)) ** 2
    fold = x.groupby(["modality", "deficit", "seed", "fold", "estimator"])["se"].mean().pow(0.5)
    trial = fold.groupby(["modality", "deficit", "estimator"]).mean().unstack("estimator")
    R, S = trial[REP], trial[F1]
    O = S - R
    pooled = lambda v: float(v.groupby(level="modality").mean().mean())
    return {"trials_outcomes_larger_root": int((O > R).sum()), "trials_root": int(len(O)),
            "root_R": pooled(R), "root_S": pooled(S), "root_O": pooled(O)}


def check_reproduction(roots: Dict[str, Dict[str, float]], table: str) -> List[str]:
    """The pooled root errors per rule reproduce the 30 Dec reading (its table within ROOT_TOL; the sharp rule's
    posted values to four decimals). Prints nothing of the values."""
    import pandas as pd

    problems = []
    if not os.path.exists(table):
        return [f"the 30 Dec reading's table is missing: {table}"]
    t = pd.read_csv(table, keep_default_na=False).set_index("rule")
    for rule, rc in roots.items():
        if rule not in t.index:
            problems.append(f"{rule}: not in the 30 Dec table"); continue
        for k, col in (("root_R", "R_mean"), ("root_S", "S_mean"), ("root_O", "O_mean")):
            if not abs(rc[k] - float(t.loc[rule, col])) <= ROOT_TOL:
                problems.append(f"{rule}: pooled {col[0]} does not reproduce the 30 Dec table")
    if "default" in roots and POSTED_SHARP:
        rc = roots["default"]
        for k, v in POSTED_SHARP.items():
            if round(rc[f"root_{k}"], 4) != v:
                problems.append(f"default: pooled {k} does not round to the value posted on 30 Dec")
    return problems


def verdict(lo, hi, plo, phi, rule: str = "") -> str:
    if rule == "null":
        return "not read"
    if lo > 0 and plo > 0:
        return "representation larger"
    if hi < 0 and phi < 0:
        return "outcomes larger"
    return "no difference shown"


def _md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=os.path.expanduser("~/Scratch/paperB_30dec/bc_results/h2"))
    ap.add_argument("--out", default=os.path.expanduser("~/Scratch/paperB_31dec/squares/out"))
    ap.add_argument("--patients", default=os.path.expanduser("~/Scratch/g1_rerun/in/export_bcb/fold_table.csv"),
                    help="validation fold table (filename, group): the patients of the patient bootstrap")
    ap.add_argument("--root-table", default=os.path.expanduser("~/Scratch/paperB_30dec/tables_30dec/h2_rules.csv"),
                    help="the 30 Dec root-subtraction reading's table, which the pooled root errors must reproduce")
    ap.add_argument("--boot", type=int, default=dc.B_DEFAULT)
    ap.add_argument("--seed", type=int, default=dc.SEED_DEFAULT)
    ap.add_argument("--check-only", action="store_true", help="run the checks, print nothing of the values")
    a = ap.parse_args(argv)
    import pandas as pd

    problems, data, all_files = [], {}, []
    for rule in RULES:
        files, pr = run_files(a.root, rule)
        problems += pr
        if pr or len(files) != len(SEEDS) * len(SPLITS):
            problems.append(f"{rule}: {len(files)} prediction files, expected {len(SEEDS) * len(SPLITS)}")
            continue
        d, _ = dc.read_predictions(files)
        problems += [f"{rule}: {p}" for p in check_rule(d, files)]
        data[rule], all_files = d, all_files + files
    keys = {r: image_keys(d) for r, d in data.items()}
    if keys and len({frozenset(k) for k in keys.values()}) != 1:
        problems.append("the rules do not score the same images per (seed, split, deficit, fold)")
    roots = {r: root_counts(d) for r, d in data.items()}
    if not problems:
        problems += check_reproduction(roots, a.root_table)
    if problems:
        print("checks failed:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print(f"checks passed: {len(all_files)} prediction files, {len(RULES)} rules x {len(SEEDS)} seeds x "
          f"{len(SPLITS)} splits; estimators {F1} and {REP}; {N_DEFICITS} deficits x {N_FOLDS} folds; the same images "
          f"under every rule; root errors equal the stored pehe_paper within {ROOT_TOL:g}; the pooled root errors "
          f"reproduce the 30 Dec reading")
    if a.check_only:
        return

    patients = dc.load_patients(a.patients)
    absolute, shares, counts, by_trial = [], [], [], []
    for rule in RULES:
        bt, ab, sh, info = dc.decompose(data[rule], REP, F1, "pfn:in_context", patients, a.boot, a.seed,
                                        label=rule, distance=True, share_over_f1=True)
        ab.insert(0, "rule", rule); sh.insert(0, "rule", rule); bt.insert(0, "rule", rule)
        absolute.append(ab); shares.append(sh); by_trial.append(bt)
        ok = bt[["outcomes", "representation"]].notna().all(axis=1)
        g = ab.set_index("term").loc["gap_squares"]
        counts.append(dict(rule=rule, name=NAME[rule], trials=int(ok.sum()),
                           trials_outcomes_larger_squares_representation_first=int(
                               (bt.loc[ok, "outcomes"] > bt.loc[ok, "representation"]).sum()),
                           **roots[rule],
                           verdict_representation_first=verdict(g["lo"], g["hi"], g["lo_patients"], g["hi_patients"],
                                                                rule),
                           patients=info["n_patients"], blanked=info["trials_blanked"]))
    os.makedirs(a.out, exist_ok=True)
    keep = ["rule", "modality", "deficit", "n_images", "n_seeds", "no_effect", "representation", "outcomes",
            "distance", "leftover", "gap_squares", f"mse_{F1}", f"mse_{REP}"]
    pd.concat(by_trial)[keep].to_csv(os.path.join(a.out, "h2_squares_by_trial.csv"), index=False)
    pd.concat(absolute).to_csv(os.path.join(a.out, "h2_squares_absolute.csv"), index=False)
    pd.concat(shares).to_csv(os.path.join(a.out, "h2_squares_shares.csv"), index=False)
    pd.DataFrame(counts).to_csv(os.path.join(a.out, "h2_squares_counts.csv"), index=False)
    here = os.path.dirname(os.path.abspath(__file__))
    commit = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    common = os.path.commonpath([os.path.abspath(f) for f in all_files])
    prov = dict(stage="h2_squares", commit=commit, code_md5={"h2_squares.py": _md5(os.path.abspath(__file__)),
                                                             "decomposition.py": _md5(dc.__file__)},
                inputs={os.path.relpath(os.path.abspath(f), common).replace(os.sep, "/"): _md5(f) for f in all_files},
                patients_table_md5=_md5(a.patients), root_table_md5=_md5(a.root_table), boot=a.boot, seed=a.seed, level=dc.LEVEL,
                numpy=np.__version__, pandas=pd.__version__,
                note="second reading of the 18 H2 runs in squares; the 30 Dec root-subtraction reading stands")
    with open(os.path.join(a.out, "provenance_h2_squares.json"), "w") as f:
        json.dump(prov, f, indent=1)
    print(f"written: {a.out}")


if __name__ == "__main__":
    main()
