"""Paper B, H2 in three parts (1 Jan 2027): the four fits of each trial, read together.

    python -m ncpfold.h2_three_parts [--lat-root L] [--cov-root C] [--out O] [--patients T] [--squares-table Q]
                                     [--boot B] [--check-only]

H2 counted in squares (``ncpfold.h2_squares``, BOARD 2, 31 Dec, 14:33 amended 14:37; read 20:24) counts the
description first, because the 18 stored H2 runs hold two of the four fits a trial needs: TabPFN-3.5 as S-learner and
TabPFN's regressor fitted to the true effects, both on the 50 latent variables. Proposal 1 of 14:33, widened at 14:37
and approved by Gladys on 1 Jan (BOARD 2, 05:56), adds the other two: the same two estimators given each trial's own
two true half coverages (Paper A's ``CEIL_truecov2_<split>_<k>`` representations, one trial each), under all six
rules. This module reads the four fits together, by the rule posted on BOARD 2 before any number is opened:

Per trial (split x deficit), pseudo-folds pooled, the squared effect error (tau_hat - tau)^2, tau = 2 y_true - 1, of
  S_lat = the S-learner on the latent variables, F_lat = the fit to the true effects on them (encoder seeds 0-2
  averaged, as in the squares reading); S_cov, F_cov = the same two on the trial's true coverages (no encoder; one
  run, the same value for every seed)
and the terms, all linear in those four:
  floor               F_cov: the fit to the true effects on the true coverages (near zero: each rule's true
                      effect is set by the two coverages)
  description_alone   F_lat - F_cov
  outcomes_alone      S_cov - F_cov
  together            S_lat - F_lat - S_cov + F_cov
                      so that floor + description_alone + outcomes_alone + together = S_lat exactly
  gap_three           description_alone - outcomes_alone = F_lat - S_cov
  rf_representation   F_lat;  rf_outcomes S_lat - F_lat;  rf_gap = 2 F_lat - S_lat   (the description counted first:
                      the squares reading's representation, outcomes and gap_squares, reproduced as a check)
  of_outcomes         S_cov;  of_representation S_lat - S_cov;  of_gap = S_lat - 2 S_cov   (outcomes counted first)
Pooled over the 16 networks of each split, then the two splits; shares of the no-effect error and of S_lat, with
absolute values; 95 % percentile intervals, B = 10,000, seed 20261218, over the networks (stratified by split) and over
patients (all images of a patient), exactly as ``ncpfold.decomposition``.

Wording only, no pass mark, per rule (the null rule: "not read"; its values are floors):
  verdict_representation_first, verdict_outcomes_first, verdict_three_parts: from rf_gap, of_gap and gap_three:
    "representation larger" if the interval lies above zero in both bootstraps, "outcomes larger" if below zero in
    both, else "no difference shown";
  verdict_both_orders: the two orders' shared verdict when they agree and it is not "no difference shown";
    "depends on the order" when one says representation larger and the other outcomes larger; else "no difference
    shown". No part is called the larger from one order alone.
Counts: in how many of the 32 trials outcomes exceed the description in each order and in three parts.

Checks before anything is read (``--check-only`` stops after them; nothing is printed of the values):
  the latent runs: the squares reading's checks (36 files, exactly tabpfn:one and tabpfn:oracle, 16 deficits x 10
  folds, root errors equal pehe_paper within 1e-9); the coverage runs: 6 rules x 32 trial runs, each DONE, one
  prediction file holding one deficit and 10 folds, exactly tabpfn:one and tabpfn:oracle, the 16 deficits of each
  split once each, root errors equal pehe_paper within 1e-9; per rule, the coverage runs score exactly the images of
  the latent runs in every (seed, split, deficit, fold); the description-first terms reproduce the squares reading's
  table (value and the four interval ends of representation, outcomes and gap_squares) within 1e-9; and under each
  of the five rules with an effect the pooled floor is below a tenth of the pooled F_lat. Exits 1 if any fails.

Writes aggregates only (no image names, no per-image values) to --out: h2_three_absolute.csv, h2_three_shares.csv,
h2_three_counts.csv, h2_three_by_trial.csv and provenance_h2_three.json.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
from typing import Dict, List, Tuple

import numpy as np

from ncpfold import decomposition as dc
from ncpfold import h2_squares as hs

RULES = hs.RULES
NAME = hs.NAME
SEEDS = hs.SEEDS
SPLITS = hs.SPLITS
S_LAT, F_LAT, S_COV, F_COV = "tabpfn:one", "tabpfn:oracle", "cov:one", "cov:oracle"
TRIAL_RE = re.compile(r"^CEIL_truecov2_(receptor|genetics)_(\d\d)$")
FLOOR_FRACTION = 0.1        # the floor must lie below this fraction of F_lat under each rule with an effect
REPRO_TOL = 1e-9
REPRO_TERMS = {"representation": "rf_representation", "outcomes": "rf_outcomes", "gap_squares": "rf_gap"}


def terms() -> Dict[str, Dict[str, float]]:
    M0 = dc.M0
    return {
        "no_effect": {M0: 1.0},
        "mse_S_lat": {S_LAT: 1.0}, "mse_F_lat": {F_LAT: 1.0}, "mse_S_cov": {S_COV: 1.0}, "mse_F_cov": {F_COV: 1.0},
        "floor": {F_COV: 1.0},
        "description_alone": {F_LAT: 1.0, F_COV: -1.0},
        "outcomes_alone": {S_COV: 1.0, F_COV: -1.0},
        "together": {S_LAT: 1.0, F_LAT: -1.0, S_COV: -1.0, F_COV: 1.0},
        "gap_three": {F_LAT: 1.0, S_COV: -1.0},
        "rf_representation": {F_LAT: 1.0}, "rf_outcomes": {S_LAT: 1.0, F_LAT: -1.0},
        "rf_gap": {F_LAT: 2.0, S_LAT: -1.0},
        "of_outcomes": {S_COV: 1.0}, "of_representation": {S_LAT: 1.0, S_COV: -1.0},
        "of_gap": {S_LAT: 1.0, S_COV: -2.0},
    }


def cov_files(root: str, rule: str) -> Tuple[Dict[Tuple[str, int], str], List[str]]:
    """{(split, k): prediction file} of the rule's 32 trial runs, and problems."""
    sub = "disconnectome-validation" if rule == "default" else f"disconnectome+{rule}-validation"
    out, problems = {}, []
    for sp in SPLITS:
        for k in range(1, hs.N_DEFICITS + 1):
            name = f"CEIL_truecov2_{sp}_{k:02d}"
            run = os.path.join(root, rule, name)
            if not os.path.exists(os.path.join(run, "DONE")):
                problems.append(f"{rule} {name}: not done")
                continue
            f = glob.glob(os.path.join(glob.escape(run), sp, "replica", name, name, "seed0", sub,
                                       "replica_predictions.csv.gz"))
            if len(f) != 1:
                problems.append(f"{rule} {name}: {len(f)} prediction files")
            else:
                out[(sp, k)] = f[0]
    return out, problems


def read_cov(files: Dict[Tuple[str, int], str]):
    """The coverage runs' rows, estimators renamed cov:one / cov:oracle; problems."""
    import pandas as pd

    frames, problems, seen = [], [], {sp: set() for sp in SPLITS}
    for (sp, k), f in sorted(files.items()):
        head = pd.read_csv(os.path.join(os.path.dirname(f), "replica_headline.csv")).iloc[0]
        if str(head["modality"]) != sp or not TRIAL_RE.match(str(head["eid"])) or \
                TRIAL_RE.match(str(head["eid"])).groups() != (sp, f"{k:02d}"):
            problems.append(f"{sp} {k:02d}: headline names {head['eid']} / {head['modality']}")
            continue
        p = pd.read_csv(f)
        p = p[p["classifier"] == "tabpfn"]
        if sorted(p["learner"].unique()) != ["one", "oracle"]:
            problems.append(f"{sp} {k:02d}: learners {sorted(p['learner'].unique())}")
            continue
        if p["deficit"].nunique() != 1 or p["fold"].nunique() != hs.N_FOLDS:
            problems.append(f"{sp} {k:02d}: {p['deficit'].nunique()} deficits, {p['fold'].nunique()} folds")
            continue
        dn = str(p["deficit"].iloc[0])
        if dn in seen[sp]:
            problems.append(f"{sp}: deficit {dn} in two trial runs")
        seen[sp].add(dn)
        r = pd.read_csv(os.path.join(os.path.dirname(f), "replica_results.csv"))
        r = r[(r["classifier"] == "tabpfn") & r["learner"].isin(["one", "oracle"])]
        q = p.copy()
        q["se"] = (q["tau_hat"] - (2.0 * q["y_true"] - 1.0)) ** 2
        g = q.groupby(["deficit", "fold", "learner"])["se"].mean().pow(0.5).rename("root").reset_index()
        m = g.merge(r[["deficit", "fold", "learner", "pehe_paper"]], on=["deficit", "fold", "learner"], how="outer")
        if m.isna().any(axis=1).any() or len(m) != 2 * hs.N_FOLDS or \
                float((m["root"] - m["pehe_paper"]).abs().max()) > hs.ROOT_TOL:
            problems.append(f"{sp} {k:02d}: root errors from the predictions do not equal pehe_paper")
            continue
        p = p.copy()
        p["modality"], p["estimator"] = sp, "cov:" + p["learner"].astype(str)
        frames.append(p)
    for sp in SPLITS:
        if len(seen[sp]) != hs.N_DEFICITS:
            problems.append(f"{sp}: {len(seen[sp])} distinct deficits in the coverage runs")
    if not frames:
        return None, problems + ["no coverage rows"]
    d = pd.concat(frames, ignore_index=True)
    if d.duplicated(["modality", "deficit", "fold", "filename", "estimator"]).any():
        problems.append("coverage rows appear twice")
    return d, problems


def combine(lat, cov) -> Tuple[object, List[str]]:
    """Latent rows plus the coverage rows repeated for every seed; problems if the images differ."""
    import pandas as pd

    key = ["modality", "deficit", "fold", "filename"]
    ck = set(map(tuple, cov.loc[cov["estimator"] == S_COV, key].astype(str).to_numpy()))
    problems = []
    for s in SEEDS:
        lk = set(map(tuple, lat.loc[(lat["estimator"] == S_LAT) & (lat["seed"] == s), key].astype(str).to_numpy()))
        if lk != ck:
            problems.append(f"seed {s}: the coverage runs score {len(ck - lk)} images the latent runs do not, and "
                            f"miss {len(lk - ck)}")
    cols = key + ["estimator", "y_true", "tau_hat"]
    rep = [cov[cols].assign(seed=s) for s in SEEDS]
    return pd.concat([lat[cols + ["seed"]]] + rep, ignore_index=True), problems


def read_rule(rows, patients, n_boot: int, seed: int, rule: str):
    """(by_trial, absolute, shares, layout) for one rule, from ``combine``'s rows."""
    w, dropped = dc.image_table(rows, F_LAT)
    if dropped:
        raise SystemExit(f"{rule}: estimators {dropped} do not cover every (split, seed)")
    estimators = [dc.M0] + sorted(c for c in w.columns if c not in dc.IMAGE_KEY + [dc.M0])
    if estimators != [dc.M0] + sorted([S_LAT, F_LAT, S_COV, F_COV]):
        raise SystemExit(f"{rule}: estimators {estimators}")
    t = terms()
    layout = dc.Layout(w, patients, estimators)
    blank = layout.n_images() < dc.MIN_TEST_TRIAL
    V, by_trial = dc.trial_terms(layout, t, blank)
    point = dc.pooled(V, layout)[0]
    boot_t = dc.trial_bootstrap(V, layout, n_boot, seed)
    boot_p = dc.patient_bootstrap(layout, t, blank, n_boot, seed)
    ab, sh = dc.summarise(point, boot_t, boot_p, V, layout, t, rule, dc.LEVEL, ("no_effect", "mse_S_lat"))
    return by_trial, ab, sh, layout


def check_reproduction(ab, rule: str, table) -> List[str]:
    """The description-first terms equal the squares reading's values and intervals."""
    if rule not in set(table["rule"]):
        return [f"{rule}: not in the squares table"]
    q = table[table["rule"] == rule].set_index("term")
    a = ab.set_index("term")
    problems = []
    for old, new in REPRO_TERMS.items():
        for col in ("value", "lo", "hi", "lo_patients", "hi_patients"):
            if not abs(float(a.loc[new, col]) - float(q.loc[old, col])) <= REPRO_TOL:
                problems.append(f"{rule}: {new} {col} does not reproduce the squares reading")
    return problems


def verdict(lo, hi, plo, phi, rule: str) -> str:
    return hs.verdict(lo, hi, plo, phi, rule)


def both_orders(v_rf: str, v_of: str, rule: str) -> str:
    if rule == "null":
        return "not read"
    if v_rf == v_of and v_rf != "no difference shown":
        return v_rf
    if {v_rf, v_of} == {"representation larger", "outcomes larger"}:
        return "depends on the order"
    return "no difference shown"


def _md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lat-root", default="/scratch0/ccornejo/paperB_30dec/h2",
                    help="the 18 stored H2 runs (as h2_squares --root)")
    ap.add_argument("--cov-root", default="/scratch0/ccornejo/paperB_1jan/three/cov",
                    help="the coverage runs: <rule>/CEIL_truecov2_<split>_<k>/...")
    ap.add_argument("--out", default="/scratch0/ccornejo/paperB_1jan/three/out")
    ap.add_argument("--patients", default="/scratch0/ccornejo/my/g1_rerun/in/export_bcb/fold_table.csv")
    ap.add_argument("--squares-table", default="/scratch0/ccornejo/paperB_31dec/squares/out/h2_squares_absolute.csv",
                    help="the squares reading's absolute table, which the description-first terms must reproduce")
    ap.add_argument("--boot", type=int, default=dc.B_DEFAULT)
    ap.add_argument("--seed", type=int, default=dc.SEED_DEFAULT)
    ap.add_argument("--check-only", action="store_true", help="run the checks, print nothing of the values")
    a = ap.parse_args(argv)
    import pandas as pd

    problems, data, inputs = [], {}, []
    for rule in RULES:
        lfiles, pr = hs.run_files(a.lat_root, rule)
        problems += pr
        cfiles, pc = cov_files(a.cov_root, rule)
        problems += pc
        if pr or pc:
            continue
        lat, _ = dc.read_predictions(lfiles)
        problems += [f"{rule} (latent): {p}" for p in hs.check_rule(lat, lfiles)]
        cov, pcv = read_cov(cfiles)
        problems += [f"{rule} (coverages): {p}" for p in pcv]
        if cov is None or pcv:
            continue
        both, pb = combine(lat, cov)
        problems += [f"{rule}: {p}" for p in pb]
        data[rule] = both
        inputs += lfiles + list(cfiles.values())
    if problems:
        print("checks failed:\n  " + "\n  ".join(problems))
        sys.exit(1)
    if not os.path.exists(a.squares_table):
        print(f"checks failed:\n  the squares table is missing: {a.squares_table}")
        sys.exit(1)
    table = pd.read_csv(a.squares_table, keep_default_na=False)
    patients = dc.load_patients(a.patients)
    results = {}
    for rule in RULES:
        bt, ab, sh, layout = read_rule(data[rule], patients, a.boot, a.seed, rule)
        problems += check_reproduction(ab, rule, table)
        v = ab.set_index("term")["value"]
        if rule != "null" and not v["floor"] < FLOOR_FRACTION * v["mse_F_lat"]:
            problems.append(f"{rule}: the fit to the true effects on the true coverages is not near zero")
        results[rule] = (bt, ab, sh, layout)
    if problems:
        print("checks failed:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print(f"checks passed: {len(inputs)} prediction files, {len(RULES)} rules; latent runs 3 seeds x 2 splits, "
          f"coverage runs 32 trials; the same images in every (seed, split, deficit, fold); root errors equal "
          f"pehe_paper within {hs.ROOT_TOL:g}; the description-first terms reproduce the squares reading within "
          f"{REPRO_TOL:g}; the floor is below {FLOOR_FRACTION:g} of the fit on the latent variables under every rule "
          f"with an effect")
    if a.check_only:
        return

    absolute, shares, counts, by_trial = [], [], [], []
    for rule in RULES:
        bt, ab, sh, layout = results[rule]
        ab.insert(0, "rule", rule); sh.insert(0, "rule", rule); bt.insert(0, "rule", rule)
        absolute.append(ab); shares.append(sh); by_trial.append(bt)
        g = ab.set_index("term")
        vd = {k: verdict(g.loc[t, "lo"], g.loc[t, "hi"], g.loc[t, "lo_patients"], g.loc[t, "hi_patients"], rule)
              for k, t in (("rf", "rf_gap"), ("of", "of_gap"), ("three", "gap_three"))}
        ok = bt[["description_alone", "outcomes_alone"]].notna().all(axis=1)
        counts.append(dict(rule=rule, name=NAME[rule], trials=int(ok.sum()),
                           trials_outcomes_larger_representation_first=int(
                               (bt.loc[ok, "rf_outcomes"] > bt.loc[ok, "rf_representation"]).sum()),
                           trials_outcomes_larger_outcomes_first=int(
                               (bt.loc[ok, "of_outcomes"] > bt.loc[ok, "of_representation"]).sum()),
                           trials_outcomes_larger_three_parts=int(
                               (bt.loc[ok, "outcomes_alone"] > bt.loc[ok, "description_alone"]).sum()),
                           verdict_representation_first=vd["rf"], verdict_outcomes_first=vd["of"],
                           verdict_three_parts=vd["three"], verdict_both_orders=both_orders(vd["rf"], vd["of"], rule),
                           patients=int(len(layout.patients))))
    os.makedirs(a.out, exist_ok=True)
    keep = ["rule", "modality", "deficit", "n_images", "n_seeds"] + list(terms())
    pd.concat(by_trial)[keep].to_csv(os.path.join(a.out, "h2_three_by_trial.csv"), index=False)
    pd.concat(absolute).to_csv(os.path.join(a.out, "h2_three_absolute.csv"), index=False)
    pd.concat(shares).to_csv(os.path.join(a.out, "h2_three_shares.csv"), index=False)
    pd.DataFrame(counts).to_csv(os.path.join(a.out, "h2_three_counts.csv"), index=False)
    here = os.path.dirname(os.path.abspath(__file__))
    commit = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    common = os.path.commonpath([os.path.abspath(f) for f in inputs])
    prov = dict(stage="h2_three_parts", commit=commit,
                code_md5={"h2_three_parts.py": _md5(os.path.abspath(__file__)), "h2_squares.py": _md5(hs.__file__),
                          "decomposition.py": _md5(dc.__file__)},
                inputs={os.path.relpath(os.path.abspath(f), common).replace(os.sep, "/"): _md5(f) for f in inputs},
                patients_table_md5=_md5(a.patients), squares_table_md5=_md5(a.squares_table), boot=a.boot,
                seed=a.seed, level=dc.LEVEL, numpy=np.__version__, pandas=pd.__version__,
                note="H2 in three parts: the two stored fits on the latent variables and the two on each trial's "
                     "true coverages; the 30 Dec root reading and the 31 Dec squares reading stand")
    with open(os.path.join(a.out, "provenance_h2_three.json"), "w") as f:
        json.dump(prov, f, indent=1)
    print(f"written: {a.out}")


if __name__ == "__main__":
    main()
