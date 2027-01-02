"""Paper B, row 12 (design on BOARD 2, 1 Jan 2027, 23:52): the Neuro-CausalPFN against TabPFN-3.5 as S-learner
with equal numbers of copies, on the validation images, encoder seed 0.

    python -m ncpfold.row12_read --runs R --refs row12_refs.csv --out O [--stage 1] [--check-only]

TabPFN-3.5 averages 8 copies of itself in every fit; the network predicts from one pass. The runs (runner
``qsub/paperB_row12/pb_row12_runner_bc.sh``) score both with 1 copy and with 8 (the network: the identity and 7 random
rotations of its latent variables), under the sharp rule and the rule with no effect, for the network retrained on all
King's lesions with the current prior (``full``) and with the second prior (``nullweak``), model seeds 0 to 3.

Layout under ``--runs``: ``<kind>_c<copies>/<rule>/<name>/<split>/replica/*/*/seed0/*validation/replica_results.csv``
with kind ``tab`` (name ``tabpfn``; classifier tabpfn, learner one) or ``net`` (name ``<prior>_s<seed>``; classifier
pfn, learner in_context), rule ``sharp`` or ``null``, copies 1, 2 (network only, with per-image predictions) or 8.

Checks, before anything is read (``--check-only`` stops after them; ``--stage 1`` checks only what stage 1 ran and
reads nothing): every run present with 16 deficits x 10 folds; TabPFN-3.5 with 8 copies and the network's single pass
reproduce the stored values of ``--refs`` (rule, estimator, split, deficit, pehe_paper: rows 5 and 6 and the H2 runs)
within 0.0005 per rule, split and deficit. Exits 1 if any fails.

The reading, in the form of 28 Dec. Error = the root effect error per fold (pehe_paper), averaged over folds. Per
rule, prior and number of copies: network minus TabPFN-3.5, per deficit averaged over the two splits and the 4 model
seeds; its mean over the 16 deficits with a 95 % t interval (df 15); "lower" or "higher" only when that interval
excludes zero and both splits' means share its sign, else "no difference shown"; and a 95 % t interval across the 4
model seeds (df 3). Also each model's change from 1 copy to 8, and the change of the gap (8 copies minus 1 copy). No
pass mark. Described beside them: the 4 model seeds averaged image by image, 2 copies each (8 in all), against
TabPFN-3.5 with 8 copies.

Writes aggregates only (no image names, no per-image values): row12_errors.csv, row12_contrasts.csv,
provenance_row12.json.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

RULES = ["sharp", "null"]
SPLITS = ["receptor", "genetics"]
PRIORS = ["full", "nullweak"]
SEEDS = [0, 1, 2, 3]
N_DEFICITS, N_FOLDS = 16, 10
TOL = 0.0005
T15, T3 = 2.131449545559323, 3.182446305284263      # 97.5 % quantiles of Student's t, df 15 and df 3


def _file(runs: str, kind: str, copies: int, rule: str, name: str, split: str, what: str) -> Optional[str]:
    f = glob.glob(os.path.join(glob.escape(os.path.join(runs, f"{kind}_c{copies}", rule, name, split)), "replica",
                               "*", "*", "seed0", "*validation", what))
    return f[0] if len(f) == 1 else None


def read_run(runs, kind, copies, rule, name):
    """(frame split x deficit -> mean error over folds, problems)."""
    import pandas as pd

    clf, lrn = ("tabpfn", "one") if kind == "tab" else ("pfn", "in_context")
    rows, problems = [], []
    for sp in SPLITS:
        f = _file(runs, kind, copies, rule, name, sp, "replica_results.csv")
        if f is None:
            problems.append(f"{kind} c{copies} {rule} {name} {sp}: no result file")
            continue
        r = pd.read_csv(f)
        r = r[(r["classifier"] == clf) & (r["learner"] == lrn)]
        if r["deficit"].nunique() != N_DEFICITS or r.groupby("deficit")["fold"].nunique().min() != N_FOLDS \
                or r["pehe_paper"].isna().any():
            problems.append(f"{kind} c{copies} {rule} {name} {sp}: not {N_DEFICITS} deficits x {N_FOLDS} folds")
            continue
        g = r.groupby("deficit")["pehe_paper"].mean()
        rows.extend(dict(split=sp, deficit=d, error=float(v)) for d, v in g.items())
    return pd.DataFrame(rows), problems


def planned(stage: int) -> List[Tuple[str, int, str, str]]:
    """(kind, copies, rule, name) of the runs of stage 1 (the two checks) or of both stages."""
    nets = [f"{p}_s{s}" for p in PRIORS for s in SEEDS]
    out = [("tab", 8, r, "tabpfn") for r in RULES] + [("net", 1, r, n) for r in RULES for n in nets]
    if stage >= 2:
        out += [("tab", 1, r, "tabpfn") for r in RULES] + [("net", c, r, n) for c in (2, 8) for r in RULES for n in nets]
    return out


def check_refs(data: Dict, refs) -> List[str]:
    """TabPFN-3.5 with 8 copies and the network's single pass reproduce the stored values."""
    problems = []
    ref = refs.set_index(["rule", "estimator", "split", "deficit"])["pehe_paper"].sort_index()
    for (kind, copies, rule, name), d in data.items():
        if (kind, copies) not in (("tab", 8), ("net", 1)):
            continue
        est = "tabpfn_s" if kind == "tab" else name
        try:
            want = ref.loc[rule, est]
        except KeyError:
            problems.append(f"{rule} {est}: not in the reference table")
            continue
        got = d.set_index(["split", "deficit"])["error"]
        if set(got.index) != set(want.index):
            problems.append(f"{rule} {est}: trials differ from the reference table")
            continue
        worst = float((got - want.reindex(got.index)).abs().max())
        if not worst < TOL:
            problems.append(f"{rule} {est}: differs from its stored value by up to {worst:.2e} (tolerance {TOL})")
    return problems


def t_interval(x: np.ndarray, q: float) -> Tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    m, h = float(x.mean()), q * float(x.std(ddof=1)) / np.sqrt(len(x))
    return m, m - h, m + h


def contrast(a, b, label: Dict, per_seed: Optional[np.ndarray] = None) -> Dict:
    """a, b: frames split x deficit -> error (a minus b). The 28 Dec form over the 16 deficits."""
    d = (a.set_index(["split", "deficit"])["error"] - b.set_index(["split", "deficit"])["error"])
    per_def = d.groupby(level="deficit").mean()
    by_split = d.groupby(level="split").mean()
    m, lo, hi = t_interval(per_def.to_numpy(), T15)
    same = bool((np.sign(by_split.to_numpy()) == np.sign(m)).all())
    word = "no difference shown"
    if lo > 0 and same:
        word = "higher"
    elif hi < 0 and same:
        word = "lower"
    row = dict(label, difference=m, lo=lo, hi=hi, **{sp: float(by_split[sp]) for sp in SPLITS}, wording=word,
               n_deficits=int(len(per_def)))
    if per_seed is not None:
        ms, los, his = t_interval(per_seed, T3)
        row.update(lo_model_seeds=los, hi_model_seeds=his)
    return row


def mean_runs(frames):
    import pandas as pd

    x = pd.concat(frames).groupby(["split", "deficit"], as_index=False)["error"].mean()
    return x


def pooled(frame) -> float:
    return float(frame.groupby("split")["error"].mean().mean())


def seed_ensemble(runs: str, rule: str, prior: str):
    """The 4 model seeds averaged image by image (2 copies each): frame split x deficit -> error; problems."""
    import pandas as pd

    rows, problems = [], []
    for sp in SPLITS:
        parts = []
        for s in SEEDS:
            f = _file(runs, "net", 2, rule, f"{prior}_s{s}", sp, "replica_predictions.csv.gz")
            if f is None:
                problems.append(f"net c2 {rule} {prior}_s{s} {sp}: no prediction file")
                continue
            p = pd.read_csv(f)
            p = p[(p["classifier"] == "pfn") & (p["learner"] == "in_context")]
            parts.append(p[["deficit", "fold", "filename", "y_true", "tau_hat"]].assign(model_seed=s))
        if len(parts) != len(SEEDS):
            continue
        p = pd.concat(parts)
        g = p.groupby(["deficit", "fold", "filename"]).agg(tau_hat=("tau_hat", "mean"), n=("model_seed", "nunique"),
                                                           y_lo=("y_true", "min"), y_hi=("y_true", "max")).reset_index()
        if (g["n"] != len(SEEDS)).any() or (g["y_lo"] != g["y_hi"]).any():
            problems.append(f"net c2 {rule} {prior} {sp}: the model seeds do not score the same images")
            continue
        g["se"] = (g["tau_hat"] - (2.0 * g["y_lo"] - 1.0)) ** 2
        e = g.groupby(["deficit", "fold"])["se"].mean().pow(0.5).groupby(level="deficit").mean()
        rows.extend(dict(split=sp, deficit=d, error=float(v)) for d, v in e.items())
    return pd.DataFrame(rows), problems


def _md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--refs", required=True, help="row12_refs.csv: rule, estimator, split, deficit, pehe_paper")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", type=int, default=2, choices=(1, 2), help="1: check stage 1's runs only, read nothing")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    import pandas as pd

    problems, data = [], {}
    for key in planned(a.stage):
        d, pr = read_run(a.runs, *key)
        problems += pr
        if not pr:
            data[key] = d
    refs = pd.read_csv(a.refs, keep_default_na=False)
    refs["pehe_paper"] = refs["pehe_paper"].astype(float)
    if not problems:
        problems += check_refs(data, refs)
    ens = {}
    if not problems and a.stage >= 2:
        for rule in RULES:
            for prior in PRIORS:
                e, pr = seed_ensemble(a.runs, rule, prior)
                problems += pr
                ens[(rule, prior)] = e
    if problems:
        print("checks failed:\n  " + "\n  ".join(problems))
        sys.exit(1)
    n_checked = sum(1 for k in data if (k[0], k[1]) in (("tab", 8), ("net", 1)))
    print(f"checks passed: {len(data)} runs complete ({N_DEFICITS} deficits x {N_FOLDS} folds x {len(SPLITS)} splits); "
          f"{n_checked} runs (TabPFN-3.5 with 8 copies, the networks' single pass) reproduce their stored values within "
          f"{TOL}")
    if a.check_only or a.stage < 2:
        return

    errors, contrasts = [], []
    for rule in RULES:
        tab = {c: data[("tab", c, rule, "tabpfn")] for c in (1, 8)}
        for c in (1, 8):
            errors.append(dict(rule=rule, model="tabpfn_s", copies=c, error=pooled(tab[c]),
                               **{sp: float(tab[c].set_index("split").loc[sp, "error"].mean()) for sp in SPLITS}))
        contrasts.append(contrast(tab[8], tab[1], dict(rule=rule, contrast="tabpfn_s: 8 copies minus 1", prior="")))
        for prior in PRIORS:
            net = {c: [data[("net", c, rule, f"{prior}_s{s}")] for s in SEEDS] for c in (1, 2, 8)}
            mean = {c: mean_runs(net[c]) for c in (1, 2, 8)}
            for c in (1, 2, 8):
                per = [pooled(x) for x in net[c]]
                errors.append(dict(rule=rule, model=f"network_{prior}", copies=c, error=pooled(mean[c]),
                                   **{sp: float(mean[c].set_index("split").loc[sp, "error"].mean()) for sp in SPLITS},
                                   model_seed_min=min(per), model_seed_max=max(per)))
            for c in (1, 8):
                per_seed = np.array([pooled(x) for x in net[c]]) - pooled(tab[c])
                contrasts.append(contrast(mean[c], tab[c], dict(rule=rule, prior=prior,
                                                                contrast=f"network minus tabpfn_s, {c} cop{'y' if c == 1 else 'ies'} each"),
                                          per_seed))
            contrasts.append(contrast(mean[8], mean[1], dict(rule=rule, prior=prior, contrast="network: 8 copies minus 1"),
                                      np.array([pooled(x8) - pooled(x1) for x8, x1 in zip(net[8], net[1])])))
            # the change of the gap: (network - tabpfn) at 8 copies minus the same at 1 copy
            g8 = mean[8].set_index(["split", "deficit"])["error"] - tab[8].set_index(["split", "deficit"])["error"]
            g1 = mean[1].set_index(["split", "deficit"])["error"] - tab[1].set_index(["split", "deficit"])["error"]
            zero = g1.reset_index().assign(error=0.0)
            contrasts.append(contrast((g8 - g1).rename("error").reset_index(), zero,
                                      dict(rule=rule, prior=prior, contrast="gap at 8 copies minus gap at 1 copy")))
            e = ens[(rule, prior)]
            errors.append(dict(rule=rule, model=f"network_{prior}_4_seeds_averaged", copies=8, error=pooled(e),
                               **{sp: float(e.set_index("split").loc[sp, "error"].mean()) for sp in SPLITS}))
            contrasts.append(contrast(e, tab[8], dict(rule=rule, prior=prior,
                                                      contrast="4 model seeds averaged (2 copies each) minus tabpfn_s with 8 copies")))
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(errors).to_csv(os.path.join(a.out, "row12_errors.csv"), index=False)
    pd.DataFrame(contrasts).to_csv(os.path.join(a.out, "row12_contrasts.csv"), index=False)
    here = os.path.dirname(os.path.abspath(__file__))
    commit = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    prov = dict(stage="row12_read", commit=commit, code_md5={"row12_read.py": _md5(os.path.abspath(__file__))},
                refs_md5=_md5(a.refs), runs=len(data), tolerance=TOL, numpy=np.__version__, pandas=pd.__version__,
                note="row 12: the network against TabPFN-3.5 as S-learner with equal numbers of copies; validation "
                     "images, encoder seed 0; design on BOARD 2, 1 Jan 2027, 23:52")
    with open(os.path.join(a.out, "provenance_row12.json"), "w") as f:
        json.dump(prov, f, indent=1)
    print(f"written: {a.out}")


if __name__ == "__main__":
    main()
