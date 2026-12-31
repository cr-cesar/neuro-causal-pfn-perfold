"""Paper B's further estimators (30 Dec 2026): seconds per fit on SYNTHETIC trials of the validation sizes,
and the processor-hours they imply. Scores nothing and reads no image: the latents are Gaussian noise with 50
columns, the allocation 1:1, the outcome binary with an effect on the first latent.

    python qsub/paperB_effest_timing.py --estimators causal_forest bcf xgb_tuned lr_tuned [causalpfn] \
        --n 400 1150 2600 4470 --n-test 50 [--sizes-from <replica_results.csv> ...]

Each estimator is timed on the scorer's own code path (``giles_replica``'s S-, T- and DR-learner functions for
the tuned models, the in-context call for the others). With ``--sizes-from`` (any earlier validation
``replica_results.csv`` of the same trials; only its ``n_train`` and ``n_test`` columns are read) the time of
one fit is interpolated log-log in n and summed over every (trial, fold) of the file, giving the hours of one
encoder seed under one rule.
"""
import argparse
import json
import os
import sys
import time

import numpy as np


def synthetic(n, n_test, d=50, seed=0):
    rng = np.random.default_rng(seed + n)
    X = rng.normal(size=(n, d)).astype(np.float32)
    Xq = rng.normal(size=(n_test, d)).astype(np.float32)
    W = rng.integers(0, 2, n)
    y_true = np.where(X[:, 0] > 0.5, 1.0, np.where(X[:, 0] < -0.5, 0.0, 0.5))    # Giles-like: right arm / either
    Y = ((y_true == 0.5) | (y_true == W)).astype(int)
    flip = rng.random(n) < 0.05                                                # a little noise, as under a rule
    Y = np.where(flip, 1 - Y, Y)
    return X, W, Y, Xq


def time_one(name, learner, X, W, Y, Xq, dr_folds=5):
    from neurocausalpfn.prior import giles_replica as gr

    t = time.time()
    if learner == "in_context":
        gr.ESTIMATORS[name](X, W, Y, Xq)
    elif learner == "one":
        gr._fit_predict_one_model(X, W, Y, Xq, name)
    elif learner == "two":
        gr._fit_predict_two_model(X, W, Y, Xq, name)
    elif learner == "dr":
        gr._fit_predict_dr(X, W, Y, Xq, name, dr_folds, 0)
    return time.time() - t


def interp_seconds(ns, secs, n):
    """Log-log interpolation (linear extrapolation in log space outside the range)."""
    ln, ls = np.log(ns), np.log(np.maximum(secs, 1e-3))
    if len(ns) == 1:
        return float(secs[0] * n / ns[0])
    b = np.polyfit(ln, ls, 1) if (n < ns[0] or n > ns[-1]) else None
    if b is not None:
        return float(np.exp(np.polyval(b, np.log(n))))
    return float(np.exp(np.interp(np.log(n), ln, ls)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estimators", nargs="+", required=True)
    ap.add_argument("--n", type=int, nargs="+", default=[400, 1150, 2600, 4470])
    ap.add_argument("--n-test", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--sizes-from", nargs="*", default=[])
    ap.add_argument("--json", default=None, help="write the timings here")
    a = ap.parse_args(argv)

    from ncpfold import effect_estimators as ee
    from neurocausalpfn.prior import giles_replica as gr

    plan = []
    for e in a.estimators:
        if e == "causalpfn":
            from neurocausalpfn.pfn.estimator import CausalPFNEstimator
            gr.register_estimator("causalpfn", CausalPFNEstimator())
            plan.append((e, "in_context"))
        elif e in ee.IN_CONTEXT:
            ee.register(e); plan.append((e, "in_context"))
        elif e in ee.FITTED:
            ee.register(e); plan += [(e, "one"), (e, "two"), (e, "dr")]
        else:
            sys.exit(f"unknown estimator {e}")
    threads = ee._threads()
    print(f"threads {threads} | host {os.uname().nodename if hasattr(os, 'uname') else '?'}", flush=True)
    out = {"threads": threads, "n": a.n, "n_test": a.n_test, "seconds": {}}
    for e, lr in plan:
        secs = []
        for n in a.n:
            X, W, Y, Xq = synthetic(n, a.n_test)
            ts = [time_one(e, lr, X, W, Y, Xq) for _ in range(a.repeats)]
            secs.append(min(ts))
            print(f"{e:14s} {lr:10s} n={n:5d} d=50 n_test={a.n_test}: {secs[-1]:8.2f} s per fit", flush=True)
        out["seconds"][f"{e}/{lr}"] = secs
    if a.sizes_from:
        import pandas as pd

        sizes = []
        for f in a.sizes_from:
            r = pd.read_csv(f)
            first = r.drop_duplicates(["deficit", "fold"])
            sizes += list(first["n_train"].astype(int))
        print(f"trial-folds per encoder seed and rule: {len(sizes)}; training patients summed: {sum(sizes)}")
        ns = np.array(a.n, dtype=float)
        hours = {}
        for key, secs in out["seconds"].items():
            tot = sum(interp_seconds(ns, np.array(secs), n) for n in sizes)
            hours[key] = tot / 3600.0
            print(f"{key:26s} {tot / 3600.0:7.2f} wall hours per seed and rule at {threads} threads "
                  f"= {tot * threads / 3600.0:7.1f} processor-hours")
        out["hours_per_seed_rule"] = hours
        out["trial_folds"] = len(sizes)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
