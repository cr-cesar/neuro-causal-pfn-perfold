"""Paper B's error decomposition on Paper A's encoder (Phase 1b), from the saved per-image predictions.

    python -m ncpfold.decomposition --preds <runs ...> --out <dir> [--patients fold_table.csv]

The Phase 1b twin of Phase 1's ``docs/requests/grid16/draft9/decomposition.py`` (core branch grid16-draft10,
commit c320dcd), with the same definitions. CPU only: it reads the ``replica_predictions.csv.gz`` files that
``ncpfold.score --save-predictions`` writes (and the ``replica_headline.csv`` beside each, for its modality and
seed), fits nothing and writes aggregates only (per trial and pooled; no image names, no per-image values).

A trial is (modality, network): 2 x 16 = 32 trials. Per trial, the mean squared effect error (MSE) over its scored
validation images, pseudo-folds pooled (sum of squared errors over the number of images), encoder seeds averaged;
a trial with fewer than 5 scored images is blanked (Phase 1's rule; the training side's >= 15 is the scorer's).
The effect error of an image is (tau_hat - tau)^2 with tau = 2 y_true - 1 in {-1, 0, +1}, the scale of pehe_paper.
Estimators are named ``classifier:learner`` as in the prediction files (``tabpfn:one`` = TabPFN-3.5 as S-learner).

  no_effect        MSE of M-0, predicting no effect: the spread of the true effects (mean tau^2)
  representation   MSE of M-e (``--rep``, default ``tabpfn:oracle``: TabPFN's regressor fitted to the true effects
                   of the training images, ``score --representation-term``). It estimates E[tau | Z] with its own
                   fitting error, so it is an UPPER BOUND on what the representation loses.
  outcomes         MSE(M-f1) - MSE(M-e): learning from one outcome per patient instead of the true effect
                   (M-f1 = ``--f1``, default ``tabpfn:one``)
  estimator_swap   MSE(M-f2) - MSE(M-f1): another estimator in place of TabPFN-3.5 as S-learner (M-f2 = ``--f2``,
                   default ``pfn:in_context``, the trained Neuro-Causal-PFN; left out when its rows are absent)
  estimation_<X>   MSE(X) - MSE(M-e) for every estimator X in the files; mse_<X> = MSE(X)
so that MSE(M-f2) = representation + outcomes + estimator_swap exactly, trial by trial and pooled.

With ``--distance`` (31 Dec 2026, the squared recount of H2), three more terms from the same per-image rows:
  distance         mean (tau_hat_f1 - tau_hat_rep)^2: how far the S-learner's predictions lie from the fit to the
                   true effects (the per-image column ``dist2``)
  leftover         outcomes - distance = 2 mean (tau_hat_f1 - tau_hat_rep)(tau_hat_rep - tau): twice the cross
                   term; zero if M-e were the best possible guess given Z
  gap_squares      representation - outcomes = 2 MSE(M-e) - MSE(M-f1): positive when the representation's part is
                   the larger in squares
and ``--share-over-f1`` adds each term's share of the S-learner's own squared error (mse_<f1>) beside its share of
no_effect (the shares table then gets a column ``over``).

Pooled: the mean over the networks of each modality, then the mean of the two modalities. Shares: each pooled
term over the pooled no_effect; absolute values beside them.

Intervals, 95 %, percentile, B = 10,000, seed 20261218:
  lo / hi                    paired bootstrap over the 32 trials: each draw resamples, with replacement, the 16
                             networks of each modality (stratified), and the same draw serves every term and
                             estimator (Phase 1's definition: networks in sorted order, one generator, receptor's
                             draws then genetics');
  lo_patients / hi_patients  paired bootstrap over patients: each draw resamples the patients with replacement (all
                             images of a drawn patient, as often as drawn; patients from ``--patients``, a table with
                             filename and group columns such as the validation fold table, else one image = one
                             patient), and recomputes every trial's MSE from the drawn images; the same draw serves
                             both modalities, every seed, term and estimator. Its own generator, same seed.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import subprocess
import warnings
from typing import Dict, List, Optional, Sequence

import numpy as np

B_DEFAULT = 10_000
SEED_DEFAULT = 20261218
LEVEL = 0.95
MIN_TEST_TRIAL = 5
SPLITS = ("receptor", "genetics")
M0 = "M-0"
DIST = "dist2"          # per-image (tau_hat_f1 - tau_hat_rep)^2, only with distance=True
IMAGE_KEY = ["modality", "seed", "deficit", "fold", "filename"]


# =========================================================================== reading
def prediction_files(paths: Sequence[str]) -> List[str]:
    out = []
    for p in paths:
        if os.path.isdir(p):
            fs = sorted(glob.glob(os.path.join(glob.escape(p), "**", "replica_predictions.csv.gz"), recursive=True))
            if not fs:
                raise SystemExit(f"{p}: no replica_predictions.csv.gz below it")
            out += fs
        elif os.path.isfile(p):
            out.append(p)
        else:
            raise SystemExit(f"{p}: no such file or folder")
    return sorted(set(out))


def read_predictions(files: Sequence[str]):
    """All prediction rows, tagged with the modality and seed of their run (its replica_headline.csv); one
    representation and one protocol across the files, and no image scored twice by one estimator."""
    import pandas as pd

    frames, runs = [], []
    for f in files:
        h = os.path.join(os.path.dirname(f), "replica_headline.csv")
        if not os.path.exists(h):
            raise SystemExit(f"{f}: no replica_headline.csv beside it (modality and seed unknown)")
        head = pd.read_csv(h).iloc[0]
        d = pd.read_csv(f)
        d["modality"], d["seed"] = str(head["modality"]), int(head["seed"])
        runs.append({"eid": str(head["eid"]), "label": str(head["label"]), "channel": str(head["channel"]),
                     "protocol": str(head["protocol"]), "task": str(head["task"])})
        frames.append(d)
    for key in ("eid", "label", "channel", "protocol", "task"):
        vals = sorted({r[key] for r in runs})
        if len(vals) > 1:
            raise SystemExit(f"the prediction files mix {key}s {vals}: decompose one representation and "
                             "one protocol at a time")
    d = pd.concat(frames, ignore_index=True)
    bad = sorted(set(d["modality"]) - set(SPLITS))
    if bad:
        raise SystemExit(f"unknown modality {bad}")
    d["estimator"] = d["classifier"].astype(str) + ":" + d["learner"].astype(str)
    dup = d.duplicated(IMAGE_KEY + ["estimator"])
    if dup.any():
        raise SystemExit(f"{int(dup.sum())} prediction rows appear twice (same image, trial and estimator)")
    return d, runs[0]


def image_table(d, rep: str, distance_of: Optional[str] = None):
    """Wide table: one row per scored image of a trial and seed (IMAGE_KEY), one squared effect error column per
    estimator, plus M-0. Estimators must cover exactly the images the representation term covers in every
    (modality, seed); an estimator absent from some (modality, seed) is dropped (returned). With ``distance_of``
    (an estimator, M-f1), also the column DIST = (tau_hat of distance_of - tau_hat of rep)^2 per image."""
    full = set(zip(d["modality"], d["seed"]))
    have = {e: set(zip(x["modality"], x["seed"])) for e, x in d.groupby("estimator")}
    if rep not in have:
        raise SystemExit(f"no rows of the representation term {rep!r}: score with --representation-term")
    dropped = sorted(e for e, g in have.items() if g != full)
    d = d[~d["estimator"].isin(dropped)].copy()
    tau = 2.0 * d["y_true"].to_numpy(dtype=float) - 1.0
    d["se"] = (d["tau_hat"].to_numpy(dtype=float) - tau) ** 2
    w = d.pivot(index=IMAGE_KEY, columns="estimator", values="se")
    if w.isna().any().any():
        bad = w.columns[w.isna().any()].tolist()
        raise SystemExit(f"estimators {bad} do not score the same images as the others in some trial "
                         f"({int(w.isna().any(axis=1).sum())} image rows differ)")
    yt = d.pivot(index=IMAGE_KEY, columns="estimator", values="y_true")
    if (yt.max(axis=1) - yt.min(axis=1)).abs().max() > 0:
        raise SystemExit("the prediction files disagree on the true effect of some images")
    w[M0] = (2.0 * yt.iloc[:, 0] - 1.0) ** 2
    if distance_of is not None:
        if distance_of not in w.columns:
            raise SystemExit(f"--distance needs the rows of {distance_of!r} in every (modality, seed)")
        th = d[d["estimator"].isin([distance_of, rep])].pivot(index=IMAGE_KEY, columns="estimator",
                                                              values="tau_hat")
        th = th.reindex(w.index)
        w[DIST] = (th[distance_of].to_numpy(dtype=float) - th[rep].to_numpy(dtype=float)) ** 2
    return w.reset_index(), dropped


def term_map(estimators: Sequence[str], rep: str, f1: str, f2: str,
             distance: bool = False) -> Dict[str, Dict[str, float]]:
    """term -> {estimator: coefficient}: every term is a linear combination of estimator MSEs (and, with
    ``distance``, of the per-image column DIST)."""
    terms: Dict[str, Dict[str, float]] = {"no_effect": {M0: 1.0}, "representation": {rep: 1.0}}
    if f1 in estimators:
        terms["outcomes"] = {f1: 1.0, rep: -1.0}
        if f2 in estimators:
            terms["estimator_swap"] = {f2: 1.0, f1: -1.0}
        if distance and DIST in estimators:
            terms["distance"] = {DIST: 1.0}
            terms["leftover"] = {f1: 1.0, rep: -1.0, DIST: -1.0}
            terms["gap_squares"] = {rep: 2.0, f1: -1.0}
    for x in estimators:
        if x not in (M0, DIST):
            terms[f"mse_{x}"] = {x: 1.0}
    for x in estimators:
        if x not in (M0, rep, DIST):
            terms[f"estimation_{x}"] = {x: 1.0, rep: -1.0}
    return terms


# =========================================================================== per trial
class Layout:
    """Trials (modality, deficit), seeds, estimators and patients, in fixed orders, and per-patient sums."""

    def __init__(self, w, patients: Optional[Dict[str, str]], estimators: Sequence[str]):
        self.modalities = [m for m in SPLITS if m in set(w["modality"])]
        self.deficits = {m: sorted(w.loc[w["modality"] == m, "deficit"].unique()) for m in self.modalities}
        self.trials = [(m, dn) for m in self.modalities for dn in self.deficits[m]]
        self.seeds = sorted(w["seed"].unique().tolist())
        self.estimators = list(estimators)
        if patients is None:
            pid = w["filename"].astype(str).to_numpy()
        else:
            miss = sorted(set(w["filename"]) - set(patients))
            if miss:
                raise SystemExit(f"{len(miss)} scored images are not in the --patients table")
            pid = w["filename"].map(patients).astype(str).to_numpy()
        self.patients, p_idx = np.unique(pid, return_inverse=True)
        t_pos = {t: i for i, t in enumerate(self.trials)}
        s_pos = {s: i for i, s in enumerate(self.seeds)}
        t_idx = np.array([t_pos[(m, dn)] for m, dn in zip(w["modality"], w["deficit"])])
        s_idx = np.array([s_pos[s] for s in w["seed"]])
        P, S, T, E = len(self.patients), len(self.seeds), len(self.trials), len(self.estimators)
        cell = s_idx * T + t_idx                                   # (seed, trial) cell of each image row
        self.N = np.zeros((P, S * T))                              # images per patient and cell
        np.add.at(self.N, (p_idx, cell), 1.0)
        se = w[self.estimators].to_numpy(dtype=float)               # [rows, E]
        self.A = np.zeros((P, S * T, E))                            # squared errors per patient, cell, estimator
        np.add.at(self.A, (p_idx, cell), se)
        self.A = self.A.reshape(P, S * T * E)
        self.shape = (S, T, E)

    def mse(self, counts: np.ndarray) -> np.ndarray:
        """counts [b, P] (patient weights) -> MSE [b, T, E], seeds averaged (nan where a seed has no image)."""
        S, T, E = self.shape
        sse = (counts @ self.A).reshape(-1, S, T, E)
        n = (counts @ self.N).reshape(-1, S, T)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.where(n[..., None] > 0, sse / n[..., None], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(m, axis=1)

    def n_images(self) -> np.ndarray:
        """Scored images per trial (max over seeds, as Phase 1)."""
        S, T, _ = self.shape
        return self.N.sum(axis=0).reshape(S, T).max(axis=0)


def coef_matrix(layout: Layout, terms: Dict[str, Dict[str, float]]) -> np.ndarray:
    C = np.zeros((len(layout.estimators), len(terms)))
    e_pos = {e: i for i, e in enumerate(layout.estimators)}
    for k, (name, co) in enumerate(terms.items()):
        for e, c in co.items():
            C[e_pos[e], k] = c
    return C


def trial_terms(layout: Layout, terms, blank: np.ndarray):
    """Per trial, the terms (absolute, squared effect error): [T, K] and as a frame."""
    import pandas as pd

    mse = layout.mse(np.ones((1, len(layout.patients))))[0]       # [T, E]
    V = mse @ coef_matrix(layout, terms)
    V[blank] = np.nan
    out = pd.DataFrame(V, columns=list(terms))
    out.insert(0, "n_images", layout.n_images().astype(int))
    out.insert(0, "deficit", [dn for _, dn in layout.trials])
    out.insert(0, "modality", [m for m, _ in layout.trials])
    out.insert(3, "n_seeds", len(layout.seeds))
    return V, out


# =========================================================================== pooling and the bootstraps
def pooled(V: np.ndarray, layout: Layout, weights: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
    """V [b, T, K] (or [T, K]) -> pooled [b, K]: weighted nan-mean over each modality's networks, then the mean
    of the modalities. ``weights`` = per modality [b, n_networks] resampling counts (Phase 1's
    _pooled_from_counts); None = every network once."""
    V = V[None] if V.ndim == 2 else V
    per = []
    for m in layout.modalities:
        idx = [i for i, (mm, _) in enumerate(layout.trials) if mm == m]
        X = V[:, idx, :]
        w = np.ones((V.shape[0], len(idx))) if weights is None else weights[m]
        if w.shape[0] != X.shape[0]:
            X = np.broadcast_to(X, (w.shape[0],) + X.shape[1:])
        ok = np.isfinite(X)
        num = np.einsum("bn,bnk->bk", w, np.where(ok, X, 0.0))
        den = np.einsum("bn,bnk->bk", w, ok.astype(np.float64))
        with np.errstate(invalid="ignore", divide="ignore"):
            per.append(np.where(den > 0, num / den, np.nan))
    return np.mean(per, axis=0)


def trial_bootstrap(V: np.ndarray, layout: Layout, n_boot: int, seed: int) -> np.ndarray:
    """[n_boot, K]: Phase 1's paired bootstrap over the trials, stratified by modality, one generator."""
    rng = np.random.default_rng(seed)
    counts = {m: rng.multinomial(len(layout.deficits[m]), np.full(len(layout.deficits[m]),
                                                                  1.0 / len(layout.deficits[m])),
                                 size=n_boot).astype(np.float64) for m in layout.modalities}
    return pooled(V, layout, counts)


def patient_bootstrap(layout: Layout, terms, blank: np.ndarray, n_boot: int, seed: int,
                      chunk: int = 500) -> np.ndarray:
    """[n_boot, K]: paired bootstrap over patients (module docstring), its own generator seeded with ``seed``."""
    rng = np.random.default_rng(seed)
    P = len(layout.patients)
    C = coef_matrix(layout, terms)
    out = []
    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        counts = rng.multinomial(P, np.full(P, 1.0 / P), size=b).astype(np.float64)
        V = layout.mse(counts) @ C                                 # [b, T, K]
        V[:, blank, :] = np.nan
        out.append(pooled(V, layout))
    return np.concatenate(out, axis=0)


def summarise(point, boot_t, boot_p, V, layout: Layout, terms, label: str, level: float = LEVEL,
              share_over: Sequence[str] = ("no_effect",)):
    import pandas as pd

    a = (1.0 - level) / 2.0
    names = list(terms)
    k0 = names.index("no_effect")
    tagged = tuple(share_over) != ("no_effect",)   # more than the default denominator: say which one per row
    dens = [(o, names.index(o)) for o in share_over if o in names]
    by_mod = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for m in layout.modalities:
            idx = [i for i, (mm, _) in enumerate(layout.trials) if mm == m]
            by_mod[m] = np.nanmean(V[idx], axis=0)
    n_ok = np.isfinite(V).sum(axis=0)

    def q(x):
        return tuple(np.nanquantile(x, [a, 1 - a])) if np.isfinite(x).any() else (np.nan, np.nan)

    rows_abs, rows_sh = [], []
    for k, name in enumerate(names):
        if not np.isfinite(point[k]):
            continue
        lo, hi = q(boot_t[:, k]); plo, phi = q(boot_p[:, k])
        rows_abs.append(dict(representation=label, term=name, value=point[k], lo=lo, hi=hi,
                             lo_patients=plo, hi_patients=phi,
                             **{m: by_mod[m][k] if m in by_mod else np.nan for m in SPLITS},
                             trials=int(n_ok[k])))
        for over, kd in dens:
            if name in ("no_effect", over) or not point[kd] > 0:
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                sh_t = boot_t[:, k] / np.where(boot_t[:, kd] > 0, boot_t[:, kd], np.nan)
                sh_p = boot_p[:, k] / np.where(boot_p[:, kd] > 0, boot_p[:, kd], np.nan)
            slo, shi = q(sh_t); splo, sphi = q(sh_p)
            row = dict(representation=label, term=name, share=point[k] / point[kd], lo=slo, hi=shi,
                       lo_patients=splo, hi_patients=sphi)
            if tagged:
                row = dict(representation=label, term=name, over=over,
                           **{c: v for c, v in row.items() if c not in ("representation", "term")})
            rows_sh.append(row)
    return pd.DataFrame(rows_abs), pd.DataFrame(rows_sh)


def decompose(d, rep: str = "tabpfn:oracle", f1: str = "tabpfn:one", f2: str = "pfn:in_context",
              patients: Optional[Dict[str, str]] = None, n_boot: int = B_DEFAULT, seed: int = SEED_DEFAULT,
              label: str = "", level: float = LEVEL, distance: bool = False, share_over_f1: bool = False):
    """(by_trial, absolute, shares, info) from the prediction rows ``d`` (``read_predictions``). ``distance`` and
    ``share_over_f1``: the optional terms and shares of the module docstring (off: the output is unchanged)."""
    w, dropped = image_table(d, rep, distance_of=f1 if distance else None)
    estimators = [M0] + sorted(c for c in w.columns if c not in IMAGE_KEY + [M0])
    terms = term_map(estimators, rep, f1, f2, distance=distance)
    layout = Layout(w, patients, estimators)
    blank = layout.n_images() < MIN_TEST_TRIAL
    V, by_trial = trial_terms(layout, terms, blank)
    point = pooled(V, layout)[0]
    boot_t = trial_bootstrap(V, layout, n_boot, seed)
    boot_p = patient_bootstrap(layout, terms, blank, n_boot, seed)
    share_over = ("no_effect", f"mse_{f1}") if share_over_f1 else ("no_effect",)
    absolute, shares = summarise(point, boot_t, boot_p, V, layout, terms, label, level, share_over)
    notes = []
    if f1 not in estimators:
        notes.append(f"M-f1 ({f1}) absent: no outcomes or estimator_swap term")
    elif f2 not in estimators:
        notes.append(f"M-f2 ({f2}) absent: no estimator_swap term")
    info = dict(estimators=estimators, dropped=dropped, rep=rep, f1=f1, f2=f2, modalities=layout.modalities,
                seeds=layout.seeds, trials=len(layout.trials), trials_blanked=int(blank.sum()),
                n_patients=int(len(layout.patients)),
                patients_from="table" if patients is not None else "images",
                n_images={m: int(w.loc[(w["modality"] == m) & (w["seed"] == layout.seeds[0])].shape[0])
                          for m in layout.modalities},
                notes=notes)
    if distance:
        info["distance"] = f"(tau_hat {f1} - tau_hat {rep})^2"
    return by_trial, absolute, shares, info


# =========================================================================== main
def _md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_patients(path: Optional[str]) -> Optional[Dict[str, str]]:
    if not path:
        return None
    import pandas as pd

    t = pd.read_csv(path)
    if not {"filename", "group"} <= set(t.columns):
        raise SystemExit(f"{path}: needs filename and group columns")
    return dict(zip(t["filename"].astype(str), t["group"].astype(str)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preds", nargs="+", required=True,
                    help="replica_predictions.csv.gz files, or folders searched for them (one representation, "
                         "one protocol; any seeds; both modalities)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--patients", default=None,
                    help="table with filename and group columns (e.g. the validation fold table): the patients "
                         "the patient bootstrap resamples; default one image = one patient")
    ap.add_argument("--rep", default="tabpfn:oracle", help="the representation term M-e (classifier:learner)")
    ap.add_argument("--f1", default="tabpfn:one", help="M-f1, TabPFN-3.5 as S-learner")
    ap.add_argument("--f2", default="pfn:in_context", help="M-f2, the estimator swapped in for M-f1")
    ap.add_argument("--boot", type=int, default=B_DEFAULT)
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    ap.add_argument("--distance", action="store_true",
                    help="also the terms distance, leftover and gap_squares (module docstring)")
    ap.add_argument("--share-over-f1", action="store_true",
                    help="also each term's share of M-f1's squared error (shares table gets a column 'over')")
    a = ap.parse_args(argv)
    import pandas as pd

    files = prediction_files(a.preds)
    d, run = read_predictions(files)
    label = f"{run['eid']}|{run['label']}|{run['channel']}|{run['protocol']}"
    by_trial, absolute, shares, info = decompose(d, a.rep, a.f1, a.f2, load_patients(a.patients), a.boot,
                                                 a.seed, label, distance=a.distance,
                                                 share_over_f1=a.share_over_f1)
    os.makedirs(a.out, exist_ok=True)
    by_trial.to_csv(os.path.join(a.out, "decomposition_by_trial.csv"), index=False)
    absolute.to_csv(os.path.join(a.out, "decomposition_absolute.csv"), index=False)
    shares.to_csv(os.path.join(a.out, "decomposition_shares.csv"), index=False)
    here = os.path.dirname(os.path.abspath(__file__))
    commit = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    common = os.path.commonpath([os.path.abspath(f) for f in files]) if len(files) > 1 else os.path.dirname(
        os.path.abspath(files[0]))
    prov = dict(stage="decomposition_phase1b", commit=commit, code_md5=_md5(os.path.abspath(__file__)),
                inputs={os.path.relpath(os.path.abspath(f), common).replace(os.sep, "/"): _md5(f) for f in files},
                representation=label, boot=a.boot, seed=a.seed, level=LEVEL, min_test_trial=MIN_TEST_TRIAL,
                numpy=np.__version__, pandas=pd.__version__,
                note="the representation term is an upper bound (M-e carries its own fitting error)", **info)
    with open(os.path.join(a.out, "provenance_decomposition.json"), "w") as f:
        json.dump(prov, f, indent=1)
    show = absolute[absolute["term"].isin(["no_effect", "representation", "outcomes", "estimator_swap"])]
    print(json.dumps({"trials": info["trials"], "blanked": info["trials_blanked"], "seeds": info["seeds"],
                      "patients": info["n_patients"], "dropped": info["dropped"], "notes": info["notes"],
                      "pooled": {r.term: [round(r.value, 4), round(r.lo, 4), round(r.hi, 4),
                                          round(r.lo_patients, 4), round(r.hi_patients, 4)]
                                 for r in show.itertuples()}}))


if __name__ == "__main__":
    main()
