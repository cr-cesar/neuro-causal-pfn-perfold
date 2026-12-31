"""Paper B's further estimators (Board, 30 Dec 2026: Claude's entry of 22:26 and block A2 of 22:43,
both confirmed by Gladys at about 22:58). Each one reads the same latents, trials and folds as every other
estimator of ``python -m ncpfold.score`` and is scored with the same effect error (``pehe_paper``):

``causal_forest``  the causal forest of Wager and Athey (2018) as in generalised random forests (Athey,
    Tibshirani and Wager 2019), through econml's ``CausalForestDML``: the chance of treatment is KNOWN (0.5,
    the trials randomise 1:1), the outcome is residualised on a regression forest that is cross-fitted inside
    the trial's training patients, and the final forest is honest. Scored as an in-context estimator (learner
    ``in_context``): tau_hat enters the scorer as p1 = tau_hat, p0 = 0, like the DR-learner.
``bcf``  the Bayesian causal forest of Hahn, Murray and Carvalho (2020) through stochtree's ``BCFModel``
    (>= 0.4), with the same known chance. The outcome is binary, so the model has stochtree's probit link;
    the score is the posterior mean over the draws of the difference in risk on the probability scale,
    Phi(mu(x) + tau(x)) - Phi(mu(x)) as the library returns it with ``scale="probability"``, never the
    effect on the probit scale.
``xgb_tuned``  XGBoost, tuned only inside the patients it is fitted on (the trial's training patients, an arm
    of them for the T-learner, a cross-fitting fold of them for the DR-learner's outcome models), by inner
    cross-validation over the grid ``XGB_GRID``; the best setting is refitted on all of them. Scored with the
    S-, T- and DR-learners (``--learners one two dr --dr-bases xgb_tuned``); its regressor twin, tuned the
    same way on squared error, is the DR-learner's final stage.
``lr_tuned``  logistic regression (L2, as the scorer's own) with its penalty C chosen in the same way over
    ``LR_C_GRID``; twin: ridge regression with alpha = 1 / C over the same grid.

CausalPFN as released is the scorer's existing ``--estimators causalpfn`` (``neurocausalpfn.pfn.estimator``).

All settings below are FIXED BEFORE ANY SCORE (30 Dec 2026) and are written into every headline row and
``images_scored.json`` of a run that uses them. Nothing here is chosen on scored images: every tuning step
sees only the patients the model is fitted on.

Use: ``python -m ncpfold.score ... --estimators causal_forest bcf xgb_tuned lr_tuned --only-estimators
--learners one two dr --dr-bases xgb_tuned lr_tuned``; any subset works, and ``--rule null`` scores them under
the rule with no effect. ``register(name)`` is the one entry point, so ``ncpfold.external`` can list the same
names through its own ``--estimators``.

Diagnostics (environment variables, off by default; aggregates only, never an image name):
``NCPFOLD_TUNING_LOG=<file>``: one JSON line per tuned fit (model, number of patients, chosen setting).
``NCPFOLD_BCF_RUNS=<k>``: fit the Bayesian causal forest k times per trial-fold, as k INDEPENDENT runs of the
main setting: separate fits, each with its own random seed (``seed + j``, j = 0..k-1; run 0 is the main
scoring's fit) and so its own grow-from-root start and its own chain, then score the pooled draws
(audit of 31 Dec 2026, point 6: stochtree's own ``num_chains`` starts every chain from one grow-from-root
run, so chains that agree with one another cannot show slow mixing);
``NCPFOLD_BCF_DIAG=<file>``: with k >= 2, one JSON line per fit with split R-hat and effective sample sizes
across the k runs, of the mean difference in risk over the evaluation images and of each image's difference
in risk (median and worst over images), and the spread of the k runs' posterior means. Used by the
convergence check on a few trials, not by the main scoring. (``NCPFOLD_BCF_CHAINS``, stochtree's chains
from one run, is withdrawn: setting it is an error.)
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PROPENSITY = 0.5          # every virtual trial allocates 1:1 at random (giles_replica.GilesTrial, trial_rules)
SEED = 0                  # the estimators' own seed, the same in every trial (the DR-learner's folds use 0 too)

# --------------------------------------------------------------------------- #
# Fixed settings (30 Dec 2026, before any score). The validation trials have
# 387 to 4,470 training patients (median about 1,150) and 3 to 112 evaluation
# images per fold (93 to 971 per trial over the 10 folds).
# --------------------------------------------------------------------------- #
# Causal forest. GRF's defaults where they exist (2,000 trees, half-samples,
# mtry = min(ceil(sqrt(p) + 20), p) = 28 of the 50 latents, balance tolerance
# 0.45 as alpha = 0.05), with leaves of at least 10 patients in each honest half
# instead of 5: with 1:1 allocation a leaf of 10 holds both arms with
# probability 1 - 2 * 0.5 ** 10 > 0.998, so a leaf effect is almost never an
# extrapolation, while trials of a few hundred patients still split several
# levels deep. The outcome model is a random forest (500 trees, leaves >= 5,
# mtry 28), cross-fitted over 5 folds of the training patients.
CAUSAL_FOREST: Dict = {
    "library": "econml.dml.CausalForestDML", "n_estimators": 2000, "min_samples_leaf": 10,
    "max_samples": 0.5, "max_features": "min(ceil(sqrt(p) + 20), p) = 28 for p = 50", "honest": True, "criterion": "mse", "min_balancedness_tol": 0.45,
    "max_depth": None, "inference": False, "drate": False, "cv": 5, "propensity": PROPENSITY,
    "model_y": "sklearn RandomForestRegressor(n_estimators=500, min_samples_leaf=5, max_features=mtry)",
    "random_state": SEED,
}
# Bayesian causal forest. stochtree's defaults for its two forests (250 trees
# for the prognostic part, 100 for the effect, its default tree priors), 10
# grow-from-root sweeps to start the chain, 1,000 burn-in draws discarded, 1,000
# draws kept, one chain, one thread. Binary outcome with probit link. The known
# chance 0.5 is the same for every patient, so it is not added as a covariate;
# adaptive coding off (the library's default).
BCF: Dict = {
    "library": "stochtree.BCFModel", "num_gfr": 10, "num_burnin": 1000, "num_mcmc": 1000, "keep_every": 1,
    "num_chains": 1, "num_trees_mu": 250, "num_trees_tau": 100, "outcome_model": "binary, probit link",
    "propensity_covariate": "none", "adaptive_coding": False, "num_threads": 1, "propensity": PROPENSITY,
    "random_seed": SEED,
    "score": "posterior mean of P(Y=1|x,1) - P(Y=1|x,0), each from predict(scale='probability')",
}
# XGBoost, tuned inside the patients it is fitted on. One 400-tree fit per
# (depth, learning rate) and inner fold is read at 50, 100, 200 and 400 trees,
# so the 24 settings cost 6 fits per inner fold. Loss: log loss (classifier),
# squared error (regressor twin). Ties go to the first setting in grid order
# (shallower, slower, fewer trees first).
XGB_GRID: Dict = {"max_depth": (2, 4, 6), "learning_rate": (0.03, 0.1), "n_estimators": (50, 100, 200, 400)}
XGB_FIXED: Dict = {"subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 1.0, "reg_lambda": 1.0,
                   "tree_method": "hist", "max_bin": 256}
XGB_INNER_FOLDS = 3
# Logistic regression: the scorer's own model (L2 penalty, lbfgs, no scaling of
# the latents) with C chosen over 13 values from 1e-4 to 100 in half decades
# by 5-fold inner cross-validation on log loss; the twin is ridge regression
# with alpha = 1 / C over the same values, chosen by squared error.
LR_C_GRID: Tuple[float, ...] = tuple(float(10.0 ** e) for e in np.arange(-4.0, 2.01, 0.5))
LR_INNER_FOLDS = 5
LR_MAX_ITER = 2000
# fewer outcomes of the minority class than this: no inner split is possible,
# the model is fitted with the fallback setting and the fit is logged as such
MIN_CLASS_FOR_TUNING = 2
XGB_FALLBACK = {"max_depth": 2, "learning_rate": 0.1, "n_estimators": 100}
LR_FALLBACK_C = 1.0       # the scorer's untuned logistic regression

IN_CONTEXT = ("causal_forest", "bcf")
FITTED = ("xgb_tuned", "lr_tuned")
NAMES = IN_CONTEXT + FITTED


def settings(name: str) -> Dict:
    """The fixed settings of one estimator, as recorded with its scores."""
    if name == "causal_forest":
        return dict(CAUSAL_FOREST)
    if name == "bcf":
        runs = _bcf_runs()
        if runs == 1:
            return dict(BCF)
        return dict(BCF, check_runs=runs, check_seeds=f"random_seed + j, j = 0..{runs - 1}, one independent fit each")
    if name == "xgb_tuned":
        return {"library": "xgboost", "grid": {k: list(v) for k, v in XGB_GRID.items()}, "fixed": dict(XGB_FIXED),
                "inner_folds": XGB_INNER_FOLDS, "loss": "log loss / squared error", "fallback": dict(XGB_FALLBACK),
                "min_class_for_tuning": MIN_CLASS_FOR_TUNING, "random_state": SEED}
    if name == "lr_tuned":
        return {"library": "sklearn LogisticRegressionCV / RidgeCV", "penalty": "l2", "C_grid": list(LR_C_GRID),
                "ridge_alpha_grid": [1.0 / c for c in LR_C_GRID], "inner_folds": LR_INNER_FOLDS,
                "loss": "log loss / squared error", "max_iter": LR_MAX_ITER, "fallback_C": LR_FALLBACK_C,
                "min_class_for_tuning": MIN_CLASS_FOR_TUNING, "random_state": SEED}
    raise ValueError(f"unknown estimator {name!r}; choose from {list(NAMES)}")


def _threads() -> int:
    for var in ("NCPFOLD_THREADS", "OMP_NUM_THREADS", "SLURM_CPUS_PER_TASK"):
        v = os.environ.get(var, "").strip()
        if v.isdigit() and int(v) > 0:
            return int(v)
    return 1


def _version(dist: str) -> str:
    try:
        from importlib.metadata import version

        return version(dist)
    except Exception:
        return "unknown"


def _log_line(env: str, record: Dict) -> None:
    path = os.environ.get(env, "").strip()
    if not path:
        return
    with open(path, "a") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


# --------------------------------------------------------------------------- #
# Causal forest
# --------------------------------------------------------------------------- #
def mtry_grf(p: int) -> int:
    """GRF's default number of candidate variables per split: min(ceil(sqrt(p) + 20), p)."""
    return int(min(math.ceil(math.sqrt(p) + 20), p))


def _known_propensity_classifier():
    """A classifier that ignores x and predicts the known chance of treatment, so
    that econml residualises the treatment as W - 0.5 exactly (GRF's W.hat = 0.5)."""
    from sklearn.base import BaseEstimator, ClassifierMixin

    class KnownPropensity(ClassifierMixin, BaseEstimator):
        def __init__(self, p: float = PROPENSITY):
            self.p = p

        def fit(self, X, y, **_):
            self.classes_ = np.array([0, 1])
            return self

        def predict_proba(self, X):
            n = np.shape(X)[0]
            return np.column_stack([np.full(n, 1.0 - self.p), np.full(n, self.p)])

        def predict(self, X):
            return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    return KnownPropensity(PROPENSITY)


class CausalForestEstimator:
    """``fn(Xtr, W, Y, Xte) -> (tau_hat, 0)``: econml's CausalForestDML with the known
    chance 0.5, an honest final forest and the fixed settings of ``CAUSAL_FOREST``."""

    name = "causal_forest"

    def __init__(self, seed: int = SEED, n_jobs: Optional[int] = None):
        import econml  # noqa: F401  (fail at registration, not in the first trial)

        self.seed, self.n_jobs = int(seed), int(n_jobs or _threads())
        self.version = _version("econml")
        self.n_calls, self.seconds = 0, 0.0

    def _model(self, p: int):
        from econml.dml import CausalForestDML
        from sklearn.ensemble import RandomForestRegressor

        s = CAUSAL_FOREST
        mtry = mtry_grf(p)
        model_y = RandomForestRegressor(n_estimators=500, min_samples_leaf=5, max_features=mtry,
                                        n_jobs=self.n_jobs, random_state=self.seed)
        return CausalForestDML(model_y=model_y, model_t=_known_propensity_classifier(), discrete_treatment=True,
                               cv=s["cv"], n_estimators=s["n_estimators"], min_samples_leaf=s["min_samples_leaf"],
                               max_samples=s["max_samples"], max_features=mtry, honest=s["honest"],
                               criterion=s["criterion"], min_balancedness_tol=s["min_balancedness_tol"],
                               max_depth=s["max_depth"], inference=s["inference"], drate=s["drate"], n_jobs=self.n_jobs,
                               random_state=self.seed)

    def __call__(self, Xtr, W, Y, Xte):
        t0 = time.time()
        Xtr = np.asarray(Xtr, dtype=np.float64); Xte = np.asarray(Xte, dtype=np.float64)
        W = np.asarray(W).astype(int).ravel(); Y = np.asarray(Y, dtype=np.float64).ravel()
        n_te = len(Xte)
        if W.min() == W.max() or Y.min() == Y.max():
            # one arm empty: the effect is not identified; one outcome: every effect is 0
            tau = np.zeros(n_te)
        else:
            m = self._model(Xtr.shape[1])
            m.fit(Y, W, X=Xtr)
            tau = np.asarray(m.effect(Xte), dtype=float).ravel()
        self.n_calls += 1
        self.seconds += time.time() - t0
        if self.n_calls == 1:
            print(f"causal_forest econml {self.version}: n_train={len(Xtr)} d={Xtr.shape[1]} "
                  f"({self.seconds:.1f} s) settings={json.dumps(settings('causal_forest'), sort_keys=True)}",
                  flush=True)
        return tau, np.zeros(n_te)


# --------------------------------------------------------------------------- #
# Bayesian causal forest
# --------------------------------------------------------------------------- #
def _bcf_runs() -> int:
    """Independent runs per fit: 1 in the main scoring, k >= 2 in the convergence check."""
    if os.environ.get("NCPFOLD_BCF_CHAINS", "").strip():
        raise ValueError("NCPFOLD_BCF_CHAINS (stochtree's chains, all started from one grow-from-root run) is "
                         "withdrawn (audit of 31 Dec 2026, point 6): set NCPFOLD_BCF_RUNS=<k> for k independent runs")
    v = os.environ.get("NCPFOLD_BCF_RUNS", "").strip()
    k = int(v) if v else 1
    if k < 1:
        raise ValueError(f"NCPFOLD_BCF_RUNS must be at least 1, got {k}")
    return k


def split_rhat(draws: np.ndarray) -> float:
    """Split R-hat (Gelman et al., BDA3, 11.4) of one quantity; ``draws`` is
    (chains, draws). Each chain is cut in two halves."""
    d = np.asarray(draws, dtype=float)
    n = d.shape[1] // 2
    if n < 2:
        return float("nan")
    halves = np.concatenate([d[:, :n], d[:, -n:]], axis=0)
    m = halves.shape[0]
    means = halves.mean(axis=1)
    b = n * means.var(ddof=1)
    w = halves.var(axis=1, ddof=1).mean()
    if w <= 0:
        return 1.0 if b <= 0 else float("inf")
    var_plus = (n - 1) / n * w + b / n
    return float(math.sqrt(var_plus / w))


def ess(draws: np.ndarray) -> float:
    """Effective sample size of one quantity over (chains, draws): the multi-chain
    estimate of Gelman et al. (BDA3, 11.5, as in Stan), whose autocorrelations
    rho_t = 1 - (W - mean_acov_t) / var_plus include the between-chain variance, so
    runs that disagree lower it; summed with Geyer's initial positive sequence."""
    d = np.asarray(draws, dtype=float)
    m, n = d.shape
    if n < 4:
        return float("nan")
    means = d.mean(axis=1)
    x = d - means[:, None]
    w = d.var(axis=1, ddof=1).mean()
    var_plus = (n - 1) / n * w + (means.var(ddof=1) if m > 1 else 0.0)
    if var_plus <= 0:
        return float(m * n)
    f = np.fft.rfft(x, n=2 * n, axis=1)
    acov = np.fft.irfft(f * np.conj(f), axis=1)[:, :n] / n
    rho = 1.0 - (w - acov.mean(axis=0)) / var_plus
    s, t = 0.0, 1
    while t + 1 < n:
        pair = rho[t] + rho[t + 1]
        if pair < 0:
            break
        s += pair
        t += 2
    return float(m * n / max(1.0 + 2.0 * s, 1e-12))


class BCFEstimator:
    """``fn(Xtr, W, Y, Xte) -> (rd_hat, 0)``: stochtree's BCFModel (>= 0.4: ``OutcomeModel``)
    with a binary outcome and probit link, the known chance 0.5 and the settings of ``BCF``.
    For every kept draw the library returns P(Y = 1 | x, arm) on the probability scale
    (``predict(..., scale="probability")`` = Phi(mu(x) + z tau(x))); rd_hat is the posterior
    mean over the draws of P(Y = 1 | x, 1) - P(Y = 1 | x, 0).

    With ``runs`` = k >= 2 (the convergence check, ``NCPFOLD_BCF_RUNS``) the model is fitted k times, each fit
    an independent run of the same setting (one chain, its own grow-from-root start) with random seed
    ``seed + j``; run 0 is exactly the main scoring's fit. rd_hat is the mean over all k runs' draws, and
    R-hat and the effective sample size are computed across the k runs."""

    name = "bcf"

    def __init__(self, seed: int = SEED, runs: Optional[int] = None):
        from stochtree import BCFModel, OutcomeModel  # noqa: F401  (stochtree >= 0.4)

        self.seed = int(seed)
        self.runs = int(runs or _bcf_runs())
        if self.runs < 1:
            raise ValueError(f"runs must be at least 1, got {self.runs}")
        self.version = _version("stochtree")
        self.n_calls, self.seconds = 0, 0.0
        self.last_run_means: Optional[np.ndarray] = None   # (runs, n_test) posterior means of the last fit

    def _fit(self, Xtr, W, Y, seed: int):
        from stochtree import BCFModel, OutcomeModel

        s = BCF
        general = {"random_seed": int(seed), "keep_every": s["keep_every"], "num_chains": s["num_chains"],
                   "propensity_covariate": s["propensity_covariate"], "adaptive_coding": s["adaptive_coding"],
                   "outcome_model": OutcomeModel(outcome="binary", link="probit"), "num_threads": s["num_threads"]}
        m = BCFModel()
        m.sample(X_train=Xtr, Z_train=W.astype(float), y_train=Y.astype(float),
                 propensity_train=np.full(len(Xtr), PROPENSITY), num_gfr=s["num_gfr"], num_burnin=s["num_burnin"],
                 num_mcmc=s["num_mcmc"], general_params=general,
                 prognostic_forest_params={"num_trees": s["num_trees_mu"]},
                 treatment_effect_forest_params={"num_trees": s["num_trees_tau"]})
        return m

    @staticmethod
    def _risk(m, Xte, z: float) -> np.ndarray:
        """P(Y = 1 | x, arm z) for every image and kept draw: (n_test, draws)."""
        n = len(Xte)
        p = m.predict(Xte, np.full(n, z), propensity=np.full(n, PROPENSITY), type="posterior",
                      terms="y_hat", scale="probability")
        p = p["y_hat"] if isinstance(p, dict) else p
        return np.asarray(p, dtype=float).reshape(n, -1)

    def __call__(self, Xtr, W, Y, Xte):
        t0 = time.time()
        Xtr = np.asarray(Xtr, dtype=np.float64); Xte = np.asarray(Xte, dtype=np.float64)
        W = np.asarray(W).astype(int).ravel(); Y = np.asarray(Y).astype(int).ravel()
        n_te = len(Xte)
        runs = None
        self.last_run_means = None
        if W.min() == W.max() or Y.min() == Y.max():
            rd = np.zeros(n_te)                                  # one arm or one outcome: no effect to learn
        elif self.runs == 1:
            m = self._fit(Xtr, W, Y, self.seed)
            draws = self._risk(m, Xte, 1.0) - self._risk(m, Xte, 0.0)   # (n_test, draws)
            rd = draws.mean(axis=1)
            self.last_run_means = rd[None, :]
        else:
            per_run = []
            for j in range(self.runs):                           # independent fits: own seed, own start, own chain
                m = self._fit(Xtr, W, Y, self.seed + j)
                per_run.append(self._risk(m, Xte, 1.0) - self._risk(m, Xte, 0.0))
                del m
            runs = np.stack(per_run)                             # (runs, n_test, draws)
            rd = runs.mean(axis=(0, 2))
            self.last_run_means = runs.mean(axis=2)
        self.n_calls += 1
        dt = time.time() - t0
        self.seconds += dt
        if runs is not None:
            mean_rd = runs.mean(axis=1)                                         # (runs, draws)
            rh = np.array([split_rhat(runs[:, i, :]) for i in range(n_te)])
            es = np.array([ess(runs[:, i, :]) for i in range(n_te)])
            sd = self.last_run_means.std(axis=0, ddof=1)                        # spread of the runs' posterior means
            _log_line("NCPFOLD_BCF_DIAG", {
                "call": self.n_calls, "n_train": int(len(Xtr)), "n_test": int(n_te), "runs": self.runs,
                "independent_runs": True, "seeds": [self.seed + j for j in range(self.runs)],
                "draws_per_run": int(runs.shape[2]), "probit": True, "seconds": round(dt, 2),
                "rhat_mean_rd": split_rhat(mean_rd), "ess_mean_rd": ess(mean_rd),
                "rhat_image_median": float(np.nanmedian(rh)), "rhat_image_max": float(np.nanmax(rh)),
                "ess_image_median": float(np.nanmedian(es)), "ess_image_min": float(np.nanmin(es)),
                "run_sd_image_median": float(np.median(sd)), "run_sd_image_max": float(np.max(sd)),
                "run_range_mean_rd": float(np.ptp(self.last_run_means.mean(axis=1)))})
        if self.n_calls == 1:
            print(f"bcf stochtree {self.version}: binary outcome, probit link, independent runs={self.runs} "
                  f"n_train={len(Xtr)} d={Xtr.shape[1]} ({dt:.1f} s) "
                  f"settings={json.dumps(settings('bcf'), sort_keys=True)}", flush=True)
        return rd, np.zeros(n_te)


# --------------------------------------------------------------------------- #
# Tuned XGBoost and logistic regression (classifier + regressor twin)
# --------------------------------------------------------------------------- #
def _inner_splits(y, k: int, classify: bool, seed: int):
    """Inner folds over the fitting patients: stratified by outcome for a classifier.
    Returns None when no split is possible (fewer than MIN_CLASS_FOR_TUNING of a class)."""
    from sklearn.model_selection import KFold, StratifiedKFold

    y = np.asarray(y)
    n = len(y)
    if classify:
        counts = np.bincount(y.astype(int), minlength=2)
        kk = int(min(k, counts.min()))
        if kk < MIN_CLASS_FOR_TUNING:
            return None
        return list(StratifiedKFold(n_splits=kk, shuffle=True, random_state=seed).split(np.zeros(n), y))
    kk = int(min(k, n))
    if kk < 2:
        return None
    return list(KFold(n_splits=kk, shuffle=True, random_state=seed).split(np.zeros(n)))


def _xgb_grid_order():
    """(depth, rate) fits in grid order; each read at every n_estimators of the grid."""
    return [(d, r) for d in XGB_GRID["max_depth"] for r in XGB_GRID["learning_rate"]]


class TunedXGB:
    """XGBoost tuned by inner cross-validation on the patients it is fitted on, then
    refitted on all of them with the best setting. ``classify`` picks
    XGBClassifier (log loss) or XGBRegressor (squared error)."""

    def __init__(self, classify: bool, seed: int = SEED, n_jobs: Optional[int] = None):
        self.classify, self.seed = bool(classify), int(seed)
        self.n_jobs = int(n_jobs or _threads())
        self.best_: Optional[Dict] = None
        self.model_ = None

    def _make(self, depth, rate, n_trees, nthread):
        import xgboost as xgb

        cls = xgb.XGBClassifier if self.classify else xgb.XGBRegressor
        kw = dict(XGB_FIXED, max_depth=int(depth), learning_rate=float(rate), n_estimators=int(n_trees),
                  random_state=self.seed, n_jobs=int(nthread), verbosity=0)
        if self.classify:
            kw.update(objective="binary:logistic", eval_metric="logloss")
        else:
            kw.update(objective="reg:squarederror")
        return cls(**kw)

    def _losses(self, X, y, splits):
        """Mean inner loss of every grid setting, in grid order."""
        from joblib import Parallel, delayed

        n_max = max(XGB_GRID["n_estimators"])
        stops = list(XGB_GRID["n_estimators"])
        jobs = [(d, r, f) for (d, r) in _xgb_grid_order() for f in range(len(splits))]

        def _one(d, r, f):
            tr, va = splits[f]
            m = self._make(d, r, n_max, 1).fit(X[tr], y[tr])
            out = []
            for s in stops:
                if self.classify:
                    p = np.clip(m.predict_proba(X[va], iteration_range=(0, s))[:, 1], 1e-12, 1 - 1e-12)
                    yv = y[va]
                    out.append(float(-np.mean(yv * np.log(p) + (1 - yv) * np.log(1 - p))))
                else:
                    out.append(float(np.mean((m.predict(X[va], iteration_range=(0, s)) - y[va]) ** 2)))
            return out

        res = Parallel(n_jobs=min(self.n_jobs, len(jobs)), prefer="threads")(delayed(_one)(*j) for j in jobs)
        grid, k = [], 0
        for (d, r) in _xgb_grid_order():
            per_fold = np.array(res[k:k + len(splits)]); k += len(splits)
            for j, s in enumerate(stops):
                grid.append(({"max_depth": d, "learning_rate": r, "n_estimators": s}, float(per_fold[:, j].mean())))
        return grid

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(int if self.classify else np.float32).ravel()
        splits = _inner_splits(y, XGB_INNER_FOLDS, self.classify, self.seed)
        if splits is None:
            self.best_, loss = dict(XGB_FALLBACK), float("nan")
        else:
            grid = self._losses(X, y, splits)
            self.best_, loss = min(grid, key=lambda g: g[1])   # first minimum = grid order on ties
        self.model_ = self._make(self.best_["max_depth"], self.best_["learning_rate"], self.best_["n_estimators"],
                                 self.n_jobs).fit(X, y)
        if self.classify:
            self.classes_ = np.asarray(self.model_.classes_)
        _log_line("NCPFOLD_TUNING_LOG", {"model": "xgb_tuned" + ("" if self.classify else "_regressor"),
                                         "n_fit": int(len(y)), "best": self.best_, "inner_loss": loss,
                                         "inner_folds": 0 if splits is None else len(splits),
                                         "fallback": splits is None})
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, dtype=np.float32))

    def predict(self, X):
        return self.model_.predict(np.asarray(X, dtype=np.float32))


class TunedLogistic:
    """The scorer's logistic regression (L2, lbfgs, unscaled latents) with C chosen by
    inner cross-validation on log loss over ``LR_C_GRID``; ``classify=False`` gives the
    twin, ridge regression with alpha = 1 / C, chosen by squared error."""

    def __init__(self, classify: bool, seed: int = SEED):
        self.classify, self.seed = bool(classify), int(seed)
        self.best_: Optional[Dict] = None
        self.model_ = None

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, Ridge, RidgeCV

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).astype(int if self.classify else float).ravel()
        splits = _inner_splits(y, LR_INNER_FOLDS, self.classify, self.seed)
        if self.classify:
            if splits is None:
                self.model_ = LogisticRegression(C=LR_FALLBACK_C, max_iter=LR_MAX_ITER).fit(X, y)
                self.best_ = {"C": LR_FALLBACK_C}
            else:
                self.model_ = LogisticRegressionCV(Cs=list(LR_C_GRID), cv=splits, penalty="l2", solver="lbfgs",
                                                   scoring="neg_log_loss", max_iter=LR_MAX_ITER, refit=True,
                                                   n_jobs=1).fit(X, y)
                self.best_ = {"C": float(np.ravel(self.model_.C_)[0])}
            self.classes_ = np.asarray(self.model_.classes_)
        else:
            alphas = [1.0 / c for c in LR_C_GRID]
            if splits is None:
                self.model_ = Ridge(alpha=1.0 / LR_FALLBACK_C).fit(X, y)
                self.best_ = {"alpha": 1.0 / LR_FALLBACK_C}
            else:
                self.model_ = RidgeCV(alphas=alphas, cv=splits, scoring="neg_mean_squared_error").fit(X, y)
                self.best_ = {"alpha": float(self.model_.alpha_)}
        _log_line("NCPFOLD_TUNING_LOG", {"model": "lr_tuned" + ("" if self.classify else "_regressor"),
                                         "n_fit": int(len(y)), "best": self.best_,
                                         "inner_folds": 0 if splits is None else len(splits),
                                         "fallback": splits is None})
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, dtype=np.float64))

    def predict(self, X):
        return self.model_.predict(np.asarray(X, dtype=np.float64))


def _fitted_info(name: str) -> Dict:
    lib = "xgboost" if name == "xgb_tuned" else "scikit-learn"
    return {"version": _version(lib), "model": f"{name}: tuned inside the fitting patients, "
            f"{XGB_INNER_FOLDS if name == 'xgb_tuned' else LR_INNER_FOLDS}-fold inner CV", "device": "cpu"}


def make_classifier(name: str, device: Optional[str] = None, seed: int = SEED, **_):
    """Panel-style factory (``pfn.panel.PANEL``): a LoggedClassifier around the tuned model."""
    from neurocausalpfn.pfn import panel as pn

    model = TunedXGB(True, seed) if name == "xgb_tuned" else TunedLogistic(True, seed)
    return pn.LoggedClassifier(name, model, _fitted_info(name))


def make_regressor(name: str, device: Optional[str] = None, seed: int = SEED, **_):
    """Regressor twin factory (``pfn.panel.REGRESSOR_TWINS``)."""
    from neurocausalpfn.pfn import panel as pn

    model = TunedXGB(False, seed) if name == "xgb_tuned" else TunedLogistic(False, seed)
    return pn.LoggedRegressor(f"{name}_regressor", model, _fitted_info(name))


# --------------------------------------------------------------------------- #
# Registration: the one entry point for score.py and external.py
# --------------------------------------------------------------------------- #
def check_installed(name: str) -> None:
    """Stop early, with the package to install, if an estimator's library is missing."""
    need = {"causal_forest": "econml", "bcf": "stochtree", "xgb_tuned": "xgboost", "lr_tuned": "sklearn"}[name]
    try:
        __import__(need)
    except ImportError as e:
        raise SystemExit(f"--estimators {name} needs the package {need!r}: {e}")


def register(name: str, seed: int = SEED) -> str:
    """Register one of ``NAMES`` in the replica and return the classifier name to score.

    - ``causal_forest``, ``bcf``: in-context estimators (``giles_replica.register_estimator``),
      scored once per trial and fold with learner ``in_context``.
    - ``xgb_tuned``, ``lr_tuned``: fitted classifiers with a regressor twin, also added to the
      panel's ``PANEL`` and ``REGRESSOR_TWINS`` so that ``score.estimator_setup`` accepts them as
      ``--dr-bases`` (and for the X-learner); scored with the learners of the run (S, T, DR, X).
    """
    from neurocausalpfn.prior import giles_replica as gr

    if name not in NAMES:
        raise ValueError(f"unknown estimator {name!r}; choose from {list(NAMES)}")
    check_installed(name)
    if name == "causal_forest":
        gr.register_estimator(name, CausalForestEstimator(seed))
    elif name == "bcf":
        gr.register_estimator(name, BCFEstimator(seed))
    else:
        from neurocausalpfn.pfn import panel as pn

        pn.PANEL[name] = lambda device=None, seed=seed, n=name, **_: make_classifier(n, device, seed)
        pn.REGRESSOR_TWINS[name] = lambda device=None, seed=seed, n=name, **_: make_regressor(n, device, seed)
        gr.register_classifier(name, lambda n=name: make_classifier(n, None, seed))
        gr.register_regressor(name, lambda n=name: make_regressor(n, None, seed))
    print(f"estimator {name}: {json.dumps(settings(name), sort_keys=True)}", flush=True)
    return name


# the libraries whose versions every record carries (audit of #37, 31 Dec, finding 5); "unknown" = not installed
LIBRARIES = ("econml", "stochtree", "xgboost", "scikit-learn", "numpy", "causalpfn")


def library_versions() -> Dict[str, str]:
    return {d: _version(d) for d in LIBRARIES}


def record(names: Sequence[str]) -> Dict[str, str]:
    """What a headline row and images_scored.json carry for these estimators: their settings and the versions
    of the libraries (``library_versions``)."""
    names = [n for n in names if n in NAMES]
    if not names:
        return {}
    rec = {n: settings(n) for n in names}
    rec["library_versions"] = library_versions()
    return {"effect_estimators": ",".join(names), "effect_settings": json.dumps(rec, sort_keys=True)}
