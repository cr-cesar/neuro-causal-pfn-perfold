"""Paper B's further estimators (30 Dec 2026, ``ncpfold.effect_estimators``) inside the per-fold scoring:
the causal forest, the Bayesian causal forest, XGBoost and logistic regression tuned inside the training
patients. Synthetic inputs only (``tests.test_secondary_common``); each library test is skipped when the
library is not installed."""
import importlib.util
import json
import os

import numpy as np
import pandas as pd
import pytest

from ncpfold import effect_estimators as ee
from ncpfold import score
from tests.test_secondary_common import fake_pairs, make_inputs

OUT = ("replica", "V1", "V1", "seed0", "primary")


def _have(mod):
    return importlib.util.find_spec(mod) is not None


@pytest.fixture
def clean_registries(monkeypatch):
    from neurocausalpfn.pfn import panel as pn
    from neurocausalpfn.prior import giles_replica as gr
    monkeypatch.setattr(gr, "REGRESSORS", {})
    monkeypatch.setattr(gr, "CLASSIFIERS", {})
    monkeypatch.setattr(gr, "ESTIMATORS", {})
    monkeypatch.setattr(pn, "PANEL", dict(pn.PANEL))
    monkeypatch.setattr(pn, "REGRESSOR_TWINS", dict(pn.REGRESSOR_TWINS))


def _score(tmp_path, monkeypatch, out, **kw):
    data_dir, rep, names, labels, y = make_inputs(str(tmp_path / "in"))
    monkeypatch.setattr(score.gr, "load_atlas_pairs", lambda atlas_dir, modality: fake_pairs())
    monkeypatch.setattr(score, "cached_labels", lambda *a, **k: labels)
    rows = score.score_reps([rep], data_dir, "unused", str(out), deficits=[1], **kw)
    d = os.path.join(out, *OUT)
    return rows[0], pd.read_csv(os.path.join(d, "replica_results.csv")), d


def _none_pehe(res):
    """pehe_paper of predicting no effect on the same scored images."""
    return float(np.sqrt(((2 * res["y_true"] - 1) ** 2).mean()))


def test_settings_are_fixed_and_named():
    assert ee.NAMES == ("causal_forest", "bcf", "xgb_tuned", "lr_tuned")
    cf = ee.settings("causal_forest")
    assert ee.mtry_grf(50) == 28 and ee.mtry_grf(5) == 5
    assert cf["n_estimators"] == 2000 and cf["min_samples_leaf"] == 10 and cf["honest"] and cf["propensity"] == 0.5
    b = ee.settings("bcf")
    assert b["num_mcmc"] == 1000 and b["num_burnin"] == 1000 and b["num_gfr"] == 10 and b["outcome_model"] == "binary, probit link" and b["num_trees_tau"] == 100
    x = ee.settings("xgb_tuned")
    assert x["grid"] == {"max_depth": [2, 4, 6], "learning_rate": [0.03, 0.1], "n_estimators": [50, 100, 200, 400]}
    lr = ee.settings("lr_tuned")
    assert len(lr["C_grid"]) == 13 and lr["C_grid"][0] == pytest.approx(1e-4) and lr["C_grid"][-1] == pytest.approx(100)
    with pytest.raises(ValueError):
        ee.settings("nope")
    assert ee.record([]) == {} and ee.record(["causalpfn"]) == {}


def test_rhat_and_ess():
    rng = np.random.default_rng(0)
    iid = rng.normal(size=(4, 1000))
    assert ee.split_rhat(iid) == pytest.approx(1.0, abs=0.01)
    assert 3000 < ee.ess(iid) < 5000
    shifted = iid + np.arange(4)[:, None]
    assert ee.split_rhat(shifted) > 1.5
    assert ee.ess(shifted) < 0.05 * 4000                 # chains that disagree: few effective draws
    assert 800 < ee.ess(iid[:1]) < 1250                   # one chain
    ar = np.zeros((4, 1000))
    for t in range(1, 1000):
        ar[:, t] = 0.9 * ar[:, t - 1] + rng.normal(size=4)
    assert ee.ess(ar) < 0.2 * 4000


def test_inner_splits_fall_back_on_a_tiny_class():
    y = np.array([0] * 30 + [1])
    assert ee._inner_splits(y, 5, True, 0) is None
    y2 = np.array([0] * 30 + [1] * 3)
    assert len(ee._inner_splits(y2, 5, True, 0)) == 3
    assert len(ee._inner_splits(np.arange(10.0), 5, False, 0)) == 5


def test_lr_tuned_s_t_dr_through_the_scorer(tmp_path, monkeypatch, clean_registries):
    log = tmp_path / "tuning.jsonl"
    monkeypatch.setenv("NCPFOLD_TUNING_LOG", str(log))
    head, res, d = _score(tmp_path, monkeypatch, tmp_path / "o", estimators=["lr_tuned"], only_estimators=True,
                          learners=["one", "two", "dr"], dr_bases=["lr_tuned"], save_predictions=True)
    assert set(res["classifier"]) == {"lr_tuned"}
    assert set(res["learner"]) == {"one", "two", "dr"}
    assert head["effect_estimators"] == "lr_tuned"
    assert json.loads(head["effect_settings"])["lr_tuned"]["inner_folds"] == 5
    js = json.load(open(os.path.join(d, "images_scored.json")))
    assert js["effect_estimators"] == ["lr_tuned"] and "C_grid" in js["effect_settings"]["lr_tuned"]
    lines = [json.loads(x) for x in open(log)]
    assert {x["model"] for x in lines} == {"lr_tuned", "lr_tuned_regressor"}
    assert all(x["best"]["C"] in ee.LR_C_GRID for x in lines if x["model"] == "lr_tuned")
    # the latents carry the effect: every learner beats predicting no effect
    p = pd.read_csv(os.path.join(d, "replica_predictions.csv.gz"))
    for lr, g in p.groupby("learner"):
        assert np.sqrt(((g["tau_hat"] - (2 * g["y_true"] - 1)) ** 2).mean()) < _none_pehe(g), lr


def test_flags_off_add_no_columns(tmp_path, monkeypatch, clean_registries):
    head, res, d = _score(tmp_path, monkeypatch, tmp_path / "o")
    assert "effect_estimators" not in head and "effect_settings" not in head
    assert "effect_estimators" not in json.load(open(os.path.join(d, "images_scored.json")))


def test_unknown_estimator_still_refused(tmp_path, monkeypatch, clean_registries):
    with pytest.raises(ValueError):
        _score(tmp_path, monkeypatch, tmp_path / "o", estimators=["random_forest"])


@pytest.mark.skipif(not _have("xgboost"), reason="xgboost not installed")
def test_xgb_tuned_s_t_dr(tmp_path, monkeypatch, clean_registries):
    log = tmp_path / "tuning.jsonl"
    monkeypatch.setenv("NCPFOLD_TUNING_LOG", str(log))
    monkeypatch.setenv("NCPFOLD_THREADS", "2")
    head, res, d = _score(tmp_path, monkeypatch, tmp_path / "o", estimators=["xgb_tuned"], only_estimators=True,
                          learners=["one", "two", "dr"], dr_bases=["xgb_tuned"], save_predictions=True)
    assert set(res["classifier"]) == {"xgb_tuned"} and set(res["learner"]) == {"one", "two", "dr"}
    lines = [json.loads(x) for x in open(log)]
    grid = {(a, b, c) for a in ee.XGB_GRID["max_depth"] for b in ee.XGB_GRID["learning_rate"]
            for c in ee.XGB_GRID["n_estimators"]}
    for x in lines:
        if not x["fallback"]:
            assert (x["best"]["max_depth"], x["best"]["learning_rate"], x["best"]["n_estimators"]) in grid
    p = pd.read_csv(os.path.join(d, "replica_predictions.csv.gz"))
    for lr, g in p.groupby("learner"):
        assert np.sqrt(((g["tau_hat"] - (2 * g["y_true"] - 1)) ** 2).mean()) < _none_pehe(g), lr


@pytest.mark.skipif(not _have("econml"), reason="econml not installed")
def test_causal_forest_in_context(tmp_path, monkeypatch, clean_registries):
    monkeypatch.setenv("NCPFOLD_THREADS", "2")
    monkeypatch.setitem(ee.CAUSAL_FOREST, "n_estimators", 200)         # speed only
    head, res, d = _score(tmp_path, monkeypatch, tmp_path / "o", estimators=["causal_forest"],
                          only_estimators=True, save_predictions=True)
    assert set(res["classifier"]) == {"causal_forest"} and set(res["learner"]) == {"in_context"}
    p = pd.read_csv(os.path.join(d, "replica_predictions.csv.gz"))
    assert (p["p0"] == 0).all()
    assert np.sqrt(((p["tau_hat"] - (2 * p["y_true"] - 1)) ** 2).mean()) < _none_pehe(p)


@pytest.mark.skipif(not _have("econml"), reason="econml not installed")
def test_causal_forest_known_propensity_and_constant_outcome():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 5)); W = rng.integers(0, 2, 400)
    tau = np.where(X[:, 0] > 0, 0.6, -0.2)
    Y = (rng.random(400) < 0.3 + tau * W + 0.0 * (tau < 0)).astype(int)
    Y = np.where((tau < 0) & (W == 1), (rng.random(400) < 0.1), Y).astype(int)
    old = ee.CAUSAL_FOREST["n_estimators"]
    ee.CAUSAL_FOREST["n_estimators"] = 400
    try:
        est = ee.CausalForestEstimator(n_jobs=2)
        t1, z = est(X, W, Y, X[:100])
        assert (z == 0).all() and np.corrcoef(t1, tau[:100])[0, 1] > 0.5
        t0, _ = est(X, W, np.zeros(400, int), X[:7])
        assert (t0 == 0).all()
    finally:
        ee.CAUSAL_FOREST["n_estimators"] = old


@pytest.mark.skipif(not _have("stochtree"), reason="stochtree not installed")
def test_bcf_difference_in_risk_and_diagnostics(tmp_path, monkeypatch):
    monkeypatch.setitem(ee.BCF, "num_burnin", 100)                    # speed only
    monkeypatch.setitem(ee.BCF, "num_mcmc", 100)
    monkeypatch.setenv("NCPFOLD_BCF_RUNS", "2")
    diag = tmp_path / "bcf.jsonl"
    monkeypatch.setenv("NCPFOLD_BCF_DIAG", str(diag))
    rng = np.random.default_rng(2)
    n = 500
    X = rng.normal(size=(n, 5)); W = rng.integers(0, 2, n)
    p1 = np.where(X[:, 0] > 0, 0.8, 0.3); p0 = np.full(n, 0.3)
    Y = (rng.random(n) < np.where(W == 1, p1, p0)).astype(int)
    est = ee.BCFEstimator()
    assert est.runs == 2
    rd, z = est(X, W, Y, X[:80])
    assert (z == 0).all() and np.all(np.abs(rd) <= 1)
    truth = (p1 - p0)[:80]
    assert np.sqrt(np.mean((rd - truth) ** 2)) < np.sqrt(np.mean(truth ** 2))
    line = json.loads(open(diag).read().splitlines()[0])
    assert line["runs"] == 2 and line["independent_runs"] and line["seeds"] == [0, 1]
    assert line["draws_per_run"] == 100 and line["n_test"] == 80
    for k in ("rhat_mean_rd", "ess_mean_rd", "run_sd_image_median", "run_sd_image_max", "run_range_mean_rd"):
        assert np.isfinite(line[k])
    assert "filename" not in line
    # run 0 is exactly the main scoring's fit (same seed, one chain); run 1 is a different, independent fit
    two = est.last_run_means
    assert two.shape == (2, 80) and np.allclose(rd, two.mean(axis=0))
    monkeypatch.delenv("NCPFOLD_BCF_RUNS")
    main = ee.BCFEstimator()
    assert main.runs == 1
    rd_main, _ = main(X, W, Y, X[:80])
    assert np.array_equal(rd_main, two[0])
    assert not np.array_equal(two[0], two[1])


def test_bcf_runs_option_and_record(monkeypatch):
    monkeypatch.delenv("NCPFOLD_BCF_RUNS", raising=False)
    monkeypatch.delenv("NCPFOLD_BCF_CHAINS", raising=False)
    assert ee._bcf_runs() == 1 and ee.settings("bcf") == ee.BCF           # the main scoring's record is unchanged
    monkeypatch.setenv("NCPFOLD_BCF_RUNS", "4")
    s = ee.settings("bcf")
    assert s["check_runs"] == 4 and s["num_chains"] == 1 and "0..3" in s["check_seeds"]
    monkeypatch.setenv("NCPFOLD_BCF_RUNS", "0")
    with pytest.raises(ValueError):
        ee._bcf_runs()
    monkeypatch.setenv("NCPFOLD_BCF_RUNS", "4")
    monkeypatch.setenv("NCPFOLD_BCF_CHAINS", "4")                        # stochtree's chains from one run: withdrawn
    with pytest.raises(ValueError, match="withdrawn"):
        ee._bcf_runs()


def _fake_bcf(monkeypatch, runs, shift, n_draws=400):
    """A BCFEstimator whose fits are stand-ins: run j's draws for image i are N(0.1 * i + shift * j, 0.05),
    from a generator seeded by the run's seed. No stochtree needed."""
    est = object.__new__(ee.BCFEstimator)
    est.seed, est.runs, est.version, est.n_calls, est.seconds, est.last_run_means = 0, runs, "fake", 0, 0.0, None
    seeds = []

    def fit(self, Xtr, W, Y, seed):
        seeds.append(seed)
        return seed

    def risk(m, Xte, z):
        if z == 0.0:
            return np.zeros((len(Xte), n_draws))
        g = np.random.default_rng(1000 + m)
        return 0.1 * np.arange(len(Xte))[:, None] + shift * (m - est.seed) + g.normal(0, 0.05, (len(Xte), n_draws))

    monkeypatch.setattr(ee.BCFEstimator, "_fit", fit)
    monkeypatch.setattr(ee.BCFEstimator, "_risk", staticmethod(risk))
    return est, seeds


def test_bcf_check_uses_independent_runs_and_sees_disagreement(tmp_path, monkeypatch):
    diag = tmp_path / "d.jsonl"
    monkeypatch.setenv("NCPFOLD_BCF_DIAG", str(diag))
    X = np.zeros((60, 3)); W = np.tile([0, 1], 30); Y = np.tile([0, 0, 1], 20); Xte = np.zeros((5, 3))
    est, seeds = _fake_bcf(monkeypatch, runs=4, shift=0.0)
    rd, _ = est(X, W, Y, Xte)
    assert seeds == [0, 1, 2, 3]                                          # four separate fits, four seeds
    assert np.allclose(rd, est.last_run_means.mean(axis=0)) and est.last_run_means.shape == (4, 5)
    agree = json.loads(diag.read_text().splitlines()[-1])
    assert agree["runs"] == 4 and agree["rhat_mean_rd"] < 1.05 and agree["rhat_image_max"] < 1.05
    assert agree["ess_mean_rd"] > 1000 and agree["ess_image_min"] > 1000
    # runs stuck in different places (what chains started from one run could hide): R-hat across runs shows it
    est, seeds = _fake_bcf(monkeypatch, runs=4, shift=0.2)
    est(X, W, Y, Xte)
    stuck = json.loads(diag.read_text().splitlines()[-1])
    assert stuck["rhat_mean_rd"] > 1.5 and stuck["rhat_image_median"] > 1.5
    assert stuck["ess_mean_rd"] < 50 and stuck["ess_image_median"] < 50
    assert stuck["run_range_mean_rd"] == pytest.approx(0.6, abs=0.01) and stuck["run_sd_image_max"] > 0.2
    # one run (the main scoring): one fit, no diagnostic line
    n_lines = len(diag.read_text().splitlines())
    est, seeds = _fake_bcf(monkeypatch, runs=1, shift=0.2)
    rd1, _ = est(X, W, Y, Xte)
    assert seeds == [0] and len(diag.read_text().splitlines()) == n_lines and est.last_run_means.shape == (1, 5)


def test_version_check_compare():
    import importlib.util as iu
    spec = iu.spec_from_file_location("vc", os.path.join(os.path.dirname(__file__), "..", "qsub",
                                                         "paperB_effest_version_check.py"))
    vc = iu.module_from_spec(spec); spec.loader.exec_module(vc)
    rows = [{"deficit": d, "fold": k, "classifier": c, "learner": lr, "pehe_paper": 0.3 + 0.01 * k, "n_train": 100}
            for d in ("a", "b") for k in range(3) for c in ("logistic_regression", "extra_trees") for lr in ("one", "two")]
    stored = pd.DataFrame(rows)
    same = vc.compare(stored, stored.copy())
    assert same["max_abs_diff_pehe_paper"] == 0 and same["rows_pehe_paper_identical"] == len(stored)
    new = stored.copy()
    new.loc[(new["classifier"] == "logistic_regression") & (new["learner"] == "one") & (new["fold"] == 2),
            "pehe_paper"] += 4e-4
    r = vc.compare(stored, new, ["one"])
    assert r["rows_compared"] == 12 and r["max_abs_diff_pehe_paper"] == pytest.approx(4e-4)
    assert r["per_classifier_learner"]["extra_trees/one"]["max_abs_diff_pehe_paper"] == 0
    assert vc.compare(stored, new.iloc[1:])["rows_only_stored"] == 1
    # NaN on one side only is a mismatch (nanmax and pandas max would skip it); NaN on both sides is a match
    one = stored.copy()
    one.loc[0, "pehe_paper"] = np.nan
    r = vc.compare(stored, one)
    assert r["max_abs_diff_pehe_paper"] == np.inf and r["rows_nan_one_side_pehe_paper"] == 1
    assert r["columns_nan_one_side"] == ["pehe_paper"] and r["rows_pehe_paper_identical"] == len(stored) - 1
    key = f"{one.loc[0, 'classifier']}/{one.loc[0, 'learner']}"
    assert r["per_classifier_learner"][key]["max_abs_diff_pehe_paper"] == np.inf
    r2 = vc.compare(one, one.copy())
    assert r2["max_abs_diff_pehe_paper"] == 0 and r2["rows_nan_one_side_any_column"] == 0
    assert r2["rows_pehe_paper_identical"] == len(stored)


def test_record_carries_library_versions():
    import sklearn
    rec = ee.record(["lr_tuned", "causalpfn"])
    s = json.loads(rec["effect_settings"])
    assert rec["effect_estimators"] == "lr_tuned" and set(s) == {"lr_tuned", "library_versions"}
    v = s["library_versions"]
    assert set(v) == set(ee.LIBRARIES) and v["scikit-learn"] == sklearn.__version__
    assert v["stochtree"] == (ee._version("stochtree"))       # "unknown" where not installed
