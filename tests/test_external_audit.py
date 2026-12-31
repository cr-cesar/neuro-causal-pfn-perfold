"""The external read after the audit of 31 Dec 2026 (BOARD 2, 06:12, points 1 and 2). Synthetic data only.

Point 1: under every rule the external read accepts (the sharp rule of the Giles trial, the coverage rules, null),
each fold's training side keeps exactly the UCLH read's trial: the training maps' true effects, allocation and
outcomes are byte-identical to the ones ``ncpfold.score`` draws over the same folds; only the external maps' true
effects come from the rule.

Point 2: Paper B's further estimators (``ncpfold.effect_estimators``: causal_forest, bcf, xgb_tuned, lr_tuned) run
in the external read through ``--estimators`` (``ncpfold.estimator_hook``), also without torch when the external
latents come from an earlier read (``--latents-from``). Each library test is skipped where the library is not
installed; Myriad NG's effest venv has them all.
"""
import functools
import shutil
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ncpfold import effect_estimators as ee
from ncpfold import estimator_hook as hook
from ncpfold import external as ext
from ncpfold import score
from tests.test_external_paperb import driver_inputs

REPO = Path(__file__).resolve().parents[1]
SIM_COLS = ["filename", "deficit", "fold", "y_true", "W", "Y"]


def _have(mod):
    return importlib.util.find_spec(mod) is not None


def _capture_sims(monkeypatch):
    """Wrap ``evaluate_representation`` so that every call also collects its simulated training rows."""
    from neurocausalpfn.prior import giles_replica as gr

    calls = []
    real = gr.evaluate_representation

    @functools.wraps(real)
    def wrapper(*a, **k):
        sims = []
        calls.append(sims)
        return real(*a, **dict(k, collect_sims=sims))

    monkeypatch.setattr(gr, "evaluate_representation", wrapper)
    return calls


def _uclh_read(tmp_path, monkeypatch, kw, rule, modality="receptor"):
    """``ncpfold.score`` over the stored folds (the read whose training sides the external read uses), with the
    same label table the external read gives its training listing."""
    names = sorted(os.listdir(os.path.join(kw["data_dir"], "disconnectomes")))
    opts = {"coverage": True} if rule and rule.startswith("coverage") else None
    labels_dev = ext.labels_cached([os.path.join("x", n) for n in names], None, modality, "unused", "dev", opts)
    monkeypatch.setattr(score, "cached_labels", lambda *a, **k: labels_dev)
    score.score_reps([kw["rep_dir"]], kw["data_dir"], "unused", str(tmp_path / "uclh"), modality=modality,
                     deficits=kw["deficits"], fold_table_csv=kw["fold_table_csv"], rule=rule, learners=["one"])
    return labels_dev


def _sims(rows):
    df = pd.DataFrame(rows)[SIM_COLS]
    return df.sort_values(["fold", "deficit"], kind="stable").reset_index(drop=True)


def _same_bytes(a: pd.DataFrame, b: pd.DataFrame):
    assert len(a) == len(b) and len(a) > 0
    assert list(a["filename"]) == list(b["filename"])
    for c in ("fold", "W", "Y"):
        assert np.array_equal(a[c].to_numpy(np.int64), b[c].to_numpy(np.int64)), c
    assert a["y_true"].to_numpy(np.float64).tobytes() == b["y_true"].to_numpy(np.float64).tobytes()


@pytest.mark.parametrize("rule", [None, "coverage_s4"])
def test_training_trials_are_the_uclh_reads(tmp_path, monkeypatch, rule):
    kw, _log = driver_inputs(tmp_path, monkeypatch)
    calls = _capture_sims(monkeypatch)
    ext.run(out=str(tmp_path / "ext"), panel=[], only_panel=False, dr=False, learners=["one"], rule=rule,
            modalities=["receptor"], **kw)
    assert len(calls) == 1
    got = _sims(calls[0])
    labels_dev = _uclh_read(tmp_path, monkeypatch, kw, rule)
    assert len(calls) == 2
    want = _sims(calls[1])
    _same_bytes(got, want)                                   # allocation, outcomes and truths, byte for byte
    assert got["fold"].nunique() == 4

    if rule is not None:
        # the external maps' true effects come from the rule, row by row
        tag = f"receptor+{rule}"
        P = pd.read_csv(tmp_path / "ext" / tag / "replica_predictions.csv.gz")
        ext_labels = ext.labels_cached([os.path.join("x", n) for n in pd.read_csv(kw["pool_tsv"], sep="\t")
                                        .query("scored == 1")["name"]], None, "receptor", "unused", "ext",
                                       {"coverage": True})
        from neurocausalpfn.prior import trial_rules as tr_rules
        m, tau, _p1, _p0 = tr_rules.rule_truth(rule, ext_labels, "hearing", 0.05)
        truth = dict(zip(ext_labels.loc[m, "filename"], (tau + 1.0) / 2.0))
        assert len(P) and all(abs(truth[f] - y) < 1e-12 for f, y in zip(P["filename"], P["y_true"]))

        # what the external read drew before the audit (common random numbers over the joined table): the
        # training outcomes differ, so the check above is sensitive to the fault it guards against
        joined = pd.concat([labels_dev, ext_labels], ignore_index=True)
        old = tr_rules.RuleTrials(rule, joined, "receptor", 0.05)
        new = tr_rules.RuleTrials(rule, labels_dev, "receptor", 0.05)
        rows = np.flatnonzero(tr_rules.enrolled_mask(labels_dev, "hearing"))
        _, w_old, y_old, _ = old.slices("hearing", rows, rows[:0])
        _, w_new, y_new, _ = new.slices("hearing", rows, rows[:0])
        assert np.array_equal(w_old, w_new) and not np.array_equal(y_old, y_new)


def test_rule_draws_belong_to_the_image(tmp_path, monkeypatch):
    """Under a rule the common random numbers belong to the map, not to the fold: a read on other folds (the
    validation read's pseudo-folds, say) gives every training map the allocation and outcome the external read
    gives it. (Under the sharp rule the Giles trial's draws follow the fold: only the read on the same folds can
    match, which the test above checks.)"""
    from neurocausalpfn.prior import giles_replica as gr
    from tests.test_secondary_common import fake_pairs

    kw, _log = driver_inputs(tmp_path, monkeypatch)
    calls = _capture_sims(monkeypatch)
    ext.run(out=str(tmp_path / "ext"), panel=[], only_panel=False, dr=False, learners=["one"],
            rule="coverage_s4", modalities=["receptor"], **kw)
    got = _sims(calls[0])
    names = sorted(os.listdir(os.path.join(kw["data_dir"], "disconnectomes")))
    labels_dev = ext.labels_cached(names, None, "receptor", "unused", "dev", {"coverage": True})
    n = len(labels_dev)
    rng = np.random.default_rng(7)
    other = rng.permutation(n)
    folds = [(np.sort(np.setdiff1d(np.arange(n), other[i::5])), np.sort(other[i::5])) for i in range(5)]
    Z = np.random.default_rng(8).normal(size=(n, 3))
    sims = []
    gr.evaluate_representation.__wrapped__(Z, labels_dev, fake_pairs(), dict(gr.HEADLINE_SCENARIOS["ideal"]),
                                           n_folds=5, folds=folds, classifiers=["logistic_regression"],
                                           learners=("one",), deficits=[1], collect_sims=sims, rule="coverage_s4",
                                           rule_split="receptor", rule_half_cut=gr.ROI_THRESH)
    val = pd.DataFrame(sims)[SIM_COLS].drop_duplicates(["filename", "deficit"]).set_index(["filename", "deficit"])
    both = got.join(val, on=["filename", "deficit"], rsuffix="_v", how="inner")
    assert len(both) > 0.5 * len(got)
    assert (both["W"] == both["W_v"]).all() and (both["Y"] == both["Y_v"]).all()
    assert (both["y_true"].to_numpy().tobytes() == both["y_true_v"].to_numpy().tobytes())


def test_rank_rules_refused_and_rows_checked(tmp_path, monkeypatch):
    kw, _log = driver_inputs(tmp_path, monkeypatch)
    for rule in ("volume_threshold", "centroid_graded"):
        with pytest.raises(SystemExit, match="rank rule"):
            ext.run(out=str(tmp_path / rule), panel=[], only_panel=False, dr=False, learners=["one"], rule=rule,
                    **kw)
    from neurocausalpfn.prior import trial_rules as tr_rules
    dev = pd.DataFrame({"hearing_W1": [1, 1, 0, 1], "hearing_W0": [0, 1, 1, 1],
                        "hearing_cov_W1": [0.2, 0.1, 0.0, 0.3], "hearing_cov_W0": [0.0, 0.1, 0.2, 0.05]})
    xt = dev.iloc[:2].reset_index(drop=True)
    with ext.external_rule_trials(dev, xt):
        rt = tr_rules.RuleTrials("coverage_s4", pd.concat([dev, xt], ignore_index=True), "receptor", 0.05, 0)
        assert isinstance(rt, ext.ExternalRuleTrials)
        with pytest.raises(ValueError, match="training rows come from"):
            rt.slices("hearing", np.array([0, 4]), np.array([5]))
        y_tr, W, Y, y_te = rt.slices("hearing", np.array([0, 1, 3]), np.array([4, 5]))
        assert np.allclose(y_te, (np.minimum(np.array([0.2, 0.1]) / 0.1, 1) - np.minimum(np.array([0.0, 0.1]) / 0.1, 1)
                                  + 1) / 2)
    assert tr_rules.RuleTrials is not None and not isinstance(
        tr_rules.RuleTrials("null", dev, "receptor", 0.05, 0), ext.ExternalRuleTrials)   # restored on exit


# ----------------------------------------------------------------------------------------------- point 2
def test_effect_kinds_are_the_effect_estimators():
    assert hook.EFFECT_KINDS == ee.NAMES
    for name in ee.NAMES:
        assert name in hook.KINDS
        assert hook.parse(name)[:2] == (name, name)
    with pytest.raises(SystemExit, match="takes no argument"):
        hook.KINDS["lr_tuned"]("C=3")


@pytest.fixture
def clean_registries(monkeypatch):
    from neurocausalpfn.pfn import panel as pn
    from neurocausalpfn.prior import giles_replica as gr
    monkeypatch.setattr(gr, "CLASSIFIERS", {})
    monkeypatch.setattr(gr, "ESTIMATORS", {})
    monkeypatch.setattr(pn, "PANEL", dict(pn.PANEL))
    monkeypatch.setattr(pn, "REGRESSOR_TWINS", dict(pn.REGRESSOR_TWINS))


def _effest_run(tmp_path, monkeypatch, names, learners, dr_bases, rule=None, **more):
    kw, _log = driver_inputs(tmp_path, monkeypatch)
    sharp = tmp_path / "sharp"
    if not (sharp / "latents").exists():
        ext.run(out=str(sharp), panel=[], only_panel=False, dr=False, learners=["one"], modalities=["receptor"],
                **kw)
    out = tmp_path / ("pb_" + "_".join(names) + (f"_{rule}" if rule else ""))
    ext.run(out=str(out), panel=[], only_panel=False, dr=False, learners=learners, dr_bases=dr_bases,
            estimators=names, only_estimators=True, latents_from=str(sharp), modalities=["receptor"], rule=rule,
            **kw, **more)
    tag = f"receptor+{rule}" if rule else "receptor"
    res = pd.read_csv(out / tag / "replica_results.csv")
    choices = json.load(open(out / f"score_choices{'+' + rule if rule else ''}.json"))
    long = pd.read_csv(out / f"ext_sets_all{'+' + rule if rule else ''}.csv")
    return res, choices, long


def test_lr_tuned_s_t_x_dr_in_the_external_read(tmp_path, monkeypatch, clean_registries):
    res, choices, long = _effest_run(tmp_path, monkeypatch, ["lr_tuned"], ["one", "two", "dr", "x"], ["lr_tuned"])
    got = set(zip(res["classifier"], res["learner"]))
    assert got == {("lr_tuned", "one"), ("lr_tuned", "two"), ("lr_tuned", "dr"), ("lr_tuned", "x")}
    assert np.isfinite(res["pehe_paper"]).all()
    assert choices["estimators"] == ["lr_tuned"] and choices["effect_estimators"] == ["lr_tuned"]
    assert choices["effect_settings"]["lr_tuned"] == json.loads(json.dumps(ee.settings("lr_tuned")))
    assert choices["estimator_kinds"][0]["form"] == "base model + regressor"
    assert {("lr_tuned", lr) for lr in ("one", "two", "dr", "x")} <= set(zip(long["classifier"], long["learner"]))
    assert ("none", "no_effect") in set(zip(long["classifier"], long["learner"]))


def test_effect_estimators_under_the_linear_rule(tmp_path, monkeypatch, clean_registries):
    res, choices, _ = _effest_run(tmp_path, monkeypatch, ["lr_tuned"], ["one", "dr"], ["lr_tuned"],
                                  rule="coverage_s4")
    assert set(res["rule"]) == {"coverage_s4"} and choices["rule"] == "coverage_s4"


@pytest.mark.skipif(not _have("xgboost"), reason="xgboost not installed")
def test_xgb_tuned_in_the_external_read(tmp_path, monkeypatch, clean_registries):
    monkeypatch.setenv("NCPFOLD_THREADS", "2")
    res, choices, _ = _effest_run(tmp_path, monkeypatch, ["xgb_tuned"], ["one", "two", "dr", "x"], ["xgb_tuned"])
    assert set(zip(res["classifier"], res["learner"])) == {("xgb_tuned", lr) for lr in ("one", "two", "dr", "x")}
    assert choices["effect_settings"]["xgb_tuned"]["inner_folds"] == ee.XGB_INNER_FOLDS


@pytest.mark.skipif(not (_have("econml") and _have("stochtree")), reason="econml / stochtree not installed")
def test_causal_forest_and_bcf_in_the_external_read(tmp_path, monkeypatch, clean_registries):
    monkeypatch.setenv("NCPFOLD_THREADS", "2")
    monkeypatch.setitem(ee.CAUSAL_FOREST, "n_estimators", 200)          # speed only
    monkeypatch.setitem(ee.BCF, "num_burnin", 100)
    monkeypatch.setitem(ee.BCF, "num_mcmc", 100)
    res, choices, long = _effest_run(tmp_path, monkeypatch, ["causal_forest", "bcf"], [], [])
    assert set(zip(res["classifier"], res["learner"])) == {("causal_forest", "in_context"), ("bcf", "in_context")}
    assert np.isfinite(res["pehe_paper"]).all()
    assert [r["form"] for r in choices["estimator_kinds"]] == ["in-context", "in-context"]
    assert choices["effect_settings"]["causal_forest"]["n_estimators"] == 200
    assert {"causal_forest", "bcf", "none"} <= set(long["classifier"])


@pytest.mark.skipif(not all(_have(m) for m in ("econml", "stochtree", "xgboost")), reason="needs the effest venv")
def test_all_four_together_under_the_linear_rule(tmp_path, monkeypatch, clean_registries):
    monkeypatch.setenv("NCPFOLD_THREADS", "2")
    monkeypatch.setitem(ee.CAUSAL_FOREST, "n_estimators", 200)
    monkeypatch.setitem(ee.BCF, "num_burnin", 100)
    monkeypatch.setitem(ee.BCF, "num_mcmc", 100)
    res, choices, _ = _effest_run(tmp_path, monkeypatch, list(ee.NAMES), ["one", "two", "dr"],
                                  ["xgb_tuned", "lr_tuned"], rule="coverage_s4")
    want = {("causal_forest", "in_context"), ("bcf", "in_context")} | {
        (c, lr) for c in ("xgb_tuned", "lr_tuned") for lr in ("one", "two", "dr")}
    assert set(zip(res["classifier"], res["learner"])) == want
    assert choices["effect_estimators"] == list(ee.NAMES)


NO_TORCH = r"""
import sys
from pathlib import Path


class _NoTorch:
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("torch is not installed here (test)")
        return None


sys.meta_path.insert(0, _NoTorch())
import pytest
from neurocausalpfn.prior import giles_replica as gr
from ncpfold import external as ext
from tests.test_external_paperb import driver_inputs

tmp = Path(sys.argv[1])
mp = pytest.MonkeyPatch()
kw, _ = driver_inputs(tmp, mp)
mp.setattr(gr, "CLASSIFIERS", {})
ext.run(out=str(tmp / "notorch"), panel=[], only_panel=False, dr=False, learners=["one", "dr"],
        dr_bases=["lr_tuned"], estimators=["lr_tuned"], only_estimators=True, latents_from=str(tmp / "sharp"),
        modalities=["receptor"], rule="coverage_s4", **kw)
assert "torch" not in sys.modules
print("NO TORCH OK")
"""


def test_latents_from_runs_without_torch(tmp_path, monkeypatch):
    """The effest venv has no torch: with ``--latents-from`` the external read encodes nothing and never imports
    it (the latents of the first read are written here, in this process, where torch may be present)."""
    kw, _log = driver_inputs(tmp_path, monkeypatch)
    ext.run(out=str(tmp_path / "sharp"), panel=[], only_panel=False, dr=False, learners=["one"],
            modalities=["receptor"], **kw)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO)] + [p for p in sys.path if p]))
    r = subprocess.run([sys.executable, "-c", NO_TORCH, str(tmp_path)], cwd=str(REPO), env=env,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    assert "NO TORCH OK" in r.stdout
    assert (tmp_path / "notorch" / "receptor+coverage_s4" / "replica_results.csv").exists()


# ----------------------------------------------------------------------------------------- points 4 and 7
def test_resume_refuses_other_choices(tmp_path, monkeypatch):
    """A split already scored into --out is reused only with the same choices (audit point 7)."""
    kw, _log = driver_inputs(tmp_path, monkeypatch)
    out = tmp_path / "pb"
    one = dict(panel=[], only_panel=False, dr=False, modalities=["receptor"], **kw)
    ext.run(out=str(out), learners=["one"], **one)
    choices = json.load(open(out / "score_choices.json"))
    assert choices["learners"] == ["one"] and choices["classifiers"] == ["logistic_regression", "extra_trees"]
    assert choices["scenario"] == "ideal" and choices["deficits"] == [1] and choices["dr_seed"] == 0
    before = (out / "receptor" / "replica_predictions.csv.gz").read_bytes()
    ext.run(out=str(out), learners=["one"], **one)                     # same choices: reused
    assert (out / "receptor" / "replica_predictions.csv.gz").read_bytes() == before
    with pytest.raises(SystemExit, match="already scored with other choices.*learners"):
        ext.run(out=str(out), learners=["one", "two"], **one)
    with pytest.raises(SystemExit, match="already scored with other choices.*dr_seed"):
        ext.run(out=str(out), learners=["one"], dr_seed=3, **one)
    assert json.load(open(out / "score_choices.json")) == choices      # not rewritten by a refused run
    with pytest.raises(SystemExit, match="already scored with Paper B's options"):
        ext.run(out=str(out), **one)                                    # Paper A's settings into a Paper B folder
    legacy = tmp_path / "legacy"
    ext.run(out=str(legacy), **one)
    ext.run(out=str(legacy), **one)                                     # Paper A's resume: unchanged
    with pytest.raises(SystemExit, match="without Paper B's options"):
        ext.run(out=str(legacy), learners=["one"], **one)
    ext.run(out=str(out), learners=["one", "two"], rule="coverage_s4", **one)   # another tag: its own folder


@pytest.mark.skipif(os.name == "nt" or not all(shutil.which(c) for c in ("bash", "sha256sum")),
                    reason="needs bash and GNU coreutils (Linux)")
def test_copy_inputs_checks_paper_a_files(tmp_path):
    """qsub/paperB_external/copy_inputs.sh copies Paper A's inputs once, by sha256, and the jobs' check fails on
    any change to a copy (audit point 4)."""
    script = REPO / "qsub" / "paperB_external" / "copy_inputs.sh"
    pa, pb = tmp_path / "PA", tmp_path / "PB"
    (pa / "labels").mkdir(parents=True)
    (pa / "external_pool.tsv").write_text("pool\n")
    for m in ("receptor", "genetics"):
        (pa / "labels" / f"labels_{m}_dev_a.csv").write_text(f"x,{m}\n")
    for s in range(3):
        d = pa / "score_ext" / f"E13a_myr_s{s}" / "latents"
        d.mkdir(parents=True)
        for k in range(10):
            (d / f"fold{k}.npz").write_text(f"{s}{k}\n")
    run = lambda *a: subprocess.run(["bash", str(script), *a], capture_output=True, text=True)
    r = run(str(pa), str(pb))
    assert r.returncode == 0 and "33 files" in r.stdout, r.stdout + r.stderr
    c = pb / "inputs" / "paperA_ext_27dec"
    assert (c / "score_ext" / "E13a_myr_s2" / "latents" / "fold9.npz").read_text() == "29\n"
    assert not os.access(c / "external_pool.tsv", os.W_OK)
    assert (pb / "labels" / "labels_receptor_dev_a.csv").read_text() == "x,receptor\n"
    assert run("--check", str(pb)).returncode == 0
    f = c / "score_ext" / "E13a_myr_s1" / "latents" / "fold3.npz"
    os.chmod(f, 0o600)
    f.write_text("changed\n")
    assert run("--check", str(pb)).returncode != 0
    (pa / "score_ext" / "E13a_myr_s0" / "latents" / "fold4.npz").unlink()
    assert run(str(pa), str(tmp_path / "PB2")).returncode != 0            # 29 of 30 folds: refused
