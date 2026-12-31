"""Paper B (31 Dec 2026): ``score --propensity`` for trials whose allocation depends on lesion location. The DR-
and X-learners run under location bias with each trial's estimated or true propensity; the folder and protocol
are tagged; the headline row reports the allocation AUC. Synthetic data only."""
import os

import numpy as np
import pandas as pd
import pytest

from ncpfold import score
from tests.test_clinical_validation_sites import _inputs
from tests.test_secondary_common import fake_pairs


@pytest.fixture
def sk_test(monkeypatch):
    """The built-in logistic regression and ExtraTrees with their regressor twins (registry reset)."""
    from neurocausalpfn.prior import giles_replica as gr
    monkeypatch.setattr(gr, "REGRESSORS", {})
    return "extra_trees"


def _run(tmp_path, monkeypatch, sk_test, **kw):
    data_dir, rep, (ft, vt), names, kind, labels, clin, pf = _inputs(str(tmp_path / "in"))
    monkeypatch.setattr(score.gr, "load_atlas_pairs", lambda atlas_dir, modality: fake_pairs())
    monkeypatch.setattr(score, "cached_labels", lambda *a, **k: labels)
    if "x" in kw.get("learners", []) or "dr" in kw.get("learners", []):
        kw.setdefault("dr_bases", ["logistic_regression", "extra_trees"] if "dr" in kw["learners"] else [])
    out = tmp_path / "out"
    rows = score.score_reps([rep], data_dir, "unused", str(out), deficits=[1], fold_table_csv=ft,
                            score_on="validation", validation_table_csv=vt, n_validation=100,
                            save_predictions=True, **kw)
    return rows[0], out


@pytest.mark.parametrize("prop", ["estimated", "simulator"])
def test_location_bias_with_a_propensity(tmp_path, monkeypatch, sk_test, prop):
    head, out = _run(tmp_path, monkeypatch, sk_test, scenario_name="location_bias_040",
                     learners=["one", "two", "x", "dr"], propensity=prop)
    tag = f"+location_bias_040+prop_{prop}"
    assert head["protocol"].endswith(tag) and head["propensity"] == prop and head["BIAS"] == 0.4
    d = os.path.join(out, "replica", "V1", "V1", "seed0")
    folder = [f for f in os.listdir(d) if tag in f]
    assert len(folder) == 1 and folder[0].endswith("-validation")
    res = pd.read_csv(os.path.join(d, folder[0], "replica_results.csv"))
    assert {"x", "dr"} <= set(res["learner"]) and (res["propensity"] == prop).all()
    assert np.isfinite(res.loc[res["learner"].isin(["x", "dr"]), "pehe_paper"]).all()
    assert 0 <= head["share_clipped_mean"] <= 1 and np.isfinite(head["alloc_auc_true_mean"])


def test_bias_without_a_propensity_is_refused(tmp_path, monkeypatch, sk_test):
    with pytest.raises(ValueError, match="propensity"):
        _run(tmp_path, monkeypatch, sk_test, scenario_name="location_bias_040", learners=["one", "x"])


def test_default_is_unchanged(tmp_path, monkeypatch, sk_test):
    seen = []
    real = score.gr.evaluate_representation
    monkeypatch.setattr(score.gr, "evaluate_representation", lambda *a, **k: seen.append(k) or real(*a, **k))
    head, out = _run(tmp_path, monkeypatch, sk_test, learners=["one", "x"])
    assert "propensity" not in seen[0] and "propensity" not in head and "+prop_" not in head["protocol"]


def test_cli_and_refusals(monkeypatch, tmp_path):
    got = {}
    monkeypatch.setattr(score, "score_reps", lambda *a, **k: got.update(k))
    score.main(["--reps", "r", "--data-dir", "d", "--atlas-dir", "a", "--scenario", "location_bias_040",
                "--propensity", "simulator"])
    assert got["propensity"] == "simulator" and got["scenario_name"] == "location_bias_040"
    got.clear()
    score.main(["--reps", "r", "--data-dir", "d", "--atlas-dir", "a"])
    assert got["propensity"] == "fixed"
    with pytest.raises(SystemExit):
        score.main(["--reps", "r", "--data-dir", "d", "--atlas-dir", "a", "--propensity", "guess"])

@pytest.mark.parametrize("est", ["causal_forest", "bcf"])
@pytest.mark.parametrize("prop", ["fixed", "estimated"])
def test_fixed_chance_estimators_are_refused_under_location_bias(tmp_path, monkeypatch, sk_test, est, prop):
    # the causal forest and BCF use the trial's known chance 0.5: under location bias the run stops before any fit,
    # with the default fixed propensity too (audit of 31 Dec)
    with pytest.raises(SystemExit, match=est):
        _run(tmp_path, monkeypatch, sk_test, scenario_name="location_bias_040", learners=["one", "two"],
             propensity=prop, estimators=[est])


def test_images_scored_records_the_propensity(tmp_path, monkeypatch, sk_test):
    import glob
    import json
    head, out = _run(tmp_path, monkeypatch, sk_test, scenario_name="location_bias_040",
                     learners=["one", "x"], propensity="simulator")
    (f,) = glob.glob(str(out / "**" / "images_scored.json"), recursive=True)
    log = json.load(open(f))
    assert log["propensity"] == "simulator" and log["scenario_name"] == "location_bias_040"
