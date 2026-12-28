"""Paper B's estimators in the per-fold scoring (28 Dec 2026): ``--learners``
(the X-learner), ``--dr-bases`` (the DR-learner on any base with a regressor
twin) and ``--representation-term`` (M-e). Synthetic inputs only; the built-in
logistic regression and ExtraTrees and their twins (Ridge, ExtraTreesRegressor)
stand in for the panel, whose weights are not available offline."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from ncpfold import score
from tests.test_secondary_common import fake_pairs, make_inputs

OUT = ("replica", "V1", "V1", "seed0", "primary")


def _score(tmp_path, monkeypatch, out, seen=None, **kw):
    from neurocausalpfn.prior import giles_replica as gr
    monkeypatch.setattr(gr, "REGRESSORS", {})
    data_dir, rep, names, labels, y = make_inputs(str(tmp_path / "in"))
    monkeypatch.setattr(score.gr, "load_atlas_pairs", lambda atlas_dir, modality: fake_pairs())
    monkeypatch.setattr(score, "cached_labels", lambda *a, **k: labels)
    if seen is not None:
        real = score.gr.evaluate_representation

        def _eval(*a, **k):
            seen.append(dict(k))
            return real(*a, **k)

        monkeypatch.setattr(score.gr, "evaluate_representation", _eval)
    rows = score.score_reps([rep], data_dir, "unused", str(out), deficits=[1], **kw)
    d = os.path.join(out, *OUT)
    return rows[0], pd.read_csv(os.path.join(d, "replica_results.csv")), d


def test_x_dr_and_representation_term_beside_s_and_t(tmp_path, monkeypatch):
    head0, res0, d0 = _score(tmp_path / "a", monkeypatch, tmp_path / "plain", save_predictions=True)
    head, res, d = _score(tmp_path / "b", monkeypatch, tmp_path / "paperb", save_predictions=True,
                          learners=["one", "two", "x"], dr=True,
                          dr_bases=["logistic_regression", "extra_trees"], representation_term="extra_trees")
    both = ["logistic_regression", "extra_trees"]
    x, dr, o = (res[res["learner"] == k] for k in ("x", "dr", "oracle"))
    assert set(x["classifier"]) == set(both) and set(dr["classifier"]) == set(both)
    assert set(o["classifier"]) == {"extra_trees"} and (o["analysis"] == "bound").all()
    assert (x["analysis"] == "secondary").all() and (dr["analysis"] == "secondary").all()
    # the S- and T-rows are those of the plain run, value for value, and the headline is unmoved
    st = res[res["learner"].isin(["one", "two"])].reset_index(drop=True)
    pd.testing.assert_frame_equal(st, res0)
    for k in ("pehe_paper_mean", "classifier", "learner"):
        assert head[k] == head0[k]
    assert head["learners"] == "one,two,dr,x" and head["representation_term"] == "extra_trees"
    assert head["dr_bases"] == "logistic_regression,extra_trees"
    p = pd.read_csv(os.path.join(d, "replica_predictions.csv.gz"))
    assert set(p["learner"]) == {"one", "two", "dr", "x", "oracle"}
    assert len(p[p["learner"] == "oracle"]) == len(p[(p["learner"] == "one") & (p["classifier"] == "extra_trees")])
    log = json.load(open(os.path.join(d, "images_scored.json")))
    assert log["x_bases"] == both and log["representation_term"] == "extra_trees"
    # the informative latents carry the true effect: M-e beats predicting no effect
    tau = 2 * p.loc[p["learner"] == "oracle", "y_true"] - 1
    assert ((p.loc[p["learner"] == "oracle", "tau_hat"] - tau) ** 2).mean() < (tau ** 2).mean()


def test_learners_x_alone_skips_s_and_t(tmp_path, monkeypatch):
    head, res, _ = _score(tmp_path, monkeypatch, tmp_path / "o", learners=["x"])
    assert set(res["learner"]) == {"x"}
    assert head["classifier"] == "" and not np.isfinite(head["pehe_mean"])   # nothing primary to select


def test_flags_off_pass_nothing_new(tmp_path, monkeypatch):
    seen = []
    _score(tmp_path, monkeypatch, tmp_path / "o", seen=seen)
    assert not {"x_classifiers", "dr_classifiers", "oracle"} & set(seen[0])
    assert tuple(seen[0]["learners"]) == ("one", "two")
    seen.clear()
    _score(tmp_path / "b", monkeypatch, tmp_path / "o2", seen=seen, learners=["x"])
    assert seen[0]["x_classifiers"] == ["logistic_regression", "extra_trees"] and seen[0]["dr_classifiers"] == []


@pytest.mark.parametrize("kw,msg", [
    (dict(dr_bases=["extra_trees"]), "needs the DR-learner"),
    (dict(learners=["dr"]), "needs a base with a regressor twin"),
    (dict(dr=True, dr_bases=["tabicl"]), "not among the scored classifiers"),
    (dict(representation_term="foo"), "no regressor twin"),
    (dict(learners=[]), "nothing to score"),
])
def test_refusals(tmp_path, monkeypatch, kw, msg):
    with pytest.raises(SystemExit, match=msg):
        _score(tmp_path, monkeypatch, tmp_path / "o", **kw)


def test_refuses_an_old_core(tmp_path, monkeypatch):
    def old_eval(Z, labels_df, pairs, scenario, n_folds=10, deficits=None, classifiers=(), learners=(),
                 collect_sims=None, folds=None, dr_folds=5, dr_seed=0, collect_preds=None, redraw=0,
                 redraw_subset=1.0):
        raise AssertionError("must not be called")

    monkeypatch.setattr(score.gr, "evaluate_representation", old_eval)
    with pytest.raises(SystemExit, match="update neuro-causal-pfn"):
        score.score_reps([str(tmp_path)], str(tmp_path), "unused", str(tmp_path / "o"), learners=["x"])


def test_cli_passes_the_estimator_options(monkeypatch):
    got = {}
    monkeypatch.setattr(score, "score_reps", lambda *a, **k: got.update(k))
    score.main(["--reps", "r", "--data-dir", "d", "--atlas-dir", "a", "--learners", "x", "dr",
                "--dr-bases", "tabicl", "extra_trees", "--representation-term"])
    assert got["learners"] == ["x", "dr"] and got["dr_bases"] == ["tabicl", "extra_trees"]
    assert got["representation_term"] == "tabpfn"
    got.clear()
    score.main(["--reps", "r", "--data-dir", "d", "--atlas-dir", "a"])
    assert got["learners"] is None and got["dr_bases"] == [] and got["representation_term"] is None
    with pytest.raises(SystemExit):
        score.main(["--reps", "r", "--data-dir", "d", "--atlas-dir", "a", "--learners", "z"])
