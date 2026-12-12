"""Secondary DR-learner in the per-fold scoring (11 Dec), on synthetic inputs:
DR rows beside the S-learner in replica_results.csv, the headline untouched,
and the 32-trial side-by-side table with the paired interval.

``sk_test`` is a small sklearn random forest registered as a replica
classifier and regressor. TEST-ONLY: it stands in for TabPFN, whose weights
are not available offline; the real run uses ``--panel tabpfn --dr``."""
import os

import numpy as np
import pandas as pd
import pytest

from ncpfold import dr_table, score
from tests.test_secondary_common import fake_pairs, make_inputs


@pytest.fixture
def sk_test(monkeypatch):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    from neurocausalpfn.prior import giles_replica as gr
    monkeypatch.setattr(gr, "CLASSIFIERS", {})
    monkeypatch.setattr(gr, "REGRESSORS", {})
    gr.register_classifier("sk_test", lambda: RandomForestClassifier(
        n_estimators=40, min_samples_leaf=3, random_state=0))
    gr.register_regressor("sk_test", lambda: RandomForestRegressor(
        n_estimators=60, min_samples_leaf=5, random_state=0))
    return "sk_test"


def _score(tmp_path, monkeypatch, sk_test, dr, out):
    data_dir, rep, names, labels, y = make_inputs(str(tmp_path / "in"))
    monkeypatch.setattr(score.gr, "load_atlas_pairs", lambda atlas_dir, modality: fake_pairs())
    monkeypatch.setattr(score, "cached_labels", lambda *a, **k: labels)
    # the test-only member is added to the classifiers the scorer passes on
    real_eval = score.gr.evaluate_representation

    def _eval(*a, **k):
        k["classifiers"] = list(k["classifiers"]) + [sk_test]
        return real_eval(*a, **k)

    monkeypatch.setattr(score.gr, "evaluate_representation", _eval)
    rows = score.score_reps([rep], data_dir, "unused", str(out), deficits=[1], dr=dr, dr_folds=5)
    res_path = os.path.join(out, "replica", "V1", "V1", "seed0", "primary", "replica_results.csv")
    return rows[0], pd.read_csv(res_path)


def test_dr_rows_beside_s_and_headline_unchanged(tmp_path, monkeypatch, sk_test):
    head_dr, res = _score(tmp_path, monkeypatch, sk_test, True, tmp_path / "with")
    dr = res[res["learner"] == "dr"]
    s = res[(res["learner"] == "one") & (res["classifier"] == sk_test)]
    assert set(dr["classifier"]) == {sk_test}                 # only the family with a regressor
    assert (dr["analysis"] == "secondary").all() and (s["analysis"] == "primary").all()
    assert dr["fold"].tolist() == s["fold"].tolist() and dr["n_test"].tolist() == s["n_test"].tolist()
    head_plain, _ = _score(tmp_path / "b", monkeypatch, sk_test, False, tmp_path / "without")
    for k in ("pehe_paper_mean", "classifier", "learner"):
        assert head_dr[k] == head_plain[k]                   # the DR-learner never moves the headline

    # two splits -> the side-by-side table and the paired interval
    table = dr_table.side_by_side({"receptor": res, "genetics": res}, classifier=sk_test)
    assert list(table["split"]) == ["receptor", "genetics"]
    assert {"pehe_paper_s_learner_primary", "pehe_paper_dr_learner_secondary"} <= set(table.columns)
    p = dr_table.paired(table)
    row = p[p["over"] == "trials"].iloc[0]
    assert row["n_deficits"] == 2 and row["label_a"].startswith("DR")
    assert np.isfinite(table["pehe_paper_dr_learner_secondary"]).all()


def test_dr_needs_a_regressor(tmp_path, monkeypatch):
    from neurocausalpfn.prior import giles_replica as gr
    monkeypatch.setattr(gr, "REGRESSORS", {})
    with pytest.raises(SystemExit):
        score.score_reps([str(tmp_path)], str(tmp_path), "unused", str(tmp_path), dr=True)


def test_side_by_side_refuses_results_without_dr():
    res = pd.DataFrame({"classifier": ["tabpfn"], "learner": ["one"], "deficit": ["hearing"],
                        "fold": [0], "n_test": [5], "pehe_paper": [0.4]})
    with pytest.raises(ValueError, match="--dr"):
        dr_table.side_by_side({"receptor": res})
