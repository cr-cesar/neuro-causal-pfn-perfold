"""Clinical baseline driver with the three learners (César, 19 Dec 2026):
``--learner one | two | dr`` on the same kept patients, each run in its own
output folder, every table carrying its learner.

``sk_test`` is a small sklearn random forest registered as a replica
classifier and regressor. TEST-ONLY: it stands in for TabPFN, which needs
weights that are not available offline; the real run uses ``--classifier tabpfn``."""
import numpy as np
import pandas as pd
import pytest

from ncpfold import clinical_baseline as cbl
from tests.test_secondary_common import fake_pairs, make_inputs


@pytest.fixture
def sk_test(monkeypatch):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    from neurocausalpfn.prior import giles_replica as gr
    monkeypatch.setattr(gr, "CLASSIFIERS", {})
    monkeypatch.setattr(gr, "REGRESSORS", {})
    gr.register_classifier("sk_test", lambda: RandomForestClassifier(
        n_estimators=30, min_samples_leaf=3, random_state=0))
    gr.register_regressor("sk_test", lambda: RandomForestRegressor(
        n_estimators=30, min_samples_leaf=5, random_state=0))
    return "sk_test"


def _inputs(tmp_path, monkeypatch):
    data_dir, rep, names, labels, y = make_inputs(str(tmp_path))
    monkeypatch.setattr(cbl.gr, "load_atlas_pairs", lambda atlas_dir, modality: fake_pairs())
    monkeypatch.setattr(cbl, "cached_labels", lambda *a, **k: labels)
    rng = np.random.default_rng(5)
    rows = [{"filename": nm, "NIHSS": "NA" if i % 7 == 0 else f"{rng.integers(0, 25)}",
             "age": f"{40 + i % 50}", "sex": "" if i % 11 == 0 else ("M" if i % 2 else "F")}
            for i, nm in enumerate(names)]
    clin = tmp_path / "clinical.csv"
    pd.DataFrame(rows).to_csv(clin, index=False)
    return data_dir, rep, str(clin)


def test_three_learners_same_patients_separate_folders(tmp_path, monkeypatch, sk_test):
    data_dir, rep, clin = _inputs(tmp_path, monkeypatch)
    out = {}
    for learner in ("one", "two", "dr"):
        out[learner] = cbl.run(rep, data_dir, "unused", clin, str(tmp_path / "out"), deficits=[1],
                               classifier=sk_test, register=False, allow_missing=True,
                               learner=learner, dr_folds=3, dr_seed=1)
    base = tmp_path / "out" / "secondary" / "clinical_baseline" / "V1" / "V1" / "seed0"
    for learner, folder in (("one", "img"), ("two", "img-learner-two"), ("dr", "img-learner-dr")):
        res, tri, paired = out[learner]
        for f in ("clinical_results.csv", "clinical_trials.csv", "clinical_paired.csv"):
            got = pd.read_csv(base / folder / f)
            assert set(got["learner"]) == {learner}, (learner, f)
        assert (tri["n_kept"] == out["one"][1]["n_kept"]).all()
        done = res[res["skipped"] == ""]
        assert (done.groupby(["split", "fold"])["features"].size() == 3).all()
    # the three learners fit exactly the same patients in every (split, fold)
    md5 = {l: out[l][0].loc[out[l][0]["skipped"] == ""].groupby(["split", "fold"])["subset_md5"].first()
           for l in out}
    assert md5["one"].equals(md5["two"]) and md5["one"].equals(md5["dr"])
    dr = out["dr"][0]
    assert set(dr.loc[dr["skipped"] == "", "dr_folds"]) == {3}
    assert set(dr.loc[dr["skipped"] == "", "learner_analysis"]) == {"secondary"}


def test_dr_without_a_regressor_stops(tmp_path, monkeypatch, sk_test):
    from neurocausalpfn.prior import giles_replica as gr
    data_dir, rep, clin = _inputs(tmp_path, monkeypatch)
    monkeypatch.setattr(gr, "REGRESSORS", {})
    with pytest.raises(SystemExit, match="needs a regressor"):
        cbl.run(rep, data_dir, "unused", clin, str(tmp_path / "out"), deficits=[1],
                classifier=sk_test, register=False, allow_missing=True, learner="dr")


def test_cli_offers_the_three_learners():
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), pytest.raises(SystemExit):
        cbl.main(["--help"])
    text = buf.getvalue()
    assert "{one,two,dr}" in text and "--dr-folds" in text and "--dr-seed" in text
