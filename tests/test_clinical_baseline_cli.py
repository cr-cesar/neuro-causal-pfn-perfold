"""Clinical baseline driver (secondary analysis, 11 Dec) on synthetic inputs:
both splits, the primary scoring's folds, counts of dropped patients, the
three fits on one subset, and the three output tables.

``sk_test`` is a small sklearn random forest registered as a replica
classifier. TEST-ONLY: it stands in for TabPFN, which needs weights that are
not available offline; the real run uses ``--classifier tabpfn``."""
import os

import numpy as np
import pandas as pd
import pytest

from ncpfold import clinical_baseline as cbl
from tests.test_secondary_common import fake_pairs, make_inputs


@pytest.fixture
def sk_test(monkeypatch):
    from sklearn.ensemble import RandomForestClassifier

    from neurocausalpfn.prior import giles_replica as gr
    monkeypatch.setattr(gr, "CLASSIFIERS", {})
    gr.register_classifier("sk_test", lambda: RandomForestClassifier(
        n_estimators=40, min_samples_leaf=3, random_state=0))
    return "sk_test"


def test_clinical_baseline_end_to_end(tmp_path, monkeypatch, sk_test):
    data_dir, rep, names, labels, y = make_inputs(str(tmp_path))
    monkeypatch.setattr(cbl.gr, "load_atlas_pairs", lambda atlas_dir, modality: fake_pairs())
    monkeypatch.setattr(cbl, "cached_labels", lambda *a, **k: labels)
    rng = np.random.default_rng(5)
    rows, n_missing = [], 0
    for i, nm in enumerate(names):
        nihss, age, sex = f"{rng.integers(0, 25)}", f"{40 + i % 50}", "M" if i % 2 else "F"
        if i % 7 == 0:
            nihss = "NA"; n_missing += 1
        elif i % 11 == 0:
            sex = ""; n_missing += 1
        if i % 13 == 0 and i % 7 and i % 11:
            n_missing += 1
            continue                                   # absent from the table: missing
        rows.append({"filename": nm, "NIHSS": nihss, "age": age, "sex": sex})
    clin = tmp_path / "clinical.csv"
    pd.DataFrame(rows).to_csv(clin, index=False)

    # complete case (the 11 Dec rule, still available)
    res, tri, paired = cbl.run(rep, data_dir, "unused", str(clin), str(tmp_path / "out"),
                               deficits=[1], classifier=sk_test, register=False,
                               require=["nihss", "age", "sex"])
    assert list(tri["split"]) == ["receptor", "genetics"]
    assert (tri["n_enrolled"] == len(names)).all()
    assert (tri["n_dropped"] == n_missing).all()
    assert (tri["n_kept"] == len(names) - n_missing).all()
    done = res[res["skipped"] == ""]
    assert (done.groupby(["split", "fold"])["subset_md5"].nunique() == 1).all()
    assert (done.groupby(["split", "fold"])["features"].size() == 3).all()
    assert (tri["pehe_paper_latents"] < tri["pehe_paper_clinical"]).all()   # latents carry the effect
    assert set(paired["over"]) == {"trials", "split_mean"}
    out = tmp_path / "out" / "secondary" / "clinical_baseline" / "V1" / "V1" / "seed0" / "img"
    for f in ("clinical_results.csv", "clinical_trials.csv", "clinical_paired.csv"):
        assert os.path.isfile(out / f)
    assert (pd.read_csv(out / "clinical_trials.csv")["analysis"] == "secondary: clinical baseline").all()

    # the 12 Dec rule: NIHSS required, a missing sex passed as missing (the
    # TEST-ONLY forest takes nan, as TabPFN-3.5 does)
    no_nihss = sum(1 for i in range(len(names)) if i % 7 == 0 or (i % 13 == 0 and i % 11))
    res2, tri2, _ = cbl.run(rep, data_dir, "unused", str(clin), str(tmp_path / "out2"),
                            deficits=[1], classifier=sk_test, register=False, allow_missing=True)
    assert (tri2["n_dropped"] == no_nihss).all()
    assert (tri2["n_kept_missing_sex"] > 0).all()
    assert set(res2.loc[res2["skipped"] == "", "require"]) == {"nihss"}
    # without native missing values the rule comes from the counts: sex loses > 5 % here
    res3, tri3, _ = cbl.run(rep, data_dir, "unused", str(clin), str(tmp_path / "out3"),
                            deficits=[1], classifier=sk_test, register=False)
    done3 = res3[res3["skipped"] == ""]
    assert set(done3["require"]) == {"nihss+age"} and set(done3["dropped_vars"]) == {"sex"}


def test_soop_hook_is_not_implemented(tmp_path, monkeypatch, sk_test):
    data_dir, rep, names, labels, y = make_inputs(str(tmp_path), n=40)
    with pytest.raises(NotImplementedError):
        cbl.run(rep, data_dir, "unused", "soop-files", str(tmp_path / "out"),
                clinical_source="soop", deficits=[1], classifier=sk_test, register=False)
