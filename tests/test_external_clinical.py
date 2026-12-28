"""The clinical baseline on the external read (28 Dec 2026), on synthetic data
only: the external maps' clinical values come from the source manifests;
the trial is the external read's; the kept patients are those with an NIHSS;
a set's value read from the predictions equals the clinical baseline run on
that set alone; the pooled value equals the fits' own rows. ``sk_test`` (a
small random forest) stands in for TabPFN."""
import csv
import json
import os

import numpy as np
import pandas as pd
import pytest

from ncpfold import external as ext
from ncpfold import external_clinical as xc
from tests.external_harness import make_case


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


def _write_tsv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    return str(path)


def _clinical(case, tmp_path):
    """The training side's table (some NIHSS missing) and one manifest per
    source: SOOP with all three, ISLES-24 with some sex missing, ISLES 2022
    without NIHSS (as the real manifests)."""
    rng = np.random.default_rng(7)
    dev = tmp_path / "clinical_dev.csv"
    with open(dev, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "nihss", "age", "sex"])
        for i, nm in enumerate(case["names"]):
            w.writerow([nm, "" if i % 4 == 0 else int(rng.integers(0, 25)), 40 + i % 50, "M" if i % 2 else "F"])
    pool = case["pool"]
    man = {}
    for src in ("soop", "isles24", "isles22"):
        rows = []
        for c in pool.loc[pool["source"] == src, "case"]:
            nihss = "" if src == "isles22" else str(int(rng.integers(0, 25)))
            age = "89+" if (src == "soop" and c % 11 == 0) else str(40 + c % 45)
            sex = "" if (src == "isles24" and c % 2 == 0) else ("M" if c % 3 else "F")
            rows.append({"case": f"c{c:04d}", "nihss": nihss, "age": age, "sex": sex})
        man[src] = _write_tsv(tmp_path / f"manifest_{src}.tsv", rows)
    return str(dev), man


def _setup(tmp_path, monkeypatch, sk):
    case = make_case(tmp_path, monkeypatch)
    monkeypatch.setattr(xc, "labels_cached", case["fake_labels"])
    first = tmp_path / "first"
    ext.run(rep_dir=case["rep"], pool_tsv=case["pool_tsv"], data_dir=case["data"], atlas_dir="unused",
            fold_table_csv=case["table"], out=str(first), labels_cache=str(tmp_path / "lab"),
            panel=[sk], only_panel=True, dr=True, check_n=5, device="cpu", deficits=[1], encode_only=True)
    dev, man = _clinical(case, tmp_path)
    return case, first, dev, man


def _kw(case, first, dev, man, out, sk, learner="one"):
    return dict(rep_dir=case["rep"], latents_from=str(first), pool_tsv=case["pool_tsv"], data_dir=case["data"],
                atlas_dir="unused", fold_table_csv=case["table"], labels_cache="unused", clinical_csv=dev,
                ext_manifests=man, out=str(out), learner=learner, classifier=sk, deficits=[1],
                allow_missing=True)


def test_ext_clinical_values_from_the_manifests(tmp_path, monkeypatch):
    case = make_case(tmp_path, monkeypatch)
    _dev, man = _clinical(case, tmp_path)
    C = xc.ext_clinical_values(case["pool"], man)
    sc = case["pool"][case["pool"]["scored"] == 1].reset_index(drop=True)
    assert C.shape == (len(sc), 3)
    soop = (sc["source"] == "soop").to_numpy()
    assert np.isfinite(C[soop]).all()
    assert np.isnan(C[(sc["source"] == "isles22").to_numpy(), 0]).all()       # no NIHSS in ISLES 2022
    c11 = ((sc["source"] == "soop") & (sc["case"] % 11 == 0)).to_numpy()
    assert (C[c11, 1] == 89.0).all()                                           # "89+" counts as 89
    assert set(np.unique(C[soop, 2])) <= {0.0, 1.0}
    # a source without a manifest is missing on all three
    C2 = xc.ext_clinical_values(case["pool"], {k: v for k, v in man.items() if k != "isles24"})
    assert np.isnan(C2[(sc["source"] == "isles24").to_numpy()]).all()


@pytest.mark.parametrize("learner", ["one", "dr"])
def test_driver_sets_and_counts(tmp_path, monkeypatch, sk_test, learner):
    case, first, dev, man = _setup(tmp_path, monkeypatch, sk_test)
    out = tmp_path / f"clin_{learner}"
    rec = xc.run(**_kw(case, first, dev, man, out, sk_test, learner))
    for f in ("ext_clinical_results.csv", "ext_clinical_sets.csv", "ext_clinical_record.json"):
        assert os.path.isfile(out / f)
    C = xc.ext_clinical_values(case["pool"], man)
    assert rec["counts"]["n_ext_with_nihss"] == int(np.isfinite(C[:, 0]).sum())
    tab = pd.read_csv(out / "ext_clinical_sets.csv")
    assert set(tab["features"]) == {"latents", "clinical", "latents+clinical"}
    assert "isles22" not in set(tab["source"])                                 # nobody kept
    assert set(tab["learner"]) == {learner}
    # the sources partition each set's kept patients
    for (st, split, which), g in tab.groupby(["set", "split", "features"]):
        assert g.loc[g["source"] != "pooled", "n_patients"].sum() == int(g.loc[g["source"] == "pooled", "n_patients"].iloc[0])
    # the whole pool's value equals the fits' own rows (mean over folds)
    res = pd.read_csv(out / "ext_clinical_results.csv")
    done = res[res["skipped"].fillna("") == ""]
    for (split, which), g in done.groupby(["split", "features"]):
        row = tab[(tab["set"] == "dups_in") & (tab["source"] == "pooled") & (tab["split"] == split)
                  & (tab["features"] == which)].iloc[0]
        assert row["pehe_paper"] == pytest.approx(g["pehe_paper"].mean(), abs=1e-12)
    # outputs carry no source path and no clinical value column
    for f in ("ext_clinical_sets.csv", "ext_clinical_record.json"):
        txt = open(out / f).read()
        assert "extsrc" not in txt and "manifest_" not in txt


def test_a_source_equals_a_run_on_it_alone(tmp_path, monkeypatch, sk_test):
    """The SOOP rows read from the predictions equal the clinical baseline run
    with only SOOP's maps on the evaluation side."""
    from neurocausalpfn.prior import clinical_baseline as cb
    from neurocausalpfn.prior import giles_replica as gr
    from tests.test_secondary_common import fake_pairs

    case, first, dev, man = _setup(tmp_path, monkeypatch, sk_test)
    out = tmp_path / "clin"
    xc.run(**_kw(case, first, dev, man, out, sk_test))
    tab = pd.read_csv(out / "ext_clinical_sets.csv")
    # by hand: the same trial with SOOP's scored maps only
    from ncpfold.folds import file_md5, list_images, load_fold_table, modality_dirs, task_dir
    from ncpfold.score import rep_meta
    meta = rep_meta(case["rep"])
    dev_files = list_images(task_dir(modality_dirs(case["data"]), "disconnectome"))
    folds = ext.stored_folds(case["rep"], meta, dev_files, load_fold_table(case["table"]), file_md5(case["table"]))
    pool = case["pool"]
    sc = pool[pool["scored"] == 1].reset_index(drop=True)
    Zext, _ = ext.stored_external_latents(str(first), len(folds), ext.pool_digest(pool), list(sc["name"]))
    soop = (sc["source"] == "soop").to_numpy()
    C = np.vstack([cb.load_clinical_table(dev, [os.path.basename(f) for f in dev_files]),
                   xc.ext_clinical_values(pool, man)[soop]])
    n_dev, n_s = len(dev_files), int(soop.sum())
    rows = np.arange(n_dev, n_dev + n_s)
    by = {tuple(tr): (Ztr, Zext[k][soop]) for k, (tr, _te, Ztr) in enumerate(folds)}

    def lookup(tr_idx, te_idx):
        assert np.array_equal(te_idx, rows)
        return by[tuple(tr_idx)]

    for split in ("receptor", "genetics"):
        labels = pd.concat([case["fake_labels"](dev_files, None, split, None, "dev"),
                            case["fake_labels"]([n for n in sc["name"]], None, split, None, "ext")[soop]],
                           ignore_index=True)
        res = cb.evaluate_clinical_baseline(lookup, C, labels, fake_pairs(), dict(gr.HEADLINE_SCENARIOS["ideal"]),
                                            [(tr, rows) for tr, _te, _Z in folds], deficits=[1], classifier=sk_test,
                                            learner="one", require=("nihss",), allow_missing=True)
        done = res[res["skipped"] == ""]
        for which, g in done.groupby("features"):
            row = tab[(tab["set"] == "dups_in") & (tab["source"] == "soop") & (tab["split"] == split)
                      & (tab["features"] == which)].iloc[0]
            assert row["pehe_paper"] == pytest.approx(g["pehe_paper"].mean(), abs=1e-12)


def test_refusals(tmp_path, monkeypatch, sk_test):
    case, first, dev, man = _setup(tmp_path, monkeypatch, sk_test)
    with pytest.raises(SystemExit, match="another folder"):
        xc.run(**_kw(case, first, dev, man, first, sk_test))
    with pytest.raises(SystemExit, match="learner"):
        xc.run(**_kw(case, first, dev, man, tmp_path / "x", sk_test, learner="xx"))


def test_cli(monkeypatch):
    got = {}
    monkeypatch.setattr(xc, "run", lambda *a, **k: got.update(args=a, **k))
    xc.main(["--reps", "r", "--latents-from", "l", "--pool", "p", "--data-dir", "d", "--atlas-dir", "a",
             "--fold-table", "t", "--labels-cache", "c", "--clinical", "k.csv", "--ext-clinical", "soop=s.tsv",
             "--ext-clinical", "ISLES24=i.tsv", "--learner", "dr", "--out", "o"])
    assert got["args"][8] == {"soop": "s.tsv", "isles24": "i.tsv"} and got["learner"] == "dr"
    with pytest.raises(SystemExit):
        xc.main(["--reps", "r", "--latents-from", "l", "--pool", "p", "--data-dir", "d", "--atlas-dir", "a",
                 "--fold-table", "t", "--labels-cache", "c", "--clinical", "k.csv", "--ext-clinical", "soop",
                 "--out", "o"])
