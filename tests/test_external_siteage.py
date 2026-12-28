"""The external read's options of 28 Dec 2026, on synthetic data only:

- ``--latents-from``: scoring an earlier read's stored latents gives that
  read's tables byte for byte, encodes nothing and leaves that folder alone;
  latents of another pool are refused.
- ``--site-age-features``: the external u is V10's input under the rule of
  27 Dec (the training-share mix of the UCLH and King's u; the missing-age
  value without an age); the training side's u is ``score --site-age``'s; the
  learners see u appended and nothing else changes; V10 is refused.
- With both options off the learners receive exactly the encoded latents.

``sk_test`` (a small random forest) stands in for TabPFN.
"""
import filecmp
import os

import numpy as np
import pandas as pd
import pytest

from ncpfold import external as ext
from ncpfold import site_age as sa
from tests.external_harness import make_case, site_age_labels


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


def _kw(case, out, sk, **extra):
    return dict(rep_dir=case["rep"], pool_tsv=case["pool_tsv"], data_dir=case["data"], atlas_dir="unused",
                fold_table_csv=case["table"], out=str(out), labels_cache=str(out) + "_lab",
                panel=[sk], only_panel=True, dr=True, check_n=5, device="cpu", deficits=[1], **extra)


# --------------------------------------------------------------------------- #
# The external u
# --------------------------------------------------------------------------- #
def test_external_u_is_v10s_input_under_the_rule():
    st = sa.fit(np.array([1.0, 2.0, 3.0, 1.0, 2.0]), np.array([50.0, 60.0, ext.MISSING_AGE, 70.0, 80.0]))
    shares = {"uclh": 0.6, "kch": 0.4}
    ages = np.array([55.0, np.nan, 81.0])
    u = ext.external_site_age_u(ages, st, shares)
    assert u.shape == (3, len(st["site_categories"]) + 1) and u.dtype == np.float32
    # with an age: the shares-weighted mean of the u of a UCLH and of a King's patient of that age
    for i in (0, 2):
        mix = (shares["uclh"] * sa.transform(np.array([1.0]), ages[[i]], st)
               + shares["kch"] * sa.transform(np.array([2.0]), ages[[i]], st))
        assert np.allclose(u[i], mix[0], atol=1e-6)
    # without: the missing-age site and value, as V10 encodes such a map
    assert np.allclose(u[1], sa.transform(np.array([3.0]), np.array([ext.MISSING_AGE]), st)[0], atol=1e-6)


def test_external_u_needs_the_rules_codes_on_the_training_side():
    st = sa.fit(np.array([1.0, 2.0, 1.0]), np.array([50.0, 60.0, 70.0]))     # no missing-age site
    shares = {"uclh": 0.6, "kch": 0.4}
    assert ext.external_site_age_u(np.array([55.0]), st, shares).shape == (1, 3)
    with pytest.raises(SystemExit, match="not on this training side"):
        ext.external_site_age_u(np.array([np.nan]), st, shares)


def test_training_u_is_score_site_ages():
    rng = np.random.default_rng(0)
    n = 40
    site = rng.choice([1.0, 2.0, 3.0], n)
    age = np.where(site == 3.0, ext.MISSING_AGE, rng.uniform(30, 90, n))
    Zd = rng.normal(size=(n, 3)).astype(np.float32)
    tr, te = np.arange(0, 30), np.arange(30, 40)
    folds = [(tr, te, Zd[tr])]
    Zext = {0: rng.normal(size=(5, 3)).astype(np.float32)}
    got_folds, got_ext = ext.with_site_age_features(folds, Zext, site, age, np.full(5, 60.0),
                                                     {"uclh": 0.6, "kch": 0.4})

    def lookup(a, b):
        return Zd[a], Zd[b]
    lookup.n_folds = 1
    want_tr, _ = sa.with_site_age(lookup, site, age)(tr, te)
    assert np.array_equal(got_folds[0][2], want_tr)
    assert np.array_equal(got_ext[0][:, :3], Zext[0]) and got_ext[0].shape[1] == want_tr.shape[1]


# --------------------------------------------------------------------------- #
# The driver
# --------------------------------------------------------------------------- #
def test_defaults_hand_the_learners_the_encoded_latents(tmp_path, monkeypatch, sk_test):
    case = make_case(tmp_path, monkeypatch)
    seen = {}
    real = ext.score_pool

    def spy(folds, Zext, *a, **k):
        seen["dims"] = {Ztr.shape[1] for _tr, _te, Ztr in folds} | {z.shape[1] for z in Zext.values()}
        return real(folds, Zext, *a, **k)

    monkeypatch.setattr(ext, "score_pool", spy)
    ext.run(**_kw(case, tmp_path / "res", sk_test))
    assert seen["dims"] == {3}
    out = tmp_path / "res"
    assert os.path.isfile(out / "ext_sets.csv") and not os.path.exists(out / "ext_sets+siteage.csv")
    assert os.path.isdir(out / "receptor") and not os.path.exists(out / "receptor+siteage")
    assert set(pd.read_csv(out / "ext_sets.csv")["set"]) == {"main", "dups_in"}


def test_latents_from_reproduces_the_read_and_encodes_nothing(tmp_path, monkeypatch, sk_test):
    case = make_case(tmp_path, monkeypatch)
    first = tmp_path / "first"
    ext.run(**_kw(case, first, sk_test))
    n_calls = len(case["calls"])
    before = {p: os.path.getmtime(os.path.join(first, "latents", p)) for p in os.listdir(first / "latents")}
    second = tmp_path / "second"
    rec = ext.run(**_kw(case, second, sk_test, latents_from=str(first)))
    assert len(case["calls"]) == n_calls                       # nothing encoded
    assert set(rec["latents_from_sha256"]) == set(range(case["n_folds"]))
    assert filecmp.cmp(first / "ext_sets.csv", second / "ext_sets.csv", shallow=False)
    for split in ("receptor", "genetics"):
        assert filecmp.cmp(first / split / "replica_results.csv", second / split / "replica_results.csv",
                           shallow=False)
    after = {p: os.path.getmtime(os.path.join(first, "latents", p)) for p in os.listdir(first / "latents")}
    assert before == after
    with pytest.raises(SystemExit, match="another folder"):
        ext.run(**_kw(case, first, sk_test, latents_from=str(first)))


def test_latents_from_refuses_another_pool(tmp_path, monkeypatch, sk_test):
    case = make_case(tmp_path, monkeypatch)
    first = tmp_path / "first"
    ext.run(**dict(_kw(case, first, sk_test), encode_only=True))
    pool = case["pool"].copy()
    pool.loc[3, "scored"] = 0                                  # one map fewer: another pool
    other = tmp_path / "pool2.tsv"
    pool.to_csv(other, sep="\t", index=False)
    with pytest.raises(SystemExit, match="another pool"):
        ext.run(**dict(_kw(case, tmp_path / "second", sk_test, latents_from=str(first)), pool_tsv=str(other)))


def test_site_age_features_append_u_and_tag_the_outputs(tmp_path, monkeypatch, sk_test):
    case = make_case(tmp_path, monkeypatch)
    lab = site_age_labels(tmp_path / "labels_site_age.csv", case["names"])
    first = tmp_path / "first"
    ext.run(**_kw(case, first, sk_test))
    seen = {}
    real = ext.score_pool

    def spy(folds, Zext, *a, **k):
        seen["folds"], seen["ext"] = folds, Zext
        return real(folds, Zext, *a, **k)

    monkeypatch.setattr(ext, "score_pool", spy)
    out = tmp_path / "sa"
    ext.run(**_kw(case, out, sk_test, latents_from=str(first), site_age_features=lab))
    n_cats = 3                                                 # sites 1, 2, 3 on every training side
    assert {Ztr.shape[1] for _tr, _te, Ztr in seen["folds"]} == {3 + n_cats + 1}
    assert {z.shape[1] for z in seen["ext"].values()} == {3 + n_cats + 1}
    stored = np.load(first / "latents" / "fold0.npz")["Z"]
    assert np.array_equal(seen["ext"][0][:, :3], stored)       # the latents themselves unchanged
    tab = pd.read_csv(out / "ext_sets+siteage.csv")
    assert set(tab["set"]) == {"main", "dups_in", "main_with_age", "dups_in_with_age"}
    assert os.path.isdir(out / "receptor+siteage") and not os.path.exists(out / "receptor")
    res = pd.read_csv(out / "receptor+siteage" / "replica_results.csv")
    assert set(res["representation"].str.endswith("|external+siteage")) == {True}
    import json
    rec = json.load(open(out / "score_record+siteage.json"))
    pool = case["pool"]
    sc = pool[pool["scored"] == 1]
    assert rec["n_with_age"] == int(np.isfinite(sc["age"]).sum()) and rec["extra_columns"] == n_cats + 1
    # with an age fewer maps, never more
    m = tab[(tab["source"] == "pooled") & (tab["split"] == "receptor")].set_index("set")["n_patients"]
    assert m["main_with_age"] <= m["main"]


def test_site_age_features_refuse_the_identifiable_vae(tmp_path, monkeypatch, sk_test):
    case = make_case(tmp_path, monkeypatch, eid="V10")
    lab = site_age_labels(tmp_path / "labels_site_age.csv", case["names"])
    with pytest.raises(SystemExit, match="already reads site and age"):
        ext.run(**_kw(case, tmp_path / "sa", sk_test, site_age_features=lab))


def test_cli_defaults_are_off(monkeypatch):
    got = {}
    monkeypatch.setattr(ext, "run", lambda *a, **k: got.update(k))
    ext.main(["--reps", "r", "--pool", "p", "--data-dir", "d", "--atlas-dir", "a", "--fold-table", "t",
              "--out", "o", "--labels-cache", "c"])
    assert got["latents_from"] is None and got["site_age_features"] is None
