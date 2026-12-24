"""Site and age as extra scoring features (24 Dec 2026): the base encoder
scored with V10's u. Synthetic names and values only; nothing here is real
data. ``sk_test`` (a small sklearn forest) stands in for TabPFN, as in
test_score_validation."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from ncpfold import score, site_age
from tests.test_clinical_validation_sites import N_FOLDS, _inputs
from tests.test_score_validation import _patch, sk_test  # noqa: F401  (fixture)


def _label_file(root, names, drop=(), site_of=None):
    from neurocausalpfn.phase1b.labels import image_id
    rng = np.random.default_rng(1)
    rows = []
    for i, nm in enumerate(names):
        if nm in drop:
            continue
        s = site_of(nm) if site_of else (1 if nm.startswith("sub-k") else (2 if i % 7 == 0 else 0))
        rows.append((image_id(nm), s, round(float(rng.uniform(30, 90)), 1)))
    path = os.path.join(root, "labels_site_age.csv")
    pd.DataFrame(rows, columns=["id", "site", "age"]).to_csv(path, index=False)
    return path


def test_u_is_v10s_u():
    """Same arithmetic as the main package's IVAEPrior._u on the same rows."""
    from neurocausalpfn.phase1b.addons import IVAEPrior
    rng = np.random.default_rng(0)
    ids = [f"m{i}" for i in range(40)]
    table = {k: {"site": float(rng.integers(0, 3)), "age": float(rng.uniform(20, 95))} for k in ids}
    fit_rows = list(range(0, 40, 2)) + [1, 3]
    from types import SimpleNamespace
    # IVAEPrior is a torch module; its _u needs only these three attributes
    el = SimpleNamespace(run="test", _state={}, site_definition="acquisition_site")
    u_v10 = IVAEPrior._u(el, ids, table, fit_rows=fit_rows)
    site = np.array([table[k]["site"] for k in ids])
    age = np.array([table[k]["age"] for k in ids])
    st = site_age.fit(site[fit_rows], age[fit_rows])
    assert st == {k: v for k, v in el._state.items() if k != "site_definition"}
    np.testing.assert_allclose(site_age.transform(site, age, st), u_v10, rtol=0, atol=1e-6)


def test_fitted_on_the_training_side_only():
    rng = np.random.default_rng(2)
    n = 30
    site = rng.integers(0, 2, n).astype(float)
    age = rng.uniform(40, 80, n)
    Z = rng.normal(size=(n, 4)).astype(np.float32)
    tr, te = np.arange(20), np.arange(20, 30)
    base = lambda a, b: (Z[a], Z[b])  # noqa: E731
    base.n_folds = 1
    lk = site_age.with_site_age(base, site, age)
    Ztr, Zte = lk(tr, te)
    assert Ztr.shape == (20, 4 + 3) and Zte.shape == (10, 4 + 3) and Ztr.dtype == np.float32
    np.testing.assert_array_equal(Ztr[:, :4], Z[tr])                       # latents untouched
    np.testing.assert_allclose(Ztr[:, -1].mean(), 0.0, atol=1e-5)           # age standardised on tr
    age2 = age.copy(); age2[te] += 50.0                                      # evaluation ages change ...
    Ztr2, _ = site_age.with_site_age(base, site, age2)(tr, te)
    np.testing.assert_array_equal(Ztr2, Ztr)                                 # ... the training side does not


def test_unknown_site_on_the_evaluation_side_stops():
    site = np.array([0, 0, 1, 1, 2], dtype=float)
    age = np.array([50, 60, 70, 80, 90], dtype=float)
    Z = np.zeros((5, 2), dtype=np.float32)
    base = lambda a, b: (Z[a], Z[b])  # noqa: E731
    base.n_folds = 1
    with pytest.raises(SystemExit, match="not on the training side"):
        site_age.with_site_age(base, site, age)(np.arange(4), np.array([4]))


def test_missing_site_or_age_stops_without_names(tmp_path):
    names = [f"lesion{i:04d}.nii.gz" for i in range(10)]
    path = _label_file(str(tmp_path), names, drop={names[3], names[7]})
    with pytest.raises(SystemExit, match=r"2 of 10 listed images") as e:
        site_age.load_site_age(path, names)
    assert "lesion0003" not in str(e.value)


def test_validation_read_with_site_age(tmp_path, monkeypatch, sk_test):  # noqa: F811
    data_dir, rep, (ft, vt), names, kind, labels, clin, pf = _inputs(str(tmp_path))
    sa = _label_file(str(tmp_path), names)
    seen, widths = [], []
    _patch(monkeypatch, labels, sk_test, seen)
    patched = score.gr.evaluate_representation

    def _eval(lookup, *a, **k):
        tr, te = k["folds"][0]
        widths.append(lookup(tr, te)[0].shape[1])
        return patched(lookup, *a, **k)

    monkeypatch.setattr(score.gr, "evaluate_representation", _eval)
    out = tmp_path / "out"
    rows = score.score_reps([rep], data_dir, "unused", str(out), deficits=[1],
                            fold_table_csv=ft, score_on="validation", validation_table_csv=vt,
                            n_validation=100, site_age_csv=sa)
    zdim = np.load(os.path.join(rep, "fold0.npz"))["Ztr"].shape[1]
    assert widths == [zdim + 3 + 1]                       # 3 site codes + standardised age
    assert rows[0]["protocol"] == "table-validation+siteage"
    assert rows[0]["extra_features"] == "site,age"
    assert rows[0]["site_age_sha256"] == site_age.file_sha256(sa)
    seed_dir = out / "replica" / "V1" / "V1" / "seed0"
    assert (seed_dir / "primary+siteage-validation" / "replica_results.csv").is_file()
    assert not (seed_dir / "primary-validation").exists()          # the encoder-alone read untouched
    assert not (seed_dir / "primary+siteage").exists()             # no test read
    log = json.load(open(seed_dir / "primary+siteage-validation" / "images_scored.json"))
    assert log["extra_features"] == ["site", "age"]
    assert log["site_age_sha256"] == site_age.file_sha256(sa)
    test_idx = set(np.flatnonzero(kind == "test").tolist())
    assert len(seen) == N_FOLDS
    for k, (tr, te) in enumerate(seen):                  # same folds as the encoder-alone read
        assert set(te.tolist()) == set(np.flatnonzero(pf == k).tolist())
        assert not set(te.tolist()) & test_idx
        fold_k = set(np.load(os.path.join(rep, f"fold{k}.npz"))["te_idx"].tolist())
        assert not set(tr.tolist()) & fold_k


def test_site_age_refuses_the_references(tmp_path):
    data_dir, rep, (ft, vt), names, kind, labels, clin, pf = _inputs(str(tmp_path))
    with pytest.raises(SystemExit, match="with-volume"):
        score.score_reps([rep], data_dir, "unused", str(tmp_path / "out"), fold_table_csv=ft,
                         with_volume=True, site_age_csv="unused.csv")


def test_cli_passes_site_age(monkeypatch):
    got = {}
    monkeypatch.setattr(score, "score_reps", lambda *a, **k: got.update(k))
    score.main(["--reps", "r", "--data-dir", "d", "--atlas-dir", "a", "--site-age", "sa.csv"])
    assert got["site_age_csv"] == "sa.csv"
