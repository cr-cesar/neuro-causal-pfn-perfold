"""Paper B's Phase 1b error decomposition (``ncpfold.decomposition``, 28 Dec
2026) on synthetic prediction files laid out as ``score --save-predictions``
writes them. Nothing here is real data."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from ncpfold import decomposition as dc

NETS = ["hearing", "language", "mood", "cognition"]
EST = {"tabpfn:oracle": 0.3, "tabpfn:one": 0.5, "pfn:in_context": 0.45, "logistic_regression:x": 0.6}


def _write_run(root, modality, seed, n_img=30, n_folds=3, protocol="table-validation", rng=None,
               small_net=None, ests=EST, label="E13a"):
    rng = rng or np.random.default_rng(seed + (0 if modality == "receptor" else 100))
    d = os.path.join(root, f"{modality}_s{seed}", "replica", label, label, f"seed{seed}", "primary-validation")
    os.makedirs(d, exist_ok=True)
    rows = []
    for net in NETS:
        n = 3 if net == small_net else n_img
        files = [f"img{i:03d}.nii.gz" for i in rng.choice(60, n, replace=False)]
        y = rng.choice([0.0, 0.5, 1.0], n)
        for e, noise in ests.items():
            c, lr = e.split(":")
            tau_hat = (2 * y - 1) * 0.6 + noise * rng.normal(size=n)
            for i, (fn, yt) in enumerate(zip(files, y)):
                rows.append({"representation": f"{label}|x", "filename": fn, "deficit": net, "fold": i % n_folds,
                             "classifier": c, "learner": lr, "analysis": "primary", "y_true": yt,
                             "p1": tau_hat[i], "p0": 0.0, "tau_hat": tau_hat[i]})
    pd.DataFrame(rows).to_csv(os.path.join(d, "replica_predictions.csv.gz"), index=False)
    pd.DataFrame([{"representation": f"{label}|x", "eid": label, "label": label, "seed": seed,
                   "budget": "chain", "channel": "primary", "protocol": protocol, "task": "disconnectome",
                   "modality": modality}]).to_csv(os.path.join(d, "replica_headline.csv"), index=False)
    return d


def _runs(root, seeds=(0, 1), **kw):
    for m in ("receptor", "genetics"):
        for s in seeds:
            _write_run(str(root), m, s, **kw)
    return dc.read_predictions(dc.prediction_files([str(root)]))[0]


def test_terms_add_up_exactly_and_match_a_hand_computation(tmp_path):
    d = _runs(tmp_path)
    by_trial, absolute, shares, info = dc.decompose(d, n_boot=200)
    assert info["trials"] == 8 and info["seeds"] == [0, 1] and info["trials_blanked"] == 0
    t = by_trial
    # M-f2 = representation + outcomes + estimator_swap, trial by trial ...
    np.testing.assert_allclose(t["mse_pfn:in_context"], t["representation"] + t["outcomes"] + t["estimator_swap"],
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(t["estimation_tabpfn:one"], t["outcomes"], atol=1e-12)
    # ... and pooled
    v = absolute.set_index("term")["value"]
    assert v["mse_pfn:in_context"] == pytest.approx(v["representation"] + v["outcomes"] + v["estimator_swap"],
                                                     abs=1e-12)
    # by hand: receptor / hearing, sum of squared errors over its images, the two seeds averaged
    sub = d[(d["modality"] == "receptor") & (d["deficit"] == "hearing")]
    tau = 2 * sub["y_true"] - 1
    se = (sub["tau_hat"] - tau) ** 2
    rep = sub["estimator"] == "tabpfn:oracle"
    m_rep = se[rep].groupby(sub.loc[rep, "seed"]).mean().mean()
    m_0 = (tau[rep] ** 2).groupby(sub.loc[rep, "seed"]).mean().mean()
    row = t[(t["modality"] == "receptor") & (t["deficit"] == "hearing")].iloc[0]
    assert row["representation"] == pytest.approx(m_rep) and row["no_effect"] == pytest.approx(m_0)
    # pooled = mean over the networks of each modality, then mean of the two
    rec = t[t["modality"] == "receptor"]["representation"].mean()
    gen = t[t["modality"] == "genetics"]["representation"].mean()
    assert v["representation"] == pytest.approx(0.5 * (rec + gen))
    sh = shares.set_index("term")["share"]
    assert sh["representation"] == pytest.approx(v["representation"] / v["no_effect"])
    for col in ("lo", "hi", "lo_patients", "hi_patients"):
        assert absolute[col].notna().all()


def test_trial_bootstrap_is_phase_1s(tmp_path):
    """The trial bootstrap reproduces Phase 1's _pooled_from_counts with its draws (one generator, receptor's
    multinomial draws then genetics', networks in sorted order)."""
    d = _runs(tmp_path)
    w, _ = dc.image_table(d, "tabpfn:oracle")
    ests = [dc.M0] + sorted(c for c in w.columns if c not in dc.IMAGE_KEY + [dc.M0])
    terms = dc.term_map(ests, "tabpfn:oracle", "tabpfn:one", "pfn:in_context")
    lay = dc.Layout(w, None, ests)
    V, _ = dc.trial_terms(lay, terms, np.zeros(len(lay.trials), bool))
    boot = dc.trial_bootstrap(V, lay, 300, 20261218)
    # Phase 1, written out: V per split [networks, cols], counts @ where(ok, V, 0) / counts @ ok, mean of splits
    rng = np.random.default_rng(20261218)
    per = []
    for s in ("receptor", "genetics"):
        idx = [i for i, (m, _) in enumerate(lay.trials) if m == s]
        assert [lay.trials[i][1] for i in idx] == sorted(NETS)
        Vs = V[idx]
        counts = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=300).astype(float)
        ok = np.isfinite(Vs)
        per.append((counts @ np.where(ok, Vs, 0.0)) / (counts @ ok.astype(float)))
    np.testing.assert_allclose(boot, 0.5 * (per[0] + per[1]), rtol=1e-12)


def test_patient_bootstrap_groups_images_and_is_seeded(tmp_path):
    d = _runs(tmp_path, seeds=(0,))
    # two images per patient
    patients = {f"img{i:03d}.nii.gz": f"p{i // 2}" for i in range(60)}
    a = dc.decompose(d, patients=patients, n_boot=300, seed=5)
    b = dc.decompose(d, patients=patients, n_boot=300, seed=5)
    c = dc.decompose(d, n_boot=300, seed=5)
    pd.testing.assert_frame_equal(a[1], b[1])
    present = set(d["filename"])
    assert c[3]["n_patients"] == len(present) and a[3]["patients_from"] == "table"
    assert a[3]["n_patients"] == len({patients[f] for f in present}) < len(present)
    assert not np.allclose(a[1]["lo_patients"], c[1]["lo_patients"])
    pd.testing.assert_series_equal(a[1]["value"], c[1]["value"])       # the point values do not depend on it
    with pytest.raises(SystemExit, match="not in the --patients table"):
        dc.decompose(d, patients={"img000.nii.gz": "p0"}, n_boot=10)


def test_small_trial_blanked(tmp_path):
    for m in ("receptor", "genetics"):
        _write_run(str(tmp_path), m, 0, small_net="mood" if m == "receptor" else None)
    d = dc.read_predictions(dc.prediction_files([str(tmp_path)]))[0]
    t, absolute, _, info = dc.decompose(d, n_boot=50)
    row = t[(t["modality"] == "receptor") & (t["deficit"] == "mood")].iloc[0]
    assert row["n_images"] == 3 and np.isnan(row["representation"]) and info["trials_blanked"] == 1
    assert absolute.set_index("term").loc["representation", "trials"] == 7


def test_missing_f2_and_partial_estimators(tmp_path):
    ests = {k: v for k, v in EST.items() if k != "pfn:in_context"}
    for m in ("receptor", "genetics"):
        _write_run(str(tmp_path), m, 0, ests=ests)
        _write_run(str(tmp_path), m, 1, ests=dict(ests, **{"tabicl:x": 0.5}) if m == "receptor" else ests)
    d = dc.read_predictions(dc.prediction_files([str(tmp_path)]))[0]
    t, absolute, _, info = dc.decompose(d, n_boot=50)
    assert "estimator_swap" not in set(absolute["term"]) and "outcomes" in set(absolute["term"])
    assert info["dropped"] == ["tabicl:x"] and any("M-f2" in n for n in info["notes"])


def test_refusals(tmp_path):
    _write_run(str(tmp_path / "a"), "receptor", 0)
    _write_run(str(tmp_path / "a"), "genetics", 0, protocol="table-validation+redraw1")
    with pytest.raises(SystemExit, match="mix protocols"):
        dc.read_predictions(dc.prediction_files([str(tmp_path / "a")]))
    _write_run(str(tmp_path / "b"), "receptor", 0)
    f = dc.prediction_files([str(tmp_path / "b")])[0]
    with pytest.raises(SystemExit, match="appear twice"):
        dc.read_predictions([f, f])
    d = dc.read_predictions([f])[0]
    with pytest.raises(SystemExit, match="representation term"):
        dc.decompose(d, rep="tabpfn:nope", n_boot=10)
    d2 = d.drop(d.index[(d["estimator"] == "tabpfn:one")][:2])
    with pytest.raises(SystemExit, match="same images"):
        dc.decompose(d2, n_boot=10)


def test_cli_writes_aggregates_only(tmp_path, capsys):
    for m in ("receptor", "genetics"):
        _write_run(str(tmp_path / "runs"), m, 0)
    pt = tmp_path / "patients.csv"
    pd.DataFrame({"filename": [f"img{i:03d}.nii.gz" for i in range(60)], "group": [f"g{i}" for i in range(60)],
                  "rank": 0, "fold": -1}).to_csv(pt, index=False)
    out = tmp_path / "dec"
    dc.main(["--preds", str(tmp_path / "runs"), "--out", str(out), "--boot", "100", "--patients", str(pt)])
    files = sorted(os.listdir(out))
    assert files == ["decomposition_absolute.csv", "decomposition_by_trial.csv", "decomposition_shares.csv",
                     "provenance_decomposition.json"]
    for fn in files:
        assert "img0" not in open(out / fn).read()                       # no image names leave the step
    prov = json.load(open(out / "provenance_decomposition.json"))
    assert prov["boot"] == 100 and prov["seed"] == 20261218 and len(prov["inputs"]) == 2
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert set(summary["pooled"]) == {"no_effect", "representation", "outcomes", "estimator_swap"}


# ---- 31 Dec 2026: the optional terms of the squared recount (distance, leftover, gap_squares) ----
def test_distance_terms_add_up_and_match_a_hand_computation(tmp_path):
    d = _runs(tmp_path)
    by_trial, absolute, shares, info = dc.decompose(d, n_boot=200, distance=True, share_over_f1=True)
    t = by_trial
    np.testing.assert_allclose(t["leftover"], t["outcomes"] - t["distance"], atol=1e-12)
    np.testing.assert_allclose(t["gap_squares"], t["representation"] - t["outcomes"], atol=1e-12)
    # by hand on receptor / hearing: distance and twice the cross term, seeds averaged
    sub = d[(d["modality"] == "receptor") & (d["deficit"] == "hearing")]
    piv = sub.pivot(index=["seed", "fold", "filename"], columns="estimator", values="tau_hat")
    tau = (2 * sub[sub["estimator"] == "tabpfn:one"].set_index(["seed", "fold", "filename"])["y_true"] - 1)
    t1, tr = piv["tabpfn:one"], piv["tabpfn:oracle"]
    dist = ((t1 - tr) ** 2).groupby(level="seed").mean().mean()
    cross2 = (2 * (t1 - tr) * (tr - tau.reindex(piv.index))).groupby(level="seed").mean().mean()
    row = t[(t["modality"] == "receptor") & (t["deficit"] == "hearing")].iloc[0]
    assert row["distance"] == pytest.approx(dist) and row["leftover"] == pytest.approx(cross2)
    # the per-image distance column is not an estimator
    assert not any(c.endswith(dc.DIST) for c in absolute["term"] if c.startswith(("mse_", "estimation_")))
    assert info["distance"].startswith("(tau_hat tabpfn:one")
    # shares of both denominators, tagged
    assert list(shares.columns[:3]) == ["representation", "term", "over"]
    v = absolute.set_index("term")["value"]
    s1 = shares[shares["over"] == "mse_tabpfn:one"].set_index("term")["share"]
    s0 = shares[shares["over"] == "no_effect"].set_index("term")["share"]
    assert s1["representation"] == pytest.approx(v["representation"] / v["mse_tabpfn:one"])
    assert s0["distance"] == pytest.approx(v["distance"] / v["no_effect"])
    assert "mse_tabpfn:one" not in s1.index
    for col in ("lo", "hi", "lo_patients", "hi_patients"):
        assert absolute.loc[absolute["term"].isin(["distance", "leftover", "gap_squares"]), col].notna().all()


def test_without_the_new_flags_the_output_is_unchanged(tmp_path):
    d = _runs(tmp_path)
    a = dc.decompose(d, n_boot=100)
    b = dc.decompose(d, n_boot=100, distance=False, share_over_f1=False)
    for x, y in zip(a[:3], b[:3]):
        pd.testing.assert_frame_equal(x, y)
    assert list(a[2].columns) == ["representation", "term", "share", "lo", "hi", "lo_patients", "hi_patients"]
    assert not {"distance", "leftover", "gap_squares"} & set(a[1]["term"]) and "distance" not in a[3]


def test_distance_needs_the_s_learner(tmp_path):
    d = _runs(tmp_path, ests={"tabpfn:oracle": 0.3, "logistic_regression:x": 0.6})
    with pytest.raises(SystemExit, match="--distance needs"):
        dc.decompose(d, n_boot=50, distance=True)
