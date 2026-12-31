"""The squared recount of H2 (``ncpfold.h2_squares``, 31 Dec 2026) on a synthetic tree laid out as the stored H2 runs.
Nothing here is real data."""
import os

import numpy as np
import pandas as pd
import pytest

from ncpfold import h2_squares as hs

DEF = ["hearing", "language", "mood"]
FOLDS = 2


def _root_table(root, path, shift=0.0):
    rows = []
    for rule in hs.RULES:
        files, _ = hs.run_files(root, rule)
        d, _ = hs.dc.read_predictions(files)
        rc = hs.root_counts(d)
        rows.append(dict(rule=rule, name=hs.NAME[rule], R_mean=rc["root_R"] + shift, S_mean=rc["root_S"],
                         O_mean=rc["root_O"]))
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _tree(root, perturb_results=False, drop_image_in=None, noise_one=0.5):
    rng = np.random.default_rng(7)
    files = {(sp, s, dn): [f"img{i:03d}.nii.gz" for i in rng.choice(80, 12, replace=False)]
             for sp in hs.SPLITS for s in hs.SEEDS for dn in DEF}
    ys = {k: rng.choice([0.0, 0.5, 1.0], 12) for k in files}
    for rule in hs.RULES:
        sub = "disconnectome-validation" if rule == "default" else f"disconnectome+{rule}-validation"
        for s in hs.SEEDS:
            run = os.path.join(root, rule, f"E13a_s{s}")
            os.makedirs(run, exist_ok=True)
            open(os.path.join(run, "DONE"), "w").close()
            for sp in hs.SPLITS:
                d = os.path.join(run, sp, "replica", "E13a", "E13a", f"seed{s}", sub)
                os.makedirs(d, exist_ok=True)
                rows = []
                for dn in DEF:
                    fn, y = files[(sp, s, dn)], ys[(sp, s, dn)]
                    if drop_image_in == rule:
                        fn, y = fn[1:], y[1:]
                    tau = 2 * y - 1
                    tr = tau * 0.7 + 0.3 * rng.normal(size=len(y))
                    t1 = tr + noise_one * rng.normal(size=len(y))
                    for lrn, an, th in (("oracle", "bound", tr), ("one", "primary", t1)):
                        for i in range(len(y)):
                            rows.append(dict(representation=f"E13a|x+{rule}", filename=fn[i], deficit=dn,
                                             fold=i % FOLDS, classifier="tabpfn", learner=lrn, analysis=an,
                                             y_true=y[i], p1=th[i], p0=0.0, tau_hat=th[i]))
                p = pd.DataFrame(rows)
                p.to_csv(os.path.join(d, "replica_predictions.csv.gz"), index=False)
                p["se"] = (p["tau_hat"] - (2 * p["y_true"] - 1)) ** 2
                r = p.groupby(["deficit", "fold", "classifier", "learner"])["se"].mean().pow(0.5) \
                    .rename("pehe_paper").reset_index()
                if perturb_results:
                    r.loc[0, "pehe_paper"] += 1e-6
                r.to_csv(os.path.join(d, "replica_results.csv"), index=False)
                pd.DataFrame([dict(representation=f"E13a|x+{rule}", eid="E13a", label="E13a", seed=s,
                                   budget="chain", channel="primary", protocol=f"table-validation+{rule}",
                                   task="disconnectome", modality=sp)]).to_csv(
                    os.path.join(d, "replica_headline.csv"), index=False)
    pt = os.path.join(root, "fold_table.csv")
    allf = sorted({f for v in files.values() for f in v})
    pd.DataFrame(dict(filename=allf, group=[f"p{i // 2}" for i in range(len(allf))])).to_csv(pt, index=False)
    return pt


@pytest.fixture(autouse=True)
def small_design(monkeypatch):
    monkeypatch.setattr(hs, "N_DEFICITS", len(DEF))
    monkeypatch.setattr(hs, "N_FOLDS", FOLDS)
    monkeypatch.setattr(hs, "POSTED_SHARP", {})      # the posted 30 Dec values belong to the real runs


def test_recount_runs_and_its_parts_agree(tmp_path, capsys):
    pt = _tree(str(tmp_path / "h2"))
    rt = _root_table(str(tmp_path / "h2"), str(tmp_path / "h2_rules.csv"))
    out = str(tmp_path / "out")
    hs.main(["--root", str(tmp_path / "h2"), "--out", out, "--patients", pt, "--root-table", rt, "--boot", "200"])
    assert "checks passed: 36 prediction files" in capsys.readouterr().out
    ab = pd.read_csv(os.path.join(out, "h2_squares_absolute.csv"), keep_default_na=False)
    c = pd.read_csv(os.path.join(out, "h2_squares_counts.csv"), keep_default_na=False)
    bt = pd.read_csv(os.path.join(out, "h2_squares_by_trial.csv"), keep_default_na=False)
    # "null" is a rule name here, not a missing value
    assert list(c["rule"]) == hs.RULES and (c["trials"] == 2 * len(DEF)).all()
    assert set(c["verdict_representation_first"]) <= {"representation larger", "outcomes larger", "no difference shown",
                                                      "not read"}
    assert c.set_index("rule").loc["null", "verdict_representation_first"] == "not read"
    for rule, g in ab.groupby("rule"):
        v = g.set_index("term")["value"]
        assert v["outcomes"] == pytest.approx(v["mse_tabpfn:one"] - v["representation"], abs=1e-12)
        assert v["leftover"] == pytest.approx(v["outcomes"] - v["distance"], abs=1e-12)
        assert v["gap_squares"] == pytest.approx(v["representation"] - v["outcomes"], abs=1e-12)
    n = bt.groupby("rule").apply(lambda x: int((x["outcomes"] > x["representation"]).sum()))
    assert (n.reindex(c["rule"]).to_numpy() == c["trials_outcomes_larger_squares_representation_first"].to_numpy()).all()
    assert "filename" not in bt.columns and "filename" not in ab.columns
    assert os.path.exists(os.path.join(out, "provenance_h2_squares.json"))


def test_root_counts_reproduce_the_30_dec_subtraction(tmp_path):
    _tree(str(tmp_path / "h2"))
    files, pr = hs.run_files(str(tmp_path / "h2"), "default")
    assert not pr and len(files) == 6
    d, _ = hs.dc.read_predictions(files)
    rc = hs.root_counts(d)
    # by hand: per trial, mean over seeds and folds of the per-fold root errors
    d = d.copy(); d["se"] = (d["tau_hat"] - (2 * d["y_true"] - 1)) ** 2
    f = d.groupby(["modality", "deficit", "seed", "fold", "estimator"])["se"].mean().pow(0.5)
    t = f.groupby(["modality", "deficit", "estimator"]).mean().unstack("estimator")
    O = t["tabpfn:one"] - t["tabpfn:oracle"]
    assert rc["trials_outcomes_larger_root"] == int((O > t["tabpfn:oracle"]).sum())
    assert rc["root_O"] == pytest.approx(O.groupby(level="modality").mean().mean())


def test_checks_refuse_a_results_mismatch(tmp_path, capsys):
    pt = _tree(str(tmp_path / "h2"), perturb_results=True)
    with pytest.raises(SystemExit) as e:
        hs.main(["--root", str(tmp_path / "h2"), "--out", str(tmp_path / "o"), "--patients", pt, "--check-only"])
    assert e.value.code == 1 and "differs from pehe_paper" in capsys.readouterr().out
    assert not os.path.exists(tmp_path / "o")


def test_checks_refuse_rules_with_different_images(tmp_path, capsys):
    pt = _tree(str(tmp_path / "h2"), drop_image_in="coverage_s2")
    with pytest.raises(SystemExit):
        hs.main(["--root", str(tmp_path / "h2"), "--out", str(tmp_path / "o"), "--patients", pt, "--check-only"])
    assert "the same images" in capsys.readouterr().out


def test_check_only_prints_no_values(tmp_path, capsys):
    pt = _tree(str(tmp_path / "h2"))
    rt = _root_table(str(tmp_path / "h2"), str(tmp_path / "h2_rules.csv"))
    hs.main(["--root", str(tmp_path / "h2"), "--out", str(tmp_path / "o"), "--patients", pt, "--root-table", rt,
             "--check-only"])
    out = capsys.readouterr().out
    assert out.startswith("checks passed") and not os.path.exists(tmp_path / "o")


def test_verdict_needs_both_bootstraps():
    assert hs.verdict(0.01, 0.2, 0.02, 0.3) == "representation larger"
    assert hs.verdict(-0.2, -0.01, -0.3, -0.02) == "outcomes larger"
    assert hs.verdict(0.01, 0.2, -0.01, 0.3) == "no difference shown"


def test_checks_refuse_a_pooled_root_that_does_not_reproduce_the_30_dec_reading(tmp_path, capsys):
    pt = _tree(str(tmp_path / "h2"))
    rt = _root_table(str(tmp_path / "h2"), str(tmp_path / "h2_rules.csv"), shift=1e-6)
    with pytest.raises(SystemExit) as e:
        hs.main(["--root", str(tmp_path / "h2"), "--out", str(tmp_path / "o"), "--patients", pt, "--root-table", rt,
                 "--check-only"])
    assert e.value.code == 1 and "does not reproduce the 30 Dec table" in capsys.readouterr().out


def test_checks_refuse_a_sharp_rule_that_does_not_round_to_the_posted_values(tmp_path, capsys, monkeypatch):
    pt = _tree(str(tmp_path / "h2"))
    rt = _root_table(str(tmp_path / "h2"), str(tmp_path / "h2_rules.csv"))
    monkeypatch.setattr(hs, "POSTED_SHARP", {"R": 0.2276, "O": 0.0281, "S": 0.2556})
    with pytest.raises(SystemExit):
        hs.main(["--root", str(tmp_path / "h2"), "--out", str(tmp_path / "o"), "--patients", pt, "--root-table", rt,
                 "--check-only"])
    assert "does not round to the value posted on 30 Dec" in capsys.readouterr().out


def test_checks_refuse_a_missing_30_dec_table(tmp_path, capsys):
    pt = _tree(str(tmp_path / "h2"))
    with pytest.raises(SystemExit):
        hs.main(["--root", str(tmp_path / "h2"), "--out", str(tmp_path / "o"), "--patients", pt, "--root-table",
                 str(tmp_path / "none.csv"), "--check-only"])
    assert "table is missing" in capsys.readouterr().out
