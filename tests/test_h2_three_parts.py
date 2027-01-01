"""H2 in three parts (``ncpfold.h2_three_parts``) and its builder (``qsub/paperB_three/build_truecov2.py``), on
synthetic trees laid out as the stored H2 runs and the coverage runs. Nothing here is real data."""
import importlib.util
import json
import os

import numpy as np
import pandas as pd
import pytest

from ncpfold import h2_squares as hs
from ncpfold import h2_three_parts as tp

DEF = ["hearing", "language", "mood"]
FOLDS = 2
N_IMG = 12


def _write_run(d, rows, eid, rule, seed, sp):
    os.makedirs(d, exist_ok=True)
    p = pd.DataFrame(rows)
    p.to_csv(os.path.join(d, "replica_predictions.csv.gz"), index=False)
    p["se"] = (p["tau_hat"] - (2 * p["y_true"] - 1)) ** 2
    r = p.groupby(["deficit", "fold", "classifier", "learner"])["se"].mean().pow(0.5).rename("pehe_paper").reset_index()
    r.to_csv(os.path.join(d, "replica_results.csv"), index=False)
    pd.DataFrame([dict(representation=f"{eid}|x+{rule}", eid=eid, label=eid, seed=seed, budget="chain",
                       channel="primary", protocol=f"table-validation+{rule}", task="disconnectome",
                       modality=sp)]).to_csv(os.path.join(d, "replica_headline.csv"), index=False)


def _rows(fn, y, dn, rule, eid, t_rep, t_one):
    rows = []
    for lrn, an, th in (("oracle", "bound", t_rep), ("one", "primary", t_one)):
        for i in range(len(y)):
            rows.append(dict(representation=f"{eid}|x+{rule}", filename=fn[i], deficit=dn, fold=i % FOLDS,
                             classifier="tabpfn", learner=lrn, analysis=an, y_true=y[i], p1=th[i], p0=0.0,
                             tau_hat=th[i]))
    return rows


def _trees(root, drop_cov=None, shift_image=None, bad_floor=False):
    """Latent runs (as the 18 H2 runs) and coverage runs (32 trial runs per rule, here 2 x len(DEF))."""
    rng = np.random.default_rng(11)
    files = {(sp, dn): [f"img{i:03d}.nii.gz" for i in rng.choice(80, N_IMG, replace=False)]
             for sp in hs.SPLITS for dn in DEF}
    ys = {k: rng.choice([0.0, 0.5, 1.0], N_IMG) for k in files}
    lat, cov = os.path.join(root, "h2"), os.path.join(root, "cov")
    for rule in hs.RULES:
        sub = "disconnectome-validation" if rule == "default" else f"disconnectome+{rule}-validation"
        for s in hs.SEEDS:
            run = os.path.join(lat, rule, f"E13a_s{s}")
            os.makedirs(run, exist_ok=True)
            open(os.path.join(run, "DONE"), "w").close()
            for sp in hs.SPLITS:
                rows = []
                for dn in DEF:
                    y = ys[(sp, dn)]; tau = 2 * y - 1
                    tr = tau * 0.6 + 0.4 * rng.normal(size=N_IMG)
                    rows += _rows(files[(sp, dn)], y, dn, rule, "E13a", tr, tr + 0.5 * rng.normal(size=N_IMG))
                _write_run(os.path.join(run, sp, "replica", "E13a", "E13a", f"seed{s}", sub), rows, "E13a", rule, s, sp)
        for sp in hs.SPLITS:
            for k, dn in enumerate(DEF, start=1):
                name = f"CEIL_truecov2_{sp}_{k:02d}"
                if drop_cov == (rule, name):
                    continue
                run = os.path.join(cov, rule, name)
                os.makedirs(run, exist_ok=True)
                open(os.path.join(run, "DONE"), "w").close()
                fn, y = list(files[(sp, dn)]), ys[(sp, dn)]
                if shift_image == (rule, name):
                    fn[0] = "img999.nii.gz"
                tau = 2 * y - 1
                f_cov = tau + (0.5 if bad_floor else 0.01) * rng.normal(size=N_IMG)
                s_cov = tau + 0.3 * rng.normal(size=N_IMG)
                _write_run(os.path.join(run, sp, "replica", name, name, "seed0", sub),
                           _rows(fn, y, dn, rule, name, f_cov, s_cov), name, rule, 0, sp)
    pt = os.path.join(root, "fold_table.csv")
    allf = sorted({f for v in files.values() for f in v} | {"img999.nii.gz"})
    pd.DataFrame(dict(filename=allf, group=[f"p{i // 2}" for i in range(len(allf))])).to_csv(pt, index=False)
    return lat, cov, pt


def _squares(root, lat, pt):
    rows = []
    for rule in hs.RULES:
        files, _ = hs.run_files(lat, rule)
        d, _ = hs.dc.read_predictions(files)
        rc = hs.root_counts(d)
        rows.append(dict(rule=rule, name=hs.NAME[rule], R_mean=rc["root_R"], S_mean=rc["root_S"], O_mean=rc["root_O"]))
    rt = os.path.join(root, "h2_rules.csv"); pd.DataFrame(rows).to_csv(rt, index=False)
    out = os.path.join(root, "sq")
    hs.main(["--root", lat, "--out", out, "--patients", pt, "--root-table", rt, "--boot", "200"])
    return os.path.join(out, "h2_squares_absolute.csv")


@pytest.fixture(autouse=True)
def small_design(monkeypatch):
    monkeypatch.setattr(hs, "N_DEFICITS", len(DEF))
    monkeypatch.setattr(hs, "N_FOLDS", FOLDS)
    monkeypatch.setattr(hs, "POSTED_SHARP", {})


def _args(root, lat, cov, pt, sq):
    return ["--lat-root", lat, "--cov-root", cov, "--out", os.path.join(root, "out"), "--patients", pt,
            "--squares-table", sq, "--boot", "200"]


def test_three_parts_add_up_and_reproduce_the_squares_reading(tmp_path, capsys):
    root = str(tmp_path)
    lat, cov, pt = _trees(root)
    sq = _squares(root, lat, pt)
    tp.main(_args(root, lat, cov, pt, sq))
    assert "checks passed" in capsys.readouterr().out
    out = os.path.join(root, "out")
    ab = pd.read_csv(os.path.join(out, "h2_three_absolute.csv"), keep_default_na=False)
    c = pd.read_csv(os.path.join(out, "h2_three_counts.csv"), keep_default_na=False)
    bt = pd.read_csv(os.path.join(out, "h2_three_by_trial.csv"), keep_default_na=False)
    q = pd.read_csv(sq, keep_default_na=False)
    for rule, g in ab.groupby("rule"):
        v = g.set_index("term")["value"]
        assert v["floor"] + v["description_alone"] + v["outcomes_alone"] + v["together"] == \
            pytest.approx(v["mse_S_lat"], abs=1e-12)
        assert v["gap_three"] == pytest.approx(v["description_alone"] - v["outcomes_alone"], abs=1e-12)
        assert v["of_outcomes"] + v["of_representation"] == pytest.approx(v["mse_S_lat"], abs=1e-12)
        w = q[q["rule"] == rule].set_index("term")["value"]
        assert v["rf_gap"] == pytest.approx(w["gap_squares"], abs=1e-12)
    assert list(c["rule"]) == hs.RULES and (c["trials"] == 2 * len(DEF)).all()
    null = c.set_index("rule").loc["null"]
    assert {null[k] for k in ("verdict_representation_first", "verdict_outcomes_first", "verdict_three_parts",
                              "verdict_both_orders")} == {"not read"}
    assert set(c["verdict_both_orders"]) <= {"representation larger", "outcomes larger", "no difference shown",
                                             "depends on the order", "not read"}
    n = (bt["outcomes_alone"] > bt["description_alone"]).groupby(bt["rule"]).sum()
    assert (n.reindex(c["rule"]).to_numpy() == c["trials_outcomes_larger_three_parts"].to_numpy()).all()
    assert all("filename" not in x.columns for x in (ab, bt, c))
    prov = json.load(open(os.path.join(out, "provenance_h2_three.json")))
    assert prov["stage"] == "h2_three_parts" and len(prov["inputs"]) == 6 * (6 + 2 * len(DEF))


@pytest.mark.parametrize("case", ["missing", "image", "floor"])
def test_checks_stop_the_reading(tmp_path, capsys, case):
    root = str(tmp_path)
    kw = {"missing": dict(drop_cov=("coverage_s2", "CEIL_truecov2_genetics_02")),
          "image": dict(shift_image=("coverage_s1", "CEIL_truecov2_receptor_01")),
          "floor": dict(bad_floor=True)}[case]
    lat, cov, pt = _trees(root, **kw)
    sq = _squares(root, lat, pt)
    with pytest.raises(SystemExit) as e:
        tp.main(_args(root, lat, cov, pt, sq) + ["--check-only"])
    assert e.value.code == 1
    o = capsys.readouterr().out
    assert "checks failed" in o and not os.path.exists(os.path.join(root, "out"))
    assert {"missing": "not done", "image": "images", "floor": "not near zero"}[case] in o


def test_both_orders_wording():
    assert tp.both_orders("representation larger", "representation larger", "linear") == "representation larger"
    assert tp.both_orders("representation larger", "outcomes larger", "linear") == "depends on the order"
    assert tp.both_orders("representation larger", "no difference shown", "linear") == "no difference shown"
    assert tp.both_orders("outcomes larger", "outcomes larger", "null") == "not read"


# ------------------------------------------------------------------ the builder
def _builder():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("build_truecov2",
                                                  os.path.join(here, "qsub", "paperB_three", "build_truecov2.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


class _FakeGR:
    DEFICIT_NAMES = [f"d{i}" for i in range(16)]

    @staticmethod
    def load_atlas_pairs(atlas_dir, sp):
        return sp

    @staticmethod
    def label_images(paths, pairs, coverage=False):
        assert coverage
        rng = np.random.default_rng(0 if pairs == "receptor" else 1)
        cols = {}
        for dn in _FakeGR.DEFICIT_NAMES:
            cols[f"{dn}_cov_W0"] = rng.random(len(paths)); cols[f"{dn}_cov_W1"] = rng.random(len(paths))
        return pd.DataFrame(cols)


def test_builder_writes_32_aligned_folders_and_hashes_them(tmp_path):
    bt = _builder()
    n = 20
    base, maps = tmp_path / "base", tmp_path / "maps"
    base.mkdir(); (maps / "disconnectomes").mkdir(parents=True)
    files = np.array([f"/x/img{i:02d}.nii.gz" for i in range(n)])
    for f in files:
        (maps / "disconnectomes" / os.path.basename(f)).write_bytes(b"")
    rng = np.random.default_rng(3)
    for k in range(10):
        te = np.arange(k * 2, k * 2 + 2); tr = np.setdiff1d(np.arange(n), te)
        np.savez(base / f"fold{k}.npz", files=files, fold=np.int64(k), tr_idx=tr, te_idx=te,
                 Ztr=rng.random((len(tr), 50)).astype(np.float32), Zte=rng.random((2, 50)).astype(np.float32))
    json.dump({"eid": "E13a", "training": {"held_out": {"fold": 0, "n": 2}}}, open(base / "meta.json", "w"))
    out = tmp_path / "reps"
    rows = bt.build(str(base), str(maps), "atlases", str(out), gr=_FakeGR)
    assert len(rows) == 32 and rows[0][0] == "CEIL_truecov2_receptor_01"
    assert dict(rows) == dict(bt.hash_all(str(out))) and len(bt.hash_all(str(out))) == 32
    lab = _FakeGR.label_images(list(files), "genetics", coverage=True)
    d = out / "CEIL_truecov2_genetics_03" / "CEIL_truecov2_genetics_03" / "seed0" / "folds"
    f = np.load(d / "fold4.npz")
    want = np.column_stack([lab["d2_cov_W0"], lab["d2_cov_W1"]]).astype(np.float32)
    assert np.array_equal(f["Ztr"], want[f["tr_idx"]]) and np.array_equal(f["Zte"], want[f["te_idx"]])
    m = json.load(open(d / "meta.json"))
    assert m["dim"] == 2 and m["training"]["held_out"] == {"fold": 0, "n": 2} and "--deficits 3" in m["meta"]["representation"]
    # one split at a time (two processes side by side) gives the same folders
    one = bt.build(str(base), str(maps), "atlases", str(tmp_path / "reps_g"), gr=_FakeGR, splits=["genetics"])
    assert len(one) == 16 and dict(one)["CEIL_truecov2_genetics_03"] == dict(rows)["CEIL_truecov2_genetics_03"]
    # a changed value changes the hash
    g = dict(np.load(d / "fold0.npz")); g["Ztr"] = g["Ztr"].copy(); g["Ztr"][0, 0] += 1e-3
    np.savez(d / "fold0.npz", **g)
    assert dict(bt.hash_all(str(out)))["CEIL_truecov2_genetics_03"] != dict(rows)["CEIL_truecov2_genetics_03"]
