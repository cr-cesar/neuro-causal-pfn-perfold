"""Paper B's options in the external read (31 Dec 2026): the X-learner, the DR-learner on any base, the
representation term, a trial rule, in-context checkpoints and logistic regression / ExtraTrees alone, with the
long sets table (predicting no effect beside them). Synthetic data only; nothing here is real data. A stand-in
encoder and test-only estimators replace the trained encoders and the Neuro-CausalPFN checkpoints."""
import csv
import json
import os

import numpy as np
import pandas as pd
import pytest

from ncpfold import external as ext
from tests.test_secondary_common import fake_pairs


def driver_inputs(tmp_path, monkeypatch, n=160, n_ext=70, n_folds=4, seed=2):
    """The inputs of test_external.test_driver_end_to_end: folds, pool, stand-in encoder, fake labels (with
    coverage columns when the coverage labels are asked for). Returns the run() keywords and a call log.
    Idempotent on its folder (qsub/check_flags_off.py builds the same inputs for two checkouts)."""
    from ncpfold.folds import all_folds, file_md5, load_fold_table
    from neurocausalpfn.prior import giles_replica as gr

    rng = np.random.default_rng(seed)
    data = tmp_path / "data"
    (data / "disconnectomes").mkdir(parents=True, exist_ok=True)
    (data / "lesions").mkdir(exist_ok=True)
    names = [f"lesion{i:04d}_{40 + i % 50}_{'M' if i % 2 else 'F'}.nii.gz" for i in range(n)]
    for nm in names:
        (data / "disconnectomes" / nm).write_bytes(b"")
        (data / "lesions" / nm).write_bytes(b"")
    table = tmp_path / "fold_table.csv"
    with open(table, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "group", "rank", "fold"])
        for i, nm in enumerate(names):
            w.writerow([nm, f"P{i}", 0, i % n_folds])
    folds = all_folds(n, n_folds, names=names, fold_table=load_fold_table(str(table)))
    var = tmp_path / "out" / "V2" / "V2" / "seed0"
    rep = var / "folds"
    rep.mkdir(parents=True, exist_ok=True)
    w1 = rng.random(n + n_ext) < 0.6
    w0 = (rng.random(n + n_ext) < 0.6) | ~w1
    y = np.where(w1 & w0, 0.5, np.where(w1, 1.0, 0.0))
    sig = np.stack([y + 0.2 * rng.normal(size=n + n_ext), rng.normal(size=n + n_ext),
                    rng.normal(size=n + n_ext)], 1).astype(np.float32)
    for k, (tr, te) in enumerate(folds):
        np.savez(rep / f"fold{k}.npz", Ztr=sig[tr] + 0.01 * k, Zte=sig[te] + 0.01 * k, tr_idx=tr, te_idx=te,
                 fold=k)
        (var / f"fold{k}").mkdir(exist_ok=True)
    json.dump({"eid": "V2", "label": "V2", "seed": 0, "task": "disconnectome", "channel": "disconnectome",
               "n_folds": n_folds, "fold_source": "table", "fold_table_md5": file_md5(str(table))},
              open(rep / "meta.json", "w"))
    srcs = []
    for j in range(n_ext):
        p = tmp_path / "extsrc" / f"m{j}.nii.gz"
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"")
        srcs.append(str(p))
    pool = pd.DataFrame({"name": [f"xsoop{j:04d}_NA_NA.nii.gz" for j in range(n_ext)],
                         "source": ["soop" if j % 2 else "isles24" for j in range(n_ext)],
                         "disco": srcs, "scored": [0 if j == 0 else 1 for j in range(n_ext)],
                         "age": 60.0, "in_main": [int(j % 5 != 0) for j in range(n_ext)], "in_dups_in": 1})
    pool_tsv = tmp_path / "pool.tsv"
    pool.to_csv(pool_tsv, sep="\t", index=False)
    ext_sig = {nm: sig[n + j] for j, nm in enumerate(pool["name"])}
    dev_sig = dict(zip(names, sig[:n]))
    log = {"encode": [], "labels": []}

    class StandIn:
        needs_u, element, checkpoint = False, None, "stand-in"

        def __init__(self, k):
            self.k = k

        def encode_dir(self, root, u=None):
            got = sorted(os.listdir(root))
            log["encode"].append((self.k, len(got)))
            return np.stack([(dev_sig.get(g, ext_sig.get(g)) + 0.01 * self.k) for g in got]), got

    monkeypatch.setattr(ext, "load_fold_encoder",
                        lambda fold_dir, spec, device, atlas_dir=None: StandIn(int(fold_dir[-1])))
    cov = np.random.default_rng(seed + 1).uniform(0, 0.15, size=(n + n_ext, 2))

    def fake_labels(files, pairs, modality, cache_dir, tag, options=None):
        log["labels"].append((tag, dict(options or {})))
        base = [os.path.basename(f) for f in files]
        idx = np.arange(0, len(base)) if tag == "dev" else n + 1 + np.arange(len(base))
        df = pd.DataFrame({"filename": base, "vol": 100 + idx % 7, "centroid_x": (idx % 20).astype(float),
                           "centroid_y": 5.0, "centroid_z": 5.0,
                           "hearing_W1": w1[idx].astype(int), "hearing_W0": w0[idx].astype(int)})
        if options and options.get("coverage"):
            df["hearing_cov_W1"] = np.where(w1[idx], cov[idx, 0] + 0.05, cov[idx, 0] * 0.3)
            df["hearing_cov_W0"] = np.where(w0[idx], cov[idx, 1] + 0.05, cov[idx, 1] * 0.3)
        return df

    monkeypatch.setattr(ext, "labels_cached", fake_labels)
    monkeypatch.setattr(gr, "load_atlas_pairs", lambda atlas_dir, modality: fake_pairs())
    monkeypatch.setattr(ext, "_register_panel", lambda panel, dr: None)
    monkeypatch.setattr(gr, "REGRESSORS", {})
    kw = dict(rep_dir=str(rep), pool_tsv=str(pool_tsv), data_dir=str(data), atlas_dir="unused",
              fold_table_csv=str(table), labels_cache=str(tmp_path / "lab"), check_n=5, device="cpu",
              deficits=[1])
    return kw, log


class FakePFN:
    """TEST-ONLY stand-in for a trained Neuro-CausalPFN checkpoint: an in-context estimator."""

    def __init__(self, path):
        self.shift = 0.1 * (len(os.path.dirname(path)) % 3)

    def __call__(self, Xtr, W, Y, Xte):
        m1 = float(np.mean(Y[W == 1])) if (W == 1).any() else 0.5
        m0 = float(np.mean(Y[W == 0])) if (W == 0).any() else 0.5
        z = np.tanh(Xte[:, 0] - 0.5)
        return np.clip(m1 + 0.3 * z + self.shift, 0, 1), np.clip(m0 - 0.3 * z, 0, 1)


@pytest.fixture
def fake_pfn(monkeypatch, tmp_path):
    from neurocausalpfn.pfn import estimator
    from neurocausalpfn.prior import giles_replica as gr
    monkeypatch.setattr(estimator, "PFNEstimator", FakePFN)
    monkeypatch.setattr(gr, "ESTIMATORS", {})
    paths = []
    for name in ("full_s0", "full_s1"):
        p = tmp_path / "nets" / name / "pfn.pt"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"not a real checkpoint")
        paths.append(f"{name}={p}")
    return paths


def test_lr_et_x_dr_oracle_and_checkpoints(tmp_path, monkeypatch, fake_pfn):
    kw, log = driver_inputs(tmp_path, monkeypatch)
    plain = tmp_path / "plain"
    ext.run(out=str(plain), panel=[], only_panel=False, dr=False, **kw)
    out = tmp_path / "pb"
    ext.run(out=str(out), panel=[], only_panel=False, dr=True, learners=["one", "two", "x"],
            dr_bases=["logistic_regression", "extra_trees"], representation_term="extra_trees",
            estimators=fake_pfn, latents_from=str(plain), **kw)
    long = pd.read_csv(out / "ext_sets_all.csv")
    est = set(zip(long["classifier"], long["learner"]))
    for c in ("logistic_regression", "extra_trees"):
        assert {(c, "one"), (c, "two"), (c, "x"), (c, "dr")} <= est
    assert {("extra_trees", "oracle"), ("pfn_full_s0", "in_context"), ("pfn_full_s1", "in_context"),
            ("none", "no_effect")} <= est
    assert set(long["source"]) == {"pooled", "soop", "isles24"} and set(long["split"]) == {"receptor", "genetics"}
    assert np.isfinite(long["pehe_paper"]).all() and np.isfinite(long["mse"]).all()
    # the S/T rows are the plain run's, value for value (latents reused, nothing encoded again)
    for split in ("receptor", "genetics"):
        a = pd.read_csv(plain / split / "replica_results.csv")
        b = pd.read_csv(out / split / "replica_results.csv")
        b = b[b["learner"].isin(["one", "two"]) & b["classifier"].isin(["logistic_regression", "extra_trees"])]
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
    choices = json.load(open(out / "score_choices.json"))
    assert choices["estimators"] == ["pfn_full_s0", "pfn_full_s1"] and choices["representation_term"] == "extra_trees"
    # legacy sets table still written (first classifier), no file paths anywhere
    assert (out / "ext_sets.csv").exists()
    for p in (out / "ext_sets_all.csv", out / "score_choices.json"):
        assert "extsrc" not in open(p).read() and "nets" not in open(p).read()


def test_long_table_matches_the_sets_table_and_no_effect(tmp_path, monkeypatch):
    kw, _ = driver_inputs(tmp_path, monkeypatch)
    out = tmp_path / "o"
    ext.run(out=str(out), panel=[], only_panel=False, dr=False, learners=["one", "two"], **kw)
    long = pd.read_csv(out / "ext_sets_all.csv")
    leg = pd.read_csv(out / "ext_sets.csv")                       # logistic regression's columns
    key = ["set", "source", "split", "deficit"]
    for learner, col in (("one", ext.LEARNER_COLS["one"]), ("two", ext.LEARNER_COLS["two"])):
        m = long[(long["classifier"] == "logistic_regression") & (long["learner"] == learner)].merge(leg, on=key)
        assert len(m) == len(leg)
        np.testing.assert_allclose(m["pehe_paper"], m[col], atol=1e-12)
    # predicting no effect: sqrt(mean tau^2) on the set's patients, by hand for the pooled main set
    P = pd.read_csv(out / "receptor" / "replica_predictions.csv.gz")
    pool = pd.read_csv(kw["pool_tsv"], sep="\t")
    keep = set(pool.loc[(pool["in_main"] == 1) & (pool["scored"] == 1), "name"])
    q = P[(P["classifier"] == "logistic_regression") & (P["learner"] == "one") & P["filename"].isin(keep)]
    tau = 2 * q["y_true"] - 1
    want = np.mean([np.sqrt((tau[q["fold"] == f] ** 2).mean()) for f in sorted(q["fold"].unique())])
    got = long[(long["learner"] == "no_effect") & (long["set"] == "main") & (long["source"] == "pooled")
               & (long["split"] == "receptor")]["pehe_paper"].iloc[0]
    assert got == pytest.approx(want, abs=1e-12)


def test_linear_rule_reads_coverage_labels(tmp_path, monkeypatch):
    kw, log = driver_inputs(tmp_path, monkeypatch)
    sharp = tmp_path / "sharp"
    ext.run(out=str(sharp), panel=[], only_panel=False, dr=False, learners=["one"], **kw)
    out = tmp_path / "lin"
    ext.run(out=str(out), panel=[], only_panel=False, dr=False, learners=["one"], rule="coverage_s4",
            representation_term="extra_trees", latents_from=str(sharp), **kw)
    assert ("dev", {"coverage": True}) in log["labels"] and ("ext", {"coverage": True}) in log["labels"]
    res = pd.read_csv(out / "receptor+coverage_s4" / "replica_results.csv")
    assert set(res["rule"]) == {"coverage_s4"}
    P = pd.read_csv(out / "receptor+coverage_s4" / "replica_predictions.csv.gz")
    assert not set(np.round(P["y_true"], 6)) <= {0.0, 0.5, 1.0}    # graded true effects
    assert (out / "ext_sets_all+coverage_s4.csv").exists() and (out / "ext_sets+coverage_s4.csv").exists()
    a = pd.read_csv(sharp / "receptor" / "replica_results.csv")
    assert not np.allclose(a["pehe_paper"].to_numpy(), res.loc[res["learner"] == "one", "pehe_paper"].to_numpy())
    with pytest.raises(SystemExit, match="unknown --rule"):
        ext.run(out=str(tmp_path / "bad"), panel=[], only_panel=False, dr=False, rule="nope", **kw)


def test_flags_off_pass_nothing_new(tmp_path, monkeypatch):
    kw, log = driver_inputs(tmp_path, monkeypatch)
    seen = []
    real = ext.score_pool

    def spy(*a, **k):
        seen.append(dict(k))
        return real(*a, **k)

    monkeypatch.setattr(ext, "score_pool", spy)
    out = tmp_path / "o"
    ext.run(out=str(out), panel=[], only_panel=False, dr=False, **kw)
    assert seen and all(set(k) == set() for k in seen)            # positional only, as before
    assert all(opts == {} for _, opts in log["labels"])
    assert not (out / "ext_sets_all.csv").exists() and not (out / "score_choices.json").exists()


def test_register_estimators(tmp_path, monkeypatch, fake_pfn):
    assert ext.register_estimators(fake_pfn) == ["pfn_full_s0", "pfn_full_s1"]
    one = fake_pfn[0].split("=", 1)[1]
    assert ext.register_estimators([one]) == ["pfn"]
    with pytest.raises(SystemExit, match="name each one"):
        ext.register_estimators([one, fake_pfn[1].split("=", 1)[1]])
    with pytest.raises(SystemExit, match="no checkpoint"):
        ext.register_estimators(["x=" + str(tmp_path / "missing" / "pfn.pt")])
    with pytest.raises(SystemExit, match="unknown estimator"):
        ext.register_estimators(["model.bin"])


def test_cli_passes_the_options(monkeypatch):
    got = {}
    monkeypatch.setattr(ext, "run", lambda *a, **k: got.update(k))
    ext.main(["--reps", "r", "--pool", "p", "--data-dir", "d", "--atlas-dir", "a", "--fold-table", "t",
              "--out", "o", "--labels-cache", "l", "--panel", "--learners", "one", "two", "x", "dr",
              "--dr-bases", "logistic_regression", "--representation-term", "--rule", "coverage_s4",
              "--estimators", "a=x/pfn.pt", "--only-estimators"])
    assert got["learners"] == ["one", "two", "x", "dr"] and got["dr_bases"] == ["logistic_regression"]
    assert got["representation_term"] == "tabpfn" and got["rule"] == "coverage_s4"
    assert got["estimators"] == ["a=x/pfn.pt"] and got["only_estimators"] is True
    got.clear()
    ext.main(["--reps", "r", "--pool", "p", "--data-dir", "d", "--atlas-dir", "a", "--fold-table", "t",
              "--out", "o", "--labels-cache", "l"])
    assert got["learners"] is None and got["rule"] is None and got["estimators"] == []


def test_read_table_script(tmp_path):
    """qsub/paperB_external/ext_paperb_table.py on synthetic long tables: differences paired on split, seed and
    deficit, averaged over splits and seeds, t interval over the deficits; no pass mark."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_xtab", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "qsub", "paperB_external", "ext_paperb_table.py"))
    xtab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(xtab)
    rng = np.random.default_rng(0)
    nets = ["airport", "bus"]
    for part, ests, seeds, tag in (("sharp_panel", [("tabpfn", "one"), ("tabpfn", "x"), ("none", "no_effect")],
                                    (0, 1, 2), ""),
                                   ("nets", [("pfn_" + n, "in_context") for n in nets] + [("none", "no_effect")],
                                    (0,), ""),
                                   ("linear", [("tabpfn", "one"), ("tabpfn", "oracle")], (0, 1, 2), "+coverage_s4")):
        for s in seeds:
            rows = []
            for split in ("receptor", "genetics"):
                for d in range(16):
                    for src in ("pooled", "soop", "isles24"):
                        for c, lr in ests:
                            v = 0.3 + 0.01 * d + (0.05 if lr == "x" else 0) + (0.2 if lr == "no_effect" else 0)
                            rows.append({"encoder": "E13a", "seed": s, "set": "main", "source": src, "split": split,
                                         "deficit": f"n{d}", "classifier": c, "learner": lr, "analysis": "a",
                                         "n_patients": 40, "n_set": 50, "n_folds": 10,
                                         "pehe_paper": v + 0.001 * rng.normal(), "mse": v ** 2})
            dd = tmp_path / "out" / part / f"E13a_s{s}"
            dd.mkdir(parents=True)
            pd.DataFrame(rows).to_csv(dd / f"ext_sets_all{tag}.csv", index=False)
    xtab.main(["--out-root", str(tmp_path / "out"), "--table", str(tmp_path / "t")])
    t = pd.read_csv(tmp_path / "t" / "external_paperB.csv")
    x = t[(t["rule"] == "sharp") & (t["source"] == "soop") & (t["estimator"] == "tabpfn/x")].iloc[0]
    assert x["diff_mean"] == pytest.approx(0.05, abs=0.002) and x["where"] == "above zero" and x["n_seeds"] == 3
    n = t[(t["rule"] == "sharp") & (t["estimator"] == "pfn_airport/in_context")]
    assert len(n) == 3 and (n["n_seeds"] == 1).all()                   # networks: seed 0, paired on seed 0
    o = t[(t["rule"] == "linear") & (t["estimator"] == "tabpfn/oracle")]
    assert len(o) == 3 and (o["n_deficits"] == 16).all()
    assert t.iloc[0]["source"] == "soop" and t.iloc[0]["rule"] == "sharp"   # SOOP first


PLUGIN = '''
import numpy as np


def make_cate(arg=None):
    """TEST-ONLY in-context CATE estimator: difference of arm means plus a slope on the first latent."""
    slope = float(arg) if arg else 0.2
    def fn(Xtr, W, Y, Xte):
        d = float(np.mean(Y[W == 1]) - np.mean(Y[W == 0])) if (W == 1).any() and (W == 0).any() else 0.0
        return d + slope * np.tanh(Xte[:, 0]), np.zeros(len(Xte))
    return fn


def make_base(arg=None):
    """TEST-ONLY base model: a small random forest classifier and its regressor twin."""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    return {"classifier": lambda: RandomForestClassifier(n_estimators=20, random_state=0),
            "regressor": lambda: RandomForestRegressor(n_estimators=20, random_state=0)}


def make_nothing(arg=None):
    return 42
'''


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    from neurocausalpfn.prior import giles_replica as gr
    (tmp_path / "pb_plugin_test.py").write_text(PLUGIN)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(gr, "ESTIMATORS", {})
    monkeypatch.setattr(gr, "CLASSIFIERS", {})
    return "pb_plugin_test"


def test_estimator_hook_plugins_in_the_external_read(tmp_path, monkeypatch, plugin):
    """A plug-in CATE estimator (in-context) and a plug-in base model (S/T/X/DR apply) by name, without any
    change to ncpfold.external."""
    kw, _ = driver_inputs(tmp_path, monkeypatch)
    out = tmp_path / "o"
    ext.run(out=str(out), panel=[], only_panel=False, dr=True, learners=["one", "two", "x"],
            dr_bases=["xgb_like"], estimators=[f"cf_like={plugin}:make_cate:0.3", f"xgb_like={plugin}:make_base"],
            **kw)
    long = pd.read_csv(out / "ext_sets_all.csv")
    est = set(zip(long["classifier"], long["learner"]))
    assert ("cf_like", "in_context") in est
    assert {("xgb_like", "one"), ("xgb_like", "two"), ("xgb_like", "x"), ("xgb_like", "dr")} <= est
    rec = json.load(open(out / "score_choices.json"))
    forms = {r["name"]: r["form"] for r in rec["estimator_kinds"]}
    assert forms == {"cf_like": "in-context", "xgb_like": "base model + regressor"}


def test_estimator_hook_kinds_and_refusals(tmp_path, monkeypatch, plugin):
    from ncpfold import estimator_hook as eh
    from neurocausalpfn.prior import giles_replica as gr
    monkeypatch.setattr(eh, "KINDS", dict(eh.KINDS))
    import importlib
    mod = importlib.import_module(plugin)
    eh.register_kind("cf", mod.make_cate)
    names, recs = eh.register(["cf", "cf2=cf:0.5"])
    assert names == ["cf", "cf2"] and set(gr.ESTIMATORS) >= {"cf", "cf2"}
    with pytest.raises(SystemExit, match="needs a name"):
        eh.register([f"{plugin}:make_cate"])
    with pytest.raises(SystemExit, match="cannot load"):
        eh.register(["x=no_such_module_pb:make"])
    with pytest.raises(SystemExit, match="not an estimator"):
        eh.register([f"n={plugin}:make_nothing"])
    with pytest.raises(SystemExit, match="given twice"):
        eh.register(["cf", "cf"])
    with pytest.raises(SystemExit, match="given twice"):
        eh.register([f"extra_trees={plugin}:make_base"])
    with pytest.raises(ValueError):
        eh.register_kind("a:b", mod.make_cate)
