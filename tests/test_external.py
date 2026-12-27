"""The external read (27 Dec 2026) on synthetic data only; nothing here is
real data.

- Every Phase 1b encoder kind, trained for one fold on the tiny cohort, is
  rebuilt from its checkpoint and re-encodes the fold's maps exactly as
  stored at training, also under a neutral external name.
- The site rule of the identifiable VAE: the training-share average of the
  two encodings equals one encoding with the shares as site input; a missing
  age takes the training's missing-age value.
- Scoring: each fold's trial is the test read's (same allocation); a set's
  value read from the stored predictions equals a run on that set alone.
- The pool: sets, the seven scans, ages.
- The driver end to end with a stand-in encoder and a test-only classifier.

``sk_test`` (a small random forest) stands in for TabPFN, whose weights are
not available offline; the real run uses ``--panel tabpfn --only-panel --dr``.
"""
import copy
import csv
import json
import os

import numpy as np
import pandas as pd
import pytest

from ncpfold import external as ext
from ncpfold import external_pool as xp
from tests.conftest import N_IMAGES, SMOKE_OVERRIDES
from tests.test_secondary_common import fake_pairs

MAE_SMOKE = dict(SMOKE_OVERRIDES, pca_components=3,
                 model={"patch": 4, "embed_dim": 16, "depth": 1, "heads": 2, "decoder_dim": 8,
                        "decoder_depth": 1, "decoder_heads": 2})
TEST_SETTINGS = {"V11a": {"train_networks": {"receptor": [1, 2], "genetics": [3]}},
                 "V11b": {"train_networks": {"receptor": [3, 4], "genetics": [1]}}}
ALL = ["E13a", "O11", "V2", "V3", "V3b", "V4", "V5", "V5s3", "V6", "V6b", "V7", "V8", "V9",
       "V10", "V11a", "V11b"]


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


def _labels(path, site=lambda i: i % 2, age=lambda i: 50 + i):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "nihss", "age", "site"])
        for i in range(N_IMAGES):
            w.writerow([f"{i:04d}", "" if i == 3 else [1, 3, 4, 6, 8, 12][i % 6], age(i), site(i)])
    return str(path)


def _atlas(root):
    nib = pytest.importorskip("nibabel")
    from tests.conftest import SHAPE
    rng = np.random.default_rng(1)
    for split in ("receptor", "genetics"):
        d = os.path.join(root, "2mm_parcellations", split)
        os.makedirs(d)
        for k in range(1, 17):
            a = np.zeros(SHAPE, dtype=np.int16)
            c = [int(rng.integers(4, s - 8)) for s in SHAPE]
            a[c[0]:c[0] + 4, c[1]:c[1] + 6, c[2]:c[2] + 5] = 1
            a[c[0] + 4:c[0] + 7, c[1]:c[1] + 6, c[2]:c[2] + 5] = 2
            nib.save(nib.Nifti1Image(a, np.eye(4)), os.path.join(d, f"{k}_net{k}.nii.gz"))
    return root


def _train(eid, tiny_data, tmp_path, monkeypatch, label_csv=None):
    """One fold of ``eid`` trained on the tiny cohort; returns the folds dir,
    the fold's checkpoint dir and the options it trained with."""
    pytest.importorskip("torch")
    import ncpfold.perfold as perfold
    from ncpfold.catalogue import find_run

    def _find(e, run=None, label=None):
        spec = copy.deepcopy(find_run(e, run=run, label=label))
        spec.meta["settings"] = dict(spec.meta.get("settings", {}), **TEST_SETTINGS.get(e, {}))
        return spec

    monkeypatch.setattr(perfold, "find_run", _find)
    options = {}
    if eid not in ("E13a", "V2", "V9", "V11a", "V11b"):
        options["label_csv"] = label_csv or _labels(tmp_path / "labels.csv")
    atlas = None
    if eid.startswith("V11"):
        atlas = _atlas(str(tmp_path / "atlas"))
        options["atlas_dir"] = atlas
    out = str(tmp_path / "out")
    over = dict(MAE_SMOKE if eid == "V9" else SMOKE_OVERRIDES, epochs=2)
    npz = perfold.run_fold(eid, None, None, seed=0, fold=1, data_dir=tiny_data, out_root=out,
                           n_folds=3, overrides=over, device="cpu", options=options,
                           hold_out_validation=False)
    folds_dir = os.path.dirname(npz)
    return folds_dir, os.path.join(os.path.dirname(folds_dir), "fold1"), options, atlas


@pytest.mark.parametrize("eid", ALL)
def test_rebuilt_encoder_reencodes_its_maps(eid, tiny_data, tmp_path, monkeypatch):
    from neurocausalpfn.phase1b.labels import load_label_table

    folds_dir, fold_dir, options, atlas = _train(eid, tiny_data, tmp_path, monkeypatch)
    meta = json.load(open(os.path.join(folds_dir, "meta.json")))
    enc = ext.load_fold_encoder(fold_dir, ext.run_spec(meta), "cpu", atlas_dir=atlas)
    z = np.load(os.path.join(folds_dir, "fold1.npz"))
    dis = os.path.join(tiny_data, "disconnectomes")
    files = [os.path.join(dis, n) for n in sorted(os.listdir(dis))]
    u_table = load_label_table(options["label_csv"], ["site", "age"]) if enc.needs_u else None
    assert enc.needs_u == (eid == "V10")
    # every training map, as stored at training
    gap = ext.check_fold(enc, 1, files, z["tr_idx"], z["Ztr"], len(z["tr_idx"]),
                         str(tmp_path / "stage"), 1e-5, u_table)
    assert gap <= 1e-5
    # the test maps under neutral external names give the stored test latents
    te = [files[i] for i in z["te_idx"]]
    links = {f"xsoop{j:04d}_NA_NA.nii.gz": p for j, p in enumerate(te)}
    root = ext.stage(str(tmp_path / "stage" / "ext"), links)
    u = None
    if enc.needs_u:
        from neurocausalpfn.phase1b.labels import image_id
        ids = [image_id(os.path.basename(p)) for p in te]
        u = dict(zip(links, enc.element._u(ids, u_table)))
    Z, names = enc.encode_dir(root, u)
    order = {n: i for i, n in enumerate(names)}
    Z = Z[[order[n] for n in links]]
    assert np.abs(Z - z["Zte"]).max() <= 1e-5 * max(1.0, np.abs(z["Zte"]).max())


def test_wrong_checkpoint_is_caught(tiny_data, tmp_path, monkeypatch):
    """A checkpoint that did not encode the stored latents stops the run."""
    folds_dir, fold_dir, _, _ = _train("E13a", tiny_data, tmp_path, monkeypatch)
    meta = json.load(open(os.path.join(folds_dir, "meta.json")))
    enc = ext.load_fold_encoder(fold_dir, ext.run_spec(meta), "cpu")
    z = np.load(os.path.join(folds_dir, "fold1.npz"))
    dis = os.path.join(tiny_data, "disconnectomes")
    files = [os.path.join(dis, n) for n in sorted(os.listdir(dis))]
    with pytest.raises(SystemExit, match="not the one that encoded"):
        ext.check_fold(enc, 1, files, z["tr_idx"], z["Ztr"] + 0.01, 4, str(tmp_path / "s"), 1e-5)


def test_site_rule_for_the_identifiable_vae(tiny_data, tmp_path, monkeypatch):
    lab = _labels(tmp_path / "labels13.csv", site=lambda i: [1, 2, 3][i % 3],
                  age=lambda i: 66.65 if i % 3 == 2 else 50 + i)
    folds_dir, fold_dir, _, _ = _train("V10", tiny_data, tmp_path, monkeypatch, label_csv=lab)
    meta = json.load(open(os.path.join(folds_dir, "meta.json")))
    enc = ext.load_fold_encoder(fold_dir, ext.run_spec(meta), "cpu")
    assert enc.element.state()["site_categories"] == [1.0, 2.0, 3.0]
    dis = os.path.join(tiny_data, "disconnectomes")
    src = [os.path.join(dis, n) for n in sorted(os.listdir(dis))][:5]
    names = [f"xisles22{j:04d}_NA_NA.nii.gz" for j in range(5)]
    root = ext.stage(str(tmp_path / "x"), dict(zip(names, src)))
    ages = [70.0, 45.5, float("nan"), 89.0, float("nan")]
    shares = {"uclh": 4181 / 6574, "kch": 2393 / 6574}
    z, gap = ext.encode_with_rule(enc, root, names, ages, shares, tol=1e-5)
    assert gap <= 1e-5

    def one(site, age):
        st = enc.element.state()
        oh = [1.0 if c == site else 0.0 for c in st["site_categories"]]
        return np.array(oh + [(age - st["age_mean"]) / st["age_sd"]], dtype=np.float32)

    def enc_with(us):
        Z, got = enc.encode_dir(root, dict(zip(names, us)))
        order = {n: i for i, n in enumerate(got)}
        return Z[[order[n] for n in names]]

    # with an age: the share-weighted mean of "as UCLH" and "as King's"
    za = enc_with([one(1.0, a if np.isfinite(a) else 66.65) for a in ages])
    zb = enc_with([one(2.0, a if np.isfinite(a) else 66.65) for a in ages])
    zm = enc_with([one(3.0, 66.65)] * 5)
    has = np.isfinite(ages)
    want = np.where(has[:, None], shares["uclh"] * za + shares["kch"] * zb, zm)
    assert np.abs(z - want).max() <= 1e-5
    # the two encodings really differ (site matters), so the average is not trivial
    assert np.abs(za - zb).max() > 1e-6


def test_site_shares_follow_the_label_file(tmp_path):
    p = tmp_path / "labels_site_age.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "site", "age"])
        for i in range(6574):
            s = 2 if i < 2393 else (3 if i < 2393 + 632 else 1)
            w.writerow([f"{i:05d}", s, 66.65 if s == 3 else 40 + i % 50])
    sh = ext.site_shares(str(p))
    assert sh["uclh"] == pytest.approx(4181 / 6574) and sh["kch"] == pytest.approx(2393 / 6574)
    rows = open(p).read().splitlines()
    with open(p, "w") as f:
        f.write("\n".join(rows[:-1]) + "\n")          # one UCLH map fewer: not the fixed counts
    with pytest.raises(SystemExit, match="fixed on"):
        ext.site_shares(str(p))


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def _synthetic(n_dev=240, n_ext=90, n_folds=4, seed=0):
    from ncpfold.folds import all_folds

    rng = np.random.default_rng(seed)

    def labels(prefix, n):
        w1 = rng.random(n) < 0.6
        w0 = (rng.random(n) < 0.6) | ~w1
        y = np.where(w1 & w0, 0.5, np.where(w1, 1.0, 0.0))
        df = pd.DataFrame({"filename": [f"{prefix}{i:04d}_NA_NA.nii.gz" for i in range(n)],
                           "vol": rng.integers(50, 500, n), "centroid_x": rng.uniform(0, 20, n),
                           "centroid_y": rng.uniform(0, 22, n), "centroid_z": rng.uniform(0, 20, n),
                           "hearing_W1": w1.astype(int), "hearing_W0": w0.astype(int)})
        return df, y

    ld, yd = labels("d", n_dev)
    le, ye = labels("x", n_ext)
    Zd = np.stack([yd + 0.2 * rng.normal(size=n_dev), rng.normal(size=n_dev)], 1).astype(np.float32)
    folds = [(tr, te, Zd[tr]) for tr, te in all_folds(n_dev, n_folds)]
    Zext = {k: np.stack([ye + 0.2 * rng.normal(size=n_ext), rng.normal(size=n_ext)], 1).astype(np.float32)
            for k in range(n_folds)}
    return ld, le, Zd, folds, Zext


def test_trial_is_the_test_reads(sk_test):
    """Same training slice, seed and allocation as the test read's fold."""
    from neurocausalpfn.prior import giles_replica as gr

    ld, le, Zd, folds, Zext = _synthetic()
    sc = dict(gr.HEADLINE_SCENARIOS["ideal"])
    sims_test, sims_ext = [], []
    gr.evaluate_representation(Zd, ld, fake_pairs(), sc, folds=[(tr, te) for tr, te, _ in folds],
                               classifiers=["logistic_regression"], learners=("one",),
                               collect_sims=sims_test, deficits=[1])
    n_dev = len(ld)
    real = gr.evaluate_representation
    captured = {}

    def spy(*a, **k):
        k["collect_sims"] = sims_ext
        captured["folds"] = k["folds"]
        return real(*a, **k)

    gr.evaluate_representation = spy
    try:
        ext.score_pool(folds, Zext, ld, le, fake_pairs(), sc, ["logistic_regression"], ("one",),
                       deficits=[1])
    finally:
        gr.evaluate_representation = real
    assert [list(tr) for tr, _ in captured["folds"]] == [list(tr) for tr, _, _ in folds]
    assert all(np.array_equal(te, np.arange(n_dev, n_dev + len(le))) for _, te in captured["folds"])
    key = lambda s: [(r["filename"], r["fold"], r["W"], r["Y"]) for r in s]
    assert key(sims_test) == key(sims_ext) and len(sims_test) > 0


def test_a_set_from_the_predictions_equals_a_run_on_the_set(sk_test):
    from neurocausalpfn.prior import giles_replica as gr

    ld, le, _Zd, folds, Zext = _synthetic()
    sc = dict(gr.HEADLINE_SCENARIOS["ideal"])
    cls, lrn = [sk_test], ("one", "two", "dr")
    res, preds = ext.score_pool(folds, Zext, ld, le, fake_pairs(), sc, cls, lrn, deficits=[1])
    rng = np.random.default_rng(5)
    keep = rng.random(len(le)) < 0.55
    pool = pd.DataFrame({"name": le["filename"], "source": np.where(np.arange(len(le)) % 3, "soop", "isles24"),
                         "scored": 1, "in_main": keep.astype(int), "in_dups_in": 1})
    tab = ext.set_table({"receptor": preds}, pool, classifier=sk_test)
    # the whole set equals the scorer's own per-fold values
    full = tab[(tab["set"] == "dups_in") & (tab["source"] == "pooled")].iloc[0]
    for learner, col in ext.LEARNER_COLS.items():
        r = res[(res["learner"] == learner) & (res["classifier"] == sk_test)]
        assert full[col] == pytest.approx(r["pehe_paper"].mean(), abs=1e-12)
    # a subset equals a run on the subset alone
    sub = tab[(tab["set"] == "main") & (tab["source"] == "pooled")].iloc[0]
    res2, _ = ext.score_pool(folds, {k: z[keep] for k, z in Zext.items()}, ld,
                             le[keep].reset_index(drop=True), fake_pairs(), sc, cls, lrn, deficits=[1])
    for learner, col in ext.LEARNER_COLS.items():
        r = res2[(res2["learner"] == learner) & (res2["classifier"] == sk_test)]
        assert sub[col] == pytest.approx(r["pehe_paper"].mean(), abs=1e-12)
    assert sub["n_patients"] == int(keep.sum() - ((le["hearing_W0"] == 0) & (le["hearing_W1"] == 0))[keep].sum())
    # by source: the sources partition the set
    by = tab[(tab["set"] == "main") & (tab["source"] != "pooled")]
    assert by["n_patients"].sum() == sub["n_patients"]


# --------------------------------------------------------------------------- #
# The pool
# --------------------------------------------------------------------------- #
def _write_tsv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    return str(path)


def test_pool_sets_and_the_seven(tmp_path):
    soop = [{"case": str(i), "disco_trace": f"/d/s{i}.nii.gz", "visual_check": "pending",
             "the948": str(i % 2 == 0), "nihss": "", "age": ["89+", "70", ""][i % 3]} for i in range(20)]
    i22 = [{"case": str(i), "disco_trace": f"/d/a{i}.nii.gz", "visual_check": "pending",
            "excluded": "True" if i == 0 else "False", "exclusion_reason": "empty lesion mask" if i == 0 else "",
            "nihss": "", "age": ["088Y", ""][i % 2]} for i in range(10)]
    i24 = [{"case": str(i), "disco_trace": f"/d/b{i}.nii.gz", "visual_check": "pending", "excluded": "False",
            "exclusion_reason": "", "nihss": "4", "age": "61.5"} for i in range(6)]
    ver_s, ver_a = [], []
    for i, (v, p) in enumerate([("ok", "uncertain"), ("exclude", "ok"), ("exclude", "ok"),
                                ("exclude", "uncertain"), ("ok", "ok"), ("exclude", "exclude")]):
        soop[i]["visual_check"] = v
        ver_s.append({"case": f"c{i:04d}", "verdict": v, "claude_proposal": p})
    for i, (v, p) in [(1, ("ok", "uncertain")), (2, ("ok", "uncertain")), (3, ("exclude", "uncertain"))]:
        i22[i]["visual_check"] = v
        ver_a.append({"case": f"c{i:04d}", "verdict": v, "claude_proposal": p})
    dup = [{"set": "soop", "case": f"c{i:04d}", "final_26dec": "leaves (exact duplicate)" if i in (4, 7) else "stays"}
           for i in range(20)]
    dup += [{"set": "isles22", "case": f"c{i}", "final_26dec": "leaves (Dice >= 0.9 ...)" if i == 2 else "stays"}
            for i in range(10)]
    dup += [{"set": "isles24", "case": f"c{i}", "final_26dec": "stays"} for i in range(6)]
    src = {"soop": (_write_tsv(tmp_path / "s.tsv", soop), _write_tsv(tmp_path / "sv.tsv", ver_s)),
           "isles22": (_write_tsv(tmp_path / "a.tsv", i22), _write_tsv(tmp_path / "av.tsv", ver_a)),
           "isles24": (_write_tsv(tmp_path / "b.tsv", i24), None)}
    pool = xp.build_pool(src, _write_tsv(tmp_path / "d.tsv", dup), check_grid=False)
    assert len(pool) == 36 and pool["scored"].sum() == 35
    assert pool["seven"].sum() == 7 and ((pool["seven"] == 1) & (pool["visual"] == "ok")).sum() == 3
    p = pool.set_index(["source", "case"])
    main = p["in_main"]
    assert main[("soop", 1)] == 0 and main[("soop", 0)] == 1 and main[("soop", 4)] == 0   # excluded / ok / duplicate
    assert main[("isles22", 0)] == 0 and p.loc[("isles22", 0), "in_dups_in"] == 0      # empty mask: never
    assert main[("isles22", 2)] == 0 and p.loc[("isles22", 2), "in_dups_in"] == 1      # duplicate back in
    assert p.loc[("soop", 1), "in_seven_in"] == 1 and p.loc[("soop", 0), "in_seven_out"] == 0
    assert p.loc[("soop", 5), "in_seven_in"] == 0                                     # agreed exclusion stays out
    assert p.loc[("soop", 9), "in_soop948"] == 0 and p.loc[("soop", 8), "in_soop948"] == 1
    assert p.loc[("soop", 9), "in_main"] == 1
    assert p.loc[("soop", 0), "age"] == 89.0 and p.loc[("isles22", 0), "age"] == 88.0
    assert np.isnan(p.loc[("soop", 2), "age"]) and p.loc[("isles24", 1), "age"] == 61.5
    assert pool["name"].is_unique and set(pool["name"].str[:5]) <= {"xsoop", "xisle"}
    # the seven are checked: one verdict changed in the manifest stops the build
    soop[0]["visual_check"] = "exclude"
    src["soop"] = (_write_tsv(tmp_path / "s2.tsv", soop), src["soop"][1])
    with pytest.raises(SystemExit):
        xp.build_pool(src, _write_tsv(tmp_path / "d.tsv", dup), check_grid=False)
    out = xp.counts(pool)
    assert "c0" not in out and "/d/" not in out


@pytest.mark.parametrize("raw,want", [("89+", 89.0), ("088Y", 88.0), ("61.5", 61.5), ("", None),
                                      ("NA", None), ("n/a", None), (None, None)])
def test_parse_age(raw, want):
    got = xp.parse_age(raw)
    assert (np.isnan(got) if want is None else got == want)


# --------------------------------------------------------------------------- #
# The driver end to end (stand-in encoder, test-only classifier)
# --------------------------------------------------------------------------- #
def test_driver_end_to_end(tmp_path, monkeypatch, sk_test):
    from ncpfold.folds import all_folds, file_md5, load_fold_table

    n, n_folds = 160, 4
    rng = np.random.default_rng(2)
    data = tmp_path / "data"
    (data / "disconnectomes").mkdir(parents=True)
    (data / "lesions").mkdir()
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
    rep.mkdir(parents=True)
    sig = rng.normal(size=(n, 3)).astype(np.float32)
    for k, (tr, te) in enumerate(folds):
        np.savez(rep / f"fold{k}.npz", Ztr=sig[tr] + k, Zte=sig[te] + k, tr_idx=tr, te_idx=te, fold=k)
        (var / f"fold{k}").mkdir()
    json.dump({"eid": "V2", "label": "V2", "seed": 0, "task": "disconnectome", "channel": "disconnectome",
               "n_folds": n_folds, "fold_source": "table", "fold_table_md5": file_md5(str(table))},
              open(rep / "meta.json", "w"))
    # external maps: files exist, the stand-in encoder reads only their names
    n_ext = 70
    srcs = []
    for j in range(n_ext):
        p = tmp_path / "extsrc" / f"m{j}.nii.gz"
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"")
        srcs.append(str(p))
    pool = pd.DataFrame({"name": [f"xsoop{j:04d}_NA_NA.nii.gz" for j in range(n_ext)],
                         "source": ["soop" if j % 2 else "isles24" for j in range(n_ext)],
                         "disco": srcs, "scored": [0 if j == 0 else 1 for j in range(n_ext)],
                         "age": 60.0, "in_main": [int(j % 5 != 0) for j in range(n_ext)],
                         "in_dups_in": 1})
    pool_tsv = tmp_path / "pool.tsv"
    pool.to_csv(pool_tsv, sep="\t", index=False)
    ext_sig = {nm: rng.normal(size=3).astype(np.float32) for nm in pool["name"]}
    dev_sig = dict(zip(names, sig))
    calls = []

    class StandIn:
        needs_u, element, checkpoint = False, None, "stand-in"

        def __init__(self, k):
            self.k = k

        def encode_dir(self, root, u=None):
            got = sorted(os.listdir(root))
            calls.append((self.k, len(got)))
            return np.stack([(dev_sig.get(g, ext_sig.get(g)) + self.k) for g in got]), got

    monkeypatch.setattr(ext, "load_fold_encoder",
                        lambda fold_dir, spec, device, atlas_dir=None: StandIn(int(fold_dir[-1])))
    w1 = rng.random(n + n_ext) < 0.6
    w0 = (rng.random(n + n_ext) < 0.6) | ~w1

    def fake_labels(files, pairs, modality, cache_dir, tag):
        base = [os.path.basename(f) for f in files]
        off = 0 if tag == "dev" else n
        idx = np.arange(off, off + len(base))
        return pd.DataFrame({"filename": base, "vol": 100, "centroid_x": rng.uniform(0, 20, len(base)),
                             "centroid_y": 5.0, "centroid_z": 5.0,
                             "hearing_W1": w1[idx].astype(int), "hearing_W0": w0[idx].astype(int)})

    monkeypatch.setattr(ext, "labels_cached", fake_labels)
    from neurocausalpfn.prior import giles_replica as gr
    monkeypatch.setattr(gr, "load_atlas_pairs", lambda atlas_dir, modality: fake_pairs())
    monkeypatch.setattr(ext, "_register_panel", lambda panel, dr: None)
    out = tmp_path / "res"
    kw = dict(rep_dir=str(rep), pool_tsv=str(pool_tsv), data_dir=str(data), atlas_dir="unused",
              fold_table_csv=str(table), out=str(out), labels_cache=str(tmp_path / "lab"),
              panel=[sk_test], only_panel=True, dr=True, check_n=5, device="cpu", deficits=[1])
    rec = ext.run(**kw)
    assert rec["n_scored"] == n_ext - 1 and set(rec["folds"]) == set(range(n_folds))
    assert all(r["check_gap"] == 0.0 for r in rec["folds"].values())
    tab = pd.read_csv(out / "ext_sets.csv")
    assert set(tab["set"]) == {"main", "dups_in"} and set(tab["split"]) == {"receptor", "genetics"}
    assert set(tab["source"]) == {"pooled", "soop", "isles24"}
    for col in ext.LEARNER_COLS.values():
        assert tab[col].notna().all()
    # a second call reuses the latents and the scores
    before = len(calls)
    ext.run(**kw)
    assert len(calls) == before
    # outputs never carry a source file path
    for p in (out / "ext_sets.csv", out / "encode_record.json"):
        assert "extsrc" not in open(p).read()
