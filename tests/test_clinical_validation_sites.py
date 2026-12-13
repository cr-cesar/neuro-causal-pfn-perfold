"""Clinical baseline (13 Dec): scored on the validation images, and the
counts by site (UCLH, KCH). Synthetic names and values only; nothing here is
real data.

``sk_test`` is a small sklearn random forest registered as a replica
classifier. TEST-ONLY: it stands in for TabPFN, which needs weights that are
not available offline; the real run uses ``--classifier tabpfn``."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from ncpfold import clinical_baseline as cbl
from ncpfold.folds import file_md5, held_out_record, validation_pseudo_folds
from tests.test_secondary_common import fake_pairs

N_FOLDS = 5


@pytest.fixture
def sk_test(monkeypatch):
    from sklearn.ensemble import RandomForestClassifier

    from neurocausalpfn.prior import giles_replica as gr
    monkeypatch.setattr(gr, "CLASSIFIERS", {})
    gr.register_classifier("sk_test", lambda: RandomForestClassifier(
        n_estimators=40, min_samples_leaf=3, random_state=0))
    return "sk_test"


def _inputs(root, n_test=150, n_val=100, n_kch=60, a5=True, seed=0):
    """Tested UCLH maps in 5 folds; validation maps (fold -1, rank 1; a few
    BIDS-named) and KCH maps (fold -1, rank 0) on every fold's training side."""
    rng = np.random.default_rng(seed)
    names = ([f"lesion{i:04d}.nii.gz" for i in range(n_test)]
             + [f"lesion{n_test + i:04d}_b.nii.gz" if i % 10 else f"sub-v{i:03d}.nii.gz"
                for i in range(n_val)]
             + [f"sub-k{i:03d}.nii.gz" for i in range(n_kch)])
    order = np.argsort(names, kind="stable")          # the listing is sorted
    names = [names[i] for i in order]
    kind = np.array((["test"] * n_test + ["val"] * n_val + ["kch"] * n_kch))[order]
    n = len(names)
    data_dir = os.path.join(root, "data")
    for sub in ("disconnectomes", "lesions"):
        os.makedirs(os.path.join(data_dir, sub))
        for nm in names:
            open(os.path.join(data_dir, sub, nm), "w").close()
    rows, t = [], 0
    for nm, kd in zip(names, kind):
        if kd == "test":
            rows.append((nm, f"P{t}", 0, t % N_FOLDS)); t += 1
        elif kd == "val":
            rows.append((nm, f"Q{nm}", 1, -1))
        else:
            rows.append((nm, f"K{nm}", 0, -1))
    # the all-site fold table (KCH at fold -1, rank 0) the encoder trained with,
    # and Phase 1's table, without the KCH rows, whose fold -1 rows are the
    # validation images
    ft = os.path.join(root, "fold_table_allsite.csv")
    pd.DataFrame(rows, columns=["filename", "group", "rank", "fold"]).to_csv(ft, index=False)
    vt = os.path.join(root, "fold_table.csv")
    pd.DataFrame([r for r in rows if not r[1].startswith("K")],
                 columns=["filename", "group", "rank", "fold"]).to_csv(vt, index=False)
    fold_of = {r[0]: r[3] for r in rows}
    w1 = rng.random(n) < 0.6
    w0 = (rng.random(n) < 0.6) | ~w1
    y = np.where(w1 & w0, 0.5, np.where(w1, 1.0, 0.0))
    labels = pd.DataFrame({"filename": names, "vol": rng.integers(50, 500, n),
                           "centroid_x": rng.uniform(0, 20, n), "centroid_y": rng.uniform(0, 22, n),
                           "centroid_z": rng.uniform(0, 20, n),
                           "hearing_W1": w1.astype(int), "hearing_W0": w0.astype(int)})
    Z = np.stack([y + 0.1 * rng.normal(size=n), rng.normal(size=n)], axis=1).astype(np.float32)
    rep = os.path.join(root, "rep")
    os.makedirs(rep)
    for k in range(N_FOLDS):
        te = np.array([i for i, nm in enumerate(names) if fold_of[nm] == k])
        tr = np.array([i for i, nm in enumerate(names) if fold_of[nm] != k])
        np.savez(os.path.join(rep, f"fold{k}.npz"), Ztr=Z[tr], Zte=Z[te], tr_idx=tr, te_idx=te,
                 fold=k)
    from ncpfold.folds import load_fold_table
    pf = validation_pseudo_folds(names, N_FOLDS, validation_table=load_fold_table(vt))
    meta = {"eid": "V1", "label": "V1", "seed": 0, "task": "disconnectome", "n_folds": N_FOLDS,
            "budget": "published", "fold_source": "table", "fold_table_md5": file_md5(ft)}
    if a5:
        rec = held_out_record(names, list(np.flatnonzero(pf == N_FOLDS - 1)), N_FOLDS - 1,
                              n_validation=int((pf >= 0).sum()))
        meta["training"] = {"held_out": {k: v for k, v in rec.items() if k != "files"}}
    with open(os.path.join(rep, "meta.json"), "w") as f:
        json.dump(meta, f)
    clin_rows = []
    for i, nm in enumerate(names):
        nihss = "NA" if i % 9 == 0 else str(rng.integers(0, 25))
        age = "" if i % 4 == 0 else str(40 + i % 50)
        sex = "" if i % 6 == 0 else ("M" if i % 2 else "F")
        clin_rows.append({"filename": nm, "NIHSS": nihss, "age": age, "sex": sex})
    clin = os.path.join(root, "clinical.csv")
    pd.DataFrame(clin_rows).to_csv(clin, index=False)
    return data_dir, rep, (ft, vt), names, kind, labels, clin, pf


def _patch(monkeypatch, labels):
    monkeypatch.setattr(cbl.gr, "load_atlas_pairs", lambda atlas_dir, modality: fake_pairs())
    monkeypatch.setattr(cbl, "cached_labels", lambda *a, **k: labels)


def test_scored_on_validation_images_only(tmp_path, monkeypatch, sk_test):
    data_dir, rep, (ft, vt), names, kind, labels, clin, pf = _inputs(str(tmp_path))
    _patch(monkeypatch, labels)
    seen = []
    real = cbl.cb.evaluate_clinical_baseline

    def spy(Z, clinical, labels_df, pairs, scenario, folds, **kw):
        seen.extend(folds)
        return real(Z, clinical, labels_df, pairs, scenario, folds, **kw)

    monkeypatch.setattr(cbl.cb, "evaluate_clinical_baseline", spy)
    res, tri, _ = cbl.run(rep, data_dir, "unused", clin, str(tmp_path / "out"), deficits=[1],
                          classifier=sk_test, register=False, allow_missing=True, fold_table_csv=ft,
                          score_on="validation", validation_table_csv=vt, n_validation=100)
    test_idx = set(np.flatnonzero(kind == "test").tolist())
    val_idx = np.flatnonzero(kind == "val")
    assert len(seen) == 2 * N_FOLDS
    for k, (tr, te) in enumerate(seen[:N_FOLDS]):
        assert set(te.tolist()) == set(np.flatnonzero(pf == k).tolist())
        assert not set(te.tolist()) & test_idx                # no tested patient is scored
        fold_k = set(np.load(os.path.join(rep, f"fold{k}.npz"))["te_idx"].tolist())
        assert not set(tr.tolist()) & fold_k                  # fold k's test images on neither side
        assert not set(tr.tolist()) & set(te.tolist())
    assert sorted(i for _, te in seen[:N_FOLDS] for i in te) == sorted(val_idx.tolist())
    enrolled = ((labels["hearing_W0"] == 1) | (labels["hearing_W1"] == 1)).to_numpy()
    assert (tri["n_enrolled"] == int(enrolled[val_idx].sum())).all()
    kch_val = [i for i in val_idx if names[i].startswith("sub-")]
    assert (tri["n_enrolled_KCH"] == int(enrolled[kch_val].sum())).all()
    assert (tri["n_enrolled_UCLH"] + tri["n_enrolled_KCH"] == tri["n_enrolled"]).all()
    assert (tri["train_n_kept_per_fold_KCH"] > 0).all()        # KCH maps train in every fold
    assert tri["representation"].str.endswith("table-validation").all()
    out = tmp_path / "out" / "secondary" / "clinical_baseline" / "V1" / "V1" / "seed0" / "table-validation"
    assert os.path.isfile(out / "clinical_trials.csv")


def test_validation_needs_the_a5_record(tmp_path, monkeypatch, sk_test):
    data_dir, rep, (ft, vt), names, kind, labels, clin, pf = _inputs(str(tmp_path), a5=False)
    _patch(monkeypatch, labels)
    with pytest.raises(SystemExit, match="A5"):
        cbl.run(rep, data_dir, "unused", clin, str(tmp_path / "out"), deficits=[1],
                classifier=sk_test, register=False, allow_missing=True, fold_table_csv=ft,
                score_on="validation", validation_table_csv=vt, n_validation=100)


def test_validation_count_is_checked(tmp_path, monkeypatch, sk_test):
    data_dir, rep, (ft, vt), names, kind, labels, clin, pf = _inputs(str(tmp_path))
    _patch(monkeypatch, labels)
    with pytest.raises(SystemExit, match="expected 1291"):
        cbl.run(rep, data_dir, "unused", clin, str(tmp_path / "out"), deficits=[1],
                classifier=sk_test, register=False, allow_missing=True, fold_table_csv=ft,
                score_on="validation", validation_table_csv=vt)


def test_validation_needs_its_table(tmp_path, monkeypatch, sk_test):
    data_dir, rep, (ft, vt), names, kind, labels, clin, pf = _inputs(str(tmp_path))
    with pytest.raises(SystemExit, match="validation-table"):
        cbl.run(rep, data_dir, "unused", clin, str(tmp_path / "out"), deficits=[1],
                classifier=sk_test, register=False, score_on="validation")


def test_site_counts_on_the_test_folds(tmp_path, monkeypatch, sk_test):
    data_dir, rep, (ft, vt), names, kind, labels, clin, pf = _inputs(str(tmp_path))
    _patch(monkeypatch, labels)
    res, tri, _ = cbl.run(rep, data_dir, "unused", clin, str(tmp_path / "out"), deficits=[1],
                          classifier=sk_test, register=False, allow_missing=True,
                          fold_table_csv=ft)
    for c in ("n_enrolled", "n_kept", "n_kept_missing_age", "n_kept_missing_sex"):
        assert (tri[f"{c}_UCLH"] + tri[f"{c}_KCH"] == tri[c]).all()
    assert (tri["n_enrolled_KCH"] == 0).all()        # only UCLH maps are tested


def test_site_of():
    assert cbl.site_of("data/x/sub-0123_ses-1.nii.gz") == "KCH"
    assert cbl.site_of("lesion0001.nii.gz") == "UCLH"
