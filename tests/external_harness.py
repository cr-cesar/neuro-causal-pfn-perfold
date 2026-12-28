"""A synthetic external read (stand-in encoder, fake trials' labels) shared by
the tests of the external read's options of 28 Dec 2026; nothing here is
real data. Built as ``test_external.test_driver_end_to_end`` builds it."""
import csv
import json
import os

import numpy as np
import pandas as pd


def make_case(tmp_path, monkeypatch, n=160, n_folds=4, n_ext=70, eid="E13a", seed=2):
    """A training cohort with stored folds, a pool of external maps and the
    monkeypatches that let ``external.run`` work on them. Returns a dict with
    the paths, the names and the call log of the stand-in encoder."""
    from ncpfold import external as ext
    from ncpfold.folds import all_folds, file_md5, load_fold_table
    from neurocausalpfn.prior import giles_replica as gr
    from tests.test_secondary_common import fake_pairs

    rng = np.random.default_rng(seed)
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
    var = tmp_path / "out" / eid / eid / "seed0"
    rep = var / "folds"
    rep.mkdir(parents=True)
    sig = rng.normal(size=(n, 3)).astype(np.float32)
    for k, (tr, te) in enumerate(folds):
        np.savez(rep / f"fold{k}.npz", Ztr=sig[tr] + k, Zte=sig[te] + k, tr_idx=tr, te_idx=te, fold=k)
        (var / f"fold{k}").mkdir()
    json.dump({"eid": eid, "label": eid, "seed": 0, "task": "disconnectome", "channel": "disconnectome",
               "n_folds": n_folds, "fold_source": "table", "fold_table_md5": file_md5(str(table))},
              open(rep / "meta.json", "w"))
    srcs = []
    for j in range(n_ext):
        p = tmp_path / "extsrc" / f"m{j}.nii.gz"
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"")
        srcs.append(str(p))
    source = ["soop" if j % 3 else ("isles24" if j % 2 else "isles22") for j in range(n_ext)]
    ages = [float("nan") if j % 7 == 0 else 45.0 + j % 40 for j in range(n_ext)]
    pool = pd.DataFrame({"name": [f"x{source[j]}{j:04d}_NA_NA.nii.gz" for j in range(n_ext)],
                         "source": source, "case": list(range(n_ext)), "disco": srcs,
                         "scored": [0 if j == 0 else 1 for j in range(n_ext)], "age": ages,
                         "in_main": [int(j % 5 != 0) for j in range(n_ext)], "in_dups_in": 1})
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
    cx = rng.uniform(0, 20, n + n_ext)

    def fake_labels(files, pairs, modality, cache_dir, tag):
        base = [os.path.basename(f) for f in files]
        off = 0 if tag == "dev" else n
        idx = np.arange(off, off + len(base))
        return pd.DataFrame({"filename": base, "vol": 100, "centroid_x": cx[idx],
                             "centroid_y": 5.0, "centroid_z": 5.0,
                             "hearing_W1": w1[idx].astype(int), "hearing_W0": w0[idx].astype(int)})

    monkeypatch.setattr(ext, "labels_cached", fake_labels)
    monkeypatch.setattr(gr, "load_atlas_pairs", lambda atlas_dir, modality: fake_pairs())
    monkeypatch.setattr(ext, "_register_panel", lambda panel, dr: None)
    return {"rep": str(rep), "pool_tsv": str(pool_tsv), "pool": pool, "data": str(data),
            "table": str(table), "names": names, "calls": calls, "n": n, "n_folds": n_folds,
            "fake_labels": fake_labels}


def site_age_labels(path, names, n_uclh=4181, n_kch=2393):
    """A label file (id, site, age) for the training maps whose site counts
    are the rule's (``external.site_shares`` checks them): the listed maps get
    sites 1, 2 or 3 in turn, and filler rows complete the fixed counts."""
    from neurocausalpfn.phase1b.labels import image_id

    from ncpfold.external import MISSING_AGE

    rows, n1, n2 = [], 0, 0
    for i, nm in enumerate(names):
        s = (1.0, 2.0, 3.0)[i % 3]
        a = MISSING_AGE if s == 3.0 else 40.0 + i % 45
        rows.append((image_id(nm), s, a))
        n1 += s in (1.0, 3.0)
        n2 += s == 2.0
    for j in range(n_uclh - n1):
        rows.append((f"fillu{j:05d}", 1.0, 60.0))
    for j in range(n_kch - n2):
        rows.append((f"fillk{j:05d}", 2.0, 70.0))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "site", "age"])
        w.writerows(rows)
    return str(path)
