"""Synthetic inputs shared by the tests of the secondary analyses (11 Dec):
an image folder of empty files (only their names are listed), a per-fold
representation whose latents carry the true effect, a label table for one
network and a fake atlas pair. Nothing here is real data."""
import json
import os

import numpy as np
import pandas as pd

from ncpfold.folds import all_folds


def make_inputs(root, n=200, n_folds=5, seed=0):
    rng = np.random.default_rng(seed)
    data_dir = os.path.join(root, "data")
    dis = os.path.join(data_dir, "disconnectomes"); les = os.path.join(data_dir, "lesions")
    os.makedirs(dis); os.makedirs(les)
    names = [f"lesion{i:04d}_{40 + i % 50}_{'M' if i % 2 else 'F'}.nii.gz" for i in range(n)]
    for nm in names:
        open(os.path.join(dis, nm), "w").close(); open(os.path.join(les, nm), "w").close()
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
    for k, (tr, te) in enumerate(all_folds(n, n_folds)):
        np.savez(os.path.join(rep, f"fold{k}.npz"), Ztr=Z[tr], Zte=Z[te], tr_idx=tr, te_idx=te)
    with open(os.path.join(rep, "meta.json"), "w") as f:
        json.dump({"eid": "V1", "label": "V1", "seed": 0, "task": "disconnectome",
                   "n_folds": n_folds, "budget": "published"}, f)
    return data_dir, rep, names, labels, y


def fake_pairs():
    from neurocausalpfn.prior import giles_replica as gr
    m = [np.zeros((2, 2, 2), int), np.zeros((2, 2, 2), int)]
    return {1: gr.RoiPair(m, [10, 5], ["1", "0"], ([5.0, 14.0], [5.0, 14.0], [5.0, 14.0]))}
