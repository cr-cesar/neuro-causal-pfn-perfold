"""Per-fold smokes of the Phase 1b add-on runs (V2, V3, V3b, V4, V5, V5s3,
V10, V11a, V11b) on the tiny synthetic cohort (CPU), with amendment A5 on
(the default for every Phase 1b run): each run trains on its fold's
training side less exactly the validation scorer's pseudo-fold k, records
those images in its checkpoint, and encodes every image.

V3, V3b, V4, V5, V5s3 and V10 run with the settings César approved on
11 Dec 2026, as the registry holds them (neuro-causal-pfn #111). Only V11's
groups file is still open (drawn later); the smokes give V11 test networks
through ``find_run``."""
import copy
import csv
import json
import os

import numpy as np
import pytest

pytest.importorskip("torch")
nib = pytest.importorskip("nibabel")

import ncpfold.perfold as perfold
from ncpfold.catalogue import PHASE1B_EIDS, STUDY_EIDS, find_run
from ncpfold.folds import all_folds, load_fold_table
from tests.conftest import N_IMAGES, SHAPE, SMOKE_OVERRIDES
from tests.test_a5_holdout import _rows, _write
from tests.test_a5_scored_set import _allsite, _scored

NEW = ["V2", "V3", "V3b", "V4", "V5", "V5s3", "V10", "V11a", "V11b"]
TEST_SETTINGS = {
    "V11a": {"train_networks": {"receptor": [1, 2], "genetics": [3]}},
    "V11b": {"train_networks": {"receptor": [3, 4], "genetics": [1]}},
}


@pytest.fixture
def filled(monkeypatch):
    """find_run with V11's networks given (its groups file is not drawn)."""
    def _find(eid, run=None, label=None):
        spec = find_run(eid, run=run, label=label)
        spec = copy.deepcopy(spec)
        spec.meta["settings"] = dict(spec.meta.get("settings", {}), **TEST_SETTINGS.get(eid, {}))
        return spec
    monkeypatch.setattr(perfold, "find_run", _find)


def _labels(path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "nihss", "age", "site"])
        for i in range(N_IMAGES):
            w.writerow([f"{i:04d}", "" if i == 3 else [1, 3, 4, 6, 8, 12][i % 6], 50 + i, i % 2])
    return str(path)


def _atlas(root):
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


def _setup(tiny_data, tmp_path):
    names = sorted(os.listdir(os.path.join(tiny_data, "disconnectomes")))
    p1 = _rows(names[:8], 3)
    table_csv = _write(_allsite(p1, names[8:]), tmp_path / "fold_table_allsite.csv")
    scored = _scored(p1, 3)
    table = load_fold_table(table_csv)
    folds = all_folds(len(names), 3, names=names, fold_table=table)
    fold = None
    for k, (tr, _) in enumerate(folds):          # a fold with no training batch of one (batch norm)
        n = len(tr) - len(scored[k])
        if scored[k] and (n - int(0.1 * n)) % 4 != 1:
            fold = k
            break
    if fold is None:
        pytest.skip("no fold with a usable batch layout in this synthetic table")
    return names, table_csv, scored, fold


def test_new_runs_are_phase1b_runs():
    assert set(NEW) <= set(PHASE1B_EIDS) and not set(NEW) & set(STUDY_EIDS)
    assert {find_run(e).kind for e in NEW} == {"addon"}


@pytest.mark.parametrize("eid", NEW)
def test_addon_run_holds_out_exactly_the_scored_set(eid, filled, tiny_data, tmp_path):
    names, table_csv, scored, k = _setup(tiny_data, tmp_path)
    options = {}
    if eid not in ("V2", "V11a", "V11b"):
        options["label_csv"] = _labels(tmp_path / "labels.csv")
    if eid.startswith("V11"):
        options["atlas_dir"] = _atlas(str(tmp_path / "atlas"))
    out = str(tmp_path / "out")
    npz = perfold.run_fold(eid, None, None, seed=0, fold=k, data_dir=tiny_data, out_root=out,
                           n_folds=3, overrides=dict(SMOKE_OVERRIDES, epochs=2), device="cpu",
                           fold_table_csv=table_csv, options=options)
    # amendment A5: the encoder's training folder lacks exactly pseudo-fold k ...
    linked = set(os.listdir(os.path.join(out, "folds_table_a5", f"fold{k}", "disconnectomes")))
    tr = all_folds(len(names), 3, names=names, fold_table=load_fold_table(table_csv))[k][0]
    assert linked == {names[i] for i in tr} - scored[k]
    # ... and the checkpoint records them, next to its commit and epochs
    import torch
    ck = torch.load(os.path.join(out, eid, eid, "seed0", f"fold{k}", "addon.pt"),
                    map_location="cpu", weights_only=False)
    prov = ck["provenance"]
    assert set(prov["held_out"]["files"]) == scored[k] and prov["held_out"]["n"] == len(scored[k])
    assert prov["epochs_planned"] == 2 and "git_commit" in prov
    meta = json.load(open(os.path.join(os.path.dirname(npz), "meta.json")))
    enc = meta["training"]["encoders"][0]
    assert enc["held_out_in_checkpoint"] == len(scored[k]) and enc["export_path_trained"]
    # the checkpoint rule (11 Dec 2026): a 10 % inner split of exactly the
    # encoder's training folder, the held-out list checked, the lowest inner loss kept
    rule = enc["checkpoint_rule"]
    split = rule["inner_split"]
    assert split["held_out_checked"] is True and split["seed"] == 0
    assert split["n_train"] + split["n_inner"] == len(linked) and split["n_inner"] >= 1
    assert len(rule["inner_losses"]) == 2
    assert rule["best_epoch"] == int(np.argmin(rule["inner_losses"])) + 1 == ck["epoch"] + 1
    z = np.load(npz)
    assert z["Ztr"].shape[1] == 50 and np.isfinite(z["Ztr"]).all() and np.isfinite(z["Zte"]).all()
    if eid == "V4":                                  # the overlap, beside the latents
        ov = np.load(os.path.join(out, eid, eid, "seed0", "folds_overlap", f"fold{k}.npz"))
        assert ov["Ztr"].shape[1] == 1
    if eid in ("V3", "V3b", "V4", "V5", "V5s3", "V11a", "V11b"):
        tw = meta["training"]["term_weights"]
        assert tw["term_weight"] * tw["term_init"] == pytest.approx(tw["rec_init"], rel=1e-6)


def test_open_settings_stop_the_run(tiny_data, tmp_path, monkeypatch):
    """A setting still open stops the run: V11a without its drawn groups
    file refuses to start (pointed at a file that does not exist, so the
    test holds after the real groups are drawn)."""
    from neurocausalpfn.phase1b.addons import OpenChoiceError

    def _find(eid, run=None, label=None):
        spec = copy.deepcopy(find_run(eid, run=run, label=label))
        spec.meta["settings"] = dict(spec.meta.get("settings", {}),
                                     groups_file=str(tmp_path / "no_groups.json"))
        return spec

    monkeypatch.setattr(perfold, "find_run", _find)
    _, table_csv, _, k = _setup(tiny_data, tmp_path)
    with pytest.raises(OpenChoiceError):
        perfold.run_fold("V11a", None, None, seed=0, fold=k, data_dir=tiny_data,
                         out_root=str(tmp_path / "o"), n_folds=3, overrides=SMOKE_OVERRIDES,
                         device="cpu", fold_table_csv=table_csv,
                         options={"atlas_dir": _atlas(str(tmp_path / "atlas"))})


def test_v11_reads_the_drawn_groups(tiny_data, tmp_path):
    """V11a/V11b as registered (no test values): they refuse until the groups
    are drawn, then train on the drawn group and record the groups file."""
    from neurocausalpfn.phase1b import v11_groups as vg
    from neurocausalpfn.phase1b.addons import OpenChoiceError

    _, table_csv, _, k = _setup(tiny_data, tmp_path)
    atlas = _atlas(str(tmp_path / "atlas"))
    groups_file = str(tmp_path / "v11_groups.json")
    opts = {"atlas_dir": atlas, "v11_groups": groups_file}
    with pytest.raises(OpenChoiceError):
        perfold.run_fold("V11a", None, None, seed=0, fold=k, data_dir=tiny_data,
                         out_root=str(tmp_path / "o0"), n_folds=3, overrides=SMOKE_OVERRIDES,
                         device="cpu", fold_table_csv=table_csv, options=opts)
    table = str(tmp_path / "table.csv")
    md5 = vg.write_overlap_table(atlas, table)
    g = vg.draw_groups(table, md5)
    vg.write_groups(g, groups_file)
    out = str(tmp_path / "o1")
    npz = perfold.run_fold("V11b", None, None, seed=0, fold=k, data_dir=tiny_data, out_root=out,
                           n_folds=3, overrides=SMOKE_OVERRIDES, device="cpu",
                           fold_table_csv=table_csv, options=opts)
    meta = json.load(open(os.path.join(os.path.dirname(npz), "meta.json")))
    labels = meta["training"]["element"]["labels"]
    assert labels["groups"]["md5"] == vg.md5_file(groups_file)
    assert labels["groups"]["train_networks"] == g["train_networks"]["V11b"]
    assert {(h.split(":")[0], int(h.split(":")[1])) for h in labels["halves"]} == \
        {(s, n) for s in vg.SPLITS for n in g["train_networks"]["V11b"][s]}


def test_v11_groups_option_is_for_v11_only(tiny_data, tmp_path):
    _, table_csv, _, k = _setup(tiny_data, tmp_path)
    with pytest.raises(ValueError, match="V11a/V11b only"):
        perfold.run_fold("V2", None, None, seed=0, fold=k, data_dir=tiny_data,
                         out_root=str(tmp_path / "o"), n_folds=3, overrides=SMOKE_OVERRIDES,
                         device="cpu", fold_table_csv=table_csv,
                         options={"v11_groups": str(tmp_path / "g.json")})


def test_v11_default_groups_file_is_the_joint_draw(tiny_data, tmp_path):
    """Without --v11-groups, V11a reads the registry's groups file, which the
    main package now ships (the joint draw of 22 Dec 2026), and records it."""
    from neurocausalpfn.experiments.registry import V11_GROUPS_FILE
    from neurocausalpfn.phase1b import v11_groups as vg

    path = vg.resolve_groups_file(V11_GROUPS_FILE)
    g = vg.load_groups(path)
    assert g["draw"] == "joint" and g["groups"]["A"]["receptor"] == g["groups"]["A"]["genetics"]
    _, table_csv, _, k = _setup(tiny_data, tmp_path)
    npz = perfold.run_fold("V11a", None, None, seed=0, fold=k, data_dir=tiny_data,
                           out_root=str(tmp_path / "o"), n_folds=3, overrides=SMOKE_OVERRIDES,
                           device="cpu", fold_table_csv=table_csv,
                           options={"atlas_dir": _atlas(str(tmp_path / "atlas"))})
    labels = json.load(open(os.path.join(os.path.dirname(npz), "meta.json")))["training"]["element"]["labels"]
    assert labels["groups"]["md5"] == vg.md5_file(path)
    assert labels["groups"]["train_networks"] == g["train_networks"]["V11a"]
