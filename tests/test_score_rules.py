"""Paper A's construct-shift check and deficit x rule analysis in the scorer (28 Dec 2026): ``--voxel-cut``,
``--half-cut``, ``--graded-map``, ``--rule`` and ``--labels-only``. Synthetic names and values only; nothing here is
real data. ``sk_test`` (a small sklearn forest) stands in for TabPFN, as in test_score_validation.

The byte-identity test loads ``ncpfold/score.py`` as it was on main before this change (BASE) from git and checks that,
with no new option, every file a validation read and a test read write is the same, byte for byte. It skips if git or
that commit is not available."""
import json
import os
import subprocess
import sys
import types

import numpy as np
import pandas as pd
import pytest

from ncpfold import score
from tests.test_clinical_validation_sites import _inputs
from tests.test_score_validation import _patch, sk_test  # noqa: F401  (fixture)

BASE = "08b4209"                       # main before this change
REAL_EVAL = score.gr.evaluate_representation
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _base_score():
    try:
        src = subprocess.run(["git", "-C", REPO, "show", f"{BASE}:ncpfold/score.py"], check=True,
                             capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"git or commit {BASE} not available")
    mod = types.ModuleType("ncpfold.score_base")
    mod.__package__ = "ncpfold"
    sys.modules[mod.__name__] = mod
    exec(compile(src, "score_base.py", "exec"), mod.__dict__)
    return mod


def _files(root):
    out = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            out[os.path.relpath(p, root)] = open(p, "rb").read()
    return out


def _with_cov(labels):
    rng = np.random.default_rng(3)
    lab = labels.copy()
    lab["hearing_cov_W1"] = np.where(lab["hearing_W1"] == 1, rng.uniform(0.05, 0.2, len(lab)), rng.uniform(0, 0.05, len(lab)))
    lab["hearing_cov_W0"] = np.where(lab["hearing_W0"] == 1, rng.uniform(0.05, 0.2, len(lab)), rng.uniform(0, 0.05, len(lab)))
    return lab


def test_default_reads_are_byte_identical_to_main(tmp_path, monkeypatch, sk_test):  # noqa: F811
    base = _base_score()
    data_dir, rep, (ft, vt), names, kind, labels, clin, pf = _inputs(str(tmp_path))
    seen = []
    _patch(monkeypatch, labels, sk_test, seen)
    monkeypatch.setattr(base, "cached_labels", lambda *a, **k: labels)
    for kw in ({"score_on": "validation", "validation_table_csv": vt, "n_validation": 100, "dr": True},
               {"score_on": "test"}):
        outs = []
        for mod, tag in ((base, "old"), (score, "new")):
            out = tmp_path / f"{tag}_{kw['score_on']}"
            rows = mod.score_reps([rep], data_dir, "unused", str(out), deficits=[1], fold_table_csv=ft, **kw)
            outs.append((rows, _files(str(out))))
        (r_old, f_old), (r_new, f_new) = outs
        assert repr(r_old) == repr(r_new)
        assert sorted(f_old) == sorted(f_new) and f_old == f_new


def _run(root, monkeypatch, sk_test, cov=False, **kw):  # noqa: F811
    """One validation read on fresh synthetic inputs under ``root``; returns rows, output root and the options
    each ``cached_labels`` call received (None for the default call)."""
    data_dir, rep, (ft, vt), names, kind, lab0, clin, pf = _inputs(str(root))
    labels = _with_cov(lab0) if cov else lab0
    seen, calls = [], []
    monkeypatch.setattr(score.gr, "evaluate_representation", REAL_EVAL)   # one wrapper per run, not nested
    _patch(monkeypatch, labels, sk_test, seen)
    monkeypatch.setattr(score, "cached_labels", lambda *a, **k: (calls.append(a[5] if len(a) > 5 else None),
                                                                 labels)[1])
    out = root / "out"
    rows = score.score_reps([rep], data_dir, "unused", str(out), deficits=[1], fold_table_csv=ft,
                            score_on="validation", validation_table_csv=vt, n_validation=100, **kw)
    return rows, out, calls


def test_rule_read_tags_and_keeps_the_trials(tmp_path, monkeypatch, sk_test):  # noqa: F811
    rows0, out0, _ = _run(tmp_path / "a", monkeypatch, sk_test)
    res0 = pd.read_csv(out0 / "replica" / "V1" / "V1" / "seed0" / "primary-validation" / "replica_results.csv")
    rows, out, calls = _run(tmp_path / "b", monkeypatch, sk_test, rule="volume_graded")
    seed_dir = out / "replica" / "V1" / "V1" / "seed0"
    assert calls == [None]                                       # the rank rules read the default labels
    assert rows[0]["protocol"] == "table-validation+volume_graded"
    assert rows[0]["rule"] == "volume_graded" and rows[0]["voxel_cut"] == 0.5 and rows[0]["half_cut"] == 0.05
    res = pd.read_csv(seed_dir / "primary+volume_graded-validation" / "replica_results.csv")
    assert (res["rule"] == "volume_graded").all()
    assert list(res["n_train"]) == list(res0["n_train"]) and list(res["n_test"]) == list(res0["n_test"])
    assert not np.allclose(res["pehe_paper"], res0["pehe_paper"])
    log = json.load(open(seed_dir / "primary+volume_graded-validation" / "images_scored.json"))
    assert log["rule"] == "volume_graded"
    assert "rule" not in rows0[0]                                # the default read carries nothing new


@pytest.mark.parametrize("kw, options, tag", [
    ({"half_cut": 0.025}, {"roi_thresh": 0.025}, "+hc0.025"),
    ({"half_cut": 0.10}, {"roi_thresh": 0.10}, "+hc0.1"),
    ({"voxel_cut": 0.3}, {"disco_thresh": 0.3}, "+vc0.3"),
    ({"voxel_cut": 0.7}, {"disco_thresh": 0.7}, "+vc0.7"),
    ({"graded_map": True}, {"graded_map": True}, "+gmap"),
    ({"rule": "coverage_s2"}, {"coverage": True}, "+coverage_s2"),
    ({"rule": "coverage_s4", "half_cut": 0.10}, {"roi_thresh": 0.10, "coverage": True}, "+hc0.1+coverage_s4"),
    ({"voxel_cut": 0.5, "half_cut": 0.05}, None, ""),            # the defaults, given explicitly
])
def test_construct_options_reach_the_labels_and_the_tags(tmp_path, monkeypatch, sk_test, kw, options, tag):  # noqa: F811
    rows, out, calls = _run(tmp_path, monkeypatch, sk_test, cov=True, **kw)
    assert calls == [options]
    assert rows[0]["protocol"] == "table-validation" + tag
    assert (out / "replica" / "V1" / "V1" / "seed0" / f"primary{tag}-validation" / "replica_results.csv").is_file()
    if not tag:
        assert "rule" not in rows[0] and "voxel_cut" not in rows[0]


def test_rule_refusals(tmp_path, monkeypatch, sk_test):  # noqa: F811
    with pytest.raises(SystemExit, match="ideal scenario"):
        _run(tmp_path / "a", monkeypatch, sk_test, rule="null", scenario_name="location_bias")
    with pytest.raises(SystemExit, match="unknown --rule"):
        _run(tmp_path / "b", monkeypatch, sk_test, rule="volume_sharp")


def test_construct_refuses_the_reference_reps(tmp_path):
    data_dir, rep, (ft, vt), *_ = _inputs(str(tmp_path))
    with pytest.raises(SystemExit, match="drop --with-volume"):
        score.score_reps([rep], data_dir, "unused", str(tmp_path / "o"), fold_table_csv=ft, with_volume=True,
                         half_cut=0.025)


def test_labels_only_prepares_and_stops(tmp_path, monkeypatch, sk_test):  # noqa: F811
    rows, out, calls = _run(tmp_path, monkeypatch, sk_test, half_cut=0.025, labels_only=True)
    assert rows == [] and calls == [{"roi_thresh": 0.025}]
    assert not (out / "replica").exists()


def test_cached_labels_names(tmp_path, monkeypatch):
    seen = []

    def _label(files, pairs, **kw):
        seen.append(kw)
        return pd.DataFrame({"filename": [os.path.basename(f) for f in files], "vol": 1})
    monkeypatch.setattr(score.gr, "label_images", _label)
    files = [f"/x/Full data/disconnectomes/m{i}.nii.gz" for i in range(3)]
    cache = str(tmp_path / "labels")
    score.cached_labels(files, None, "/x/Full data/disconnectomes", "receptor", cache)
    score.cached_labels(files, None, "/x/Full data/disconnectomes", "receptor", cache,
                        score.construct_options(0.3, 0.025, True, True))
    names = sorted(os.listdir(cache))
    assert len(names) == 2 and seen == [{}, {"disco_thresh": 0.3, "roi_thresh": 0.025, "graded_map": True,
                                             "coverage": True}]
    plain = [n for n in names if "_vc" not in n][0]
    assert plain.startswith("labels_receptor_disconnectomes_") and plain.count("_") == 3   # the old name
    assert [n for n in names if "_vc" in n][0].endswith("_vc0.3_hc0.025_gmap_cov.csv")
    score.cached_labels(files, None, "/x/Full data/disconnectomes", "receptor", cache)
    assert len(seen) == 2                                        # read back from the cache
