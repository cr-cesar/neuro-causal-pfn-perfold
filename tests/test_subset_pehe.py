"""Per-image predictions and the subset read (addition 2 of the clinical
baseline's NIHSS link, 21 Dec 2026): ``score --save-predictions`` writes one
row per scored image, and ``subset_pehe`` recomputes the per-trial PEHE on a
subset, paired with the full set. Synthetic names and values only.

``sk_test`` (from test_score_validation) is a TEST-ONLY sklearn stand-in for
TabPFN, whose weights are not available offline."""
import numpy as np
import pandas as pd
import pytest

from ncpfold import score, subset_pehe
from tests.test_clinical_validation_sites import _inputs
from tests.test_score_validation import _patch, sk_test  # noqa: F401  (fixture)


def _score(inputs, out, save):
    data_dir, rep, (ft, vt) = inputs[:3]
    score.score_reps([rep], data_dir, "unused", str(out), deficits=[1], dr=True,
                     fold_table_csv=ft, score_on="validation", validation_table_csv=vt,
                     n_validation=100, save_predictions=save)
    return out / "replica" / "V1" / "V1" / "seed0" / "primary-validation"


def _run(tmp_path, monkeypatch, sk_test, save):
    inputs = _inputs(str(tmp_path))
    _patch(monkeypatch, inputs[5], sk_test, [])
    return _score(inputs, tmp_path / "out", save), inputs[3]


def test_predictions_written_and_results_unchanged(tmp_path, monkeypatch, sk_test):
    inputs = _inputs(str(tmp_path))
    _patch(monkeypatch, inputs[5], sk_test, [])
    d_save = _score(inputs, tmp_path / "out_save", True)
    d_plain = _score(inputs, tmp_path / "out_plain", False)
    pd.testing.assert_frame_equal(pd.read_csv(d_save / "replica_results.csv"),
                                  pd.read_csv(d_plain / "replica_results.csv"))
    assert not (d_plain / "replica_predictions.csv.gz").exists()
    P = pd.read_csv(d_save / "replica_predictions.csv.gz")
    res = pd.read_csv(d_save / "replica_results.csv")
    assert len(P) == int(res["n_test"].sum())
    assert {"one", "dr"} <= set(P["learner"])


def test_full_subset_reproduces_the_stored_scoring(tmp_path, monkeypatch, sk_test):
    d, names = _run(tmp_path, monkeypatch, sk_test, True)
    P = pd.read_csv(d / "replica_predictions.csv.gz")
    res = pd.read_csv(d / "replica_results.csv")
    tri = subset_pehe.subset_trials({"receptor": P}, set(P["filename"]))
    for _, r in tri.iterrows():
        cell = res[(res.deficit == r.deficit) & (res.classifier == r.classifier)
                   & (res.learner == r.learner)]
        assert r.pehe_paper_full == pytest.approx(cell["pehe_paper"].mean(), abs=1e-12)
        assert r.pehe_paper_subset == pytest.approx(r.pehe_paper_full, abs=1e-12)
        assert r.n_subset == r.n_full and r.folds_subset == r.folds_full


def test_subset_scores_only_the_listed_images(tmp_path, monkeypatch, sk_test):
    d, _ = _run(tmp_path, monkeypatch, sk_test, True)
    P = pd.read_csv(d / "replica_predictions.csv.gz")
    one_fold = set(P.loc[P["fold"] == 0, "filename"])
    keep = set(P["filename"]) - one_fold                   # drop every image of fold 0
    keep = set(sorted(keep)[::2])                          # and half of the others
    tri = subset_pehe.subset_trials({"receptor": P}, keep)
    from neurocausalpfn.prior import giles_replica as gr
    for _, r in tri.iterrows():
        cells = P[(P.deficit == r.deficit) & (P.classifier == r.classifier)
                  & (P.learner == r.learner) & P.filename.isin(keep)]
        assert r.n_subset == len(cells) and 0 not in set(cells["fold"])
        want = np.mean([gr.score_predictions(c.p1.to_numpy(), c.p0.to_numpy(),
                                             c.y_true.to_numpy())["pehe_paper"]
                        for _, c in cells.groupby("fold")])
        assert r.pehe_paper_subset == pytest.approx(want, abs=1e-12)
        assert r.folds_subset == cells["fold"].nunique() < r.folds_full


def test_cli_writes_trials_and_paired(tmp_path, monkeypatch, sk_test):
    d, _ = _run(tmp_path, monkeypatch, sk_test, True)
    p = str(d / "replica_predictions.csv.gz")
    P = pd.read_csv(p)
    sub = tmp_path / "keep.txt"
    sub.write_text("\n".join(sorted(set(P["filename"]))[::2]) + "\n")
    out = tmp_path / "res" / "V1_d08.csv"
    out.parent.mkdir()
    subset_pehe.main(["--receptor", p, "--genetics", p, "--subset", str(sub),
                      "--label", "d08", "--out", str(out)])
    tri = pd.read_csv(out)
    assert set(tri["split"]) == {"receptor", "genetics"} and set(tri["subset"]) == {"d08"}
    pr = pd.read_csv(tmp_path / "res" / "V1_d08_paired.csv")
    assert {"trials", "split_mean"} <= set(pr["over"])


def test_cli_passes_save_predictions(monkeypatch):
    got = {}
    monkeypatch.setattr(score, "score_reps", lambda *a, **k: got.update(k))
    score.main(["--reps", "r", "--data-dir", "d", "--atlas-dir", "a", "--save-predictions"])
    assert got["save_predictions"] is True
    score.main(["--reps", "r", "--data-dir", "d", "--atlas-dir", "a"])
    assert got["save_predictions"] is False


def test_refuses_without_the_core_option(tmp_path, monkeypatch):
    monkeypatch.setattr(score.gr, "evaluate_representation", lambda Z, labels, pairs, scenario: None)
    with pytest.raises(SystemExit, match="collect_preds"):
        score.score_reps(["r"], "d", "a", str(tmp_path), save_predictions=True)
