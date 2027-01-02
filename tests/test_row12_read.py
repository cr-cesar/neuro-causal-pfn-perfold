"""Row 12's reader (``ncpfold.row12_read``) on a synthetic tree laid out as the runner writes it. Nothing here is real
data."""
import os

import numpy as np
import pandas as pd
import pytest

from ncpfold import row12_read as rr

DEF = [f"d{i:02d}" for i in range(16)]
N_IMG = 20


def _write(runs, kind, copies, rule, name, split, err, preds=None):
    sub = "disconnectome-validation" if rule == "sharp" else "disconnectome+null-validation"
    d = os.path.join(runs, f"{kind}_c{copies}", rule, name, split, "replica", "E13a", "E13a", "seed0", sub)
    os.makedirs(d, exist_ok=True)
    clf, lrn = ("tabpfn", "one") if kind == "tab" else ("pfn", "in_context")
    rows = [dict(deficit=dn, fold=k, classifier=clf, learner=lrn, pehe_paper=err[i]) for i, dn in enumerate(DEF)
            for k in range(10)]
    pd.DataFrame(rows).to_csv(os.path.join(d, "replica_results.csv"), index=False)
    if preds is not None:
        preds.assign(classifier=clf, learner=lrn).to_csv(os.path.join(d, "replica_predictions.csv.gz"), index=False)


def _tree(runs, stage=2, gap1=0.02, gap8=0.01, drop=None):
    rng = np.random.default_rng(5)
    ref = []
    for rule in rr.RULES:
        for sp in rr.SPLITS:
            base = 0.25 + 0.01 * rng.random(16) if rule == "sharp" else 0.001 + 0.001 * rng.random(16)
            _write(runs, "tab", 8, rule, "tabpfn", sp, base)
            ref += [dict(rule=rule, estimator="tabpfn_s", split=sp, deficit=dn, pehe_paper=base[i]) for i, dn in enumerate(DEF)]
            if stage >= 2:
                _write(runs, "tab", 1, rule, "tabpfn", sp, base + 0.004)
            for prior in rr.PRIORS:
                for s in rr.SEEDS:
                    name = f"{prior}_s{s}"
                    e1 = base + 0.004 + gap1 + 0.001 * s
                    if drop != (rule, name, sp):
                        _write(runs, "net", 1, rule, name, sp, e1)
                    ref += [dict(rule=rule, estimator=name, split=sp, deficit=dn, pehe_paper=e1[i]) for i, dn in enumerate(DEF)]
                    if stage >= 2:
                        _write(runs, "net", 8, rule, name, sp, base + gap8 + 0.001 * s)
                        y = np.tile([0.0, 0.5, 1.0, 1.0], N_IMG // 4)
                        pr = pd.DataFrame([dict(deficit=dn, fold=i % 10, filename=f"img{i:03d}.nii.gz", y_true=y[i],
                                                tau_hat=(2 * y[i] - 1) + (0.1 if s % 2 else -0.1))
                                           for dn in DEF for i in range(N_IMG)])
                        _write(runs, "net", 2, rule, name, sp, base + 0.015, preds=pr)
    return pd.DataFrame(ref)


def test_reading_gives_the_planted_gaps(tmp_path, capsys):
    runs, out = str(tmp_path / "runs"), str(tmp_path / "out")
    refs = str(tmp_path / "refs.csv"); _tree(runs).to_csv(refs, index=False)
    rr.main(["--runs", runs, "--refs", refs, "--out", out])
    assert "checks passed: 52 runs complete" in capsys.readouterr().out
    c = pd.read_csv(os.path.join(out, "row12_contrasts.csv"), keep_default_na=False)
    e = pd.read_csv(os.path.join(out, "row12_errors.csv"), keep_default_na=False)
    g = c[(c.rule == "sharp") & (c.prior == "full")].set_index("contrast")
    assert g.loc["network minus tabpfn_s, 1 copy each", "difference"] == pytest.approx(0.0215, abs=1e-9)
    assert g.loc["network minus tabpfn_s, 8 copies each", "difference"] == pytest.approx(0.0115, abs=1e-9)
    assert g.loc["gap at 8 copies minus gap at 1 copy", "difference"] == pytest.approx(-0.0100, abs=1e-9)
    assert g.loc["network minus tabpfn_s, 8 copies each", "wording"] == "higher"
    assert g.loc["network: 8 copies minus 1", "wording"] == "lower"
    # the model-seed interval is centred on the same difference
    r = g.loc["network minus tabpfn_s, 1 copy each"]
    assert (float(r["lo_model_seeds"]) + float(r["hi_model_seeds"])) / 2 == pytest.approx(0.0215, abs=1e-9)
    # the four seeds' +0.1 and -0.1 cancel image by image: the averaged model has no error
    ens = e[(e.rule == "sharp") & (e.model == "network_full_4_seeds_averaged")]
    assert float(ens["error"].iloc[0]) == pytest.approx(0.0, abs=1e-12)
    t = c[(c.rule == "sharp") & (c.contrast == "tabpfn_s: 8 copies minus 1")]
    assert float(t["difference"].iloc[0]) == pytest.approx(-0.004, abs=1e-9)
    assert all("filename" not in x.columns for x in (c, e))


def test_stage_1_checks_and_reads_nothing(tmp_path, capsys):
    runs, out = str(tmp_path / "runs"), str(tmp_path / "out")
    refs = str(tmp_path / "refs.csv"); _tree(runs, stage=1).to_csv(refs, index=False)
    rr.main(["--runs", runs, "--refs", refs, "--out", out, "--stage", "1"])
    assert "checks passed: 18 runs complete" in capsys.readouterr().out and not os.path.exists(out)
    with pytest.raises(SystemExit):          # stage 2's runs are not there
        rr.main(["--runs", runs, "--refs", refs, "--out", out])
    assert "no result file" in capsys.readouterr().out and not os.path.exists(out)


@pytest.mark.parametrize("case", ["ref", "missing"])
def test_a_failed_check_stops_the_reading(tmp_path, capsys, case):
    runs, out = str(tmp_path / "runs"), str(tmp_path / "out")
    ref = _tree(runs, drop=("null", "nullweak_s2", "genetics") if case == "missing" else None)
    if case == "ref":
        ref.loc[(ref.estimator == "full_s1") & (ref.rule == "sharp") & (ref.deficit == "d03"), "pehe_paper"] += 0.001
    refs = str(tmp_path / "refs.csv"); ref.to_csv(refs, index=False)
    with pytest.raises(SystemExit) as x:
        rr.main(["--runs", runs, "--refs", refs, "--out", out])
    o = capsys.readouterr().out
    assert x.value.code == 1 and "checks failed" in o and not os.path.exists(out)
    assert ("differs from its stored value" if case == "ref" else "no result file") in o
