"""Flags-off regression check (Paper B estimators, 28 Dec 2026): the same scoring run with an OLD and a NEW
checkout of the two packages must write byte-identical files when none of the new flags is given.

    python qsub/check_flags_off.py --old CORE_SRC PERFOLD_ROOT --new CORE_SRC PERFOLD_ROOT [--work DIR]

Synthetic mode (no data): builds a synthetic cohort and representation once (the tests' helpers), then each
checkout scores it in its own process (PYTHONPATH = that checkout) under several flag-off configurations:
the default test read, --save-predictions with the DR-learner (a test-only random forest as classifier and
regressor, the legacy rule: every classifier with a registered regressor), the validation read and a
validation redraw with a training subset, and the external read (Paper A's settings with a test-only
classifier; logistic regression and ExtraTrees alone). Every output file is compared by md5 (gzip files by their
decompressed bytes: the gzip header carries a time stamp).

Real mode: ``--cli ARGS...`` runs ``python -m ncpfold.score ARGS --out-root <work>/<old|new>`` with each checkout
and compares the outputs the same way (used on Myriad NG with real latents; prints counts and md5 matches only).
Exit status 0 when every file matches.
"""
import argparse
import gzip
import hashlib
import json
import os
import pickle
import subprocess
import sys
import tempfile

CONFIGS = ("default", "preds_dr", "validation", "validation_redraw", "external_panel_dr", "external_lr_et")


def _child(work, which, cfg):
    """Runs inside one checkout's process."""
    import numpy as np  # noqa: F401
    from neurocausalpfn.prior import giles_replica as gr
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    from ncpfold import score
    with open(os.path.join(work, "inputs.pkl"), "rb") as f:
        inp = pickle.load(f)
    m = [np.zeros((2, 2, 2), int), np.zeros((2, 2, 2), int)]
    pairs = {1: gr.RoiPair(m, [10, 5], ["1", "0"], ([5.0, 14.0], [5.0, 14.0], [5.0, 14.0]))}
    score.gr.load_atlas_pairs = lambda atlas_dir, modality: pairs
    out = os.path.join(work, which, cfg)
    if cfg.startswith("external"):
        # the external read (31 Dec 2026): the inputs of tests/test_external_paperb.driver_inputs, built in one
        # folder shared by both checkouts, with the stand-in encoder and fake labels patched into this
        # checkout's ncpfold.external
        import importlib.util

        import pytest
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        spec = importlib.util.spec_from_file_location("_xpb", os.path.join(here, "tests", "test_external_paperb.py"))
        xpb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(xpb)
        from pathlib import Path

        from ncpfold import external as ext
        kw, _ = xpb.driver_inputs(Path(work) / "ext_in", pytest.MonkeyPatch())
        if cfg == "external_panel_dr":
            gr.register_classifier("sk_test", lambda: RandomForestClassifier(n_estimators=30, random_state=0))
            gr.register_regressor("sk_test", lambda: RandomForestRegressor(n_estimators=30, random_state=0))
            ext.run(out=out, panel=["sk_test"], only_panel=True, dr=True, **kw)
        else:
            ext.run(out=out, panel=[], only_panel=False, dr=False, **kw)
        return
    if cfg in ("default", "preds_dr"):
        score.cached_labels = lambda *a, **k: inp["labels"]
        kw = {}
        if cfg == "preds_dr":
            gr.register_classifier("sk_test", lambda: RandomForestClassifier(n_estimators=30, random_state=0))
            gr.register_regressor("sk_test", lambda: RandomForestRegressor(n_estimators=30, random_state=0))
            real = score.gr.evaluate_representation

            def _eval(*a, **k):
                k["classifiers"] = list(k["classifiers"]) + ["sk_test"]
                return real(*a, **k)

            score.gr.evaluate_representation = _eval
            kw = dict(dr=True, save_predictions=True)
        score.score_reps([inp["rep"]], inp["data_dir"], "unused", out, deficits=[1], **kw)
    else:
        score.cached_labels = lambda *a, **k: inp["vlabels"]
        kw = dict(fold_table_csv=inp["ft"], score_on="validation", validation_table_csv=inp["vt"],
                  n_validation=inp["n_val"], save_predictions=True)
        if cfg == "validation_redraw":
            kw.update(redraw=1, redraw_subset=0.75)
        score.score_reps([inp["vrep"]], inp["vdata_dir"], "unused", out, deficits=[1], **kw)


def _digests(root):
    out = {}
    for dirpath, _, files in os.walk(root):
        for fn in files:
            p = os.path.join(dirpath, fn)
            with open(p, "rb") as f:
                b = f.read()
            if fn.endswith(".gz"):
                b = gzip.decompress(b)
            elif fn.endswith(".npz"):                  # zip entries carry a time stamp: compare the arrays
                import io

                import numpy as np
                with np.load(io.BytesIO(b), allow_pickle=False) as z:
                    b = b"".join(k.encode() + str(z[k].dtype).encode() + z[k].tobytes() for k in sorted(z.files))
            out[os.path.relpath(p, root).replace(os.sep, "/")] = hashlib.md5(b).hexdigest()
    return out


def _env(core, perfold):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.abspath(core), os.path.abspath(perfold)])
    return env


def _compare(work):
    old, new = _digests(os.path.join(work, "old")), _digests(os.path.join(work, "new"))
    same = sorted(k for k in old if new.get(k) == old[k])
    diff = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
    print(json.dumps({"files_old": len(old), "files_new": len(new), "identical": len(same), "different": diff},
                     indent=1))
    return not diff and len(old) > 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--old", nargs=2, metavar=("CORE_SRC", "PERFOLD_ROOT"))
    ap.add_argument("--new", nargs=2, metavar=("CORE_SRC", "PERFOLD_ROOT"))
    ap.add_argument("--work", default=None)
    ap.add_argument("--child", nargs=3, help=argparse.SUPPRESS)
    ap.add_argument("--cli", nargs=argparse.REMAINDER, help="real mode: the ncpfold.score arguments")
    a = ap.parse_args(argv)
    if a.child:
        _child(*a.child)
        return 0
    work = os.path.abspath(a.work or tempfile.mkdtemp(prefix="flags_off_"))
    os.makedirs(work, exist_ok=True)
    if a.cli:
        for which, (core, perfold) in (("old", a.old), ("new", a.new)):
            r = subprocess.run([sys.executable, "-m", "ncpfold.score", *a.cli, "--out-root",
                                os.path.join(work, which)], env=_env(core, perfold), cwd=perfold,
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if r.returncode:
                print(f"{which}: rc={r.returncode}\n" + "\n".join(r.stderr.splitlines()[-5:]))
                return 2
        return 0 if _compare(work) else 1
    # synthetic inputs, built with the NEW checkout's test helpers
    sys.path[:0] = [os.path.abspath(a.new[0]), os.path.abspath(a.new[1])]
    from tests.test_clinical_validation_sites import _inputs
    from tests.test_secondary_common import make_inputs
    data_dir, rep, _names, labels, _y = make_inputs(os.path.join(work, "in"))
    vdata_dir, vrep, (ft, vt), _vn, _kind, vlabels, _clin, pf = _inputs(os.path.join(work, "vin"))
    with open(os.path.join(work, "inputs.pkl"), "wb") as f:
        pickle.dump(dict(data_dir=data_dir, rep=rep, labels=labels, vdata_dir=vdata_dir, vrep=vrep, ft=ft, vt=vt,
                         vlabels=vlabels, n_val=int((pf >= 0).sum())), f)
    for which, (core, perfold) in (("old", a.old), ("new", a.new)):
        for cfg in CONFIGS:
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", work, which, cfg],
                               env=_env(core, perfold), cwd=perfold, capture_output=True, text=True)
            if r.returncode:
                print(f"{which}/{cfg}: rc={r.returncode}\n{r.stderr[-2000:]}")
                return 2
    return 0 if _compare(work) else 1


if __name__ == "__main__":
    sys.exit(main())
