"""Estimators by name for the scorers (Paper B, 31 Dec 2026): the generic hook behind ``--estimators``.

New estimators plug in here without any change to ``ncpfold.external`` (or to this module): register a kind in
the same process (``register_kind``) or name a factory in any importable module (``NAME=module:attr``).

An ``--estimators`` entry is one of:

    causalpfn                       the off-the-shelf CausalPFN, fixed weights (built-in kind ``causalpfn``)
    causal_forest | bcf             Paper B's further estimators (``ncpfold.effect_estimators``, fixed settings):
    xgb_tuned | lr_tuned            the causal forest and the Bayesian causal forest (in-context), XGBoost and
                                    logistic regression tuned inside the fitting patients (base models with a
                                    regressor twin: S-, T-, X- and DR-learners; ``--dr-bases xgb_tuned lr_tuned``)
    path/pfn.pt | NAME=path/pfn.pt  a trained Neuro-CausalPFN checkpoint, forward pass (built-in kind ``pfn``);
                                    scored as ``pfn`` / ``pfn_NAME``, as ``score --estimators`` names it
    KIND[:ARG] | NAME=KIND[:ARG]    a kind registered with ``register_kind(KIND, factory)``
    NAME=module:attr[:ARG]          the factory ``attr`` of an importable module (a plug-in); NAME is required

The factory is called as ``factory(ARG)`` (``None`` without ARG; ARG is everything after the kind's or the
attribute's first colon, so it may hold a path or a small spec the factory parses) and returns one of:

- a callable ``fn(Xtr, W, Y, Xte) -> (p1, p0)``: registered as an in-context estimator
  (``giles_replica.register_estimator``): called once per trial with the trial's training latents, allocation
  and outcomes and the evaluation latents, scored with learner ``in_context``. This is the form for a whole CATE
  estimator (causal forest, Bayesian causal forest, CausalPFN, a tuned model that predicts both arms): return
  p1 = tau_hat and p0 = 0 when it predicts the effect only (every score reads p1 - p0);
- a mapping ``{"classifier": factory[, "regressor": factory]}`` of zero-argument factories of sklearn-style
  models: registered as a replica classifier (``fit`` / ``predict_proba``) and, when given, its regressor twin
  (``fit`` / ``predict``), so the S-, T-, X- and DR-learners apply to it exactly as to logistic regression (X and
  DR need the regressor). This is the form for a base model (tuned XGBoost, tuned logistic regression).

Each entry must end with a distinct name; the names are what the result rows carry in ``classifier``. Nothing
here prints an image name.
"""
from __future__ import annotations

import hashlib
import importlib
import os
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

KINDS: Dict[str, Callable[[Optional[str]], object]] = {}


def register_kind(kind: str, factory: Callable[[Optional[str]], object]) -> None:
    """Make ``--estimators KIND[:ARG]`` (or ``NAME=KIND[:ARG]``) available in this process."""
    if not kind or "=" in kind or ":" in kind or kind.endswith(".pt"):
        raise ValueError(f"bad estimator kind {kind!r}")
    KINDS[kind] = factory


def _causalpfn(arg: Optional[str]):
    from neurocausalpfn.pfn.estimator import CausalPFNEstimator
    return CausalPFNEstimator()


def _pfn(arg: Optional[str]):
    if not arg or not os.path.isfile(arg):
        sys.exit(f"no checkpoint at {arg}")
    from neurocausalpfn.pfn.estimator import PFNEstimator
    return PFNEstimator(arg)


def _effect_kind(name: str) -> Callable[[Optional[str]], object]:
    """Paper B's further estimators (``ncpfold.effect_estimators``, settings fixed on 30 Dec 2026) as kinds: the
    causal forest and the Bayesian causal forest as in-context estimators, the tuned XGBoost and logistic regression
    as base models with their regressor twins, exactly the objects ``effect_estimators.register`` puts in the
    replica for ``score --estimators``."""
    def factory(arg: Optional[str]):
        from . import effect_estimators as ee
        if arg:
            sys.exit(f"--estimators {name}: takes no argument (its settings are fixed in ncpfold.effect_estimators)")
        ee.check_installed(name)
        if name == "causal_forest":
            return ee.CausalForestEstimator(ee.SEED)
        if name == "bcf":
            return ee.BCFEstimator(ee.SEED)
        return {"classifier": lambda: ee.make_classifier(name, None, ee.SEED),
                "regressor": lambda: ee.make_regressor(name, None, ee.SEED)}
    return factory


EFFECT_KINDS = ("causal_forest", "bcf", "xgb_tuned", "lr_tuned")   # = effect_estimators.NAMES (a test checks)

register_kind("causalpfn", _causalpfn)
register_kind("pfn", _pfn)
for _name in EFFECT_KINDS:
    register_kind(_name, _effect_kind(_name))


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def parse(entry: str) -> Tuple[str, str, Callable, Optional[str]]:
    """(name, kind label, factory, arg) of one ``--estimators`` entry (see the module docstring)."""
    name, spec = (entry.split("=", 1) if "=" in entry else ("", entry))
    if spec.endswith(".pt"):                                   # a checkpoint, as score --estimators takes it
        return (f"pfn_{name}" if name else "pfn"), "pfn", KINDS["pfn"], spec
    head, _, arg = spec.partition(":")
    if head in KINDS:
        return (name or head), head, KINDS[head], (arg or None)
    if ":" in spec and head:                                   # module:attr[:arg], a plug-in
        attr, _, arg = arg.partition(":")
        if not name:
            sys.exit(f"--estimators {entry!r}: a plug-in needs a name, NAME={spec}")
        try:
            factory = getattr(importlib.import_module(head), attr)
        except (ImportError, AttributeError) as e:
            sys.exit(f"--estimators {entry!r}: cannot load {head}:{attr} ({e})")
        return name, f"{head}:{attr}", factory, (arg or None)
    sys.exit(f"unknown estimator {entry!r}: give causalpfn, path/pfn.pt, NAME=path/pfn.pt, a registered kind "
             f"({sorted(KINDS)}) or NAME=module:attr")


def register(entries: Sequence[str]) -> Tuple[List[str], List[Dict]]:
    """Register every entry in the replica; returns (classifier names, records of what each one is)."""
    from neurocausalpfn.prior import giles_replica as gr

    plain = [e for e in entries if e.endswith(".pt") and "=" not in e]
    if len(plain) > 1:
        sys.exit("several checkpoints: name each one as NAME=path/pfn.pt")
    names: List[str] = []
    records: List[Dict] = []
    for e in entries:
        name, kind, factory, arg = parse(e)
        if name in names or name in gr.BUILTIN_CLASSIFIERS:
            sys.exit(f"estimator name {name} given twice (or a built-in name)")
        made = factory(arg)
        rec = {"name": name, "kind": kind}
        if kind in EFFECT_KINDS:
            from . import effect_estimators as ee
            rec["settings"] = ee.settings(kind)
        if kind == "pfn":
            rec["checkpoint_md5"] = file_md5(arg)[:12]
            print(f"{name}: checkpoint {os.path.basename(os.path.dirname(arg))}/{os.path.basename(arg)}, "
                  f"md5 {rec['checkpoint_md5']}", flush=True)
        if isinstance(made, dict):
            if "classifier" not in made:
                sys.exit(f"--estimators {e!r}: a base model needs a 'classifier' factory")
            gr.register_classifier(name, made["classifier"])
            if made.get("regressor") is not None:
                gr.register_regressor(name, made["regressor"])
            rec["form"] = "base model" + (" + regressor" if made.get("regressor") is not None else "")
        elif callable(made):
            gr.register_estimator(name, made)
            rec["form"] = "in-context"
        else:
            sys.exit(f"--estimators {e!r}: the factory returned {type(made).__name__}, not an estimator")
        if kind not in ("pfn",):
            print(f"{name}: {kind} ({rec['form']})", flush=True)
        names.append(name)
        records.append(rec)
    return names, records
