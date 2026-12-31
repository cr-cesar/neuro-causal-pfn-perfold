"""Score per-fold latents on the Giles virtual-trial replica (CPU).

    python -m ncpfold.score --data-dir "data/Full data" --atlas-dir data/atlases \\
        --reps outputs_perfold/E5/E5/seed0/folds outputs_perfold/E1/E1/seed0/folds \\
        --out-root outputs_perfold

For every representation folder (10 ``fold*.npz`` files plus ``meta.json``) the
replica's ``evaluate_representation`` is called with a per-fold lookup, so
each test fold is scored with latents produced by an encoder that never saw
it. Results land in ``<out-root>/replica/<eid>/<label>/seed<S>/`` as
``replica_results.csv`` (per deficit, fold, classifier, learner) and
``replica_headline.csv`` (the paper's aggregation; ``pehe_paper_mean`` is the
headline). A variant's ``folds/`` folder is its primary channel (the
disconnectome export for two-encoder variants); ``folds_lesion`` and
``folds_both`` score the other channels when wanted. The anatomical labels of the images are computed once per
(images dir, atlas modality) and cached under ``<out-root>/labels/``.

``--ensemble`` concatenates, fold by fold, the latents of every ``--reps`` folder
that shares eid, label, budget and channel across seeds (a seed ensemble: 3
seeds of a 50-d encoder give one 150-d representation) and scores it as
``<label>+x<n>``; ``--ensemble-only`` skips the single seeds. Each fold still
only uses encoders that never saw its test images.

``--test-singles`` keeps the trained folds but scores only the patients with a
single image (the paper's evaluation set). In 'giles' group mode the later
acquisitions of a multi-image patient train every fold's encoder, so that
patient's tested image is not independent of its encoder; single-image
patients are, whatever the mode. Protocol and output folder get a
``-singles`` suffix.

``--score-on validation --validation-table <fold_table.csv>`` (15 Dec 2026)
scores the validation images instead of the test folds, as the clinical
baseline does since 13 Dec: in fold k the evaluation side is validation
pseudo-fold k (the images amendment A5 kept out of fold k's encoder), the
training side is fold k's stored training side without them, and fold k's
test images are on neither side. The run stops unless the folder carries a
matching A5 record and the table gives ``--n-validation`` images (1,291).
Protocol and output folder get a ``-validation`` suffix, so the test read's
files are never overwritten. ``--panel tabpfn --dr`` works the same way on
either set.

``--site-age <label file>`` (24 Dec 2026) appends V10's u (site one-hot and
standardised age, fitted on each split's training side) to every latent before
the classifiers: the base encoder scored with site and age, the fair
comparison for the identifiable VAE. Folder and protocol get a ``+siteage``
tag. See ``ncpfold.site_age``.

Paper B's estimators (28 Dec 2026; core package with the X-learner, explicit DR
bases and the representation term). All off by default, and then every output
file is byte-identical to before:

``--learners L ...`` the learners to score, from one (S), two (T), dr, x (the
X-learner of Kunzel et al. 2019, secondary like the DR-learner); default one two
(plus dr with ``--dr``). ``--learners x dr`` skips the S- and T-learners, so a
run can add estimators beside an earlier one without refitting it. The X-learner
runs for every fitted classifier, each with its regressor twin (logistic
regression: Ridge(alpha=1); ExtraTrees: ExtraTreesRegressor; tabpfn and tabicl:
their packages' regressors).

``--dr-bases B ...`` the bases that get the DR-learner (default, as before: the
panel members of ``REGRESSOR_PANEL``, i.e. TabPFN); e.g. ``--dr-bases
logistic_regression extra_trees tabicl``. Each must be a scored classifier.

``--representation-term [REG]`` per virtual trial, the regressor REG (default
tabpfn) fitted to the TRUE effect of the trial's training images on their
latents, predicting the evaluation images: Phase 1's rung e (M-e), whose squared
error is an upper bound on what the representation loses. Rows: classifier REG,
learner ``oracle``, analysis ``bound``; per-image rows under
``--save-predictions``. Read with ``ncpfold.decomposition``.

These rows never enter the headline. The output folder is not tagged: give such
a run its own ``--out-root``. Its headline row and ``images_scored.json`` record
the learners and bases.

Paper B's further estimators (30 Dec 2026; ``ncpfold.effect_estimators``), through
``--estimators``: ``causal_forest`` (econml, known chance 0.5, honest trees) and ``bcf``
(stochtree's Bayesian causal forest, posterior mean of the difference in risk) as in-context
estimators, ``xgb_tuned`` and ``lr_tuned`` (XGBoost and logistic regression tuned by inner
cross-validation inside the patients each model is fitted on) as classifiers with regressor
twins, for ``--learners one two dr --dr-bases xgb_tuned lr_tuned``. Their fixed settings go into
the headline row (``effect_estimators``, ``effect_settings``) and ``images_scored.json``. Not
given, nothing changes.

Paper A's construct-shift check and deficit x rule analysis (28 Dec 2026;
registration 6.7 and 6.9, design 5.4.4 and 8.5; core ``trial_rules``). All off
by default, and then every output file is byte-identical to before:

``--voxel-cut V`` binarises the maps at V instead of 0.5 and ``--half-cut H``
cuts a half's coverage at H instead of 5 %, for enrolment and effect alike (the
trial built another way); ``--graded-map`` reads the coverage from the map
without binarising it. Each gets its own label cache. ``--rule R`` keeps every
network's enrolment and replaces the true effect and the outcome draws by a rule
of ``trial_rules.RULES``: the second family (volume_threshold, volume_graded,
centroid_threshold, centroid_graded), the graded coverage rules (coverage_s1 to
coverage_s4, at the half cut) or the null rule; the ideal scenario only. Folder
and protocol get the tags ``+vc<V>``, ``+hc<H>``, ``+gmap`` and ``+<rule>``, in
that order, after ``+siteage``. ``--labels-only`` computes (or reads) the label
table of the options given and stops, so the labels can be prepared on CPU.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

from neurocausalpfn.prior import giles_replica as gr

from .folds import (all_folds, file_md5, list_images, load_fold_table, load_groups,
                    modality_dirs, task_dir, validation_pseudo_folds)

from .effect_estimators import NAMES as EFFECT_ESTIMATORS  # noqa: E402
from .image_log import scoring_log, write_json  # noqa: E402
from .site_age import SITE_AGE_TAG, load_site_age, with_site_age  # noqa: E402

SCORE_ON = ("test", "validation")
LEARNERS = ("one", "two", "dr", "x")


def estimator_setup(classifiers: List[str], panel: Sequence[str], only_panel: bool, dr: bool,
                    learners: Optional[Sequence[str]], dr_bases: Sequence[str],
                    representation_term: Optional[str]):
    """Paper B's estimators (``--learners``, ``--dr-bases``, ``--representation-term``):
    registers the panel and the regressor twins the run needs, and returns
    ``(classifiers, learners, keyword arguments for evaluate_representation,
    record of the choices)``. Stops on a choice the run cannot honour."""
    import inspect

    params = inspect.signature(gr.evaluate_representation).parameters
    if not {"x_classifiers", "dr_classifiers", "oracle"} <= set(params) and not any(
            q.kind is inspect.Parameter.VAR_KEYWORD for q in params.values()):
        sys.exit("--learners / --dr-bases / --representation-term need the core package with "
                 "evaluate_representation(x_classifiers=, dr_classifiers=, oracle=): update neuro-causal-pfn")
    from neurocausalpfn.pfn import panel as pn

    chosen = list(learners) if learners is not None else ["one", "two"]
    bad = sorted(set(chosen) - set(LEARNERS))
    if bad:
        sys.exit(f"unknown learner(s) {bad}; choose from {list(LEARNERS)}")
    if dr and "dr" not in chosen:
        chosen.append("dr")
    if dr_bases and "dr" not in chosen:
        sys.exit("--dr-bases needs the DR-learner: add --dr (or dr to --learners)")
    chosen = [lr for lr in LEARNERS if lr in chosen]         # S, T, DR, X: earlier rows first
    if panel:
        pn.register_panel(list(panel), warm_up=True)          # classifiers; twins below, by name
        classifiers = (classifiers if not only_panel else
                       [c for c in classifiers if c not in gr.BUILTIN_CLASSIFIERS]) + list(panel)
    fitted = [c for c in classifiers if c not in gr.ESTIMATORS]
    dr_set: List[str] = []
    if "dr" in chosen:
        dr_set = list(dr_bases) if dr_bases else [p for p in panel if p in pn.REGRESSOR_PANEL]
        if not dr_set:
            sys.exit(f"the DR-learner needs a base with a regressor twin: --panel tabpfn, or --dr-bases "
                     f"from {sorted(set(gr.BUILTIN_REGRESSORS) | set(pn.REGRESSOR_TWINS))}")
        missing = [b for b in dr_set if b not in fitted]
        if missing:
            sys.exit(f"--dr-bases {missing} are not among the scored classifiers {fitted}")
    x_set = fitted if "x" in chosen else []
    oracle = [representation_term] if representation_term else []
    if not chosen and not oracle and not any(c in gr.ESTIMATORS for c in classifiers):
        sys.exit("nothing to score: --learners is empty and no --representation-term")
    need = sorted(set(dr_set) | set(x_set) | set(oracle))
    builtin = [n for n in need if n in gr.BUILTIN_REGRESSORS]
    twins = [n for n in need if n in pn.REGRESSOR_TWINS]
    # a twin already in the replica (a base model registered through ncpfold.estimator_hook) is used as it is
    other = [n for n in need if n not in builtin and n not in twins and n not in gr.REGRESSORS]
    if other:
        sys.exit(f"no regressor twin for {other} (X-learner, DR-learner or representation term); "
                 f"twins exist for {sorted(set(gr.BUILTIN_REGRESSORS) | set(pn.REGRESSOR_TWINS))}")
    gr.register_builtin_regressors(builtin)
    pn.register_regressors(twins, warm_up=True)
    record = {"learners": chosen, "dr_bases": dr_set, "x_bases": x_set,
              "representation_term": representation_term or ""}
    print(f"learners {chosen}; DR-learner bases {dr_set}; X-learner bases {x_set}; representation "
          f"term {representation_term or 'none'}", flush=True)
    return classifiers, tuple(chosen), {"dr_classifiers": dr_set, "x_classifiers": x_set,
                                        "oracle": oracle}, record


def fold_lookup(rep_dir: str, n: int):
    """``(tr_idx, te_idx) -> (Ztr, Zte)`` from the folder's fold*.npz, matched
    to the replica's folds by their test indices (never by call order).
    Same contract as scripts/run_giles_replica.py --fold-latents."""
    by_key: Dict = {}
    # glob.escape: variant labels carry brackets (E3[backbone=cnn]) that glob
    # would otherwise read as a character class
    for path in sorted(glob.glob(os.path.join(glob.escape(rep_dir), "fold*.npz"))):
        with np.load(path, allow_pickle=False) as z:
            tr, te = z["tr_idx"], z["te_idx"]
            if len(tr) + len(te) != n:
                sys.exit(f"{path}: covers {len(tr) + len(te)} images, expected {n}")
            by_key[(len(te), int(te[0]), int(te[-1]))] = (z["Ztr"].copy(), z["Zte"].copy(),
                                                         tr.copy(), te.copy())
    if not by_key:
        sys.exit(f"no fold*.npz in {rep_dir}")

    owner = {int(i): key for key, (_, _, _, te) in by_key.items() for i in te}

    def _lookup(tr_idx, te_idx):
        key = (len(te_idx), int(te_idx[0]), int(te_idx[-1]))
        if key in by_key:
            Ztr, Zte, tr, te = by_key[key]
            if not (np.array_equal(tr, tr_idx) and np.array_equal(te, te_idx)):
                sys.exit(f"{rep_dir}: stored fold indices differ from the replica's")
            return Ztr, Zte
        # a subset of one stored test fold (e.g. --test-singles): same training
        # side, rows of Zte picked by position
        key = owner.get(int(te_idx[0]))
        if key is None:
            sys.exit(f"{rep_dir}: no stored fold matches the requested split "
                     f"(different image listing, task or fold count?)")
        Ztr, Zte, tr, te = by_key[key]
        pos = {int(i): p for p, i in enumerate(te)}
        if not np.array_equal(tr, tr_idx) or any(int(i) not in pos for i in te_idx):
            sys.exit(f"{rep_dir}: requested test images are not a subset of one stored fold")
        return Ztr, Zte[[pos[int(i)] for i in te_idx]]

    _lookup.n_folds = len(by_key)
    return _lookup


def ensemble_lookup(lookups):
    """Column-wise concatenation of several per-fold lookups (one per seed):
    the seed ensemble of a representation, fold by fold."""
    def _lookup(tr_idx, te_idx):
        parts = [lk(tr_idx, te_idx) for lk in lookups]
        return (np.concatenate([a for a, _ in parts], axis=1),
                np.concatenate([b for _, b in parts], axis=1))
    _lookup.n_folds = lookups[0].n_folds
    return _lookup


def ensemble_units(rep_dirs: Sequence[str], ensemble: bool, ensemble_only: bool):
    """``[(meta, [rep_dir, ...])]`` to score: every folder on its own and, with
    ``ensemble``, one unit per group of folders sharing eid/label/budget/
    channel/task across seeds (label ``<label>+x<n>``, seed 0)."""
    units = [(rep_meta(d), [d]) for d in rep_dirs]
    if not ensemble:
        return units
    groups: Dict[tuple, list] = {}
    for meta, dirs in units:
        key = (meta["eid"], str(meta["label"]), meta.get("budget", "chain"),
               meta.get("channel", "primary"), meta.get("task", "disconnectome"))
        groups.setdefault(key, []).append((int(meta["seed"]), meta, dirs[0]))
    out = [] if ensemble_only else list(units)
    for members in groups.values():
        if len(members) < 2:
            continue
        members.sort()
        meta = dict(members[0][1]); meta["label"] = f"{meta['label']}+x{len(members)}"
        meta["seed"] = 0; meta["seeds"] = [m[0] for m in members]
        out.append((meta, [m[2] for m in members]))
    return out


def singles_mask(names: Sequence[str], groups: Optional[Dict[str, tuple]]) -> np.ndarray:
    """True for images whose group holds a single image in this listing (the
    paper's evaluation set: patients with one acquisition). Without a group
    table every image counts as a single."""
    if groups is None:
        return np.ones(len(names), dtype=bool)
    gid = [groups.get(nm, (f"__solo__{nm}", 0))[0] for nm in names]
    counts: Dict[str, int] = {}
    for g in gid:
        counts[g] = counts.get(g, 0) + 1
    return np.array([counts[g] == 1 for g in gid], dtype=bool)


def restrict_test(folds, mask: np.ndarray):
    """Same training sides; test sides reduced to the masked images."""
    return [(tr, te[mask[te]]) for tr, te in folds]


def construct_options(voxel_cut: Optional[float] = None, half_cut: Optional[float] = None,
                      graded_map: bool = False, coverage: bool = False) -> Dict:
    """The label options that differ from the Giles trial's (none for the default trial)."""
    out: Dict = {}
    if voxel_cut is not None and float(voxel_cut) != gr.DISCO_THRESH:
        out["disco_thresh"] = float(voxel_cut)
    if half_cut is not None and float(half_cut) != gr.ROI_THRESH:
        out["roi_thresh"] = float(half_cut)
    if graded_map:
        out["graded_map"] = True
    if coverage:
        out["coverage"] = True
    return out


def cached_labels(files: Sequence[str], pairs, images_dir: str, modality: str, cache_dir: str,
                  options: Optional[Dict] = None):
    """The label table of ``files``, cached by listing and, when ``options`` (``construct_options``) is not
    empty, by those options too; without options, the file name and the call are the ones they always were."""
    import pandas as pd

    os.makedirs(cache_dir, exist_ok=True)
    digest = hashlib.sha1(("\n".join(os.path.basename(f) for f in files)).encode()).hexdigest()[:10]
    options = dict(options or {})
    suffix = ""
    if options:
        suffix = ("_vc%g" % options.get("disco_thresh", gr.DISCO_THRESH)
                  + "_hc%g" % options.get("roi_thresh", gr.ROI_THRESH)
                  + ("_gmap" if options.get("graded_map") else "") + ("_cov" if options.get("coverage") else ""))
    path = os.path.join(cache_dir, f"labels_{modality}_{os.path.basename(images_dir.rstrip('/'))}_{digest}{suffix}.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    labels = gr.label_images(files, pairs, **options)
    labels.to_csv(path, index=False)
    return labels


def rep_meta(rep_dir: str) -> Dict:
    path = os.path.join(rep_dir, "meta.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    # fall back to the npz fields
    first = sorted(glob.glob(os.path.join(glob.escape(rep_dir), "fold*.npz")))[0]
    with np.load(first, allow_pickle=False) as z:
        return {"eid": str(z["eid"]), "label": str(z["label"]), "seed": int(z["seed"]),
                "task": str(z["task"]), "n_folds": int(z["n_folds"]), "budget": str(z["budget"])}


def unit_folds(meta: Dict, rep_dir: str, files: Sequence[str], groups, fold_table,
               table_md5: Optional[str], test_singles: bool, group_of):
    """The folds a representation is scored on and the protocol tag of its
    output, after checking that the fold source given now (image-level, group
    table or fold table) is the one the encoder was trained with. Shared by the
    primary scoring and the secondary analyses, so both score the same folds."""
    n_folds = int(meta.get("n_folds", 10))
    gmode = meta.get("group_mode") or None
    if meta.get("fold_source") == "table":
        if fold_table is None:
            sys.exit(f"{rep_dir} was trained on folds read from a fold table; pass --fold-table")
        if meta.get("fold_table_md5") != table_md5:
            sys.exit(f"{rep_dir}: trained with fold table md5 {meta.get('fold_table_md5')}, "
                     f"--fold-table has md5 {table_md5}")
    elif fold_table is not None:
        sys.exit(f"{rep_dir} was not trained on the fold table's folds; drop --fold-table")
    elif gmode and groups is None:
        sys.exit(f"{rep_dir} was trained on group-aware folds ({gmode}); pass --groups")
    if not gmode and groups is not None:
        sys.exit(f"{rep_dir} was trained on image-level folds; drop --groups")
    names = [os.path.basename(f) for f in files]
    folds = all_folds(len(files), n_folds, names=names, groups=groups, mode=gmode or "giles",
                      fold_table=fold_table)
    if test_singles:
        # evaluate only single-acquisition patients: none of them was in the
        # training side of its fold's encoder, whatever the group mode
        folds = restrict_test(folds, singles_mask(names, group_of))
    protocol = (("table" if fold_table is not None else f"grp-{gmode}" if gmode else "img")
                + ("-singles" if test_singles else ""))
    return folds, protocol


def validation_folds(rep_dir: str, names: Sequence[str], validation_table, n_validation: int,
                     meta: dict):
    """Folds and latent lookup for scoring on the validation images.

    Fold k: evaluation side = validation pseudo-fold k, training side = the
    stored fold k's training side without pseudo-fold k; fold k's test images
    are on neither side. Every latent comes from the stored ``Ztr`` of fold k,
    computed by an encoder that, under amendment A5, never trained on
    pseudo-fold k. Stops if the validation count is not ``n_validation``, if
    a pseudo-fold is not inside its fold's training side, or if the folder's
    A5 record (``meta.json``: ``training.held_out``) is absent or does not
    match the pseudo-fold computed now."""
    n = len(names)
    n_folds = int(meta.get("n_folds", 10))
    pf = validation_pseudo_folds(names, n_folds, validation_table=validation_table)
    if int((pf >= 0).sum()) != n_validation:
        sys.exit(f"the validation table gives {int((pf >= 0).sum())} validation images, "
                 f"expected {n_validation}: wrong table?")
    held = (meta.get("training") or {}).get("held_out")
    if not held:
        sys.exit(f"{rep_dir} carries no amendment A5 record: its encoder may have trained on the "
                 "validation images, which cannot then be scored")
    stored = {}
    for path in sorted(glob.glob(os.path.join(glob.escape(rep_dir), "fold*.npz"))):
        with np.load(path, allow_pickle=False) as z:
            tr, te = z["tr_idx"].copy(), z["te_idx"].copy()
            k = int(z["fold"]) if "fold" in z.files else int(os.path.basename(path)[4:-4])
            if len(tr) + len(te) != n:
                sys.exit(f"{path}: covers {len(tr) + len(te)} images, expected {n}")
            stored[k] = (tr, z["Ztr"].copy())
    if sorted(stored) != list(range(n_folds)):
        sys.exit(f"{rep_dir}: folds {sorted(stored)} stored, expected 0..{n_folds - 1}")
    k_rec = int(held["fold"])
    rec_idx = np.flatnonzero(pf == k_rec)
    rec_sha = hashlib.sha1("\n".join(sorted(names[i] for i in rec_idx)).encode()).hexdigest()
    if int(held["n"]) != len(rec_idx) or held.get("files_sha1") != rec_sha:
        sys.exit(f"{rep_dir}: the A5 record of fold {k_rec} ({held['n']} images) does not match "
                 f"validation pseudo-fold {k_rec} of this table ({len(rec_idx)} images)")
    folds, by_first = [], {}
    for k in range(n_folds):
        tr, Ztr = stored[k]
        te_k = np.flatnonzero(pf == k)
        if not len(te_k):
            sys.exit(f"validation pseudo-fold {k} is empty")
        if not np.isin(te_k, tr).all():
            sys.exit(f"{rep_dir}: validation pseudo-fold {k} is not inside fold {k}'s training side")
        tr_k = tr[~np.isin(tr, te_k)]
        folds.append((tr_k, te_k))
        by_first[int(te_k[0])] = (tr_k, te_k, {int(i): p for p, i in enumerate(tr)}, Ztr)

    def _lookup(tr_idx, te_idx):
        hit = by_first.get(int(te_idx[0]))
        if hit is None or not (np.array_equal(hit[0], tr_idx) and np.array_equal(hit[1], te_idx)):
            sys.exit(f"{rep_dir}: requested split is not a validation fold")
        pos, Ztr = hit[2], hit[3]
        return Ztr[[pos[int(i)] for i in tr_idx]], Ztr[[pos[int(i)] for i in te_idx]]

    _lookup.n_folds = n_folds
    return folds, _lookup


def score_reps(rep_dirs: List[str], data_dir: str, atlas_dir: str, out_root: str,
               modality: str = "receptor", scenario_name: str = "ideal",
               deficits=None, with_volume: bool = False, with_nmf: bool = False,
               groups_csv: Optional[str] = None, test_singles: bool = False,
               estimators: Sequence[str] = (), only_estimators: bool = False,
               ensemble: bool = False, ensemble_only: bool = False,
               fold_table_csv: Optional[str] = None, panel: Sequence[str] = (),
               only_panel: bool = False, dr: bool = False, dr_folds: int = 5,
               dr_seed: int = 0, score_on: str = "test",
               validation_table_csv: Optional[str] = None,
               n_validation: int = 1291, save_predictions: bool = False,
               site_age_csv: Optional[str] = None, redraw: int = 0,
               redraw_subset: float = 1.0, learners: Optional[Sequence[str]] = None,
               dr_bases: Sequence[str] = (),
               representation_term: Optional[str] = None,
               voxel_cut: Optional[float] = None, half_cut: Optional[float] = None,
               graded_map: bool = False, rule: Optional[str] = None,
               labels_only: bool = False, propensity: str = "fixed") -> List[Dict]:
    """``save_predictions``: also write ``replica_predictions.csv.gz`` beside
    ``replica_results.csv``: one row per scored image, deficit, fold,
    classifier and learner (``giles_replica.evaluate_representation``'s
    ``collect_preds``), so that the scoring can be recomputed on a subset of
    the scored images, paired with the full set, without refitting
    (``ncpfold.subset_pehe``). The results table is unchanged.

    ``estimators``: extra in-context estimators registered in the main
    package's replica (``causalpfn`` = the off-the-shelf CausalPFN with fixed
    weights, the design's Tier-4 evaluator); they are scored next to the
    logistic regression and extra trees on the same folds.

    ``panel``: tabular foundation models scored as classifiers with the one-
    and two-model learners (``tabpfn`` = TabPFN, the fixed estimator of the
    primary scoring as one-model / S-learner); ``only_panel`` drops the
    logistic regression and extra trees.

    ``dr``: also score the secondary DR-learner (``learner = dr``, rows marked
    ``analysis = secondary``) for every panel member with a regressor twin
    (TabPFN: its classifier's probabilities as outcome models, its regressor
    as final stage), cross-fitted over ``dr_folds`` folds seeded with ``dr_seed``,
    in the same results table and on the same trials as the S-learner. It never
    enters the headline selection. Randomised scenarios only.

    ``score_on``: 'test' (default: the stored test folds, the decisive read)
    or 'validation': the validation images of ``validation_table_csv`` (its
    fold -1 rows, ``n_validation`` of them), with the folds and latents of
    ``validation_folds``, the same ones the clinical baseline scores on. The
    test folds are then used on neither side. Results go to
    ``<channel>-validation`` beside the test read's folder, and the protocol
    tag ends in ``-validation``. Single folders only: no seed ensemble, no
    volume or NMF reference, no ``test_singles``.

    ``site_age_csv``: V10's label file (id, site, age). Every latent then
    carries u, V10's site one-hot and standardised age, fitted on each split's
    training side (``ncpfold.site_age``); folder and protocol get ``+siteage``.
    No volume or NMF reference with it.

    ``redraw``: Monte Carlo redraw r >= 1 of every virtual trial (design,
    Section 8.5): the allocation is drawn from redraw r's own seed stream
    (``giles_replica.REDRAW_SEED_STRIDE``), the same for every encoder, so
    encoders stay paired within a redraw. ``redraw_subset`` < 1 also enrols
    only that fraction of each trial's training patients, drawn without
    replacement by fold, deficit and redraw (``giles_replica.redraw_rows``);
    the scored images never change. Folder ``<channel>-redraw<r>[-sub<pct>]``,
    protocol ``+redraw<r>[x<f>]``; redraw 0 is the original read and writes
    nothing new. No volume or NMF reference with it.

    ``learners``, ``dr_bases``, ``representation_term``: Paper B's estimators
    (module docstring; ``estimator_setup``). None / empty / None, the defaults,
    leave the run exactly as before.

    ``voxel_cut``, ``half_cut``, ``graded_map``, ``rule``: the trial built
    another way (module docstring); None / None / False / None, the defaults,
    leave the run exactly as before. ``labels_only``: prepare the label table
    of these options and stop."""
    import pandas as pd

    if save_predictions:
        import inspect
        params = inspect.signature(gr.evaluate_representation).parameters
        if "collect_preds" not in params and not any(
                q.kind is inspect.Parameter.VAR_KEYWORD for q in params.values()):
            sys.exit("--save-predictions needs the core package with "
                     "evaluate_representation(collect_preds=...): update neuro-causal-pfn")
    if int(redraw) < 0 or not 0.0 < float(redraw_subset) <= 1.0:
        sys.exit("--redraw must be >= 0 and --redraw-subset in (0, 1]")
    if float(redraw_subset) != 1.0 and not redraw:
        sys.exit("--redraw-subset needs --redraw r (r >= 1): redraw 0 is the original trial")
    if redraw:
        import inspect
        params = inspect.signature(gr.evaluate_representation).parameters
        if "redraw" not in params and not any(
                q.kind is inspect.Parameter.VAR_KEYWORD for q in params.values()):
            sys.exit("--redraw needs the core package with "
                     "evaluate_representation(redraw=...): update neuro-causal-pfn")
        if with_volume or with_nmf:
            sys.exit("--redraw redraws the encoders' trials; drop --with-volume / --with-nmf")
        if score_on != "validation":
            sys.exit("--redraw needs --score-on validation")
    rd_tag = (f"-redraw{int(redraw)}" + (f"-sub{int(round(100 * float(redraw_subset)))}"
                                         if float(redraw_subset) != 1.0 else "")) if redraw else ""
    rd_kw = {"redraw": int(redraw), "redraw_subset": float(redraw_subset)} if redraw else {}
    construct = construct_options(voxel_cut, half_cut, graded_map)
    rule_kw: Dict = {}
    construct_record: Dict = {}
    if rule is not None:
        from neurocausalpfn.prior import trial_rules as tr_rules
        if rule not in tr_rules.RULES:
            sys.exit(f"unknown --rule {rule!r}; choose from {list(tr_rules.RULES)}")
        if scenario_name != "ideal":
            sys.exit("--rule draws its own outcomes with randomised allocation: use the ideal scenario")
        if rule in tr_rules.COVERAGE_LEVELS:
            construct["coverage"] = True
        rule_kw = {"rule": rule, "rule_split": modality,
                   "rule_half_cut": float(half_cut) if half_cut is not None else gr.ROI_THRESH}
    if construct or rule is not None:
        import inspect
        if with_volume or with_nmf:
            sys.exit("--voxel-cut / --half-cut / --graded-map / --rule build the encoders' trials another way; "
                     "drop --with-volume / --with-nmf")
        def _takes(fn, names):
            params = inspect.signature(fn).parameters
            return set(names) <= set(params) or any(
                q.kind is inspect.Parameter.VAR_KEYWORD for q in params.values())
        if not _takes(gr.label_images, construct) or (
                rule is not None and not _takes(gr.evaluate_representation, ("rule", "rule_split"))):
            sys.exit("--voxel-cut / --half-cut / --graded-map / --rule need the core package with "
                     "label_images(graded_map=, coverage=) and evaluate_representation(rule=): "
                     "update neuro-causal-pfn")
        construct_record = {"voxel_cut": float(voxel_cut) if voxel_cut is not None else gr.DISCO_THRESH,
                            "half_cut": float(half_cut) if half_cut is not None else gr.ROI_THRESH,
                            "graded_map": bool(graded_map), "rule": rule or ""}
    ctag = (("+vc%g" % construct["disco_thresh"] if "disco_thresh" in construct else "")
            + ("+hc%g" % construct["roi_thresh"] if "roi_thresh" in construct else "")
            + ("+gmap" if construct.get("graded_map") else "") + (f"+{rule}" if rule else ""))
    # the causal forest and BCF (Paper B's further estimators) use the trial's known chance 0.5, so they are refused
    # in any trial whose allocation depends on the lesion (the scenario's BIAS is not 0), whatever --propensity says
    # (audit of 31 Dec 2026)
    fixed_chance = [e for e in estimators if e in ("causal_forest", "bcf")]
    bias = float(gr.HEADLINE_SCENARIOS.get(scenario_name, {}).get("BIAS", 0.0))
    if fixed_chance and bias != 0.0:
        sys.exit(f"scenario {scenario_name} allocates by lesion location (BIAS = {bias:g}): {', '.join(fixed_chance)} "
                 "use the trial's known chance 0.5 and are refused here")
    # Paper B (31 Dec 2026): the DR- and X-learners with each trial's propensity (estimated from the latents,
    # or the simulator's true one, "simulator") instead of 0.5, allowed under location bias; folder and protocol get
    # +<scenario>+prop_<version>. Default "fixed": nothing changes.
    prop_kw: Dict = {}
    ptag = ""
    if propensity != "fixed":
        import inspect
        if propensity not in ("estimated", "simulator"):
            sys.exit("--propensity must be fixed, estimated or simulator")
        params = inspect.signature(gr.evaluate_representation).parameters
        if "propensity" not in params and not any(q.kind is inspect.Parameter.VAR_KEYWORD
                                                  for q in params.values()):
            sys.exit("--propensity needs the core package with evaluate_representation(propensity=): "
                     "update neuro-causal-pfn")
        prop_kw = {"propensity": propensity}
        ptag = f"+{scenario_name}+prop_{propensity}"

    classifiers = ["logistic_regression", "extra_trees"]
    for name in estimators:
        if name == "causalpfn":
            from neurocausalpfn.pfn.estimator import CausalPFNEstimator
            gr.register_estimator("causalpfn", CausalPFNEstimator())
        elif name.endswith(".pt"):
            from neurocausalpfn.pfn.estimator import PFNEstimator
            gr.register_estimator("pfn", PFNEstimator(name)); name = "pfn"
        elif name in EFFECT_ESTIMATORS:
            from . import effect_estimators
            name = effect_estimators.register(name)
        else:
            raise ValueError(f"unknown estimator {name!r}")
        classifiers.append(name)
    from . import effect_estimators
    effect_record = effect_estimators.record(estimators)
    if only_estimators and estimators:
        classifiers = classifiers[2:]        # the design's Tier 4: the fixed estimator alone
    est_kw: Dict = {}
    est_record: Dict = {}
    paper_b = learners is not None or bool(dr_bases) or bool(representation_term)
    if paper_b:
        classifiers, learners, est_kw, est_record = estimator_setup(
            classifiers, panel, only_panel, dr, learners, dr_bases, representation_term)
    elif panel:
        from neurocausalpfn.pfn.panel import REGRESSOR_PANEL, register_panel
        if dr and not any(p in REGRESSOR_PANEL for p in panel):
            sys.exit(f"--dr needs a panel member with a regressor ({sorted(REGRESSOR_PANEL)})")
        register_panel(list(panel), warm_up=True, regressors=dr)
        classifiers = (classifiers if not only_panel else
                       [c for c in classifiers if c not in gr.BUILTIN_CLASSIFIERS]) + list(panel)
    elif dr and not gr.REGRESSORS:
        sys.exit("--dr needs --panel tabpfn (the DR-learner's final stage uses TabPFN's regressor)")
    if not paper_b:
        learners = ("one", "two") + (("dr",) if dr else ())

    if groups_csv and fold_table_csv:
        sys.exit("--groups and --fold-table are exclusive: the table already fixes the folds")
    if score_on not in SCORE_ON:
        sys.exit(f"--score-on must be one of {SCORE_ON}")
    on_validation = score_on == "validation"
    if on_validation:
        if not validation_table_csv:
            sys.exit("--score-on validation needs --validation-table")
        if test_singles:
            sys.exit("--test-singles applies to the test folds; drop it with --score-on validation")
        if ensemble or ensemble_only:
            sys.exit("--score-on validation scores single folders; drop --ensemble")
        if with_volume or with_nmf:
            sys.exit("--with-volume / --with-nmf score the test folds; drop them with --score-on validation")
    if site_age_csv and (with_volume or with_nmf):
        sys.exit("--site-age adds site and age to the representations; drop --with-volume / --with-nmf")
    feat = SITE_AGE_TAG if site_age_csv else ""
    site_age_by_task: Dict[str, tuple] = {}
    validation_table = load_fold_table(validation_table_csv) if on_validation else None
    groups = load_groups(groups_csv)
    fold_table = load_fold_table(fold_table_csv)
    table_md5 = file_md5(fold_table_csv) if fold_table_csv else None
    # patient groups for --test-singles come from the fold table when one is given
    group_of = groups if fold_table is None else {k: (g, r) for k, (g, r, _f) in fold_table.items()}
    dirs = modality_dirs(data_dir)
    pairs = gr.load_atlas_pairs(atlas_dir, modality)
    scenario = dict(gr.HEADLINE_SCENARIOS[scenario_name])
    summaries = []
    labels_by_task: Dict[str, object] = {}
    files_by_task: Dict[str, List[str]] = {}

    for meta, unit_dirs in ensemble_units(rep_dirs, ensemble, ensemble_only):
        rep_dir = unit_dirs[0]
        task = meta.get("task", "disconnectome")
        if task not in files_by_task:
            images_dir = task_dir(dirs, task)
            files_by_task[task] = list_images(images_dir)
            if not files_by_task[task]:
                sys.exit(f"no images under {images_dir}")
            labels_by_task[task] = (cached_labels(files_by_task[task], pairs, images_dir, modality,
                                                  os.path.join(out_root, "labels"), construct)
                                    if construct else
                                    cached_labels(files_by_task[task], pairs, images_dir,
                                                  modality, os.path.join(out_root, "labels")))
            if labels_only:
                print(f"labels ready for {task} ({modality}"
                      + (f", {construct}" if construct else "") + f"): {len(files_by_task[task])} images",
                      flush=True)
                continue
        if labels_only:
            continue
        files, labels = files_by_task[task], labels_by_task[task]
        if site_age_csv and task not in site_age_by_task:
            site_age_by_task[task] = load_site_age(site_age_csv, files)
        n_folds = int(meta.get("n_folds", 10))
        lookup = fold_lookup(rep_dir, len(files)) if len(unit_dirs) == 1 else \
            ensemble_lookup([fold_lookup(d, len(files)) for d in unit_dirs])
        if lookup.n_folds != n_folds:
            sys.exit(f"{rep_dir}: {lookup.n_folds} folds stored, meta says {n_folds}")
        folds, protocol = unit_folds(meta, rep_dir, files, groups, fold_table, table_md5,
                                     test_singles, group_of)
        if on_validation:
            # the fold source was checked above; the folds and latents scored
            # are the validation pseudo-folds (test folds on neither side)
            folds, lookup = validation_folds(rep_dir, [os.path.basename(f) for f in files],
                                             validation_table, n_validation, meta)
            protocol += "-validation"
            print(f"scored on the validation images: {sum(len(te) for _, te in folds)} over "
                  f"{len(folds)} pseudo-folds; the test folds are used on neither side", flush=True)
        sa_info = {}
        if site_age_csv:
            site, age, sa_info = site_age_by_task[task]
            lookup = with_site_age(lookup, site, age)
            protocol += feat
            print(f"site and age added to every latent ({len(sa_info['site_codes'])} site codes "
                  f"+ standardised age, fitted on each training side)", flush=True)
        if ctag:
            protocol += ctag
            print(f"trial built another way: {construct_record}", flush=True)
        if ptag:
            protocol += ptag
            print(f"scenario {scenario_name}: DR- and X-learners with the {propensity} propensity "
                  f"(clipped to [0.05, 0.95])", flush=True)
        if redraw:
            protocol += f"+redraw{int(redraw)}" + (f"x{float(redraw_subset):g}"
                                                   if float(redraw_subset) != 1.0 else "")
            print(f"Monte Carlo redraw {int(redraw)}: allocations from their own seed stream"
                  + (f", {float(redraw_subset):g} of each trial's training patients"
                     if float(redraw_subset) != 1.0 else ", every training patient"), flush=True)
        channel = meta.get("channel", "primary")
        name = f"{meta['eid']}|{meta['label']}|seed{meta['seed']}|{meta.get('budget', 'chain')}|{channel}|{protocol}"
        print(f"scoring {name} ({task} task, {modality}, {scenario_name}) ...", flush=True)
        preds = [] if save_predictions else None
        extra = {"collect_preds": preds} if save_predictions else {}
        res = gr.evaluate_representation(lookup, labels, pairs, scenario,
                                         n_folds=n_folds, deficits=deficits, folds=folds,
                                         classifiers=classifiers, learners=learners,
                                         dr_folds=dr_folds, dr_seed=dr_seed, **extra, **rd_kw,
                                         **est_kw, **rule_kw, **prop_kw)
        res.insert(0, "representation", name)
        agg = gr.headline_row(res)
        row = {"representation": name, "eid": meta["eid"], "label": meta["label"],
               "seed": int(meta["seed"]), "budget": meta.get("budget", "chain"),
               "channel": channel, "protocol": protocol, "task": task, "modality": modality,
               **agg, **scenario}
        if sa_info:
            row["extra_features"] = "site,age"
            row["site_age_sha256"] = sa_info["site_age_sha256"]
        row.update(rd_kw)
        row.update(construct_record)
        if est_record:
            row.update({k: ",".join(v) if isinstance(v, list) else v for k, v in est_record.items()})
        row.update(effect_record)
        if prop_kw and len(res) and "alloc_auc" in res.columns:
            per_trial = res.groupby(["deficit", "fold"])[["alloc_auc", "alloc_auc_true", "share_clipped"]].first()
            row.update({"propensity": propensity, "scenario_name": scenario_name,
                        "alloc_auc_mean": float(per_trial["alloc_auc"].mean()),
                        "alloc_auc_true_mean": float(per_trial["alloc_auc_true"].mean()),
                        "share_clipped_mean": float(per_trial["share_clipped"].mean())})
            print(f"  allocation predicted from the latents: cross-fitted AUC {row['alloc_auc_mean']:.3f} "
                  f"(true propensity {row['alloc_auc_true_mean']:.3f}); clipped share "
                  f"{row['share_clipped_mean']:.3f}", flush=True)

        out_dir = os.path.join(out_root, "replica", meta["eid"],
                               str(meta["label"]).replace("/", "_"), f"seed{meta['seed']}",
                               channel + feat + ctag + ptag + rd_tag + ("-singles" if test_singles else "")
                               + ("-validation" if on_validation else ""))
        os.makedirs(out_dir, exist_ok=True)
        res.to_csv(os.path.join(out_dir, "replica_results.csv"), index=False)
        if save_predictions:
            P = pd.DataFrame(preds)
            P.insert(0, "representation", name)
            P.to_csv(os.path.join(out_dir, "replica_predictions.csv.gz"), index=False)
        pd.DataFrame([row]).to_csv(os.path.join(out_dir, "replica_headline.csv"), index=False)
        # which images this read used (César, 22 Dec 2026)
        write_json(os.path.join(out_dir, "images_scored.json"),
                   scoring_log(name, protocol, [os.path.basename(f) for f in files], folds,
                               extra={"rep_dirs": list(unit_dirs), "task": task, "modality": modality,
                                      **({"extra_features": ["site", "age"],
                                          "site_age_sha256": sa_info["site_age_sha256"],
                                          "site_codes": sa_info["site_codes"]} if sa_info else {}),
                                      **rd_kw, **est_record, **construct_record,
                                      **({"propensity": propensity, "scenario_name": scenario_name}
                                         if prop_kw else {}),
                                      **({"effect_estimators": effect_record["effect_estimators"].split(","),
                                          "effect_settings": json.loads(effect_record["effect_settings"])}
                                         if effect_record else {})}))
        print(f"  {name}: PEHE paper {row.get('pehe_paper_mean', float('nan')):.3f}  "
              f"(code-scale {agg['pehe_mean']:.3f}, {agg['classifier']}/{agg['learner']}, "
              f"{agg['n_deficits']} deficits) -> {out_dir}")
        summaries.append(row)

    if labels_only:
        return summaries
    if with_volume or with_nmf:
        # reference points on the same folds, task = first rep's task
        task = next(iter(files_by_task))
        files, labels = files_by_task[task], labels_by_task[task]
        ref_names = [os.path.basename(f) for f in files]
        if fold_table is not None:
            ref_folds = all_folds(len(files), 10, names=ref_names, fold_table=fold_table)
            ref_protocol = "table"
        else:
            ref_folds = all_folds(len(files), 10, names=ref_names,
                                  groups=groups, mode="giles") if groups is not None else None
            ref_protocol = "grp-giles" if groups is not None else "img"
        if test_singles:
            ref_folds = restrict_test(ref_folds if ref_folds is not None
                                      else all_folds(len(files), 10), singles_mask(ref_names, group_of))
            ref_protocol += "-singles"
        reps: Dict = {}
        if with_volume:
            v = labels["vol"].to_numpy(dtype=float)
            reps["volume"] = v[:, None] / max(v.max(), 1.0)
        if with_nmf:
            reps["nmf50_perfold"] = _nmf_perfold(files)
        for name, Z in reps.items():
            res = gr.evaluate_representation(Z, labels, pairs, scenario, n_folds=10, folds=ref_folds)
            res.insert(0, "representation", name)
            agg = gr.headline_row(res)
            row = {"representation": name, "eid": "ref", "label": name, "seed": 0,
                   "budget": "-", "channel": "-", "protocol": ref_protocol, "task": task,
                   "modality": modality, **agg, **scenario}
            out_dir = os.path.join(out_root, "replica", "ref", name + ("-singles" if test_singles else ""))
            os.makedirs(out_dir, exist_ok=True)
            res.to_csv(os.path.join(out_dir, "replica_results.csv"), index=False)
            pd.DataFrame([row]).to_csv(os.path.join(out_dir, "replica_headline.csv"), index=False)
            write_json(os.path.join(out_dir, "images_scored.json"),
                       scoring_log(name, ref_protocol, ref_names,
                                   ref_folds if ref_folds is not None else all_folds(len(files), 10),
                                   extra={"task": task, "modality": modality}))
            print(f"  {name}: PEHE paper {row.get('pehe_paper_mean', float('nan')):.3f}")
            summaries.append(row)
    return summaries


def _nmf_perfold(files):
    """sklearn NMF-50 refitted on each fold's train side (the paper's protocol
    for the reductions; same as run_giles_replica.py --nmf-per-fold)."""
    import nibabel as nib
    from scipy import sparse
    from sklearn.decomposition import NMF

    rows, cols, shape = [], [], None
    for i, path in enumerate(files):
        img = nib.load(path).get_fdata()
        shape = img.shape
        nz = np.flatnonzero(img.ravel() > gr.DISCO_THRESH)
        rows.append(np.full(len(nz), i)); cols.append(nz)
    X = sparse.csr_matrix((np.ones(sum(map(len, cols)), dtype=np.float32),
                           (np.concatenate(rows), np.concatenate(cols))),
                          shape=(len(files), int(np.prod(shape))))
    k = min(50, len(files) - 1)

    def _refit(tr_idx, te_idx):
        m = NMF(n_components=k, init="nndsvd", max_iter=200, random_state=0, tol=1e-3)
        Ztr = m.fit_transform(X[tr_idx])
        return Ztr.astype(np.float32), m.transform(X[te_idx]).astype(np.float32)

    return _refit


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", nargs="+", required=True,
                    help="representation folders (each holding fold*.npz + meta.json)")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--atlas-dir", required=True, help="dir containing 2mm_parcellations/")
    ap.add_argument("--out-root", default="outputs_perfold")
    ap.add_argument("--modality", default="receptor", choices=["receptor", "genetics"])
    ap.add_argument("--scenario", default="ideal", choices=sorted(gr.HEADLINE_SCENARIOS))
    ap.add_argument("--deficits", type=int, nargs="*", default=None)
    ap.add_argument("--with-volume", action="store_true", help="also score the volume baseline")
    ap.add_argument("--with-nmf", action="store_true", help="also score per-fold NMF-50 (slow)")
    ap.add_argument("--groups", default=None,
                    help="the same filename,group,rank CSV the folds were trained with")
    ap.add_argument("--fold-table", default=None,
                    help="the same filename,group,rank,fold CSV the folds were trained with "
                         "(its md5 must equal the one stored in meta.json)")
    ap.add_argument("--estimators", nargs="*", default=[],
                    help="extra estimators: 'causalpfn' (off-the-shelf, fixed weights), a path to a trained "
                         "Neuro-Causal-PFN checkpoint (pfn.pt), or Paper B's further estimators (30 Dec 2026, "
                         "ncpfold.effect_estimators): causal_forest and bcf (in-context: one fit per trial and "
                         "fold), xgb_tuned and lr_tuned (tuned inside the training patients; scored with the "
                         "run's learners, e.g. --learners one two dr --dr-bases xgb_tuned lr_tuned)")
    ap.add_argument("--only-estimators", action="store_true",
                    help="score the --estimators alone (no logistic regression / extra trees)")
    ap.add_argument("--ensemble", action="store_true",
                    help="also score the seed ensemble of every group of --reps sharing "
                         "eid/label/budget/channel (latents concatenated fold by fold)")
    ap.add_argument("--ensemble-only", action="store_true",
                    help="with --ensemble: skip the single seeds")
    ap.add_argument("--panel", nargs="*", default=[],
                    help="tabular foundation models scored as classifiers, e.g. 'tabpfn' "
                         "(the primary fixed estimator: TabPFN one-model = S-learner)")
    ap.add_argument("--only-panel", action="store_true",
                    help="with --panel: drop the logistic regression and extra trees")
    ap.add_argument("--dr", action="store_true",
                    help="secondary analysis: also score the DR-learner (TabPFN classifier "
                         "probabilities as outcome models, TabPFN regressor as final stage, "
                         "propensity 0.5, cross-fitted); never selected for the headline")
    ap.add_argument("--dr-folds", type=int, default=5, help="cross-fitting folds of the DR-learner")
    ap.add_argument("--dr-seed", type=int, default=0, help="seed of the DR-learner's folds")
    ap.add_argument("--test-singles", action="store_true",
                    help="evaluate only patients with a single image (the paper's evaluation "
                         "set); training sides and stored folds unchanged, so no image of a "
                         "tested patient was ever in its fold's encoder")
    ap.add_argument("--score-on", default="test", choices=list(SCORE_ON),
                    help="test: the stored test folds (the decisive read); validation: the "
                         "validation images of --validation-table, test folds untouched")
    ap.add_argument("--validation-table", default=None,
                    help="the fold table whose fold -1 rows are the validation images")
    ap.add_argument("--n-validation", type=int, default=1291,
                    help="expected number of validation images (the run stops otherwise)")
    ap.add_argument("--save-predictions", action="store_true",
                    help="also write the per-image predictions (replica_predictions.csv.gz)")
    ap.add_argument("--site-age", default=None,
                    help="V10's label file (id,site,age): add V10's u (site one-hot, standardised "
                         "age, fitted on each training side) to every latent; folder tag +siteage")
    ap.add_argument("--redraw", type=int, default=0,
                    help="Monte Carlo redraw r >= 1 of every virtual trial: allocations from "
                         "redraw r's own seed stream, the same for every encoder; folder tag "
                         "-redraw<r> (0, the default, is the original read)")
    ap.add_argument("--redraw-subset", type=float, default=1.0,
                    help="with --redraw: enrol only this fraction of each trial's training "
                         "patients, drawn without replacement by fold, deficit and redraw; "
                         "folder tag -sub<pct>")
    ap.add_argument("--learners", nargs="*", default=None, choices=list(LEARNERS),
                    help="Paper B: the learners to score (one = S, two = T, dr, x = X-learner); "
                         "default one two (+ dr with --dr). E.g. '--learners x dr' adds estimators "
                         "beside an earlier S/T run without refitting it")
    ap.add_argument("--dr-bases", nargs="+", default=[],
                    help="Paper B: the bases that get the DR-learner (default: TabPFN, as --dr always "
                         "did), from logistic_regression, extra_trees, tabpfn, tabicl")
    ap.add_argument("--representation-term", nargs="?", const="tabpfn", default=None,
                    help="Paper B: per trial, a regressor (default tabpfn) fitted to the TRUE effect of "
                         "the training images on their latents, predicting the evaluation images "
                         "(M-e, rows learner 'oracle', analysis 'bound')")
    ap.add_argument("--voxel-cut", type=float, default=None,
                    help="Paper A construct shift: binarise the maps at this value instead of 0.5 "
                         "(enrolment and effect); folder tag +vc<V>")
    ap.add_argument("--half-cut", type=float, default=None,
                    help="Paper A construct shift: a half counts as covered above this fraction instead of "
                         "0.05 (enrolment and effect; also the cut of the graded coverage rules); tag +hc<H>")
    ap.add_argument("--graded-map", action="store_true",
                    help="Paper A construct shift: a half's coverage from the map itself, without "
                         "binarising it; tag +gmap")
    ap.add_argument("--rule", default=None,
                    help="Paper A: replace each enrolled lesion's true effect and the outcome draws by a "
                         "trial rule (volume_threshold, volume_graded, centroid_threshold, centroid_graded, "
                         "coverage_s1 .. coverage_s4, null); ideal scenario only; tag +<rule>")
    ap.add_argument("--labels-only", action="store_true",
                    help="compute (or read) the label table of the options given, then stop")
    ap.add_argument("--propensity", default="fixed", choices=["fixed", "estimated", "simulator"],
                    help="Paper B: the DR- and X-learners' propensity: fixed 0.5 (default), estimated from "
                         "the latents (cross-fitted logistic regression) or the simulator's true one (simulator), both "
                         "clipped to [0.05, 0.95]; allows them under location bias; tag +<scenario>+prop_<v>")
    args = ap.parse_args(argv)
    score_reps(args.reps, args.data_dir, args.atlas_dir, args.out_root, modality=args.modality,
               scenario_name=args.scenario, deficits=args.deficits,
               with_volume=args.with_volume, with_nmf=args.with_nmf, groups_csv=args.groups,
               test_singles=args.test_singles, estimators=args.estimators,
               only_estimators=args.only_estimators, ensemble=args.ensemble,
               ensemble_only=args.ensemble_only, fold_table_csv=args.fold_table,
               panel=args.panel, only_panel=args.only_panel, dr=args.dr,
               dr_folds=args.dr_folds, dr_seed=args.dr_seed, score_on=args.score_on,
               validation_table_csv=args.validation_table, n_validation=args.n_validation,
               save_predictions=args.save_predictions, site_age_csv=args.site_age,
               redraw=args.redraw, redraw_subset=args.redraw_subset, learners=args.learners,
               dr_bases=args.dr_bases, representation_term=args.representation_term,
               voxel_cut=args.voxel_cut, half_cut=args.half_cut, graded_map=args.graded_map,
               rule=args.rule, labels_only=args.labels_only, propensity=args.propensity)


if __name__ == "__main__":
    main()
