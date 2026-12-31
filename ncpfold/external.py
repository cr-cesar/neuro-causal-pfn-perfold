"""External read of Paper A (Phase 1b), 27 Dec 2026: encode the pooled
external maps with each fold's trained encoder and score the registered
virtual trials on them.

    python -m ncpfold.external --reps <out>/<E>/<E>/seed<S>/folds \\
        --pool external_pool.tsv --data-dir "Full data" --atlas-dir data/atlases \\
        --fold-table fold_table_allsite.csv --labels-cache <dir> --out <dir> \\
        --panel tabpfn --only-panel --dr [--site-age labels_site_age_v10.csv]

One encoder-seed (one ``folds/`` folder) per call, in three steps:

1. Encode. For each fold k the encoder is rebuilt from the checkpoint that
   fold's training wrote (``load_fold_encoder``: the saved weights, loaded
   strictly; nothing is trained). It first re-encodes ``--check-n`` of the
   fold's own training maps and stops unless they match the latents stored
   at training (``--check-tol``, relative to the largest stored value). Then
   it encodes every scored map of the pool. Latents: ``<out>/latents``.
2. Score. Fold k's trial is the UCLH test read's: the stored training side
   of fold k with its stored latents, so the same slices, the same seeded
   allocation and outcomes and the same learners. Only the evaluation side
   changes: the pool's maps, encoded by fold k's encoder. Per-image
   predictions are kept (``collect_preds``), never printed.
3. Sets. From those predictions, for every named set of the pool (its
   ``in_<set>`` columns), pooled and by source: per deficit, the effect error
   of the S-learner (primary), the T-learner and the DR-learner (secondary),
   each the mean over folds of the fold's value on the set's patients, as the
   test read's ``dr_table``. Nothing is refitted: an evaluation patient never
   enters a fit, so a set's value is the one a run on that set alone gives.

The identifiable VAE (V10) reads site and age. The external rule of 27 Dec
2026 (``external_u``): a patient with an age is encoded as a UCLH patient and
as a King's patient and the two latents are averaged with the training shares
of the two sites (checked equal to one encoding with the shares as its site
input); a patient without an age takes the missing-age value of training.

Two options of 28 Dec 2026, both off by default (the read above is then
unchanged):

- ``--latents-from <dir>``: take the external latents an earlier external read
  of the same encoder-seed stored in ``<dir>/latents`` (checked against this
  pool: its digest and its list of maps) instead of encoding again. Nothing is
  encoded and no checkpoint is loaded; ``<dir>`` is only read, and ``--out``
  must be another folder.
- ``--site-age-features <label file>``: the base with site and age, the fair
  comparison for the identifiable VAE on the external read (validation: Board,
  26 Dec 17:52; UCLH test: 28 Dec 15:45). V10's u is appended to every latent
  before the learners, as ``score --site-age`` does: on fold k's training side
  from the label file, with the site categories and the age mean and standard
  deviation of that training side (``site_age.fit`` / ``transform``); on the
  external maps by the external rule above, in u itself: a map with an age
  gets the training shares of UCLH and King's in the two site columns and its
  standardised age; a map without one gets the missing-age site and the
  missing-age value, as V10 got. Because V10 reads u linearly (checked at
  every encoding), this u is exactly the input V10's encoder received. The
  encoder itself must not read u (V10 is refused). Outputs carry the
  ``+siteage`` tag (``<split>+siteage/``, ``ext_sets+siteage.csv``), and the
  sets table adds ``<set>_with_age`` (the set's maps that have an age).
- ``--v10-site uclh|kch`` (default ``shares``, the rule above; option of 28 Dec
  2026, the sensitivity left open on 23 Dec 01:11): the identifiable VAE only.
  Every external map with an age is encoded as a UCLH patient (``uclh``) or as
  a King's patient (``kch``) instead of the share-weighted mean of the two; a
  map without an age keeps the missing-age input of training (site 3, age
  66.65) under both settings. The setting is written into each fold's latents
  file and the encoding record, latents of one setting are never reused for
  another, and the outputs carry the tag ``+site_uclh`` / ``+site_kch``. Not
  with ``--latents-from`` (the latents must be encoded again) or with
  ``--site-age-features``.

Paper B's options (31 Dec 2026; as ``ncpfold.score`` has them), all off by default, and then every output file
is byte-identical to before:

- ``--learners {one,two,dr,x} ...``, ``--dr-bases B ...`` and ``--representation-term [REG]``: the X-learner, the
  DR-learner on any base with a regressor twin and the representation term M-e (``score.estimator_setup``).
  ``--panel`` with no member scores logistic regression and ExtraTrees alone (CPU).
- ``--estimators E ...`` (``--only-estimators``): estimators by name, through the generic hook
  ``ncpfold.estimator_hook``: a trained Neuro-CausalPFN checkpoint (``pfn.pt``; several as ``NAME=path/pfn.pt``,
  scored as ``pfn_NAME``; forward pass), ``causalpfn``, a kind registered with ``estimator_hook.register_kind``,
  or a plug-in ``NAME=module:attr[:ARG]`` whose factory returns either an in-context CATE estimator or a base
  model (classifier [+ regressor]) that the S/T/X/DR learners use. A checkpoint trained on one encoder-seed's
  latents belongs with that seed's read.
- ``--rule R``: the trial rule of ``trial_rules`` (e.g. ``coverage_s4``, the linear rule; ``null``), as
  ``score --rule``: same enrolment and the rule's true effect. Every fold's training side keeps exactly the
  UCLH read's trial (``ExternalRuleTrials``, audit of 31 Dec 2026): the rule's truth and common random numbers
  are taken over the training listing alone, as ``score`` takes them, so each training map has the allocation
  and outcome that read gives it. The external maps only get their true effect from the rule; they draw
  nothing. The rank rules (``volume_*``, ``centroid_*``) rank within one trial's table and have no effect
  defined for a map outside it: refused. The coverage rules read coverage labels (their own cache files;
  ``--labels-only --rule R`` writes them). Outputs carry ``+<rule>``.
- With any of these, ``ext_sets_all<tags>.csv`` adds one row per (set, source, split, deficit, classifier,
  learner): patients, folds, ``pehe_paper`` and ``mse`` (means over folds of the fold's value on the set's
  patients, as the sets table), with ``none/no_effect`` (predicting no effect) beside the fitted estimators.
  ``ext_sets<tags>.csv`` keeps its columns for the first panel member.

Nothing here prints an image name: counts and errors only.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import hashlib
import json
import os
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

SPLITS = ("receptor", "genetics")
LEARNER_COLS = {"one": "pehe_paper_s_learner_primary", "two": "pehe_paper_t_learner",
                "dr": "pehe_paper_dr_learner_secondary"}

# the external site rule of 27 Dec 2026 (registration Section 9's open item):
# the identifiable VAE's site codes in its label file (Board, 22 Dec 13:15)
SITE_UCLH, SITE_KCH, SITE_MISSING_AGE = 1.0, 2.0, 3.0
MISSING_AGE = 66.65
SHARES = {"uclh": 4181, "kch": 2393}          # acquisition sites of the 6,574 training maps
SITE_SETTINGS = ("shares", "uclh", "kch")    # --v10-site: the rule (default), or one site for every map


# --------------------------------------------------------------------------- #
# 1. The fold's trained encoder, rebuilt from its checkpoint
# --------------------------------------------------------------------------- #
# the maps of a folder as the encoder's dataset gives them, kept in memory
# for the job: the ten fold encoders of one run read the same external maps
_ITEMS: Dict[tuple, tuple] = {}


class _Items:
    """A dataset of already loaded items (same values, read once)."""

    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class FoldEncoder:
    """A trained fold encoder in eval mode: ``encode_dir(root, extras)``
    returns the latents of every map under ``root`` and their file names, in
    the order of the encoder's own dataset."""

    def __init__(self, kind: str, model, in_shape, batch_size: int, device,
                 make_dataset: Callable, encode_fn: Callable, readout=None, element=None,
                 checkpoint: str = ""):
        self.kind, self.model, self.in_shape = kind, model, tuple(in_shape)
        self.batch_size, self.device = int(batch_size), device
        self.make_dataset, self.encode_fn = make_dataset, encode_fn
        self.readout, self.element, self.checkpoint = readout, element, checkpoint

    @property
    def needs_u(self) -> bool:
        return bool(self.element is not None and getattr(self.element, "encode_keys", ()))

    def encode_dir(self, root: str, u: Optional[Dict[str, np.ndarray]] = None):
        from .encoders import encode_dataset

        key = (self.kind, os.path.realpath(root), self.in_shape, tuple(sorted(os.listdir(root))))
        if key not in _ITEMS:
            base, names = self.make_dataset(root)
            _ITEMS[key] = ([base[i] for i in range(len(base))], list(names))
        items, names = _ITEMS[key]
        ds = _Items(items)
        if self.needs_u:
            if u is None:
                raise ValueError(f"{self.kind}: this encoder reads site and age; none given")
            from neurocausalpfn.phase1b.train_addon import ExtrasView
            missing = [n for n in names if n not in u]
            if missing:
                raise ValueError(f"{len(missing)} maps have no site and age input")
            arr = np.stack([np.asarray(u[n], dtype=np.float32) for n in names])
            ds = ExtrasView(ds, {"u": arr}, ("u",))
        Z = encode_dataset(self.encode_fn, ds, self.batch_size, self.device)
        if self.readout is not None:
            Z = self.readout.transform(Z)
        return np.asarray(Z, dtype=np.float32), list(names)


def _load(path: str, device):
    import torch

    if not os.path.isfile(path):
        sys.exit(f"checkpoint missing: {path}")
    return torch.load(path, map_location=device, weights_only=False)


def _vae_disco(fold_dir, spec, device, **_):
    """E13a (the base) and O11 (its twin): the disconnectome VAE's posterior
    mean, the export of ``encoders._fusion_vae``."""
    from neurocausalpfn.vae.conv3d_vae import ConvVAE3D

    from .encoders import _lesion_dataset

    if spec.meta.get("fusion_mode", "both") != "disconnectome":
        raise NotImplementedError(f"{spec.label}: only disconnectome-only VAEs are wired")
    path = os.path.join(fold_dir, "disco", "vae_disconnectome.pt")
    ck = _load(path, device)
    cfg, v = ck["cfg"], ck["cfg"]["vae"]
    shape = tuple(int(s) for s in cfg["data"]["resolution"])
    model = ConvVAE3D(in_channels=int(ck.get("in_channels", 1)), zdim=int(v["zdim"]), in_shape=shape,
                      channels=tuple(v["channels"]), backbone=ck.get("backbone", v.get("backbone", "cnn")),
                      use_daft=bool(ck.get("use_daft", False)), n_clinical=int(ck.get("n_clinical", 0)),
                      use_ard=bool(ck.get("use_ard", False)))
    model.load_state_dict(ck["state_dict"])
    model = model.to(device).eval()
    seed = int(cfg.get("seed", 0))
    return FoldEncoder("fusion_vae", model, shape, v["batch_size"], device,
                       lambda root: _lesion_dataset({"x": root}, "x", shape, seed, binarize=False),
                       lambda items: model.encode_mean(items[0]), checkpoint=path)


def _addon(fold_dir, spec, device, atlas_dir: Optional[str] = None, **_):
    """The add-on runs (V2, V3, V3b, V4, V5, V5s3, V10, V11a, V11b): E1-bin
    plus the run's element, rebuilt as ``train_addon.run_addon`` builds it,
    the export of ``encoders._addon`` (V4 with its label hidden, V10 with u)."""
    from neurocausalpfn.phase1b.addons import make_element
    from neurocausalpfn.phase1b.train_addon import AddonModel
    from neurocausalpfn.vae.conv3d_vae import ConvVAE3D

    from .encoders import _lesion_dataset

    path = os.path.join(fold_dir, "addon.pt")
    ck = _load(path, device)
    cfg, v = ck["cfg"], ck["cfg"]["vae"]
    shape = tuple(int(s) for s in cfg["data"]["resolution"])
    kind = cfg["element"]["kind"]
    settings = copy.deepcopy(cfg["element"].get("settings", {}))
    labels = dict((ck.get("element") or {}).get("labels") or {})
    if kind == "coverage":
        # the head's targets need the atlas and the drawn groups at build time
        # only; the export (the posterior mean) reads neither. Paths written on
        # the training machine are replaced by this machine's, checked by md5.
        if atlas_dir:
            settings["atlas_dir"] = atlas_dir
        gf = settings.get("groups_file")
        if gf:
            from neurocausalpfn.phase1b.v11_groups import resolve_groups_file
            if not os.path.isfile(resolve_groups_file(gf)):
                from neurocausalpfn.experiments.registry import V11_GROUPS_FILE
                settings["groups_file"] = V11_GROUPS_FILE
    vae = ConvVAE3D(in_channels=1, zdim=int(v["zdim"]), in_shape=shape,
                    channels=tuple(v["channels"]), backbone=v["backbone"])
    el = make_element(kind, settings, cfg.get("run", spec.label))
    model = AddonModel(vae, el)
    el.setup(model.vae, shape, int(v["zdim"]), tuple(v["channels"]), v["backbone"])
    if kind == "coverage" and labels.get("groups"):
        got = getattr(el, "groups_record", None) or {}
        if got.get("md5") != labels["groups"].get("md5"):
            sys.exit(f"{spec.label}: the groups file found here is not the one the encoder trained with")
    if kind == "ivae":
        if not labels.get("site_categories"):
            sys.exit(f"{spec.label}: the checkpoint keeps no site and age statistics")
        el._state = dict(labels)
        el.build_u(len(labels["site_categories"]) + 1)
    model.load_state_dict(ck["state_dict"])
    model = model.to(device).eval()
    return FoldEncoder("addon", model, shape, v["batch_size"], device,
                       lambda root: _lesion_dataset({"x": root}, "x", shape, int(cfg.get("seed", 0)),
                                                    binarize=False),
                       lambda items: model.encode_z(items[0], *items[1:]), element=el, checkpoint=path)


def _predict(fold_dir, spec, device, **_):
    """V6: E1-bin's encoder trained to predict NIHSS (``train_predict``)."""
    from neurocausalpfn.phase1b.train_predict import NIHSSPredictor

    from .encoders import _disco_dataset

    path = os.path.join(fold_dir, "predict.pt")
    ck = _load(path, device)
    cfg, m = ck["cfg"], ck["cfg"]["model"]
    shape = tuple(int(s) for s in cfg["data"]["resolution"])
    model = NIHSSPredictor(shape, m["zdim"], m["channels"], m["backbone"],
                           n_out=len(cfg["label_columns"]))
    model.load_state_dict(ck["state_dict"])
    model = model.to(device).eval()
    return FoldEncoder("predict", model, shape, cfg["train"]["batch_size"], device,
                       lambda root: _disco_dataset({"disconnectomes": root}, shape),
                       lambda items: model.encode_z(items[0]), checkpoint=path)


def _yaware(fold_dir, spec, device, **_):
    """V6b, V7, V8 (``train_yaware``): the disconnectome encoder's code."""
    from neurocausalpfn.phase1b.train_yaware import YAwareModel

    from .encoders import _disco_dataset

    m0 = spec.meta
    name = ("regression" if m0.get("objective") == "regression"
            else "yaware_rebuild" if m0.get("rebuild") else "yaware")
    path = os.path.join(fold_dir, f"{name}.pt")
    ck = _load(path, device)
    cfg, m = ck["cfg"], ck["cfg"]["model"]
    shape = tuple(int(s) for s in cfg["data"]["resolution"])
    model = YAwareModel(shape, m["zdim"], m["channels"], m["backbone"], m["proj_dim"],
                        bool(m.get("rebuild", False)), cfg["loss"]["objective"],
                        len(cfg["label_columns"]))
    model.load_state_dict(ck["state_dict"])
    model = model.to(device).eval()
    return FoldEncoder("yaware", model, shape, cfg["train"]["batch_size"], device,
                       lambda root: _disco_dataset({"disconnectomes": root}, shape),
                       lambda items: model.encode_z(items[0]), checkpoint=path)


def _mae_pca(fold_dir, spec, device, **_):
    """V9: the masked autoencoder's patch codes read out by the fold's own
    principal components (``pca_readout.npz``, fitted on its training side)."""
    from neurocausalpfn.mae.model import HiEndMAE3D
    from neurocausalpfn.phase1b.readout import PatchPCA

    from .encoders import _encoding_dataset

    path = os.path.join(fold_dir, "mae.pt")
    ck = _load(path, device)
    cfg, m = ck["cfg"], ck["cfg"]["model"]
    shape = tuple(int(s) for s in cfg["data"]["resolution"])
    model = HiEndMAE3D(in_shape=shape, patch=m["patch"], embed_dim=m["embed_dim"], depth=m["depth"],
                       heads=m["heads"], decoder_dim=m["decoder_dim"], decoder_depth=m["decoder_depth"],
                       decoder_heads=m["decoder_heads"], zdim=m["zdim"], mask_ratio=m["mask_ratio"],
                       block=tuple(m["block"]), in_channels=int(ck["in_channels"]),
                       pooling=ck.get("pooling", m.get("pooling", "mean")),
                       latent_projection=bool(ck.get("latent_projection", m.get("latent_projection", True))))
    model.load_state_dict(ck["state_dict"])
    model = model.to(device).eval()
    pca_path = os.path.join(fold_dir, "pca_readout.npz")
    if not os.path.isfile(pca_path):
        sys.exit(f"read-out missing: {pca_path}")
    inp, seed = cfg["data"].get("input", "disconnectome"), int(cfg.get("seed", 0))
    if inp != "disconnectome":
        raise NotImplementedError(f"{spec.label}: only the disconnectome input is wired")
    return FoldEncoder("mae_pca", model, shape, cfg["train"]["batch_size"], device,
                       lambda root: _encoding_dataset({"disconnectomes": root}, inp, shape, seed),
                       lambda items: model.encode_z(items[0]), readout=PatchPCA.load(pca_path),
                       checkpoint=path)


LOADERS = {"fusion_vae": _vae_disco, "addon": _addon, "predict": _predict,
           "yaware": _yaware, "mae_pca": _mae_pca}


def run_spec(meta: Dict):
    from .catalogue import find_run

    return find_run(meta["eid"], label=meta.get("label"))


def load_fold_encoder(fold_dir: str, spec, device, atlas_dir: Optional[str] = None) -> FoldEncoder:
    if spec.kind not in LOADERS:
        raise NotImplementedError(f"{spec.label}: run kind {spec.kind!r} is not wired for the external read")
    return LOADERS[spec.kind](fold_dir, spec, device, atlas_dir=atlas_dir)


# --------------------------------------------------------------------------- #
# The external site rule (V10)
# --------------------------------------------------------------------------- #
def site_shares(label_csv: str) -> Dict[str, float]:
    """The two acquisition sites' shares of the training maps, from the
    identifiable VAE's own label file, checked against the rule's counts:
    King's maps carry site 2, UCLH maps site 1 (age recorded) or 3 (age
    missing, set to 66.65)."""
    n = {SITE_UCLH: 0, SITE_KCH: 0, SITE_MISSING_AGE: 0}
    bad_age = 0
    with open(label_csv, newline="") as f:
        for r in csv.DictReader(f):
            s = float(r["site"])
            if s not in n:
                sys.exit(f"site code {s} in the label file is not one of the rule's three")
            n[s] += 1
            if s == SITE_MISSING_AGE and abs(float(r["age"]) - MISSING_AGE) > 1e-9:
                bad_age += 1
    uclh, kch = n[SITE_UCLH] + n[SITE_MISSING_AGE], n[SITE_KCH]
    if bad_age or uclh != SHARES["uclh"] or kch != SHARES["kch"]:
        sys.exit(f"the label file gives UCLH {uclh}, King's {kch}, {bad_age} missing-age rows not at "
                 f"{MISSING_AGE}; the rule was fixed on {SHARES['uclh']} and {SHARES['kch']}")
    tot = float(uclh + kch)
    return {"uclh": uclh / tot, "kch": kch / tot}


def setting_shares(shares: Dict[str, float], setting: str = "shares") -> Dict[str, float]:
    """The weights of the "as UCLH" and "as King's" encodings under a
    ``--v10-site`` setting: the training shares (the rule, ``shares``), or the
    whole weight on one site (``uclh``, ``kch``)."""
    if setting == "shares":
        return shares
    if setting == "uclh":
        return {"uclh": 1.0, "kch": 0.0}
    if setting == "kch":
        return {"uclh": 0.0, "kch": 1.0}
    raise ValueError(f"--v10-site must be one of {SITE_SETTINGS}, got {setting!r}")


def latents_reusable(z, digest: str, names: Sequence[str], setting: str = "shares") -> bool:
    """Whether a stored external latents file can be reused: same pool, same
    maps, and the same ``--v10-site`` setting (a file without the key was
    written under the rule, ``shares``)."""
    stored = str(z["site_setting"]) if "site_setting" in z.files else "shares"
    return str(z["pool_sha1"]) == digest and list(z["names"]) == list(names) and stored == setting


def external_u(element, names: Sequence[str], ages: Sequence[float]) -> Tuple[Dict, Dict, np.ndarray]:
    """u for each external map under the rule: ``(u_a, u_b, has_age)``, u_a
    as UCLH and u_b as King's with the patient's age; without an age both
    are the missing-age value (site 3, age 66.65). The arithmetic is the
    encoder's own (``IVAEPrior._u`` with the checkpoint's statistics)."""
    ages = np.asarray(ages, dtype=np.float64)
    has = np.isfinite(ages)
    cats = set(float(c) for c in element.state()["site_categories"])
    if not {SITE_UCLH, SITE_KCH, SITE_MISSING_AGE} <= cats:
        sys.exit(f"the encoder's site categories {sorted(cats)} lack one of the rule's codes")

    def _u(site_code, age_vals):
        ids = [f"r{i}" for i in range(len(names))]
        table = {k: {"site": float(s), "age": float(a)} for k, s, a in zip(ids, site_code, age_vals)}
        return element._u(ids, table)

    age_used = np.where(has, ages, MISSING_AGE)
    ua = _u(np.where(has, SITE_UCLH, SITE_MISSING_AGE), age_used)
    ub = _u(np.where(has, SITE_KCH, SITE_MISSING_AGE), age_used)
    return dict(zip(names, ua)), dict(zip(names, ub)), has


def encode_with_rule(enc: FoldEncoder, root: str, names: Sequence[str], ages: Sequence[float],
                     shares: Dict[str, float], tol: float = 1e-4):
    """The rule's latent: shares-weighted mean of the two encodings; checked
    against one encoding with the shares as site input (the encoder reads u
    linearly, Board 23 Dec 01:11). Returns the latents in ``names`` order and
    the largest gap between the two ways."""
    ua, ub, _has = external_u(enc.element, names, ages)
    za, na = enc.encode_dir(root, ua)
    zb, nb = enc.encode_dir(root, ub)
    if na != nb:
        raise RuntimeError("the two encodings listed the maps in different orders")
    z = shares["uclh"] * za + shares["kch"] * zb
    um = {n: shares["uclh"] * ua[n] + shares["kch"] * ub[n] for n in names}
    zm, nm = enc.encode_dir(root, um)
    scale = max(1.0, float(np.abs(z).max()))
    gap = float(np.abs(z - zm).max()) / scale
    if gap > tol:
        sys.exit(f"the two-encoding average and the one-encoding share input differ by {gap:.2e} "
                 f"(relative), above {tol:g}: the encoder does not read u linearly")
    order = {n: i for i, n in enumerate(na)}
    return z[[order[n] for n in names]], gap


def external_site_age_u(ages: Sequence[float], st: Dict, shares: Dict[str, float]) -> np.ndarray:
    """V10's u for the external maps under the rule of 27 Dec, as extra
    scoring columns (``--site-age-features``): one column per site category
    of the training side (``site_age.fit``), then the standardised age. A map
    with an age: the UCLH and King's columns hold the two sites' training
    shares; a map without one: the missing-age site column holds 1 and the age
    is the missing-age value. This is the u V10's encoder received (the mean
    of the two encodings equals one encoding with this u)."""
    ages = np.asarray(ages, dtype=np.float64)
    has = np.isfinite(ages)
    cats = [float(c) for c in st["site_categories"]]
    need = {SITE_UCLH, SITE_KCH} | ({SITE_MISSING_AGE} if (~has).any() else set())
    absent = sorted(need - set(cats))
    if absent:
        sys.exit(f"--site-age-features: site codes {absent} are not on this training side")
    onehot = np.zeros((len(ages), len(cats)), dtype=np.float64)
    onehot[has, cats.index(SITE_UCLH)] = shares["uclh"]
    onehot[has, cats.index(SITE_KCH)] = shares["kch"]
    if (~has).any():
        onehot[~has, cats.index(SITE_MISSING_AGE)] = 1.0
    agez = (np.where(has, ages, MISSING_AGE) - st["age_mean"]) / st["age_sd"]
    return np.column_stack([onehot, agez]).astype(np.float32)


def with_site_age_features(folds, Zext: Dict[int, np.ndarray], site_dev: np.ndarray, age_dev: np.ndarray,
                           ages_ext: Sequence[float], shares: Dict[str, float]):
    """The folds' stored training latents and the external latents with u
    appended, fold by fold: u fitted on fold k's training side only, as
    ``site_age.with_site_age`` does for the validation and test reads."""
    from .site_age import fit, transform

    out_folds, out_ext = [], {}
    for k, (tr, te, Ztr) in enumerate(folds):
        st = fit(site_dev[tr], age_dev[tr])
        u_tr = transform(site_dev[tr], age_dev[tr], st)
        u_ext = external_site_age_u(ages_ext, st, shares)
        out_folds.append((tr, te, np.concatenate([Ztr, u_tr.astype(Ztr.dtype)], axis=1)))
        out_ext[k] = np.concatenate([Zext[k], u_ext.astype(Zext[k].dtype)], axis=1)
    return out_folds, out_ext


def with_age_sets(pool):
    """The pool with ``in_<set>_with_age`` added for every set: the set's maps
    that have an age (``--site-age-features`` reads them as a sensitivity)."""
    import pandas as pd

    p = pool.copy()
    has = pd.to_numeric(p["age"], errors="coerce").notna()
    for s in pool_sets(pool):
        p[f"in_{s}_with_age"] = ((p[f"in_{s}"] == 1) & has).astype(int)
    return p


def stored_external_latents(src: str, n_folds: int, digest: str, names: Sequence[str]):
    """The external latents an earlier external read stored in
    ``<src>/latents/fold<k>.npz``, checked against this pool (its digest and
    its list of maps). Returns them and each file's SHA-256 (16 characters)."""
    from .site_age import file_sha256

    Z, sha = {}, {}
    for k in range(n_folds):
        path = os.path.join(src, "latents", f"fold{k}.npz")
        if not os.path.isfile(path):
            sys.exit(f"--latents-from: fold {k} has no stored external latents")
        with np.load(path, allow_pickle=False) as z:
            if str(z["pool_sha1"]) != digest:
                sys.exit(f"--latents-from: fold {k}'s latents were encoded for another pool")
            if list(z["names"]) != list(names):
                sys.exit(f"--latents-from: fold {k}'s latents list other maps")
            Zk = z["Z"].copy()
        if not np.isfinite(Zk).all():
            sys.exit(f"--latents-from: fold {k}'s latents are not finite")
        Z[k], sha[k] = Zk, file_sha256(path)[:16]
    return Z, sha


# --------------------------------------------------------------------------- #
# Staging, labels, the check
# --------------------------------------------------------------------------- #
def stage(root: str, links: Dict[str, str]) -> str:
    """A folder holding exactly ``links`` (name -> target) as symlinks,
    rebuilt if it holds anything else."""
    os.makedirs(root, exist_ok=True)
    absent = sum(1 for t in links.values() if not os.path.isfile(t))
    if absent:
        sys.exit(f"{absent} of {len(links)} maps to stage are missing")
    have = set(os.listdir(root))
    if have != set(links) or any(os.path.realpath(os.path.join(root, n)) != os.path.realpath(t)
                                 for n, t in links.items()):
        for n in have:
            os.remove(os.path.join(root, n))
        for n, t in links.items():
            _link(os.path.abspath(t), os.path.join(root, n))
    return root


def _link(target: str, path: str) -> None:
    """A symlink; where the system refuses one (Windows without the right),
    a hard link, else a copy."""
    try:
        os.symlink(target, path)
    except OSError:
        try:
            os.link(target, path)
        except OSError:
            import shutil
            shutil.copyfile(target, path)


def labels_cached(files: Sequence[str], pairs, modality: str, cache_dir: str, tag: str,
                  options: Optional[Dict] = None):
    """``label_images`` of ``files`` (the trials' susceptibility labels),
    cached by the files' names; written atomically so parallel jobs never
    read a partial file. ``options`` (e.g. ``{"coverage": True}`` for the
    coverage rules) go to ``label_images`` and into the file name; without
    them the file is the one it always was."""
    import pandas as pd

    from neurocausalpfn.prior import giles_replica as gr

    os.makedirs(cache_dir, exist_ok=True)
    digest = hashlib.sha1("\n".join(os.path.basename(f) for f in files).encode()).hexdigest()[:10]
    options = dict(options or {})
    suffix = "".join(f"_{k}" for k in sorted(options))
    path = os.path.join(cache_dir, f"labels_{modality}_{tag}_{digest}{suffix}.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        if list(df["filename"]) != [os.path.basename(f) for f in files]:
            sys.exit(f"cached labels {path} do not list the same maps")
        return df
    df = gr.label_images(files, pairs, progress=False, **options)
    tmp = f"{path}.tmp{os.getpid()}"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return df


def check_fold(enc: FoldEncoder, k: int, dev_files: Sequence[str], tr_idx: np.ndarray, Ztr: np.ndarray,
               n_check: int, stage_root: str, tol: float, u_table: Optional[Dict] = None) -> float:
    """Re-encode ``n_check`` of the fold's training maps (spread over its
    training side) and compare with the latents stored at training. Returns
    the largest gap relative to the largest stored value; stops above ``tol``."""
    pos = np.unique(np.linspace(0, len(tr_idx) - 1, max(1, n_check)).round().astype(int))
    names = [os.path.basename(dev_files[int(tr_idx[p])]) for p in pos]
    root = stage(os.path.join(stage_root, f"check_fold{k}"),
                 {n: dev_files[int(tr_idx[p])] for n, p in zip(names, pos)})
    u = None
    if enc.needs_u:
        if u_table is None:
            sys.exit("the check of an encoder that reads site and age needs --site-age")
        from neurocausalpfn.phase1b.labels import image_id
        ids = [image_id(n) for n in names]
        u = dict(zip(names, enc.element._u(ids, u_table)))
    Z, got = enc.encode_dir(root, u)
    want = Ztr[[int(p) for p in pos]]
    order = {n: i for i, n in enumerate(got)}
    Z = Z[[order[n] for n in names]]
    gap = float(np.abs(Z - want).max()) / max(1.0, float(np.abs(want).max()))
    if not np.isfinite(gap) or gap > tol:
        sys.exit(f"fold {k}: the rebuilt encoder re-encodes its training maps {gap:.2e} away from the "
                 f"stored latents (relative; limit {tol:g}); the checkpoint is not the one that encoded")
    return gap


# --------------------------------------------------------------------------- #
# The pool
# --------------------------------------------------------------------------- #
def read_pool(path: str):
    """The pool written by ``ncpfold.external_pool``: one row per external
    map (name, source, disco, scored, age, in_<set> columns)."""
    import pandas as pd

    pool = pd.read_csv(path, sep="\t", dtype={"name": str, "source": str})
    need = {"name", "source", "disco", "scored", "age"}
    if not need <= set(pool.columns):
        sys.exit(f"{path}: needs columns {sorted(need)}")
    if pool["name"].duplicated().any():
        sys.exit(f"{path}: names are not unique")
    return pool


def pool_sets(pool) -> List[str]:
    return [c[3:] for c in pool.columns if c.startswith("in_")]


def pool_digest(pool) -> str:
    s = pool[pool["scored"] == 1]
    return hashlib.sha1("\n".join(f"{n}\t{d}" for n, d in zip(s["name"], s["disco"])).encode()).hexdigest()


# --------------------------------------------------------------------------- #
# 2-3. Scoring on the pool, then the sets
# --------------------------------------------------------------------------- #
def stored_folds(rep_dir: str, meta: Dict, dev_files: Sequence[str], fold_table, table_md5):
    """The test read's folds (fold source checked as ``score`` does) with each
    fold's stored training side and latents; stops unless stored fold k is
    the k-th fold of the table."""
    from .score import fold_lookup, unit_folds

    folds, _protocol = unit_folds(meta, rep_dir, dev_files, None, fold_table, table_md5, False, None)
    lookup = fold_lookup(rep_dir, len(dev_files))
    out = []
    for k, (tr, te) in enumerate(folds):
        path = os.path.join(rep_dir, f"fold{k}.npz")
        with np.load(path, allow_pickle=False) as z:
            if not (np.array_equal(z["te_idx"], te) and np.array_equal(z["tr_idx"], tr)):
                sys.exit(f"{path}: stored fold {k} is not the table's fold {k}")
            if "fold" in z.files and int(z["fold"]) != k:
                sys.exit(f"{path}: records fold {int(z['fold'])}")
        Ztr, _ = lookup(tr, te)
        out.append((tr, te, Ztr))
    return out


def score_pool(folds, Zext: Dict[int, np.ndarray], labels_dev, labels_ext, pairs, scenario,
               classifiers, learners, dr_folds=5, dr_seed=0, deficits=None, **kw):
    """Fold k: training side = the test read's (rows of ``labels_dev``, stored
    latents), evaluation side = every external row with fold k's latents.
    ``kw`` goes to ``evaluate_representation`` (Paper B's estimators, a rule)."""
    import pandas as pd

    from neurocausalpfn.prior import giles_replica as gr

    n_dev, n_ext = len(labels_dev), len(labels_ext)
    ext_rows = np.arange(n_dev, n_dev + n_ext)
    by_key = {}
    ext_folds = []
    for k, (tr, _te, Ztr) in enumerate(folds):
        if Zext[k].shape != (n_ext, Ztr.shape[1]):
            sys.exit(f"fold {k}: external latents {Zext[k].shape}, expected {(n_ext, Ztr.shape[1])}")
        by_key[hashlib.sha1(np.asarray(tr, dtype=np.int64).tobytes()).hexdigest()] = (k, Ztr, Zext[k])
        ext_folds.append((tr, ext_rows))
    if len(by_key) != len(folds):
        sys.exit("two folds share a training side")

    def _lookup(tr_idx, te_idx):
        hit = by_key.get(hashlib.sha1(np.asarray(tr_idx, dtype=np.int64).tobytes()).hexdigest())
        if hit is None or not np.array_equal(te_idx, ext_rows):
            sys.exit("requested split is not an external fold")
        return hit[1], hit[2]

    labels = pd.concat([labels_dev, labels_ext], ignore_index=True)
    preds: List[Dict] = []
    trials = (external_rule_trials(labels_dev, labels_ext) if kw.get("rule") is not None
              else contextlib.nullcontext())
    with trials:
        res = gr.evaluate_representation(_lookup, labels, pairs, scenario, n_folds=len(folds),
                                         folds=ext_folds, classifiers=classifiers, learners=learners,
                                         dr_folds=dr_folds, dr_seed=dr_seed, collect_preds=preds,
                                         deficits=deficits, **kw)
    return res, pd.DataFrame(preds)


class ExternalRuleTrials:
    """``trial_rules.RuleTrials`` for the external read (audit of 31 Dec 2026, point 1).

    The replica's label table is the training listing (rows ``0 .. n_dev - 1``, the UCLH read's table, in its
    order) followed by the external maps. A training row gets exactly the UCLH read's trial: its truth, its
    allocation and its outcome come from ``RuleTrials(rule, labels_dev, split, half_cut, redraw)``, the object
    ``score --rule`` builds over the same listing, so the common random numbers are indexed and drawn as there
    (drawing them over the longer table would shift every outcome stream). An external row gets only its true
    effect from the rule (``rule_truth`` over the external maps: the coverage rules and null are row by row);
    it draws nothing, since nothing is fitted on it."""

    def __init__(self, rule_trials_cls, rule: str, labels_dev, labels_ext, split: str, half_cut: float,
                 redraw: int = 0):
        from neurocausalpfn.prior import trial_rules as tr_rules
        if rule in tr_rules.RANK_RULES:
            raise ValueError(f"rank rule {rule!r}: no effect is defined for an external map")
        self.rule, self.half_cut, self.n_dev = rule, float(half_cut), len(labels_dev)
        self.dev = rule_trials_cls(rule, labels_dev, split, half_cut, redraw)
        self.labels_ext = labels_ext
        self._tau_ext: Dict[str, np.ndarray] = {}

    def ext_tau(self, deficit_name: str) -> np.ndarray:
        """The rule's effect over the external maps (nan off the trial's enrolment)."""
        if deficit_name not in self._tau_ext:
            from neurocausalpfn.prior import trial_rules as tr_rules
            m, tau, _p1, _p0 = tr_rules.rule_truth(self.rule, self.labels_ext, deficit_name, self.half_cut)
            full = np.full(len(self.labels_ext), np.nan)
            full[m] = tau
            self._tau_ext[deficit_name] = full
        return self._tau_ext[deficit_name]

    def slices(self, deficit_name: str, rows_tr, rows_te):
        """(y_true of the training rows, W, Y, y_true of the external rows), as ``RuleTrials.slices``."""
        rows_tr = np.asarray(rows_tr, dtype=np.int64)
        rows_te = np.asarray(rows_te, dtype=np.int64)
        if (rows_tr >= self.n_dev).any() or (rows_te < self.n_dev).any():
            raise ValueError("external read: training rows come from the training listing and evaluation "
                             "rows from the external maps")
        y_tr, W, Y, _ = self.dev.slices(deficit_name, rows_tr, rows_tr[:0])
        tau = self.ext_tau(deficit_name)[rows_te - self.n_dev]
        if np.isnan(tau).any():
            raise ValueError(f"{deficit_name}: an external row outside the trial's enrolment was asked for")
        return y_tr, W, Y, (tau + 1.0) / 2.0


@contextlib.contextmanager
def external_rule_trials(labels_dev, labels_ext):
    """While scoring, ``evaluate_representation(rule=...)`` builds ``ExternalRuleTrials`` instead of
    ``RuleTrials`` over the joined table (the core function is unchanged; restored on exit)."""
    from neurocausalpfn.prior import trial_rules as tr_rules

    original = tr_rules.RuleTrials
    n = len(labels_dev) + len(labels_ext)

    def build(rule, labels_df, split, half_cut=0.05, redraw=0):
        if len(labels_df) != n:
            raise ValueError(f"external read: label table of {len(labels_df)} rows, expected {n}")
        return ExternalRuleTrials(original, rule, labels_dev, labels_ext, split, half_cut, redraw)

    tr_rules.RuleTrials = build
    try:
        yield
    finally:
        tr_rules.RuleTrials = original


def set_table(preds_by_split: Dict[str, "object"], pool, classifier: str = "tabpfn",
              metric: str = "pehe_paper"):
    """One row per (set, source, split, deficit): patients, folds and the
    effect error of each learner, the mean over folds of the fold's value on
    the set's patients (the test read's per-trial value)."""
    import pandas as pd

    from neurocausalpfn.prior import giles_replica as gr

    sources = ["pooled"] + sorted(pool["source"].unique())
    rows = []
    for sname in pool_sets(pool):
        members = pool[(pool[f"in_{sname}"] == 1) & (pool["scored"] == 1)]
        for src in sources:
            keep = set(members["name"] if src == "pooled" else members.loc[members["source"] == src, "name"])
            for split, P in preds_by_split.items():
                Q = P[(P["classifier"] == classifier) & P["filename"].isin(keep)]
                for deficit, g in Q.groupby("deficit", sort=False):
                    row = {"set": sname, "source": src, "split": split, "deficit": deficit,
                           "n_patients": int(g["filename"].nunique()), "n_set": len(keep)}
                    folds_seen = None
                    for learner, col in LEARNER_COLS.items():
                        h = g[g["learner"] == learner]
                        if h.empty:
                            continue
                        per_fold = [float(gr.score_predictions(c["p1"].to_numpy(float), c["p0"].to_numpy(float),
                                                               c["y_true"].to_numpy(float))[metric])
                                    for _f, c in h.groupby("fold")]
                        row[col] = float(np.mean(per_fold))
                        folds = sorted(h["fold"].unique())
                        if folds_seen is not None and folds != folds_seen:
                            sys.exit(f"{split}/{deficit}: learners scored on different folds")
                        folds_seen = folds
                    row["n_folds"] = len(folds_seen or [])
                    rows.append(row)
    return pd.DataFrame(rows)


def set_table_all(preds_by_split: Dict[str, "object"], pool) -> "object":
    """Paper B's long sets table: one row per (set, source, split, deficit, classifier, learner) with the
    patients, the folds, ``pehe_paper`` and ``mse`` (each the mean over folds of the fold's value on the set's
    patients, as ``set_table``), plus ``none``/``no_effect``: predicting no effect (tau_hat = 0) on the same
    patients. Aggregates only."""
    import pandas as pd

    sources = ["pooled"] + sorted(pool["source"].unique())
    rows = []
    for sname in pool_sets(pool):
        members = pool[(pool[f"in_{sname}"] == 1) & (pool["scored"] == 1)]
        for src in sources:
            keep = set(members["name"] if src == "pooled" else members.loc[members["source"] == src, "name"])
            for split, P in preds_by_split.items():
                Q = P[P["filename"].isin(keep)]
                for (deficit, cname, learner), g in Q.groupby(["deficit", "classifier", "learner"], sort=False):
                    tau = 2.0 * g["y_true"].to_numpy(float) - 1.0
                    err = (g["p1"].to_numpy(float) - g["p0"].to_numpy(float) - tau) ** 2
                    per = pd.DataFrame({"fold": g["fold"].to_numpy(), "err": err, "tau2": tau ** 2})
                    by = per.groupby("fold")
                    rows.append({"set": sname, "source": src, "split": split, "deficit": deficit,
                                 "classifier": cname, "learner": learner,
                                 "analysis": str(g["analysis"].iloc[0]) if "analysis" in g else "",
                                 "n_patients": int(g["filename"].nunique()), "n_set": len(keep),
                                 "n_folds": int(by.ngroups),
                                 "pehe_paper": float(np.sqrt(by["err"].mean()).mean()),
                                 "mse": float(by["err"].mean().mean()),
                                 "_none_pehe": float(np.sqrt(by["tau2"].mean()).mean()),
                                 "_none_mse": float(by["tau2"].mean().mean())})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    key = ["set", "source", "split", "deficit"]
    none = t.groupby(key, sort=False).agg(n_patients=("n_patients", "max"), n_set=("n_set", "first"),
                                          n_folds=("n_folds", "max"), pehe_paper=("_none_pehe", "first"),
                                          mse=("_none_mse", "first")).reset_index()
    none["classifier"], none["learner"], none["analysis"] = "none", "no_effect", "reference"
    t = pd.concat([t.drop(columns=["_none_pehe", "_none_mse"]), none[t.columns.drop(["_none_pehe", "_none_mse"])]],
                  ignore_index=True)
    return t


def register_estimators(estimators: Sequence[str]) -> List[str]:
    """Register the ``--estimators`` entries in the replica through the generic hook (``ncpfold.estimator_hook``:
    ``causalpfn``, a trained Neuro-CausalPFN ``path/pfn.pt`` or ``NAME=path/pfn.pt``, a registered kind, or a
    plug-in ``NAME=module:attr``). Returns the classifier names; the records go to ``score_choices.json``."""
    from .estimator_hook import register

    names, records = register(estimators)
    _ESTIMATOR_RECORDS[:] = records
    return names


_ESTIMATOR_RECORDS: List[Dict] = []


def _file_md5(path: str) -> str:
    from .estimator_hook import file_md5
    return file_md5(path)


def rule_options(rule: Optional[str]):
    """(label options, evaluate_representation keywords without the split, tag) of ``--rule``."""
    if rule is None:
        return {}, {}, ""
    from neurocausalpfn.prior import giles_replica as gr
    from neurocausalpfn.prior import trial_rules as tr_rules
    if rule not in tr_rules.RULES:
        sys.exit(f"unknown --rule {rule!r}; choose from {list(tr_rules.RULES)}")
    if rule in tr_rules.RANK_RULES:
        sys.exit(f"--rule {rule}: a rank rule ranks the lesions of one trial's table; its effect on an external "
                 f"map is not defined (the external read takes the coverage rules and null)")
    opts = {"coverage": True} if rule in tr_rules.COVERAGE_LEVELS else {}
    return opts, {"rule": rule, "rule_half_cut": gr.ROI_THRESH}, f"+{rule}"


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def prepare_labels(pool_tsv: str, data_dir: str, atlas_dir: str, labels_cache: str, out: str,
                   modalities: Sequence[str] = SPLITS, rule: Optional[str] = None) -> Dict[str, int]:
    """The trials' labels of the training listing and of the pool's scored
    maps, for each split, written to the shared cache once before the
    encoder jobs start (they read it; none recomputes it). With ``rule``, the
    labels that rule reads (coverage labels for the coverage rules)."""
    from neurocausalpfn.prior import giles_replica as gr

    from .folds import list_images, modality_dirs, task_dir

    lopts = rule_options(rule)[0]
    pool = read_pool(pool_tsv)
    scored = pool[pool["scored"] == 1].reset_index(drop=True)
    root = stage(os.path.join(out, "stage", "external"), dict(zip(scored["name"], scored["disco"])))
    ext_files = [os.path.join(root, n) for n in scored["name"]]
    dev_files = list_images(task_dir(modality_dirs(data_dir), "disconnectome"))
    out_counts = {}
    for modality in modalities:
        pairs = gr.load_atlas_pairs(atlas_dir, modality)
        dl = (labels_cached(dev_files, pairs, modality, labels_cache, "dev", lopts) if lopts
              else labels_cached(dev_files, pairs, modality, labels_cache, "dev"))
        el = (labels_cached(ext_files, pairs, modality, labels_cache, "ext", lopts) if lopts
              else labels_cached(ext_files, pairs, modality, labels_cache, "ext"))
        cols = [c for c in el.columns if c.endswith("_W0") or c.endswith("_W1")]
        out_counts[modality] = {"dev": len(dl), "ext": len(el),
                                "ext_in_no_trial": int((el[cols].sum(axis=1) == 0).sum())}
        print(f"{modality}: labels of {len(dl)} training maps and {len(el)} external maps; "
              f"{out_counts[modality]['ext_in_no_trial']} external maps hit no network", flush=True)
    return out_counts


def _register_panel(panel: Sequence[str], dr: bool) -> None:
    """The tabular models as the scorer registers them (``score.score_reps``)."""
    from neurocausalpfn.pfn.panel import REGRESSOR_PANEL, register_panel

    if dr and not any(p in REGRESSOR_PANEL for p in panel):
        sys.exit(f"--dr needs a panel member with a regressor ({sorted(REGRESSOR_PANEL)})")
    register_panel(list(panel), warm_up=True, regressors=dr)


def run(rep_dir: str, pool_tsv: str, data_dir: str, atlas_dir: str, fold_table_csv: str,
        out: str, labels_cache: str, site_age: Optional[str] = None,
        modalities: Sequence[str] = SPLITS, panel: Sequence[str] = ("tabpfn",), only_panel: bool = True,
        dr: bool = True, dr_folds: int = 5, dr_seed: int = 0, scenario_name: str = "ideal",
        check_n: int = 8, check_tol: float = 1e-4, rule_tol: float = 1e-4, device: str = "auto",
        encode_only: bool = False, deficits: Optional[Sequence[int]] = None,
        latents_from: Optional[str] = None, site_age_features: Optional[str] = None,
        v10_site: str = "shares", learners: Optional[Sequence[str]] = None, dr_bases: Sequence[str] = (),
        representation_term: Optional[str] = None, rule: Optional[str] = None,
        estimators: Sequence[str] = (), only_estimators: bool = False) -> Dict:
    import pandas as pd

    from neurocausalpfn.prior import giles_replica as gr

    from .folds import file_md5, list_images, load_fold_table, modality_dirs, task_dir
    from .score import rep_meta

    meta = rep_meta(rep_dir)
    spec = run_spec(meta)
    if meta.get("channel") != "disconnectome" or meta.get("task", "disconnectome") != "disconnectome":
        sys.exit(f"{rep_dir}: the external read scores the disconnectome code of the disconnectome "
                 f"task; this folder holds channel {meta.get('channel')!r}")
    var_dir = os.path.dirname(os.path.abspath(rep_dir))
    n_folds = int(meta.get("n_folds", 10))
    os.makedirs(out, exist_ok=True)
    dev = None                                         # resolved when a fold is encoded (torch only then)

    pool = read_pool(pool_tsv)
    scored = pool[pool["scored"] == 1].reset_index(drop=True)
    digest = pool_digest(pool)
    stage_root = os.path.join(out, "stage")
    ext_root = stage(os.path.join(stage_root, "external"), dict(zip(scored["name"], scored["disco"])))
    ext_names = list(scored["name"])
    ext_files = [os.path.join(ext_root, n) for n in ext_names]

    dirs = modality_dirs(data_dir)
    dev_files = list_images(task_dir(dirs, meta.get("task", "disconnectome")))
    fold_table = load_fold_table(fold_table_csv)
    table_md5 = file_md5(fold_table_csv)
    folds = stored_folds(rep_dir, meta, dev_files, fold_table, table_md5)
    if len(folds) != n_folds:
        sys.exit(f"{rep_dir}: {len(folds)} folds, meta says {n_folds}")
    if latents_from and os.path.realpath(latents_from) == os.path.realpath(out):
        sys.exit("--out must be another folder than --latents-from: that read's files are only read")
    if site_age_features and str(meta.get("eid")) == "V10":
        sys.exit("--site-age-features: the identifiable VAE already reads site and age")
    if v10_site not in SITE_SETTINGS:
        sys.exit(f"--v10-site must be one of {SITE_SETTINGS}")
    if v10_site != "shares":
        if str(meta.get("eid")) != "V10":
            sys.exit("--v10-site sets the identifiable VAE's site input; this encoder does not read one")
        if latents_from:
            sys.exit("--v10-site: the latents must be encoded again under the setting; drop --latents-from")
        if site_age_features:
            sys.exit("--v10-site and --site-age-features do not go together")

    u_table, shares, ages = None, None, None
    record = {"eid": meta["eid"], "label": meta["label"], "seed": int(meta["seed"]), "kind": spec.kind,
              "pool_sha1": digest, "n_scored": len(ext_names), "fold_table_md5": table_md5,
              "folds": {}}
    lat_dir = os.path.join(out, "latents")
    os.makedirs(lat_dir, exist_ok=True)
    Zext: Dict[int, np.ndarray] = {}
    if latents_from:                                   # --latents-from: nothing is encoded
        Zext, record["latents_from_sha256"] = stored_external_latents(latents_from, n_folds, digest, ext_names)
        print(f"external latents of {n_folds} folds read from an earlier read; nothing encoded", flush=True)
    for k, (tr, _te, Ztr) in enumerate(folds):
        if k in Zext:
            continue
        path = os.path.join(lat_dir, f"fold{k}.npz")
        if os.path.exists(path):
            with np.load(path, allow_pickle=False) as z:
                if latents_reusable(z, digest, ext_names, v10_site):
                    Zext[k] = z["Z"].copy()
                    print(f"fold {k}: external latents already encoded ({Zext[k].shape[1]} dims)", flush=True)
                    continue
        if dev is None:
            if device == "cpu":
                dev = "cpu"                            # what resolve_device gives, without importing torch
            else:
                from neurocausalpfn.utils.runtime import resolve_device
                dev = resolve_device({"device": device})
        enc = load_fold_encoder(os.path.join(var_dir, f"fold{k}"), spec, dev, atlas_dir=atlas_dir)
        if site_age_features and enc.needs_u:
            sys.exit("--site-age-features: this encoder already reads site and age")
        if enc.needs_u and u_table is None:
            if not site_age:
                sys.exit(f"{spec.label} reads site and age: pass --site-age (its label file)")
            from neurocausalpfn.phase1b.labels import load_label_table
            trained_md5 = {v.get("md5") for e in (meta.get("training") or {}).get("encoders", [])
                           for v in (e.get("label_files") or {}).values() if v.get("md5")}
            if trained_md5 and file_md5(site_age) not in trained_md5:
                sys.exit(f"--site-age is not the label file {spec.label} trained with (md5 differs)")
            u_table = load_label_table(site_age, ["site", "age"])
            shares = site_shares(site_age)
            ages = pd.to_numeric(scored["age"], errors="coerce").to_numpy(float)
            record["site_rule"] = {"shares": shares, "n_with_age": int(np.isfinite(ages).sum()),
                                   "n_missing_age": int((~np.isfinite(ages)).sum())}
            if v10_site != "shares":
                record["site_rule"]["setting"] = v10_site
                record["site_rule"]["shares_used"] = setting_shares(shares, v10_site)
        gap = check_fold(enc, k, dev_files, tr, Ztr, check_n, stage_root, check_tol, u_table)
        if enc.needs_u:
            Z, rgap = encode_with_rule(enc, ext_root, ext_names, ages, setting_shares(shares, v10_site), rule_tol)
        else:
            Z, names = enc.encode_dir(ext_root)
            order = {n: i for i, n in enumerate(names)}
            Z, rgap = Z[[order[n] for n in ext_names]], None
        if not np.isfinite(Z).all():
            sys.exit(f"fold {k}: non-finite external latents")
        extra = {"site_setting": np.array(v10_site)} if v10_site != "shares" else {}
        np.savez_compressed(path, Z=Z.astype(np.float32), names=np.array(ext_names),
                            pool_sha1=np.array(digest), checkpoint=np.array(enc.checkpoint), **extra)
        Zext[k] = Z
        record["folds"][k] = {"check_gap": gap, "rule_gap": rgap, "dims": int(Z.shape[1])}
        print(f"fold {k}: check gap {gap:.1e}" + (f", rule gap {rgap:.1e}" if rgap is not None else "")
              + f"; {Z.shape[0]} external maps encoded ({Z.shape[1]} dims)", flush=True)
        del enc
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
    rec_path = os.path.join(out, "encode_record.json")
    if os.path.exists(rec_path):                       # a resumed run keeps the folds encoded before
        with open(rec_path) as f:
            old = json.load(f)
        if old.get("pool_sha1") == digest:
            record["folds"] = {**{int(k): v for k, v in old.get("folds", {}).items()}, **record["folds"]}
            record.setdefault("site_rule", old.get("site_rule"))
    with open(rec_path, "w") as f:
        json.dump(record, f, indent=1, default=str)
    if encode_only:
        return record

    paper_b = (learners is not None or bool(dr_bases) or bool(representation_term) or rule is not None
               or bool(estimators))
    est_kw: Dict = {}
    est_record: Dict = {}
    lopts, rule_kw, rtag = rule_options(rule)
    if paper_b:                                        # Paper B's options (31 Dec 2026)
        from .score import estimator_setup
        if rule is not None and scenario_name != "ideal":
            sys.exit("--rule draws its own outcomes with randomised allocation: use the ideal scenario")
        est_names = register_estimators(estimators)
        if only_estimators and not est_names:
            sys.exit("--only-estimators needs --estimators")
        base = est_names if only_estimators else ["logistic_regression", "extra_trees"] + est_names
        classifiers, learners, est_kw, est_record = estimator_setup(
            base, panel, only_panel and not only_estimators, dr, learners, dr_bases, representation_term)
        if only_estimators:
            classifiers = [c for c in classifiers if c not in gr.BUILTIN_CLASSIFIERS]
        if rule is not None:
            est_record["rule"] = rule
        if est_names:
            from . import effect_estimators
            est_record["estimators"] = est_names
            est_record["estimator_kinds"] = list(_ESTIMATOR_RECORDS)
            eff = effect_estimators.record(est_names)       # Paper B's further estimators: fixed settings
            if eff:
                est_record["effect_estimators"] = eff["effect_estimators"].split(",")
                est_record["effect_settings"] = json.loads(eff["effect_settings"])
    else:
        classifiers = list(panel) if only_panel else ["logistic_regression", "extra_trees"] + list(panel)
        if panel:
            _register_panel(list(panel), dr)
        elif dr:
            sys.exit("--dr needs --panel tabpfn")
        learners = ("one", "two") + (("dr",) if dr else ())
    classifier = panel[0] if panel else ("logistic_regression" if not paper_b or not classifiers
                                         else classifiers[0])
    scenario = dict(gr.HEADLINE_SCENARIOS[scenario_name])
    s_folds, s_ext, tag, sets_pool = folds, Zext, "", pool
    if v10_site != "shares":
        tag = f"+site_{v10_site}"
    if site_age_features:                              # the base with site and age (V10's u)
        from .site_age import SITE_AGE_TAG, file_sha256, load_site_age
        site_dev, age_dev, _info = load_site_age(site_age_features, dev_files)
        sa_shares = site_shares(site_age_features)
        ages_ext = pd.to_numeric(scored["age"], errors="coerce").to_numpy(float)
        s_folds, s_ext = with_site_age_features(folds, Zext, site_dev, age_dev, ages_ext, sa_shares)
        tag, sets_pool = SITE_AGE_TAG, with_age_sets(pool)
        sa_record = {"site_age_sha256": file_sha256(site_age_features)[:16], "shares": sa_shares,
                     "n_with_age": int(np.isfinite(ages_ext).sum()),
                     "n_missing_age": int((~np.isfinite(ages_ext)).sum()),
                     "extra_columns": int(s_ext[0].shape[1] - Zext[0].shape[1])}
        with open(os.path.join(out, f"score_record{tag}.json"), "w") as f:
            json.dump(sa_record, f, indent=1, default=str)
        print(f"site and age appended ({sa_record['extra_columns']} columns): {sa_record['n_with_age']} external "
              f"maps with an age, {sa_record['n_missing_age']} without", flush=True)
    tag += rtag
    # resuming into the same --out (audit of 31 Dec, point 7): a split already scored is reused only when it was
    # scored with the same choices; otherwise stop, rather than pair old predictions with new choices
    choices_path = os.path.join(out, f"score_choices{tag}.json")
    done = [m for m in modalities
            if all(os.path.exists(os.path.join(out, m + tag, fn))
                   for fn in ("replica_results.csv", "replica_predictions.csv.gz"))]
    if paper_b:
        est_record.update({"classifiers": list(classifiers), "scenario": scenario_name, "dr_folds": int(dr_folds),
                           "dr_seed": int(dr_seed),
                           "deficits": None if deficits is None else [int(d) for d in deficits]})
        if done:
            if not os.path.exists(choices_path):
                sys.exit(f"{out}: {', '.join(done)} already scored without Paper B's options; give another --out")
            with open(choices_path) as f:
                stored = json.load(f)
            if stored != json.loads(json.dumps(est_record, default=str)):
                diff = sorted(k for k in set(stored) | set(est_record)
                              if stored.get(k) != json.loads(json.dumps(est_record.get(k), default=str)))
                sys.exit(f"{out}: {', '.join(done)} already scored with other choices ({', '.join(diff)} differ "
                         f"from {os.path.basename(choices_path)}); give another --out")
        with open(choices_path, "w") as f:
            json.dump(est_record, f, indent=1, default=str)
    elif done and os.path.exists(choices_path):
        sys.exit(f"{out}: {', '.join(done)} already scored with Paper B's options ({os.path.basename(choices_path)}); "
                 f"give another --out")
    preds_by_split = {}
    for modality in modalities:
        sdir = os.path.join(out, modality + tag)
        res_path, pred_path = os.path.join(sdir, "replica_results.csv"), os.path.join(sdir, "replica_predictions.csv.gz")
        if os.path.exists(res_path) and os.path.exists(pred_path):
            print(f"{modality}: already scored", flush=True)
            preds_by_split[modality] = pd.read_csv(pred_path)
            continue
        pairs = gr.load_atlas_pairs(atlas_dir, modality)
        if lopts:
            labels_dev = labels_cached(dev_files, pairs, modality, labels_cache, "dev", lopts)
            labels_ext = labels_cached(ext_files, pairs, modality, labels_cache, "ext", lopts)
        else:
            labels_dev = labels_cached(dev_files, pairs, modality, labels_cache, "dev")
            labels_ext = labels_cached(ext_files, pairs, modality, labels_cache, "ext")
        print(f"{modality}: scoring {len(ext_names)} external maps on {n_folds} folds ...", flush=True)
        kw = dict(est_kw, **({**rule_kw, "rule_split": modality} if rule_kw else {}))
        res, preds = score_pool(s_folds, s_ext, labels_dev, labels_ext, pairs, scenario,
                                classifiers, learners, dr_folds, dr_seed, deficits, **kw)
        os.makedirs(sdir, exist_ok=True)
        res.insert(0, "representation", f"{meta['eid']}|{meta['label']}|seed{meta['seed']}|external{tag}")
        res.to_csv(res_path, index=False)
        preds.to_csv(pred_path, index=False, compression="gzip")
        preds_by_split[modality] = preds
        print(f"{modality}: {len(res)} result rows", flush=True)
    table = set_table(preds_by_split, sets_pool, classifier=classifier)
    table.insert(0, "encoder", meta["eid"])
    table.insert(1, "seed", int(meta["seed"]))
    table.to_csv(os.path.join(out, f"ext_sets{tag}.csv"), index=False)
    if paper_b:
        long = set_table_all(preds_by_split, sets_pool)
        long.insert(0, "encoder", meta["eid"])
        long.insert(1, "seed", int(meta["seed"]))
        long.to_csv(os.path.join(out, f"ext_sets_all{tag}.csv"), index=False)
        print(f"long sets table: {len(long)} rows, {long[['classifier', 'learner']].drop_duplicates().shape[0]} "
              f"estimators (no effect included)", flush=True)
    if paper_b and (table.empty or LEARNER_COLS["one"] not in table.columns):
        print(f"sets table: {len(table)} rows ({classifier}: no S-learner rows)", flush=True)
        return record
    main = table[(table["set"] == pool_sets(pool)[0]) & (table["source"] == "pooled")]
    print(f"sets table: {len(table)} rows; first set pooled: {main['deficit'].nunique()} deficits, "
          f"mean S-learner effect error {main[LEARNER_COLS['one']].mean():.4f}", flush=True)
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", default=None, help="one encoder-seed's folds/ folder (fold*.npz + meta.json)")
    ap.add_argument("--labels-only", action="store_true",
                    help="only write the trials' labels of the training and external maps to --labels-cache")
    ap.add_argument("--pool", required=True, help="the pool written by ncpfold.external_pool")
    ap.add_argument("--data-dir", required=True, help="the training tier folder the folds were built on")
    ap.add_argument("--atlas-dir", required=True)
    ap.add_argument("--fold-table", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels-cache", required=True, help="shared folder for the trials' labels")
    ap.add_argument("--site-age", default=None, help="the identifiable VAE's label file (id,site,age)")
    ap.add_argument("--modality", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    ap.add_argument("--panel", nargs="*", default=["tabpfn"])
    ap.add_argument("--only-panel", action="store_true")
    ap.add_argument("--dr", action="store_true")
    ap.add_argument("--dr-folds", type=int, default=5)
    ap.add_argument("--dr-seed", type=int, default=0)
    ap.add_argument("--check-n", type=int, default=8)
    ap.add_argument("--check-tol", type=float, default=1e-4)
    ap.add_argument("--rule-tol", type=float, default=1e-4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--encode-only", action="store_true")
    ap.add_argument("--deficits", type=int, nargs="*", default=None,
                    help="dry runs only: score these networks (1..16) instead of all 16")
    ap.add_argument("--latents-from", default=None,
                    help="an earlier external read's --out of the same encoder-seed: use the external "
                         "latents it stored (checked against this pool) instead of encoding again")
    ap.add_argument("--site-age-features", default=None,
                    help="the identifiable VAE's label file: append V10's u to every latent before the "
                         "learners (the base with site and age); outputs get the +siteage tag")
    ap.add_argument("--v10-site", default="shares", choices=list(SITE_SETTINGS),
                    help="the identifiable VAE only: encode every external map with an age as a UCLH "
                         "(uclh) or a King's (kch) patient instead of the training shares (shares, the "
                         "rule); outputs get the +site_<setting> tag")
    ap.add_argument("--learners", nargs="*", default=None, choices=["one", "two", "dr", "x"],
                    help="Paper B: the learners (one = S, two = T, dr, x = X-learner); default one two (+ dr with --dr)")
    ap.add_argument("--dr-bases", nargs="+", default=[],
                    help="Paper B: the bases that get the DR-learner (default TabPFN, as --dr), from "
                         "logistic_regression, extra_trees, tabpfn, tabicl")
    ap.add_argument("--representation-term", nargs="?", const="tabpfn", default=None,
                    help="Paper B: the representation term M-e, a regressor (default tabpfn) fitted to the true "
                         "effects of the training maps")
    ap.add_argument("--rule", default=None,
                    help="Paper B: a trial rule of trial_rules (coverage_s4 = the linear rule, null, ...); "
                         "ideal scenario only; outputs get +<rule>")
    ap.add_argument("--estimators", nargs="*", default=[],
                    help="Paper B: estimators by name (ncpfold.estimator_hook): path/pfn.pt (as pfn), "
                         "NAME=path/pfn.pt (as pfn_NAME; several), causalpfn, Paper B's further estimators "
                         "causal_forest, bcf, xgb_tuned, lr_tuned (ncpfold.effect_estimators; with "
                         "--dr-bases xgb_tuned lr_tuned for their DR-learner), a registered KIND[:ARG], or a "
                         "plug-in NAME=module:attr[:ARG]")
    ap.add_argument("--only-estimators", action="store_true",
                    help="with --estimators: no logistic regression / extra trees")
    a = ap.parse_args(argv)
    if a.labels_only:
        prepare_labels(a.pool, a.data_dir, a.atlas_dir, a.labels_cache, a.out, a.modality, rule=a.rule)
        return
    if not a.reps or not a.fold_table:
        ap.error("--reps and --fold-table are needed (except with --labels-only)")
    run(a.reps, a.pool, a.data_dir, a.atlas_dir, a.fold_table, a.out, a.labels_cache, a.site_age,
        a.modality, a.panel, a.only_panel, a.dr, a.dr_folds, a.dr_seed, check_n=a.check_n,
        check_tol=a.check_tol, rule_tol=a.rule_tol, device=a.device, encode_only=a.encode_only,
        deficits=a.deficits, latents_from=a.latents_from, site_age_features=a.site_age_features,
        v10_site=a.v10_site, learners=a.learners, dr_bases=a.dr_bases,
        representation_term=a.representation_term, rule=a.rule, estimators=a.estimators,
        only_estimators=a.only_estimators)


if __name__ == "__main__":
    main()
