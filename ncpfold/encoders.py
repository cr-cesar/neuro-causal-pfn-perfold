"""Train one variant's encoder(s) on a fold's train side and encode the whole
canonical listing with the frozen result.

Each trainer of the main package is called through its public ``run_*`` entry
point with its own ``full_config()``, exactly as the Phase-1 runner does, with
two differences only: the data roots point at the fold's symlink folders, and
nothing is exported by the trainer (the encoding is done here, over the full
listing, so both sides of the fold are encoded by the same frozen model).

Which weights encode: for the VAE family the best-validation checkpoint the
trainer wrote (``vae_<rep>.pt``, the same file the Phase-1 replica
certification exported from); for the other Phase 1 trainers their single
checkpoint (final epoch, the only one they keep).

Phase 1b checkpoint rule (approved 11 Dec 2026; main package
``utils.checkpoint_rule``): every Phase 1b run (V1 = E13a, V2 to V11b) encodes
with the epoch of lowest loss on a 10 % inner split of the fold's encoder
training maps, drawn before training from the recorded seed; the encoder
trains on the other 90 %. Under A5 the validation images are not in the
training folder, and the trainer also checks the held-out list against its
maps before it splits. ``meta.json`` records, per encoder, the best epoch,
every epoch's inner loss and the split (seed, sizes, sha1 of each part's file
names, whether the held-out list was checked).

Phase 1b (F6), ``options`` of ``train_and_encode``:
- ``outcome_csv`` / ``env_csv``: the label file (id,outcome) of the objectives
  that need one (E5b's PNS term, E9a/E9b's SupCon) and the environment file
  (id,env) of E10b. They are passed to the trainer, which refuses to train
  without them; in Phase 1 they were never passed and the trainers drew random
  labels and environments.
- ``input``: which map(s) the masked autoencoder and the conditional HVAE read
  ("lesion", Phase 1's default, "disconnectome" or "both"); the encoding pass
  reads the same map(s). The VAE family takes its input from the registry.
- ``pooling`` / ``latent_projection``: the masked autoencoder's export readout.
  Phase 1's (mean token through the untrained ``to_latent``) is refused.
- ``label_csv``: the Phase 1b label file (id, nihss[, age]) of V6, V6b, V7, V8;
  required by them; images without the needed labels are left out of
  training (and still encoded).
- ``rebuild_weight``: V8's frozen 1 : 1 weight from the pilot, or "init" (the
  default) to compute it at initialisation in this fold.
- ``term_weight``: the same for the added term of the add-on runs (V3, V3b,
  V4, V5, V5s3, V11a, V11b); ``atlas_dir``: the trial atlas folder V11 reads
  its targets from; ``v11_groups``: the groups file V11a/V11b read their
  training networks from (drawn by the main package's
  ``phase1b.v11_groups``; default the registry's path; the run refuses
  while the file does not exist).
Phase 1b runs (kinds ``predict``, ``yaware``, ``mae_pca``, ``addon``) take
their epochs from the registry (32), whatever the budget. The add-on runs
(V2, V3, V3b, V4, V5, V5s3, V10, V11a, V11b) are E1-bin plus one element,
trained by ``phase1b.train_addon`` on V1's own code path.
Before any latent is written, ``trained_check.assert_export_trained`` confirms
that every parameter the exported latent depends on was updated by training.
"""
from __future__ import annotations

import contextvars
import copy
import os
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from neurocausalpfn.data.nifti_dataset import (LesionMaskDataset,
                                               PairedLesionDisconnectomeDataset)
from neurocausalpfn.experiments.runner import RunSpec
from neurocausalpfn.utils.provenance import git_state
from neurocausalpfn.utils.runtime import resolve_device
from neurocausalpfn.utils.trained_check import assert_export_trained, example_inputs

from .folds import align_to_canonical, basenames

PUBLISHED_VAE_EPOCHS = 32          # the paper's cap (min 16 / max 32, early stop 4)
CHAIN_VAE_EPOCHS = 200

# Phase 1b (F6) options and the run kinds that use them
OPTION_KINDS = {"input": ("mae", "dscm", "contrastive"),
                "pooling": ("mae",), "latent_projection": ("mae",),
                "label_csv": ("predict", "yaware", "addon", "fusion_vae"), "rebuild_weight": ("yaware",),
                "term_weight": ("addon",), "atlas_dir": ("addon",), "v11_groups": ("addon",)}
PHASE1B_KINDS = ("predict", "yaware", "mae_pca", "addon")
INPUTS = ("lesion", "disconnectome", "both")
INPUT_CHANNEL = {"lesion": "lesion", "disconnectome": "disconnectome", "both": "both"}


def check_options(kind: str, options: Optional[Dict]) -> Dict:
    """The F6 options that apply to ``kind``; an input, pooling or projection
    switch given for a kind that has none is an error, not ignored."""
    options = {k: v for k, v in (options or {}).items() if v is not None}
    unknown = set(options) - set(OPTION_KINDS) - {"outcome_csv", "env_csv"}
    if unknown:
        raise ValueError(f"unknown option(s) {sorted(unknown)}")
    for key, kinds in OPTION_KINDS.items():
        if key in options and kind not in kinds:
            raise ValueError(f"option {key!r} does not apply to run kind {kind!r} "
                             f"(only {', '.join(kinds)})")
    if "input" in options and options["input"] not in INPUTS:
        raise ValueError(f"input must be one of {INPUTS}, got {options['input']!r}")
    return options


def runner_provenance() -> Dict:
    """This repository's commit and dirty flag, stored in every trainer cfg
    (hence in every checkpoint) next to the main package's own."""
    st = git_state(os.path.dirname(os.path.abspath(__file__)))
    return {"name": "ncpfold", "git_commit": st["git_commit"], "git_dirty": st["git_dirty"],
            "git_modified": st["git_modified"], "git_diff_md5": st["git_diff_md5"]}


# amendment A5: the images held out of this fold's encoder, set by
# train_and_encode for the duration of one call and written into every
# trainer config, hence (main package utils.provenance) into every checkpoint
_HELD_OUT: "contextvars.ContextVar[Optional[Dict]]" = contextvars.ContextVar("held_out", default=None)


def _stamp(cfg: Dict) -> None:
    """This repository's provenance and, under A5, the held-out images."""
    cfg["runner"] = runner_provenance()
    held = _HELD_OUT.get()
    if held is not None:
        cfg["held_out"] = dict(held)


def _note(record: Optional[Dict], model, checkpoint: str, export_path: List[str]) -> None:
    """What the fold's meta.json keeps about one trained encoder."""
    if record is None:
        return
    prov = dict(getattr(model, "checkpoint_provenance", None) or {})
    record.setdefault("encoders", []).append({
        "checkpoint": checkpoint,
        "trainer_seed": prov.get("seed"),
        "epochs_planned": prov.get("epochs_planned"),
        "epochs_completed": prov.get("epochs_completed"),
        "git_commit": prov.get("git_commit"), "git_dirty": prov.get("git_dirty"),
        "git_diff_md5": prov.get("git_diff_md5"),
        "label_files": prov.get("label_files", {}),
        "held_out_in_checkpoint": (prov.get("held_out") or {}).get("n"),   # A5, None when off
        "export_path_parameters": len(export_path),
        "export_path_trained": True,
        "checkpoint_rule": _rule_note(getattr(model, "checkpoint_rule", None)),
    })


def _rule_note(rule: Optional[Dict]) -> Optional[Dict]:
    """The Phase 1b checkpoint rule's record (None for Phase 1 trainers)."""
    if not rule:
        return None
    split = rule.get("inner_split", {})
    return {"best_epoch": rule.get("best_epoch"), "best_inner_loss": rule.get("best_inner_loss"),
            "inner_losses": list(rule.get("inner_losses", [])),
            "every_epoch_saved": rule.get("every_epoch_saved"),
            "inner_split": {k: split.get(k) for k in ("seed", "frac", "n_maps", "n_train", "n_inner",
                                                      "inner_files_sha1", "train_files_sha1",
                                                      "held_out_checked", "inner_loss_rng_seed")}}


def _check_and_note(model, ds, n_inputs: int, device, record, checkpoint: str, what: str) -> None:
    """Refuse to encode through parameters training did not update."""
    trained = getattr(model, "trained_parameter_names", None)
    if trained is None:
        raise RuntimeError(f"{what}: the trainer did not report its trained parameters; "
                           "the main package needs its Phase 1b (F6) update")
    inputs = example_inputs(ds, range(2), positions=tuple(range(n_inputs)), device=device)
    path = assert_export_trained(model, inputs, trained, what)
    _note(record, model, checkpoint, path)


# --------------------------------------------------------------------------- #
# Config helpers
# --------------------------------------------------------------------------- #
def apply_budget(cfg: Dict, budget: str) -> Dict:
    """``chain`` keeps every trainer's own epochs (the only change of the study
    is then the fold protocol); ``published`` caps the VAEs at 32 epochs and
    scales the other trainers by the same 32/200 ratio."""
    if budget == "chain":
        return cfg
    if budget != "published":
        raise ValueError(f"budget must be 'chain' or 'published', got {budget!r}")
    if "vae" in cfg:
        cfg["vae"]["epochs"] = min(int(cfg["vae"]["epochs"]), PUBLISHED_VAE_EPOCHS)
    if "train" in cfg and "epochs" in cfg["train"]:
        cfg["train"]["epochs"] = max(1, int(round(cfg["train"]["epochs"]
                                                  * PUBLISHED_VAE_EPOCHS / CHAIN_VAE_EPOCHS)))
    return cfg


def apply_overrides(cfg: Dict, overrides: Optional[Dict]) -> Dict:
    """Smoke/test knobs (resolution, epochs, batch_size, channels, device...).
    Never used on the cluster runs."""
    if not overrides:
        return cfg
    if "resolution" in overrides:
        cfg["data"]["resolution"] = [int(v) for v in overrides["resolution"]]
    for key in ("epochs", "batch_size"):
        if key in overrides:
            for sec in ("vae", "train"):
                if sec in cfg and key in cfg[sec]:
                    cfg[sec][key] = overrides[key]
    if "channels" in overrides:
        for sec in ("vae", "model"):
            if sec in cfg and "channels" in cfg[sec]:
                cfg[sec]["channels"] = [int(c) for c in overrides["channels"]]
    for key in ("device", "amp", "num_workers"):
        if key in overrides:
            cfg[key] = overrides[key]
    if "model" in overrides and "model" in cfg:
        cfg["model"].update(overrides["model"])
    return cfg


def _roots(cfg: Dict, fold_dirs: Dict[str, str], primary: str) -> None:
    cfg["data"]["n_synth"] = 0
    cfg["data"]["root"] = fold_dirs[primary]
    cfg["data"]["lesion_root"] = fold_dirs["lesions"]
    cfg["data"]["disconnectome_root"] = fold_dirs["disconnectomes"]


# --------------------------------------------------------------------------- #
# Encoding helpers
# --------------------------------------------------------------------------- #
@torch.no_grad()
def encode_dataset(fn: Callable, dataset, batch_size: int, device) -> np.ndarray:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    codes = []
    for batch in loader:
        items = list(batch) if isinstance(batch, (list, tuple)) else [batch]
        codes.append(fn([t.to(device) for t in items]).float().cpu().numpy())
    return np.concatenate(codes, axis=0)


def _lesion_dataset(full_dirs, kind: str, resolution, seed: int, binarize: bool, **kw):
    ds = LesionMaskDataset(root=full_dirs[kind], in_shape=tuple(resolution),
                           n_synth=0, seed=seed, binarize=binarize, **kw)
    if ds.synthetic or len(ds) == 0:
        raise FileNotFoundError(f"no images under {full_dirs[kind]}")
    return ds, basenames(ds.paths)


def _paired_dataset(full_dirs, resolution, seed: int, **kw):
    ds = PairedLesionDisconnectomeDataset(lesion_root=full_dirs["lesions"],
                                          disconnectome_root=full_dirs["disconnectomes"],
                                          in_shape=tuple(resolution), n_synth=0, seed=seed, **kw)
    if ds.synthetic or len(ds) == 0:
        raise FileNotFoundError("no paired images under the full data folders")
    return ds, basenames([lp for lp, _ in ds.pairs])


def _release(model) -> None:
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# Trainer adapters, one per RunSpec.kind
# --------------------------------------------------------------------------- #
def _vae_cfg(meta: Dict, rep: str, zdim: int, seed: int, out_dir: str,
             fold_dirs: Dict[str, str], budget: str, overrides, device: str,
             options: Optional[Dict] = None) -> Dict:
    from neurocausalpfn.train.train_vae import full_config

    if meta.get("use_daft"):
        raise NotImplementedError("DAFT conditioning (E8/E5c) needs the clinical CSV; not wired yet")
    cfg = full_config()
    cfg["seed"] = seed
    cfg["out_dir"] = out_dir
    cfg["export"] = False
    cfg["representation"] = rep
    cfg["device"] = device
    cfg["vae"]["zdim"] = int(zdim)
    cfg["vae"]["backbone"] = meta.get("backbone", "resnet")
    cfg["vae"]["w_dice"] = 1.0 if rep == "disconnectome" else float(meta.get("w_dice", 1.0))
    # E13a (E1-bin, Phase 1b V1): the contour term on the binarised
    # disconnectome, the KL weight and the post-warm-up checkpoint choice, set
    # only when the variant pins them, so every earlier variant is unchanged
    if rep == "disconnectome" and meta.get("disco_contour"):
        cfg["vae"]["disco_contour"] = float(meta["disco_contour"])
    if "beta_max" in meta:
        cfg["vae"]["beta_max"] = float(meta["beta_max"])
    if "select_after_warmup" in meta:
        cfg["vae"]["select_after_warmup"] = bool(meta["select_after_warmup"])
    if "checkpoint_rule" in meta:                    # V1 (E13a): the Phase 1b rule
        cfg["checkpoint_rule"] = meta["checkpoint_rule"]
    cfg["vae"]["use_daft"] = False
    cfg["vae"]["use_ard"] = bool(meta.get("use_ard", False))
    cfg["vae"]["use_pns"] = bool(meta.get("use_pns", False))
    cfg["vae"]["lambda_pns"] = float(meta.get("lambda_pns", 0.1))
    if cfg["vae"]["use_pns"]:
        cfg["outcome_csv"] = (options or {}).get("outcome_csv")   # required: no random label
    _stamp(cfg)
    _roots(cfg, fold_dirs, "lesions" if rep in ("lesion", "early_fusion") else "disconnectomes")
    return apply_overrides(apply_budget(cfg, budget), overrides)


def _run_vae_best(cfg: Dict, rep: str, device):
    from neurocausalpfn.train.train_vae import run_vae

    model, _ = run_vae(cfg)
    best = os.path.join(cfg["out_dir"], f"vae_{rep}.pt")
    if os.path.exists(best):
        ckpt = torch.load(best, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        # the trained set and provenance of the weights that will encode
        model.trained_parameter_names = frozenset(ckpt["trained_params"])
        model.checkpoint_provenance = ckpt["provenance"]
    return model.to(device).eval()


def train_subset_dirs(spec, fold_dirs: Dict[str, str], out_dir: str, options: Optional[Dict],
                      record: Optional[Dict]) -> Dict[str, str]:
    """O11 (the base encoder's twin): the fold's training folders cut to the
    maps the run named in ``train_subset["labels_of"]`` (V6) trains on,
    chosen by that run's own function (``train_predict._labelled_dataset``:
    the maps of its training folder with every one of its label columns in
    the label file), as symlinks under ``out_dir/train_subset``. Every other
    run: the fold's folders unchanged; a label file given to one of them is
    refused (it would not be read)."""
    subset = spec.meta.get("train_subset")
    label_csv = (options or {}).get("label_csv")
    if not subset:
        if label_csv:
            raise ValueError(f"{spec.label}: --label-csv is read only by the runs that train on labels "
                             "(and by O11, to pick V6's maps); this run would ignore it")
        return fold_dirs
    from neurocausalpfn.experiments.registry import get_experiment
    from neurocausalpfn.phase1b.data import map_names
    from neurocausalpfn.phase1b.train_predict import _labelled_dataset

    from .folds import _relink, file_md5

    of = subset["labels_of"]
    cols = list(get_experiment(of).params["label_columns"])
    root = fold_dirs["disconnectomes"]
    ids, _raw, counts = _labelled_dataset({"label_columns": cols, "label_csv": label_csv,
                                           "data": {"disconnectome_root": root}})
    keep = map_names(root, ids)
    dirs = {}
    for kind, src in fold_dirs.items():
        by_name = {n: os.path.realpath(os.path.join(src, n)) for n in os.listdir(src)}
        missing = [n for n in keep if n not in by_name]
        if missing:
            raise FileNotFoundError(f"{len(missing)} of {of}'s maps are missing from {src}")
        dst = os.path.join(out_dir, "train_subset", kind)
        _relink(dst, by_name, keep)
        dirs[kind] = dst
    if record is not None:
        import hashlib

        record["train_subset"] = {
            "labels_of": of, "label_columns": cols, "label_file_md5": file_md5(label_csv),
            "n_fold_training_maps": counts["n_maps"], "n_kept": len(keep),
            "kept_sha1": hashlib.sha1("\n".join(sorted(keep)).encode()).hexdigest(),
            "rule": f"the maps {of} trains on: its training folder's maps with every one of "
                    f"{cols} in the label file (train_predict._labelled_dataset)"}
    print(f"{spec.label}: trains on {len(keep)} of {counts['n_maps']} maps, those {of} trains on "
          f"({'+'.join(cols)} in the label file)", flush=True)
    return dirs


def _fusion_vae(spec, seed, fold_dirs, full_dirs, canonical, out_dir, budget, overrides, device,
                options=None, record=None):
    meta = spec.meta
    fold_dirs = train_subset_dirs(spec, fold_dirs, out_dir, options, record)
    fusion = meta.get("fusion_mode", "both")
    reps: List = []
    if fusion in ("both", "lesion"):
        reps.append(("lesion", "lesions", os.path.join(out_dir, "lesion"), meta["d_lesion"]))
    if fusion in ("both", "disconnectome"):
        reps.append(("disconnectome", "disconnectomes", os.path.join(out_dir, "disco"),
                     meta.get("d_disco", meta["d_lesion"])))
    out: Dict[str, np.ndarray] = {}
    for rep, kind, sub, zdim in reps:                    # lesion first, then disco (chain order)
        cfg = _vae_cfg(meta, rep, zdim, seed, sub, fold_dirs, budget, overrides, device, options)
        model = _run_vae_best(cfg, rep, device)
        ds, names = _lesion_dataset(full_dirs, kind, cfg["data"]["resolution"], seed,
                                    binarize=(rep == "lesion"))
        _check_and_note(model, ds, 1, device, record, f"{os.path.basename(sub)}/vae_{rep}.pt",
                        f"{spec.label} {rep} VAE latent")
        Z = encode_dataset(lambda items: model.encode_mean(items[0]), ds,
                           cfg["vae"]["batch_size"], device)
        out[rep] = align_to_canonical(Z, names, canonical)
        _release(model)
    if len(out) == 2:                                     # the chain's fused code, lesion first
        out["both"] = np.concatenate([out["lesion"], out["disconnectome"]], axis=1)
    return out


def _vae_single(spec, seed, fold_dirs, full_dirs, canonical, out_dir, budget, overrides, device,
                options=None, record=None):
    meta = spec.meta
    cfg = _vae_cfg(meta, "early_fusion", meta["d_lesion"], seed, out_dir, fold_dirs,
                   budget, overrides, device, options)
    model = _run_vae_best(cfg, "early_fusion", device)
    ds, names = _paired_dataset(full_dirs, cfg["data"]["resolution"], seed, stack_channels=True)
    _check_and_note(model, ds, 1, device, record, "vae_early_fusion.pt",
                    f"{spec.label} early-fusion VAE latent")
    Z = encode_dataset(lambda items: model.encode_mean(items[0]), ds,
                       cfg["vae"]["batch_size"], device)
    _release(model)
    return {"both": align_to_canonical(Z, names, canonical)}


def _dmvae(spec, seed, fold_dirs, full_dirs, canonical, out_dir, budget, overrides, device,
           options=None, record=None):
    from neurocausalpfn.train.train_dmvae import full_config, run_dmvae

    cfg = full_config()
    cfg["seed"], cfg["out_dir"], cfg["export"], cfg["device"] = seed, out_dir, False, device
    cfg["model"]["shared_dim"] = int(spec.meta["shared_dim"])
    cfg["model"]["private_dim"] = int(spec.meta["private_dim"])
    _stamp(cfg)
    _roots(cfg, fold_dirs, "lesions")
    cfg = apply_overrides(apply_budget(cfg, budget), overrides)
    model, _ = run_dmvae(cfg)
    model = model.to(device).eval()
    ds, names = _paired_dataset(full_dirs, cfg["data"]["resolution"], seed, stack_channels=False)
    _check_and_note(model, ds, 2, device, record, "dmvae.pt", f"{spec.label} DMVAE latent")
    Z = encode_dataset(lambda items: model.encode_z(items[0], items[1]), ds,
                       cfg["train"]["batch_size"], device)
    _release(model)
    return {"both": align_to_canonical(Z, names, canonical)}


def _contrastive(spec, seed, fold_dirs, full_dirs, canonical, out_dir, budget, overrides, device,
                 options=None, record=None):
    from neurocausalpfn.train.train_contrastive import full_config, run_contrastive

    options = options or {}
    cfg = full_config()
    cfg["seed"], cfg["out_dir"], cfg["export"], cfg["device"] = seed, out_dir, False, device
    if spec.meta.get("no_recon"):
        cfg["model"]["recon"] = False
    cfg["outcome_csv"] = options.get("outcome_csv")        # SupCon labels: required
    if options.get("input"):
        cfg["data"]["input"] = options["input"]           # the trainer accepts "both" only
    _stamp(cfg)
    _roots(cfg, fold_dirs, "lesions")
    cfg = apply_overrides(apply_budget(cfg, budget), overrides)
    model, _ = run_contrastive(cfg)
    model = model.to(device).eval()
    ds, names = _paired_dataset(full_dirs, cfg["data"]["resolution"], seed, stack_channels=False)
    _check_and_note(model, ds, 2, device, record, "contrastive.pt", f"{spec.label} contrastive Z")
    Z = encode_dataset(lambda items: model.encode_z(items[0], items[1]), ds,
                       cfg["train"]["batch_size"], device)
    _release(model)
    return {"both": align_to_canonical(Z, names, canonical)}


def _encoding_dataset(full_dirs, inp: str, resolution, seed: int, **kw):
    """The full listing in the map(s) a single-encoder trainer read."""
    if inp == "lesion":
        return _lesion_dataset(full_dirs, "lesions", resolution, seed, binarize=True, **kw)
    if inp == "disconnectome":
        return _lesion_dataset(full_dirs, "disconnectomes", resolution, seed, binarize=False, **kw)
    return _paired_dataset(full_dirs, resolution, seed, stack_channels=True, **kw)


def _mae(spec, seed, fold_dirs, full_dirs, canonical, out_dir, budget, overrides, device,
         options=None, record=None):
    from neurocausalpfn.train.train_mae import full_config, run_mae

    options = options or {}
    cfg = full_config()
    cfg["seed"], cfg["out_dir"], cfg["export"], cfg["device"] = seed, out_dir, False, device
    cfg["model"]["mask_ratio"] = float(spec.meta.get("mask_ratio", 0.75))
    cfg["train"]["lesion_weight"] = float(spec.meta.get("lesion_weight", 5.0))
    for key in ("pooling", "latent_projection"):
        if key in options:
            cfg["model"][key] = options[key]
    if "input" in options:
        cfg["data"]["input"] = options["input"]
    _stamp(cfg)
    _roots(cfg, fold_dirs, "lesions")
    cfg = apply_overrides(apply_budget(cfg, budget), overrides)
    model, _ = run_mae(cfg)
    model = model.to(device).eval()
    inp = cfg["data"].get("input", "lesion")
    ds, names = _encoding_dataset(full_dirs, inp, cfg["data"]["resolution"], seed)
    _check_and_note(model, ds, 1, device, record, "mae.pt", f"{spec.label} MAE latent")
    Z = encode_dataset(lambda items: model.encode_z(items[0]), ds, cfg["train"]["batch_size"], device)
    _release(model)
    return {INPUT_CHANNEL[inp]: align_to_canonical(Z, names, canonical)}


def _dscm(spec, seed, fold_dirs, full_dirs, canonical, out_dir, budget, overrides, device,
          options=None, record=None):
    from neurocausalpfn.train.train_dscm import full_config, run_dscm

    options = options or {}
    cfg = full_config()
    cfg["seed"], cfg["out_dir"], cfg["export"], cfg["device"] = seed, out_dir, False, device
    cfg["model"]["multi_env"] = bool(spec.meta.get("multi_env", False))
    cfg["model"]["use_ard"] = bool(spec.meta.get("use_ard", False))
    if cfg["model"]["multi_env"]:
        cfg["env_csv"] = options.get("env_csv")            # required: no random environment
    if "input" in options:
        cfg["data"]["input"] = options["input"]
    _stamp(cfg)
    _roots(cfg, fold_dirs, "lesions")
    cfg = apply_overrides(apply_budget(cfg, budget), overrides)
    model, _ = run_dscm(cfg)
    model = model.to(device).eval()
    inp = cfg["data"].get("input", "lesion")
    ds, names = _encoding_dataset(full_dirs, inp, cfg["data"]["resolution"], seed, with_clinical=True)
    _check_and_note(model, ds, 1, device, record, "dscm.pt", f"{spec.label} conditional HVAE latent")
    Z = encode_dataset(lambda items: model.encode_z(items[0]), ds, cfg["train"]["batch_size"], device)
    _release(model)
    return {INPUT_CHANNEL[inp]: align_to_canonical(Z, names, canonical)}


# --------------------------------------------------------------------------- #
# Phase 1b runs that replace E1-bin's objective (V6, V7, V8, V9)
# --------------------------------------------------------------------------- #
def _phase1b_epochs(cfg: Dict, meta: Dict, overrides) -> None:
    """The registry's epochs (32), whatever the budget; smoke overrides win."""
    cfg["train"]["epochs"] = int(meta.get("epochs", 32))
    if overrides and "epochs" in overrides:
        cfg["train"]["epochs"] = int(overrides["epochs"])


def _disco_dataset(full_dirs, resolution):
    from neurocausalpfn.phase1b.data import Phase1bMaps

    ds = Phase1bMaps(full_dirs["disconnectomes"], tuple(resolution))
    return ds, basenames(ds.disco_paths)


def _predict(spec, seed, fold_dirs, full_dirs, canonical, out_dir, budget, overrides, device,
             options=None, record=None):
    """V6: E1-bin's encoder trained only to predict the standardised NIHSS."""
    from neurocausalpfn.phase1b.train_predict import full_config, run_predict

    options = options or {}
    cfg = full_config()
    cfg["seed"], cfg["out_dir"], cfg["device"] = seed, out_dir, device
    cfg["label_csv"] = options.get("label_csv")            # required: no random label
    cfg["label_columns"] = list(spec.meta.get("label_columns", ["nihss"]))
    cfg["model"]["zdim"] = int(spec.meta.get("zdim", 50))
    cfg["data"]["disconnectome_root"] = fold_dirs["disconnectomes"]
    _stamp(cfg)
    cfg = apply_overrides(cfg, overrides)
    _phase1b_epochs(cfg, spec.meta, overrides)
    model, _ = run_predict(cfg)
    model = model.to(device).eval()
    ds, names = _disco_dataset(full_dirs, cfg["data"]["resolution"])
    _check_and_note(model, ds, 1, device, record, "predict.pt", f"{spec.label} NIHSS-predictor code")
    Z = encode_dataset(lambda items: model.encode_z(items[0]), ds, cfg["train"]["batch_size"], device)
    _release(model)
    return {"disconnectome": align_to_canonical(Z, names, canonical)}


def _yaware(spec, seed, fold_dirs, full_dirs, canonical, out_dir, budget, overrides, device,
            options=None, record=None):
    """V7 (and V8 with ``rebuild``): y-aware contrastive on NIHSS and age.
    V6b (``objective = "regression"``, amendment A2): the same run with a
    squared-error regression head on NIHSS and age in place of the y-aware
    loss; everything else, the exported code included, is V7's."""
    from neurocausalpfn.phase1b.train_yaware import full_config, run_yaware

    options = options or {}
    cfg = full_config()
    cfg["seed"], cfg["out_dir"], cfg["device"] = seed, out_dir, device
    cfg["label_csv"] = options.get("label_csv")            # required: no random label
    cfg["label_columns"] = list(spec.meta.get("label_columns", ["nihss", "age"]))
    cfg["model"]["zdim"] = int(spec.meta.get("zdim", 50))
    cfg["model"]["rebuild"] = bool(spec.meta.get("rebuild", False))
    cfg["loss"]["objective"] = spec.meta.get("objective", "yaware")
    cfg["loss"]["tau"] = float(spec.meta.get("tau", 0.1))
    cfg["loss"]["sigma"] = float(spec.meta.get("sigma", 1.0))
    if "rebuild_weight" in options:
        if not cfg["model"]["rebuild"]:
            raise ValueError(f"{spec.label} has no rebuild term; --rebuild-weight applies to V8 only")
        rw = options["rebuild_weight"]
        cfg["loss"]["rebuild_weight"] = rw if rw == "init" else float(rw)
    cfg["data"]["lesion_root"] = fold_dirs["lesions"]
    cfg["data"]["disconnectome_root"] = fold_dirs["disconnectomes"]
    _stamp(cfg)
    cfg = apply_overrides(cfg, overrides)
    _phase1b_epochs(cfg, spec.meta, overrides)
    model, _ = run_yaware(cfg)
    model = model.to(device).eval()
    ds, names = _disco_dataset(full_dirs, cfg["data"]["resolution"])
    ckpt = ("regression.pt" if cfg["loss"]["objective"] == "regression"
            else "yaware_rebuild.pt" if cfg["model"]["rebuild"] else "yaware.pt")
    _check_and_note(model, ds, 1, device, record, ckpt, f"{spec.label} disconnectome code")
    if record is not None and cfg["model"]["rebuild"]:
        record["term_weights"] = dict((model.checkpoint_provenance or {}).get("term_weights", {}))
    Z = encode_dataset(lambda items: model.encode_z(items[0]), ds, cfg["train"]["batch_size"], device)
    _release(model)
    return {"disconnectome": align_to_canonical(Z, names, canonical)}


def _mae_pca(spec, seed, fold_dirs, full_dirs, canonical, out_dir, budget, overrides, device,
             options=None, record=None):
    """V9: the masked autoencoder on the disconnectome (random masking, squared
    error on hidden patches, best epoch), read out by principal components of
    its patch codes fitted on this fold's training side only."""
    from neurocausalpfn.phase1b.readout import PatchPCA
    from neurocausalpfn.train.train_mae import full_config, run_mae

    m = spec.meta
    cfg = full_config()
    cfg["seed"], cfg["out_dir"], cfg["export"], cfg["device"] = seed, out_dir, False, device
    cfg["data"]["input"] = m.get("input", "disconnectome")
    cfg["model"].update({"mask_ratio": float(m.get("mask_ratio", 0.75)),
                         "block": [int(b) for b in m.get("block", [1, 1, 1])],
                         "pooling": m.get("pooling", "flatten"),
                         "latent_projection": bool(m.get("latent_projection", False))})
    cfg["train"].update({"loss": m.get("loss", "mse"), "keep": m.get("keep", "best")})
    _stamp(cfg)
    _roots(cfg, fold_dirs, "disconnectomes")
    cfg = apply_overrides(cfg, overrides)
    _phase1b_epochs(cfg, m, overrides)
    model, _ = run_mae(cfg)
    model = model.to(device).eval()
    ds, names = _encoding_dataset(full_dirs, cfg["data"]["input"], cfg["data"]["resolution"], seed)
    _check_and_note(model, ds, 1, device, record, "mae.pt", f"{spec.label} MAE patch codes")
    Z = align_to_canonical(
        encode_dataset(lambda items: model.encode_z(items[0]), ds, cfg["train"]["batch_size"], device),
        names, canonical)
    _release(model)
    train_names = set(os.listdir(fold_dirs["disconnectomes"]))
    tr_rows = [i for i, n in enumerate(canonical) if n in train_names]
    n_comp = int((overrides or {}).get("pca_components", m.get("pca_components", 50)))   # smoke knob
    pca = PatchPCA(n_comp, seed=seed).fit(Z[tr_rows])
    pca.save(os.path.join(out_dir, "pca_readout.npz"),
             {"n_train": len(tr_rows), "patch_code_dim": Z.shape[1]})
    if record is not None:
        record["readout"] = {"kind": "pca", "components": pca.n_components, "fitted_on": len(tr_rows),
                             "patch_code_dim": int(Z.shape[1]),
                             "explained_variance": float(pca.explained_variance_ratio_.sum()),
                             "file": "pca_readout.npz"}
    return {"disconnectome": pca.transform(Z)}


# --------------------------------------------------------------------------- #
# Phase 1b add-on runs: E1-bin plus one element (V2, V3, V3b, V4, V5, V5s3,
# V10, V11a, V11b)
# --------------------------------------------------------------------------- #
def _addon(spec, seed, fold_dirs, full_dirs, canonical, out_dir, budget, overrides, device,
           options=None, record=None):
    """E1-bin (V1's code path) plus the run's element; the code exported is
    the posterior mean (for V4, through the label-free path, amendment A6;
    for V10, with each image's site and age); V4 also writes its overlap."""
    from neurocausalpfn.phase1b.labels import image_id, load_label_table
    from neurocausalpfn.phase1b.train_addon import ExtrasView, full_config, run_addon

    m, options = spec.meta, dict(options or {})
    cfg = full_config()
    cfg["seed"], cfg["out_dir"], cfg["device"], cfg["run"] = seed, out_dir, device, spec.label
    cfg["label_csv"] = options.get("label_csv")             # required by the label runs
    settings = copy.deepcopy(m.get("settings", {}))
    if m["element"] == "coverage":
        settings["atlas_dir"] = options.get("atlas_dir")
        if options.get("v11_groups"):
            settings["groups_file"] = options["v11_groups"]
    elif "atlas_dir" in options or "v11_groups" in options:
        raise ValueError(f"{spec.label}: --atlas-dir and --v11-groups apply to V11a/V11b only")
    cfg["element"] = {"kind": m["element"], "settings": settings}
    if "term_weight" in options:
        tw = options["term_weight"]
        cfg["term_weight"] = tw if tw == "init" else float(tw)
    cfg["data"]["disconnectome_root"] = fold_dirs["disconnectomes"]
    _stamp(cfg)
    cfg = apply_overrides(cfg, overrides)
    cfg["vae"]["epochs"] = int((overrides or {}).get("epochs", m.get("epochs", 32)))
    model, _ = run_addon(cfg)
    model = model.to(device).eval()
    el = model.element
    ds, names = _lesion_dataset(full_dirs, "disconnectomes", cfg["data"]["resolution"], seed,
                                binarize=False)
    if el.encode_keys:
        table = load_label_table(cfg["label_csv"], list(el.label_columns))
        ds = ExtrasView(ds, el.encoding_extras([image_id(p) for p in ds.paths], table), el.encode_keys)
    n_in = 1 + len(el.encode_keys)
    _check_and_note(model, ds, n_in, device, record, "addon.pt", f"{spec.label} latent")
    if record is not None:
        prov = model.checkpoint_provenance or {}
        record["term_weights"] = dict(prov.get("term_weights", {}))
        record["element"] = dict(prov.get("element", {}))
    bs = cfg["vae"]["batch_size"]
    Z = encode_dataset(lambda items: model.encode_z(items[0], *items[1:]), ds, bs, device)
    out = {"disconnectome": align_to_canonical(Z, names, canonical)}
    if m["element"] == "dlm":
        ov = encode_dataset(lambda items: el.export_overlap(model.vae, items[0])[:, None], ds, bs, device)
        out["overlap"] = align_to_canonical(ov, names, canonical)
    _release(model)
    return out


ADAPTERS = {"fusion_vae": _fusion_vae, "vae_single": _vae_single, "dmvae": _dmvae,
            "contrastive": _contrastive, "mae": _mae, "dscm": _dscm,
            "predict": _predict, "yaware": _yaware, "mae_pca": _mae_pca, "addon": _addon}


def primary_channel(codes: Dict[str, np.ndarray]) -> str:
    """The channel the Phase-1 leaderboard certified for a variant: the
    disconnectome export when it exists, else the single code available."""
    if "disconnectome" in codes:
        return "disconnectome"
    if len(codes) == 1:
        return next(iter(codes))
    return "both"


def train_and_encode(spec: RunSpec, seed: int, fold_dirs: Dict[str, str],
                     full_dirs: Dict[str, str], canonical_names: Sequence[str],
                     out_dir: str, budget: str = "chain",
                     overrides: Optional[Dict] = None, device: str = "auto",
                     options: Optional[Dict] = None,
                     record: Optional[Dict] = None,
                     held_out: Optional[Dict] = None) -> Dict[str, np.ndarray]:
    """Train ``spec`` on the fold's train side and return the codes of the
    whole canonical listing, one ``[n_canonical, d]`` array per channel:
    ``lesion`` / ``disconnectome`` / ``both`` (concatenation) for the
    two-encoder variants, ``both`` for single codes built from both inputs
    (early fusion, DMVAE, contrastive), and for the MAE and DSCM the channel
    of their ``input`` (``lesion`` by default). Rows are in canonical order.

    ``options``: the Phase 1b (F6) label files and switches (module doc).
    ``record``: if given, filled with what each trained encoder's checkpoint
    says about its provenance (commit, epochs, label files) for meta.json."""
    if spec.kind not in ADAPTERS:
        raise ValueError(f"no per-fold adapter for run kind {spec.kind!r} ({spec.label})")
    options = check_options(spec.kind, options)
    dev = resolve_device({"device": device})
    os.makedirs(out_dir, exist_ok=True)
    if record is not None:
        record["options"] = dict(options)
        record["runner"] = runner_provenance()
    token = _HELD_OUT.set(held_out)
    try:
        codes = ADAPTERS[spec.kind](spec, seed, dict(fold_dirs), dict(full_dirs), list(canonical_names),
                                    out_dir, budget, copy.deepcopy(overrides) if overrides else None, dev,
                                    options=options, record=record)
    finally:
        _HELD_OUT.reset(token)
    for ch, Z in codes.items():
        if Z.shape[0] != len(canonical_names):
            raise RuntimeError(f"{ch}: encoded {Z.shape[0]} rows for {len(canonical_names)} files")
    return {ch: Z.astype(np.float32) for ch, Z in codes.items()}
