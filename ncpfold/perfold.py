"""One fold of one variant: build the fold's train folders, train the
encoder(s) on them, encode the whole listing and write the fold latents.

    python -m ncpfold.perfold --eid E5 --run 0 --seed 0 --fold 3 \\
        --data-dir "data/Full data" --out-root outputs_perfold

Output: ``<out-root>/<eid>/<label>/seed<S>/folds/fold<K>.npz`` with Ztr, Zte,
tr_idx, te_idx and files, the exact layout ``scripts/run_giles_replica.py
--fold-latents`` consumes, plus ``meta.json`` next to it. The checkpoints and
logs of the training go to ``<out-root>/<eid>/<label>/seed<S>/fold<K>/``.

The training seed is ``1000 * seed + fold`` so folds of one study seed start
from different initialisations while staying reproducible.

Phase 1b (F6): ``--outcome-csv`` (id,outcome) and ``--env-csv`` (id,env) give
the label and environment files the label-needing objectives require (E5b,
E9a, E9b; E10b); without them those trainers stop. ``--input``, ``--pooling``
and ``--no-latent-projection`` are the masked autoencoder's and the
conditional HVAE's switches (defaults: Phase 1). ``meta.json`` records, under
``training``, the commits and dirty flags of both repositories, the trainer
seed, the epochs planned and completed, the label files with their md5 and the
switches used.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Optional

import numpy as np

from .catalogue import PHASE1B_EIDS, find_run
from .image_log import training_log, write_json
from .encoders import primary_channel, train_and_encode
from .folds import (N_FOLDS, file_md5, fold_source, list_images, load_fold_table,
                    load_groups, make_fold_dirs, modality_dirs, task_dir)


def run_fold(eid: str, run, label, seed: int, fold: int, data_dir: str, out_root: str,
             task: str = "disconnectome", budget: str = "chain", n_folds: int = N_FOLDS,
             overrides=None, device: str = "auto", force: bool = False,
             groups_csv: Optional[str] = None, group_mode: str = "giles",
             options: Optional[dict] = None, fold_table_csv: Optional[str] = None,
             hold_out_validation: Optional[bool] = None,
             validation_table_csv: Optional[str] = None) -> str:
    """``hold_out_validation`` (amendment A5): keep validation pseudo-fold K
    out of fold K's encoder training set. None (the default) applies it to
    every Phase 1b run (catalogue.PHASE1B_EIDS) and not to the Phase 1 study,
    whose folds stay as they ran. The validation images are the ones the
    validation scorer scores: the fold -1 rows of ``validation_table_csv``
    (the scorer's fold table) when given, else the fold -1, rank > 0 rows of
    the fold table (never the rank-0 maps added at fold -1 to train in every
    fold)."""
    spec = find_run(eid, run=run, label=label)
    if hold_out_validation is None:
        hold_out_validation = eid in PHASE1B_EIDS
    if groups_csv and fold_table_csv:
        sys.exit("--groups and --fold-table are exclusive: the table already fixes the folds")
    groups = load_groups(groups_csv)
    fold_table = load_fold_table(fold_table_csv)
    table_md5 = file_md5(fold_table_csv) if fold_table_csv else None
    validation_table = load_fold_table(validation_table_csv)
    validation_md5 = file_md5(validation_table_csv) if validation_table_csv else None
    if hold_out_validation and groups is None and fold_table is None:
        sys.exit(f"{eid}: amendment A5 holds out the validation pseudo-folds, which needs "
                 "--fold-table (or --groups with the fold table); pass one, or "
                 "--hold-out-validation off to train without A5")
    dirs = modality_dirs(data_dir)
    canonical_paths = list_images(task_dir(dirs, task))
    if not canonical_paths:
        sys.exit(f"no images under {task_dir(dirs, task)}")

    var_dir = os.path.join(out_root, eid, spec.label.replace("/", "_"), f"seed{seed}")
    folds_dir = os.path.join(var_dir, "folds")
    npz_path = os.path.join(folds_dir, f"fold{fold}.npz")
    if os.path.exists(npz_path) and not force:
        print(f"exists, skipping: {npz_path}")
        return npz_path

    # table folds live in their own root, so they never overwrite the
    # symlink folders of KFold/group folds built under the same out-root
    # A5 folders hold a different training set, so they get their own root too
    fold_root = os.path.join(out_root, ("folds_table" if fold_table is not None else "folds")
                             + ("_a5" if hold_out_validation else ""))
    fold_info = make_fold_dirs(fold_root, dirs, canonical_paths, fold, n_folds,
                               groups=groups, mode=group_mode, fold_table=fold_table,
                               fold_table_md5=table_md5, hold_out_validation=hold_out_validation,
                               validation_table=validation_table if hold_out_validation else None,
                               validation_table_md5=validation_md5)
    held_out = fold_info["held_out"]
    tr_idx, te_idx, names = fold_info["tr_idx"], fold_info["te_idx"], fold_info["files"]
    source = fold_source(groups, fold_table)
    protocol = {"table": f"fold table (md5 {table_md5})", "groups": f"group-aware ({group_mode})",
                "kfold": "image-level"}[source]
    print(f"{eid} {spec.label} seed {seed} fold {fold}/{n_folds}: "
          f"{len(tr_idx)} train / {len(te_idx)} test | {protocol} folds | kind {spec.kind} | budget {budget}"
          + (f" | A5: {held_out['n']} validation images of pseudo-fold {fold} kept out of the encoder"
             if held_out is not None else " | A5 off"))

    t0 = time.time()
    trainer_seed = 1000 * seed + fold
    record = {"trainer_seed": trainer_seed,
              "held_out": ({k: v for k, v in held_out.items() if k != "files"}
                           if held_out is not None else None)}
    codes = train_and_encode(spec, trainer_seed, fold_info["dirs"], dirs, names,
                             os.path.join(var_dir, f"fold{fold}"), budget=budget,
                             overrides=overrides, device=device, options=options, record=record,
                             held_out=held_out)
    primary = primary_channel(codes)
    # Every channel is kept under its own folder; "folds/" holds the primary
    # one (the channel the Phase-1 leaderboard certified: disconnectome when
    # the variant has it), so the scoring command is the same for every variant.
    for channel, Z in codes.items():
        targets = [os.path.join(var_dir, CHANNEL_DIRS[channel])]
        if channel == primary:
            targets.insert(0, folds_dir)
        for target in targets:
            _write_fold(target, Z, tr_idx, te_idx, names, fold, n_folds, eid, spec, seed,
                        budget, task, channel, channel == primary,
                        group_mode if groups is not None else None, training=record,
                        fold_source=source, fold_table_md5=table_md5)
    # which images this run used (César, 22 Dec 2026): beside every fold file
    log = training_log(eid, spec.label, seed, fold, os.path.join(var_dir, f"fold{fold}"),
                       fold_info.get("encoder_train_names", [names[i] for i in tr_idx]), names,
                       [names[i] for i in tr_idx], [names[i] for i in te_idx],
                       held_out=held_out, train_subset=record.get("train_subset"))
    for channel in codes:
        for target in ([folds_dir] if channel == primary else []) + [os.path.join(var_dir, CHANNEL_DIRS[channel])]:
            write_json(os.path.join(target, f"images_fold{fold}.json"), dict(log, channel=channel))
    Zp = codes[primary]
    print(f"wrote {npz_path} [{primary}]  Ztr{Zp[tr_idx].shape} Zte{Zp[te_idx].shape}  "
          f"channels {sorted(codes)}  ({(time.time() - t0) / 3600:.2f} h)")
    return npz_path


CHANNEL_DIRS = {"disconnectome": "folds_disco", "lesion": "folds_lesion", "both": "folds_both",
                "overlap": "folds_overlap"}       # V4's learned overlap, beside its latents


def _write_fold(folder, Z, tr_idx, te_idx, names, fold, n_folds, eid, spec, seed,
                budget, task, channel, is_primary, group_mode=None, training=None,
                fold_source="kfold", fold_table_md5=None):
    os.makedirs(folder, exist_ok=True)
    np.savez(os.path.join(folder, f"fold{fold}.npz"), Ztr=Z[tr_idx], Zte=Z[te_idx],
             tr_idx=tr_idx, te_idx=te_idx, files=np.array(names), fold=fold, n_folds=n_folds,
             dim=Z.shape[1], eid=np.array(eid), label=np.array(spec.label), seed=seed,
             budget=np.array(budget), task=np.array(task), channel=np.array(channel),
             group_mode=np.array(group_mode or "none"), fold_source=np.array(fold_source),
             fold_table_md5=np.array(fold_table_md5 or ""))
    meta = {"eid": eid, "label": spec.label, "kind": spec.kind, "seed": seed,
            "budget": budget, "task": task, "n_folds": n_folds, "dim": int(Z.shape[1]),
            "channel": channel, "primary": bool(is_primary), "group_mode": group_mode,
            "fold_source": fold_source, "fold_table_md5": fold_table_md5,
            "meta": {k: (list(v) if isinstance(v, tuple) else v) for k, v in spec.meta.items()}}
    if training is not None:
        meta["training"] = training
    with open(os.path.join(folder, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eid", required=True)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--run", type=int, default=None, help="variant index within the eid (see plan)")
    g.add_argument("--label", default=None, help="exact variant label, e.g. 'E3[backbone=cnn]'")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, required=True, help="0-based fold index")
    ap.add_argument("--n-folds", type=int, default=N_FOLDS)
    ap.add_argument("--data-dir", required=True, help='tier folder, e.g. "data/Full data"')
    ap.add_argument("--out-root", default="outputs_perfold")
    ap.add_argument("--task", default="disconnectome", choices=["disconnectome", "lesion"],
                    help="which modality's listing defines the folds (the replica task)")
    ap.add_argument("--budget", default="chain", choices=["chain", "published"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--overrides", default=None, help="JSON with smoke knobs (tests only)")
    ap.add_argument("--groups", default=None,
                    help="filename,group,rank CSV for group-aware folds (kept outside git)")
    ap.add_argument("--group-mode", default="giles", choices=["giles", "strict"])
    ap.add_argument("--fold-table", default=None,
                    help="filename,group,rank,fold CSV: use the stored folds (fold column; "
                         "-1 = never tested) instead of recomputing them; excludes --groups")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--hold-out-validation", default="auto", choices=["auto", "on", "off"],
                    help="amendment A5: keep validation pseudo-fold K out of fold K's encoder "
                         "training set; auto = on for the Phase 1b runs (catalogue.PHASE1B_EIDS), off for "
                         "the Phase 1 study")
    ap.add_argument("--validation-table", default=None,
                    help="A5: the fold table the validation scorer reads (filename,group,rank,fold); "
                         "its fold -1 rows are the validation images held out. Default: the fold -1, "
                         "rank > 0 rows of --fold-table")
    ap.add_argument("--outcome-csv", default=None,
                    help="id,outcome CSV: the label of E5b (PNS) and E9a/E9b (SupCon); required by them")
    ap.add_argument("--env-csv", default=None,
                    help="id,env CSV: the environment of E10b; required by it")
    ap.add_argument("--label-csv", default=None,
                    help="id,nihss[,age][,site] CSV: the labels of the Phase 1b runs V3, V3b, V4, V5, V5s3, "
                         "V6, V6b, V7, V8, V10; required by them")
    ap.add_argument("--term-weight", default=None,
                    help="add-on runs (V3, V3b, V4, V5, V5s3, V11a, V11b): the 1:1 weight of the "
                         "added term frozen from the pilot, or 'init' (default) to compute it in this fold")
    ap.add_argument("--atlas-dir", default=None,
                    help="V11a/V11b: the trial atlas folder (2mm_parcellations/<split>/), their targets")
    ap.add_argument("--v11-groups", default=None,
                    help="V11a/V11b: the groups file written by the main repo's "
                         "scripts/phase1b/v11_draw_groups.py (default: the registry's "
                         "configs/phase1b/v11_groups.json); the run refuses until it exists")
    ap.add_argument("--rebuild-weight", default=None,
                    help="V8 only: the 1:1 weight frozen from the pilot, or 'init' (default) "
                         "to compute it at initialisation in this fold")
    ap.add_argument("--input", default=None, choices=["lesion", "disconnectome", "both"],
                    help="map(s) read by the MAE (E9c) and conditional HVAE (E10a-c); default lesion")
    ap.add_argument("--pooling", default=None, choices=["mean", "flatten"],
                    help="MAE token pooling for the exported latent; default mean")
    ap.add_argument("--no-latent-projection", dest="latent_projection", action="store_const",
                    const=False, default=None,
                    help="export the MAE's pooled tokens, not its untrained to_latent projection")
    args = ap.parse_args(argv)
    overrides = json.loads(args.overrides) if args.overrides else None
    options = {"outcome_csv": args.outcome_csv, "env_csv": args.env_csv, "input": args.input,
               "label_csv": args.label_csv, "rebuild_weight": args.rebuild_weight,
               "term_weight": args.term_weight, "atlas_dir": args.atlas_dir,
               "v11_groups": args.v11_groups,
               "pooling": args.pooling, "latent_projection": args.latent_projection}
    run_fold(args.eid, args.run, args.label, args.seed, args.fold, args.data_dir,
             args.out_root, task=args.task, budget=args.budget, n_folds=args.n_folds,
             overrides=overrides, device=args.device, force=args.force,
             groups_csv=args.groups, group_mode=args.group_mode,
             options={k: v for k, v in options.items() if v is not None},
             fold_table_csv=args.fold_table,
             hold_out_validation={"auto": None, "on": True, "off": False}[args.hold_out_validation],
             validation_table_csv=args.validation_table)


if __name__ == "__main__":
    main()
