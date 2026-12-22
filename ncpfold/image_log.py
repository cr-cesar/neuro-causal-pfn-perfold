"""Which images each read used (César, 22 Dec 2026).

Every per-fold training run and every scoring run writes, next to its
outputs, the images it used: for each set, the sorted file names, their
count and a sha1 of the sorted list (the same hash as the trainers' inner
split records, ``neurocausalpfn.utils.checkpoint_rule``). The files stay in
the run's output folder, on the data machine; nothing here enters a
repository.

- Training (``fold{K}_images.json`` beside ``fold{K}.npz``): the fold's
  encoder training folder (after amendment A5), the images each trainer
  actually trained on and chose its checkpoint on (from its inner split
  file), a training subset if the run has one (O11), the images encoded,
  and the two sides of the stored fold.
- Scoring (``images_scored.json`` beside the results): for each fold, the
  evaluation side and the training side (context) the learners saw; for
  the clinical baseline, also the images that pass its keep rule.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
from typing import Dict, Iterable, List, Optional, Sequence

FORMAT = "image-log/1"


def id_record(names: Iterable[str]) -> Dict:
    """``{"n", "sha1", "ids"}`` of a set of images (basenames, sorted)."""
    ids = sorted(os.path.basename(str(n)) for n in names)
    return {"n": len(ids), "sha1": hashlib.sha1("\n".join(ids).encode()).hexdigest(), "ids": ids}


def write_json(path: str, record: Dict) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(dict(record, format=FORMAT), f, indent=1)
    return path


def trainer_sets(run_dir: str) -> List[Dict]:
    """The images each trainer under ``run_dir`` trained on and chose its
    checkpoint on, from the inner split files the trainers write
    (``inner_split_<name>.json``: the 90 % trained on, the 10 % inner part)."""
    out = []
    for path in sorted(glob.glob(os.path.join(run_dir, "**", "inner_split_*.json"), recursive=True)):
        with open(path) as f:
            parts = json.load(f)
        train, inner = parts.get("train", []), parts.get("inner", [])
        out.append({"file": os.path.relpath(path, run_dir).replace(os.sep, "/"),
                    "trained_on": id_record(train), "checkpoint_chosen_on": id_record(inner),
                    "used": id_record(list(train) + list(inner))})
    return out


def training_log(eid: str, label: str, seed: int, fold: int, run_dir: str,
                 encoder_folder: Sequence[str], encoded: Sequence[str],
                 train_side: Sequence[str], test_side: Sequence[str],
                 held_out: Optional[Dict] = None, train_subset: Optional[Dict] = None) -> Dict:
    trainers = trainer_sets(run_dir)
    return {"eid": eid, "label": label, "seed": int(seed), "fold": int(fold),
            "encoder_training_folder": id_record(encoder_folder),
            "held_out_a5": (id_record(held_out["files"]) if held_out and held_out.get("files") else None),
            "train_subset": train_subset,
            "trainers": trainers,
            "trainers_note": (None if trainers else
                              "no inner split file: this trainer predates the 11 Dec checkpoint rule; "
                              "it trained on the encoder training folder (90/10 split not written)"),
            "encoded": id_record(encoded),
            "stored_fold": {"train_side": id_record(train_side), "test_side": id_record(test_side)}}


def scoring_log(name: str, protocol: str, names: Sequence[str], folds, keep=None,
                extra: Optional[Dict] = None) -> Dict:
    """Per fold, the evaluation side and the context (training side); with
    ``keep`` (a boolean per image), also those of each side that pass it."""
    per = []
    union = set()
    for k, (tr, te) in enumerate(folds):
        ev = [names[int(i)] for i in te]
        ctx = [names[int(i)] for i in tr]
        union.update(ev)
        row = {"fold": k, "evaluation": id_record(ev), "context": id_record(ctx)}
        if keep is not None:
            row["evaluation_kept"] = id_record([names[int(i)] for i in te if keep[int(i)]])
            row["context_kept"] = id_record([names[int(i)] for i in tr if keep[int(i)]])
        per.append(row)
    out = {"representation": name, "protocol": protocol, "evaluation_all_folds": id_record(union),
           "folds": per}
    if extra:
        out.update(extra)
    return out
