"""Site and age as extra scoring features: the fair comparison for the
identifiable VAE (V10), 24 Dec 2026.

V10 reads u = (site one-hot, standardised age) from the label file of 22 Dec
(columns id, site, age; the rule is on the Board, 22 Dec 13:15: a missing age
is set to the mean and carried as a third site value). The base encoder scored
alone never sees u, so a gain of V10 over it could come from u rather than
from its identifiable latent. ``score --site-age <label file>`` appends the
same u to every latent before the classifiers, fold by fold:

- the site categories and the age mean and standard deviation are taken from
  the scoring split's training side only, as V10 takes them from its own
  training side (``fit``), and the evaluation side is transformed with them
  (``transform``); the arithmetic is V10's (``IVAEPrior._u`` in the main
  package), and a test checks the two give the same u;
- every listed image must have a site and an age, as V10 needs; otherwise the
  run stops (only the count is printed, never an image name);
- a site code absent from a training side stops the run, as in V10.

The output folder and the protocol get the ``+siteage`` tag, so the scores
of the encoder alone are never overwritten.
"""
from __future__ import annotations

import hashlib
import sys
from typing import Dict, Sequence, Tuple

import numpy as np

SITE_AGE_TAG = "+siteage"
COLUMNS = ("site", "age")


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_site_age(path: str, files: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Site and age of every listed image, matched by the main package's image
    id (the same matching V10's training used). Stops if any image lacks one."""
    from neurocausalpfn.phase1b.labels import image_id, load_label_table

    table = load_label_table(path, list(COLUMNS))
    ids = [image_id(f) for f in files]
    site = np.array([table.get(k, {}).get("site", np.nan) for k in ids], dtype=np.float64)
    age = np.array([table.get(k, {}).get("age", np.nan) for k in ids], dtype=np.float64)
    missing = int((~(np.isfinite(site) & np.isfinite(age))).sum())
    if missing:
        sys.exit(f"--site-age: {missing} of {len(ids)} listed images have no site or no age in "
                 f"the label file; V10 needs both for every map, so the comparison does too")
    info = {"site_age_file": path, "site_age_sha256": file_sha256(path),
            "site_codes": sorted({float(v) for v in site}), "n_images": len(ids)}
    return site, age, info


def fit(site: np.ndarray, age: np.ndarray) -> Dict:
    """V10's statistics on a training side: sorted site codes, age mean and
    standard deviation (ddof 1; 1.0 if it is 0)."""
    return {"site_categories": sorted({float(v) for v in site}),
            "age_mean": float(age.mean()), "age_sd": float(age.std(ddof=1)) or 1.0}


def transform(site: np.ndarray, age: np.ndarray, st: Dict) -> np.ndarray:
    """u = (one-hot of the training side's site codes, standardised age)."""
    unknown = sorted({float(v) for v in site} - set(st["site_categories"]))
    if unknown:
        sys.exit(f"--site-age: site codes {unknown} were not on the training side")
    onehot = np.array([[1.0 if float(v) == c else 0.0 for c in st["site_categories"]] for v in site])
    agez = (age - st["age_mean"]) / st["age_sd"]
    return np.column_stack([onehot, agez]).astype(np.float32)


def with_site_age(lookup, site: np.ndarray, age: np.ndarray):
    """A per-fold lookup ``(tr_idx, te_idx) -> (Ztr, Zte)`` whose latents carry
    u as extra columns, u fitted on ``tr_idx`` only."""
    def _lookup(tr_idx, te_idx):
        Ztr, Zte = lookup(tr_idx, te_idx)
        tr, te = np.asarray(tr_idx), np.asarray(te_idx)
        st = fit(site[tr], age[tr])
        u_tr, u_te = transform(site[tr], age[tr], st), transform(site[te], age[te], st)
        return (np.concatenate([Ztr, u_tr.astype(Ztr.dtype)], axis=1),
                np.concatenate([Zte, u_te.astype(Zte.dtype)], axis=1))
    _lookup.n_folds = lookup.n_folds
    return _lookup
