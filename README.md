# neuro-causal-pfn-perfold

Per-fold replication of the Neuro-Causal-PFN Phase-1 encoder chain under the
Giles et al. (2025) protocol: every representation is fitted inside each
cross-validation fold, on the fold's training side only, and used frozen to
encode both sides. The Phase-1 chain trained each encoder once on the whole
cohort before the split (a documented deviation); this study removes it for
E1 to E11 and scores everything on the same virtual-trial replica.

Nothing is re-implemented. The trainers, the Table-9 registry, the variant
builder and the replica scorer are imported from the main package
[`neurocausalpfn`](https://github.com/cr-cesar/neuro-causal-pfn); this
repository only adds the fold protocol around them.

## Protocol

1. **Folds.** `KFold(10, shuffle=True, random_state=0)` over the sorted file
   listing of the task modality (disconnectomes by default), the exact folds
   of the replica. They are fixed before any model is fitted.
2. **Training.** For fold K, a folder of symlinks to the train-side files is
   built for both modalities and every trainer's data root points at it. The
   trainer's own `full_config()` and epochs are used (`--budget chain`);
   `--budget published` caps the VAEs at 32 epochs, the paper's budget.
3. **Encoding.** The frozen encoder (best-validation checkpoint for the VAE
   family, final checkpoint for the others) encodes the full listing; the
   rows are split into `Ztr` / `Zte` by the fold indices. Two-encoder
   variants keep every channel: `folds/` = the primary channel (the
   disconnectome export, the one the Phase-1 leaderboard certified),
   `folds_lesion/`, `folds_disco/`, `folds_both/` (concatenation, lesion
   first). Single-code variants write `folds/` plus `folds_both/` or
   `folds_lesion/` according to their input.
4. **Scoring.** `evaluate_representation` of the replica receives a per-fold
   lookup, so each test fold is scored with latents its encoder never saw.
   Headline: `pehe_paper_mean` (all participants, tau in {-1, 0, +1}).

Seeds: study seed `s` trains fold K with seed `1000*s + K`.

**Group-aware folds.** With `--groups <csv>` (columns `filename, group, rank`;
rank 0 = the group's earliest acquisition; built outside the repositories and
never committed) the folds become the paper's: only rank-0 images are split
and tested, later acquisitions train. `--group-mode giles` trains them in every
fold (the published protocol); `strict` keeps a whole group on one side. The
definition lives in the main package (`giles_replica.group_folds`) and is
shared by the replica scorer, so scoring must receive the same `--groups`.
Use a separate `--out-root` per protocol (e.g. `outputs_perfold_grp`). Needs
the main package at or after its PR #33.

## Install (Myriad)

```bash
module load python3/3.11 && source ~/venvs/neuro/bin/activate   # has neurocausalpfn -e
git clone <this repo> ~/Scratch/neuro-causal-pfn-perfold
cd ~/Scratch/neuro-causal-pfn-perfold
pip install -e .
ln -s ~/Scratch/neuro-causal-pfn/data data          # lesions, disconnectomes, atlases
python -m pytest tests -q                            # CPU, ~1-2 min (tiny synthetic cohort)
```

## Run

```bash
python -m ncpfold.plan --eids E1 E5 --seeds 1                 # variants, indices, GPU-hours
python -m ncpfold.plan --eids E1 E5 --seeds 1 --emit-qsub > submit.sh && bash submit.sh
# ... one array job (10 folds) per variant and seed; when they finish:
qsub -v REPS="outputs_perfold/E1/E1/seed0/folds outputs_perfold/E5/E5/seed0/folds",WITH_VOLUME=1 \
     qsub/perfold_score.qsub.sh
python -m ncpfold.leaderboard --out-root outputs_perfold
```

A single fold by hand:

```bash
python -m ncpfold.perfold --eid E3 --run 1 --seed 0 --fold 4 --data-dir "data/Full data"
```

External read (Phase 1b, 27 Dec 2026): each fold's trained encoder, rebuilt
from its checkpoint and checked against its stored training latents, encodes
the pooled external maps; the UCLH test read's trials are scored on them and
the registered sets (main, duplicates in, the seven scans in and out, SOOP's
948) are read, pooled and by source, from the per-image predictions:

```bash
python -m ncpfold.external_pool --source soop=<manifest>,<verdicts> ... --duplicates <table> \
    --reference <a training map> --out external_pool.tsv
python -m ncpfold.external --labels-only --pool external_pool.tsv --data-dir "data/Full data" \
    --atlas-dir data/atlases --labels-cache labels --out stage
python -m ncpfold.external --reps outputs_perfold/V10/V10/seed0/folds --pool external_pool.tsv \
    --data-dir "data/Full data" --atlas-dir data/atlases --fold-table fold_table_allsite.csv \
    --labels-cache labels --out ext/V10_s0 --panel tabpfn --only-panel --dr \
    --site-age labels_site_age_v10.csv     # the identifiable VAE only
```

Two additions of 28 Dec 2026, both off by default. The base with site and age
on the external maps (V10's u appended to the latents, the external site rule
in u itself), reusing an earlier read's latents instead of encoding again:

```bash
python -m ncpfold.external --reps outputs_perfold/E13a/E13a/seed0/folds --pool external_pool.tsv \
    --data-dir "data/Full data" --atlas-dir data/atlases --fold-table fold_table_allsite.csv \
    --labels-cache labels --out ext_siteage/E13a_s0 --panel tabpfn --only-panel --dr \
    --latents-from ext/E13a_s0 --site-age-features labels_site_age_v10.csv
```

The clinical baseline on the external read (NIHSS, age and sex; the external
maps' values from the source manifests), CPU only, one learner per call:

```bash
python -m ncpfold.external_clinical --reps outputs_perfold/E13a/E13a/seed0/folds \
    --latents-from ext/E13a_s0 --pool external_pool.tsv --data-dir "data/Full data" \
    --atlas-dir data/atlases --fold-table fold_table_allsite.csv --labels-cache labels \
    --clinical clinical_allsite_d08.csv --ext-clinical soop=<manifest> --ext-clinical isles24=<manifest> \
    --ext-clinical isles22=<manifest> --learner one --out ext_clinical/E13a_s0_one
```

Paper B's estimators (28 Dec 2026; core package with the X-learner): the
X-learner for every fitted base (`--learners ... x`), the DR-learner on any
base with a regressor twin (`--dr-bases logistic_regression extra_trees tabicl`)
and the representation term M-e (`--representation-term`, TabPFN's regressor
fitted to the true effects), all secondary or bounds, never in a headline;
`--learners x dr` adds them beside an earlier S/T run without refitting it.
`ncpfold.decomposition` then reads the saved per-image predictions and writes
Paper B's decomposition (no effect, representation, outcomes, estimator swap),
per trial and pooled, with paired bootstrap intervals over the 32 trials and
over patients. With none of the new flags every output is byte-identical to
before (`qsub/check_flags_off.py` checks it against an older checkout):

```bash
python -m ncpfold.score ... --score-on validation --save-predictions \
    --panel tabpfn tabicl --only-panel --learners x dr --dr-bases tabicl \
    --representation-term tabpfn --out-root est/E13a_s0/receptor
python -m ncpfold.decomposition --preds cross/ est/ --patients fold_table.csv --out decomposition
```

Layout: `outputs_perfold/<eid>/<label>/seed<S>/fold<K>/` (checkpoints),
`.../seed<S>/folds/fold<K>.npz` (latents), `outputs_perfold/replica/...`
(scores), `outputs_perfold/folds/fold<K>/` (symlink folders, shared by all
variants), `outputs_perfold/labels/` (cached anatomical labels).

## Scope and cost

| Experiments | Variants | Encoders per fold | 3 seeds x 10 folds | chain budget | published budget |
|---|---|---|---|---|---|
| E1, E2, E3, E4, E5, E5b, E6, E7a, E7b, E9a-c, E10a-c, E11a, E11b | 36 | 62 | 1,080 GPU array tasks | ~2,500 GPU-h | ~400 GPU-h |

Unlike the chain, a variant here never reuses another variant's encoder
(E6's single channels and E11b's disconnectomes are retrained per variant),
which is what a clean per-fold protocol requires and why the encoder count is
higher than the chain's.

`python -m ncpfold.plan` prints the exact figures. Per-encoder times are the
Phase-1 measurements for the VAEs (1.2 h per 200-epoch VAE on A100, 2.3 h for
resnet50); the non-VAE trainers are estimates until their first fold is timed
(`catalogue.HOURS_PER_ENCODER`). Excluded: E0 (the scorer computes the volume
and per-fold NMF-50 references itself: `--with-volume`, `--with-nmf`), E8 and
E5c (need the clinical CSV), E12 (Phase 2).

## What is different from the Phase-1 chain, on purpose

- Every variant sees the final pinned context (backbone resnet, lambda_Dice
  0.1, 100+100 dims, ARD, disconnectome channel). E4 therefore trains its
  lesion encoders with lambda_Dice 0.1, not the 0.5 of its historical run.
  E2 and E3 stay at the pre-registered 50+50, as in the registry.
- Reference points on the same folds: the Phase-1 plan-B VAE-50 (per fold,
  published budget) scored 0.294; the chain's whole-cohort E1 scored 0.320
  and E5 0.317. Compare like with like: this study's E1 (chain budget) is the
  new baseline for this study's E2 to E11.

## Labels, trained exports, provenance and switches (Phase 1b, F6)

Needs the main package at or after its Phase 1b F6 change.

- **Labels are required.** E5b (PNS) and E9a/E9b (SupCon) read their label
  from `--outcome-csv` (columns `id,outcome`), E10b its environment from
  `--env-csv` (columns `id,env`). Without them, or with an image missing from
  the file, the trainer stops. Before this change the adapters never passed
  these files and the trainers silently drew a random 0/1 label (E5b, E9a,
  E9b) or a random environment index (E10b) per image.
- **Every exported layer is trained.** Before a fold's latents are written,
  every parameter the exported latent depends on must have changed during
  training. E9c's Phase 1 readout (mean token through `to_latent`, a layer the
  training never reaches) is refused; `--no-latent-projection` exports the
  pooled encoder tokens instead (`--pooling mean`, 384 values, or `flatten`,
  all 252 tokens).
- **Provenance.** Every checkpoint stores the commit and dirty flag of the main
  package (and, under `cfg["runner"]`, of this repository), the seed, the
  epochs planned and completed, the full config and the md5 of each label
  file. `meta.json` repeats them under `training`.
- **Input switch.** `--input lesion|disconnectome|both` for the MAE (E9c) and
  the conditional HVAE (E10a to E10c); default `lesion`, as in Phase 1. The
  VAE variants take their input from the registry, as before.

The qsub script takes the same as `OUTCOME_CSV`, `ENV_CSV`, `INPUT`, `POOLING`
and `LATENT_PROJECTION=0`; `python -m ncpfold.plan --emit-qsub` passes
`--outcome-csv` and `--env-csv` to every job.

## Status

- Adapters for all six trainer kinds (`ncpfold/encoders.py`); the VAE family,
  early fusion, DMVAE, E5b, E9a, E9c and E10b are exercised end to end by the
  tests on a tiny synthetic cohort (E9b and E10a/E10c share their adapters).
- Tests run on CPU without the real data.
