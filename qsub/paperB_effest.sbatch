#!/bin/bash -l
# Paper B's further estimators (Board, 30 Dec 2026: Claude's entry of 22:26, block A2 of 22:43): ONE scoring on
# Myriad NG's processors, VALIDATION images only (the 1,291 UCLH validation images, 32 trials x 10 folds), Paper A's
# base encoder (E13a, first training: out_siena), per-image predictions kept on Myriad. The UCLH test folds are never
# read. Same inputs and arguments as the 28 Dec validation scorings (ng_estcpu), plus the estimator and the rule.
#   estimator: causal_forest | bcf | xgb_tuned | lr_tuned | causalpfn
#   rule:      sharp (the 5 % rule of the Giles trial, the default) | null (--rule null, no effect)
#   mode:      score (default)
#              check (bcf only: 4 independent runs, seeds 0-3, on trials 3 and 11; R-hat and effective sample sizes
#                     across the runs, aggregates only; its scores are not used)
#              panel (lr_tuned only: the version check of the tuned logistic regression; the same scoring in the
#                     panel venv, scikit-learn 1.4.2, compared with the effest run of the same seed, split and rule)
# Usage (from paperB_effest_submit.sh, which passes the log path built from $HOME):
#   sbatch -J <name> <resources> --output=<log> --export=ALL,CORE=<sha>,PERFOLD=<sha> \
#          paperB_effest.sbatch <estimator> <seed> <modality> <rule> [mode]
#SBATCH --partition=myriad
#SBATCH --qos=highcpu48h
set -uo pipefail
umask 077
E=$1; S=$2; M=$3; R=$4; MODE=${5:-score}
: "${CORE:?set CORE to the merged core commit}" "${PERFOLD:?set PERFOLD to the merged perfold commit}"
# --export=ALL carries the submitting shell's environment: drop every estimator knob it may hold (NCPFOLD_*, e.g. the
# withdrawn NCPFOLD_BCF_CHAINS; CAUSALPFN_*, e.g. CAUSALPFN_CONTEXT_CAP; PFN_*) before setting the ones this job needs
for v in $(compgen -e | grep -E '^(NCPFOLD_|CAUSALPFN_|PFN_)'); do unset "$v"; done
P=$HOME/Scratch/paperB_effest_30dec; SRC=$P/code; W=$HOME/Scratch/v45_timing; A=$W/phase1b/allsite
F=$W/out_siena/E13a/E13a/seed$S/folds
VT=$HOME/Scratch/g1_rerun/in/export_bcb/fold_table.csv
case $MODE in score|check|panel) ;; *) echo "mode must be score, check or panel"; exit 2 ;; esac
[ "$MODE" = check ] && [ "$E" != bcf ] && { echo "check mode is for bcf"; exit 2; }
[ "$MODE" = panel ] && [ "$E" != lr_tuned ] && { echo "panel mode is for lr_tuned"; exit 2; }
case $E in
  causalpfn) VENV=neuro ;;                                           # causalpfn 0.1.4 and its cached weights
  causal_forest|bcf|xgb_tuned|lr_tuned) VENV=effest ;;
  *) echo "unknown estimator $E"; exit 2 ;;
esac
[ "$MODE" = panel ] && VENV=panel
module load python/3.11.6/gcc-12.3.0
source ~/venvs_ng/$VENV/bin/activate
# the library versions this driver is fixed to; any other version stops the job (and they go in the log)
python - "$VENV" <<'PY' || { echo "library versions differ from the fixed ones"; exit 2; }
import importlib.metadata as md
import sys
want = {"effest": {"econml": "0.16.0", "stochtree": "0.4.5", "xgboost": "2.1.4", "scikit-learn": "1.6.1"},
        "panel": {"scikit-learn": "1.4.2"},                       # the panel venv has no xgboost
        "neuro": {"causalpfn": "0.1.4"}}[sys.argv[1]]
have = {}
for d in want:
    try:
        have[d] = md.version(d)
    except md.PackageNotFoundError:
        have[d] = None
print(f"venv {sys.argv[1]}: {have}", flush=True)
sys.exit(0 if have == want else 1)
PY
case $R in sharp) RA="" ;; null) RA="--rule null" ;; *) echo "rule must be sharp or null"; exit 2 ;; esac
case $E in
  causal_forest|bcf|causalpfn) EA="--estimators $E --only-estimators" ;;
  xgb_tuned|lr_tuned) EA="--estimators $E --only-estimators --learners one two dr --dr-bases $E" ;;
esac
T=${SLURM_CPUS_PER_TASK:-1}
# fixed thread counts: logistic regression changes in the 4th decimal with the BLAS thread count (28 Dec finding)
export PYTHONPATH="$SRC/neuro-causal-pfn/src:$SRC/neuro-causal-pfn-perfold" OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T \
  OPENBLAS_NUM_THREADS=$T NCPFOLD_THREADS=$T CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
cd $SRC/neuro-causal-pfn-perfold
[ "$(git rev-parse HEAD)" = "$(git rev-parse $PERFOLD)" ] && [ "$(git -C $SRC/neuro-causal-pfn rev-parse HEAD)" = "$(git -C $SRC/neuro-causal-pfn rev-parse $CORE)" ] \
  && [ -z "$(git status --porcelain --untracked-files=no)$(git -C $SRC/neuro-causal-pfn status --porcelain --untracked-files=no)" ] \
  || { echo "commit mismatch or modified checkout"; exit 2; }
[ "$(ls $F/fold?.npz 2>/dev/null | wc -l)" -eq 10 ] && [ -f $F/meta.json ] || { echo "inputs incomplete for E13a s$S"; exit 2; }
case $MODE in
  check) O=$P/check/bcf/E13a_s$S/$R/$M
         export NCPFOLD_BCF_RUNS=4 NCPFOLD_BCF_DIAG=$O/bcf_diagnostics.jsonl     # 4 independent fits
         XA="--deficits 3 11" ;;
  panel) O=$P/version_check/lr_tuned_panel/E13a_s$S/$R/$M
         export NCPFOLD_TUNING_LOG=$O/tuning.jsonl
         XA="" ;;
  score) O=$P/out/$E/E13a_s$S/$R/$M
         export NCPFOLD_TUNING_LOG=$O/tuning.jsonl
         XA="--save-predictions" ;;
esac
# one writer per output folder: a duplicate submission stops here instead of deleting a running job's files. A lock
# left by a job that no longer runs (killed, timed out) is taken over.
mkdir -p "$(dirname $O)"; L=$O.lock
if ! mkdir $L 2>/dev/null; then
  h=$(cat $L/job 2>/dev/null)
  if [ -n "$h" ] && [ "$h" != "${SLURM_JOB_ID:-}" ] && squeue -h -j "$h" 2>/dev/null | grep -q .; then
    echo "job $h is writing $O: this duplicate stops"; exit 3
  fi
  echo "stale lock of job ${h:-unknown}: taken over"; rm -rf $L; mkdir $L || { echo "lock race on $O"; exit 3; }
fi
echo "${SLURM_JOB_ID:-$$}" > $L/job
trap 'rm -rf "$L"' EXIT
[ -f $O/DONE ] && { echo "$E s$S $M $R $MODE already done"; exit 0; }
rm -f $O/bcf_diagnostics.jsonl $O/tuning.jsonl
mkdir -p $O/labels; cp -n $W/score_val/$M/labels/*.csv $O/labels/ 2>/dev/null
echo "$E | E13a s$S | $M | rule $R | $MODE | venv $VENV | host $(hostname) | $T cpus | core $(git -C $SRC/neuro-causal-pfn rev-parse --short HEAD) perfold $(git rev-parse --short HEAD) | VALIDATION | $(date +%FT%T)"
t0=$(date +%s)
python -m ncpfold.score --reps $F --data-dir "$A/Full data" \
  --atlas-dir $HOME/Scratch/neuro-causal-pfn/data/atlases --fold-table $A/fold_table_allsite.csv \
  --score-on validation --validation-table $VT --modality $M $EA $RA $XA --out-root $O
rc=$?; echo "rc=$rc wall_s=$(( $(date +%s) - t0 ))"
if [ $rc -eq 0 ] && [ "$MODE" = check ]; then
  python - "$O" <<'PY'
import json, sys, numpy as np
o = sys.argv[1]
L = [json.loads(x) for x in open(f"{o}/bcf_diagnostics.jsonl")]
s = {"fits": len(L), "runs": L[0]["runs"] if L else 0, "independent_runs": all(x["independent_runs"] for x in L),
     "seeds": L[0]["seeds"] if L else [], "draws_per_run": L[0]["draws_per_run"] if L else 0,
     "probit": all(x["probit"] for x in L)}
for k in ("rhat_mean_rd", "ess_mean_rd", "rhat_image_median", "rhat_image_max", "ess_image_median", "ess_image_min",
          "run_sd_image_median", "run_sd_image_max", "run_range_mean_rd"):
    v = np.array([x[k] for x in L], float)
    s[k] = {"min": float(np.nanmin(v)), "median": float(np.nanmedian(v)), "max": float(np.nanmax(v))}
s["share_fits_rhat_mean_rd_below_1.01"] = float(np.mean([x["rhat_mean_rd"] < 1.01 for x in L]))
s["share_fits_rhat_image_max_below_1.05"] = float(np.mean([x["rhat_image_max"] < 1.05 for x in L]))
json.dump(s, open(f"{o}/bcf_convergence_summary.json", "w"), indent=1)
print(json.dumps(s))
PY
  rc=$?; [ $rc -eq 0 ] || echo "convergence summary failed: rc=$rc"
fi
if [ $rc -eq 0 ] && [ "$MODE" = panel ]; then
  EFF=$P/out/lr_tuned/E13a_s$S/$R/$M
  NEWF=$(find $O/replica -name replica_results.csv 2>/dev/null); EFFF=$(find $EFF/replica -name replica_results.csv 2>/dev/null)
  [ "$(echo "$NEWF" | grep -c .)" -eq 1 ] || { echo "panel results table not found once under $O"; rc=4; }
  if [ $rc -eq 0 ] && [ -f $EFF/DONE ] && [ "$(echo "$EFFF" | grep -c .)" -eq 1 ]; then
    python qsub/paperB_effest_version_check.py --stored "$EFFF" --new "$NEWF" --json $O/version_check_lr_tuned.json
    rc=$?
  elif [ $rc -eq 0 ]; then
    echo "the effest lr_tuned run of s$S $M $R is not done: compare once it is, with"
    echo "  python qsub/paperB_effest_version_check.py --stored <$EFF/replica/.../replica_results.csv> --new $NEWF --json $O/version_check_lr_tuned.json"
  fi
fi
[ $rc -eq 0 ] && date +%FT%T > $O/DONE; exit $rc
