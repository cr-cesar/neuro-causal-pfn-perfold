#!/bin/bash -l
# Paper B's further estimators (Board, 30 Dec 2026: Claude's entry of 22:26, block A2 of 22:43): ONE scoring on
# Myriad NG's processors, VALIDATION images only (the 1,291 UCLH validation images, 32 trials x 10 folds), Paper A's
# base encoder (E13a, first training: out_siena), per-image predictions kept on Myriad. The UCLH test folds are never
# read. Same inputs and arguments as the 28 Dec validation scorings (ng_estcpu), plus the estimator and the rule.
#   estimator: causal_forest | bcf | xgb_tuned | lr_tuned | causalpfn
#   rule:      sharp (the 5 % rule of the Giles trial, the default) | null (--rule null, no effect)
#   mode:      score (default) | check (bcf only: 4 chains on trials 3 and 11, R-hat and effective sample sizes,
#              aggregates only; its scores are not used)
# Usage (from paperB_effest_submit.sh): sbatch -J <name> <resources> --export=ALL,CORE=<sha>,PERFOLD=<sha> \
#          paperB_effest.sbatch <estimator> <seed> <modality> <rule> [mode]
#SBATCH --partition=myriad
#SBATCH --qos=highcpu48h
#SBATCH --output=/home/ucabcrc/Scratch/paperB_effest_30dec/logs/%x-%j.out
set -uo pipefail
umask 077
E=$1; S=$2; M=$3; R=$4; MODE=${5:-score}
: "${CORE:?set CORE to the merged core commit}" "${PERFOLD:?set PERFOLD to the merged perfold commit}"
P=$HOME/Scratch/paperB_effest_30dec; SRC=$P/code; W=$HOME/Scratch/v45_timing; A=$W/phase1b/allsite
F=$W/out_siena/E13a/E13a/seed$S/folds
VT=$HOME/Scratch/g1_rerun/in/export_bcb/fold_table.csv
module load python/3.11.6/gcc-12.3.0
case $E in
  causalpfn) source ~/venvs_ng/neuro/bin/activate ;;                 # causalpfn 0.1.4 and its cached weights
  causal_forest|bcf|xgb_tuned|lr_tuned) source ~/venvs_ng/effest/bin/activate ;;
  *) echo "unknown estimator $E"; exit 2 ;;
esac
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
if [ "$MODE" = check ]; then
  [ "$E" = bcf ] || { echo "check mode is for bcf"; exit 2; }
  O=$P/check/bcf/E13a_s$S/$R/$M
  export NCPFOLD_BCF_CHAINS=4 NCPFOLD_BCF_DIAG=$O/bcf_diagnostics.jsonl
  XA="--deficits 3 11"
else
  O=$P/out/$E/E13a_s$S/$R/$M
  export NCPFOLD_TUNING_LOG=$O/tuning.jsonl
  XA="--save-predictions"
fi
[ -f $O/DONE ] && { echo "$E s$S $M $R $MODE already done"; exit 0; }
rm -f $O/bcf_diagnostics.jsonl $O/tuning.jsonl
mkdir -p $O/labels; cp -n $W/score_val/$M/labels/*.csv $O/labels/ 2>/dev/null
echo "$E | E13a s$S | $M | rule $R | $MODE | host $(hostname) | $T cpus | core $(git -C $SRC/neuro-causal-pfn rev-parse --short HEAD) perfold $(git rev-parse --short HEAD) | VALIDATION | $(date +%FT%T)"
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
s = {"fits": len(L), "chains": L[0]["chains"] if L else 0, "draws_per_chain": L[0]["draws_per_chain"] if L else 0,
     "probit": all(x["probit"] for x in L)}
for k in ("rhat_mean_rd", "ess_mean_rd", "rhat_image_median", "rhat_image_max", "ess_image_median", "ess_image_min"):
    v = np.array([x[k] for x in L], float)
    s[k] = {"min": float(np.nanmin(v)), "median": float(np.nanmedian(v)), "max": float(np.nanmax(v))}
s["share_fits_rhat_mean_rd_below_1.01"] = float(np.mean([x["rhat_mean_rd"] < 1.01 for x in L]))
s["share_fits_rhat_image_max_below_1.05"] = float(np.mean([x["rhat_image_max"] < 1.05 for x in L]))
json.dump(s, open(f"{o}/bcf_convergence_summary.json", "w"), indent=1)
print(json.dumps(s))
PY
fi
[ $rc -eq 0 ] && date +%FT%T > $O/DONE; exit $rc
