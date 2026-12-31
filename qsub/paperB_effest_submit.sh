#!/bin/bash
# Paper B's further estimators (Board, 30 Dec 2026, 22:26 / block A2 of 22:43): submit the validation scorings on Myriad
# NG's processors. Encoder E13a (first training) seeds 0-2 x {receptor, genetics} x {sharp rule, null rule} for each of
# causal_forest, bcf, xgb_tuned, lr_tuned and causalpfn (60 jobs), plus the Bayesian causal forest's convergence check
# (seed 0, both splits, both rules, 4 chains on trials 3 and 11: 4 jobs), plus the version check of the effest venv
# (scikit-learn 1.6.1) against the stored 28 Dec values (1.4.2), with the panel venv as control (2 splits x 2 venvs: 4
# jobs). 68 jobs. No card. Nothing is chosen on these scores.
# Usage, after the merge and paperB_effest_setup.sh:
#   CORE=<merged core sha> PERFOLD=<merged perfold sha> bash paperB_effest_submit.sh          (DRY=1 prints only)
set -uo pipefail
: "${CORE:?set CORE}" "${PERFOLD:?set PERFOLD}"
P=$HOME/Scratch/paperB_effest_30dec; SB=$P/code/neuro-causal-pfn-perfold/qsub/paperB_effest.sbatch
mkdir -p $P/logs
# resources per estimator (cpus, memory, time limit). From the timings of 30-31 Dec on synthetic trials of these sizes
# (paperB_effest_timing.sbatch): estimated wall per job (one seed, split and rule) causal_forest 1.3 h at 4 threads,
# bcf 2.3 h at 1 thread, xgb_tuned 1.8 h at 4, lr_tuned 0.2 h at 2, causalpfn 0.3 h at 4; limits about 4x that.
declare -A RES=(
  [causal_forest]="--cpus-per-task=4 --mem=16G --time=6:00:00"
  [bcf]="--cpus-per-task=1 --mem=8G --time=10:00:00"
  [xgb_tuned]="--cpus-per-task=4 --mem=16G --time=8:00:00"
  [lr_tuned]="--cpus-per-task=2 --mem=8G --time=2:00:00"
  [causalpfn]="--cpus-per-task=4 --mem=32G --time=3:00:00"
)
CHECK_RES="--cpus-per-task=1 --mem=8G --time=12:00:00"
VC=$P/code/neuro-causal-pfn-perfold/qsub/paperB_effest_version_check.sbatch     # 16 cpus, 32G, 3 h in its header
n=0
sub() {  # name resources args...
  local name=$1 res=$2; shift 2
  if [ "${DRY:-0}" = 1 ]; then
    echo "sbatch --parsable -J $name $res --export=ALL,CORE=$CORE,PERFOLD=$PERFOLD $SB $*"
  else
    local j; j=$(sbatch --parsable -J "$name" $res --export=ALL,CORE=$CORE,PERFOLD=$PERFOLD "$SB" "$@") \
      && { echo "$name $j"; n=$((n + 1)); }
  fi
}
for E in causal_forest bcf xgb_tuned lr_tuned causalpfn; do
  for S in 0 1 2; do for M in receptor genetics; do for R in sharp null; do
    sub "pbe-$E-s$S-${M:0:3}-$R" "${RES[$E]}" $E $S $M $R
  done; done; done
done
for M in receptor genetics; do for R in sharp null; do
  sub "pbe-bcfcheck-s0-${M:0:3}-$R" "$CHECK_RES" bcf 0 $M $R check
done; done
for V in effest panel; do for M in receptor genetics; do
  if [ "${DRY:-0}" = 1 ]; then
    echo "sbatch --parsable -J pbe-vcheck-$V-${M:0:3} --export=ALL,CORE=$CORE,PERFOLD=$PERFOLD $VC $M $V"
  else
    j=$(sbatch --parsable -J "pbe-vcheck-$V-${M:0:3}" --export=ALL,CORE=$CORE,PERFOLD=$PERFOLD "$VC" $M $V) \
      && { echo "pbe-vcheck-$V-${M:0:3} $j"; n=$((n + 1)); }
  fi
done; done
[ "${DRY:-0}" = 1 ] || { echo "submitted: $n"; squeue -u $USER -h -o "%T %P" | sort | uniq -c; }
