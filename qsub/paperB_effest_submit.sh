#!/bin/bash
# Paper B's further estimators (Board, 30 Dec 2026, 22:26 / block A2 of 22:43): submit the validation scorings on Myriad
# NG's processors. Encoder E13a (first training) seeds 0-2 x {receptor, genetics} x {sharp rule, null rule} for each of
# causal_forest, bcf, xgb_tuned, lr_tuned and causalpfn (group main: 60 jobs), plus the Bayesian causal forest's
# convergence check (group bcfcheck: seed 0, both splits, both rules, 4 independent runs on trials 3 and 11: 4 jobs),
# plus the version check of the effest venv (scikit-learn 1.6.1) against the stored 28 Dec values (1.4.2), with the
# panel venv as control (group vcheck: 2 splits x 2 venvs: 4 jobs), plus the tuned logistic regression scored again in
# the panel venv and compared with its effest run (group lrpanel: seed 0, sharp rule, 2 splits: 2 jobs). 70 jobs.
# No card. Nothing is chosen on these scores.
# Usage, after the merge and paperB_effest_setup.sh:
#   CORE=<merged core sha> PERFOLD=<merged perfold sha> [ONLY="bcfcheck vcheck"] bash paperB_effest_submit.sh
#   (DRY=1 prints only; ONLY picks groups among main, bcfcheck, vcheck and lrpanel, all by default)
set -uo pipefail
: "${CORE:?set CORE}" "${PERFOLD:?set PERFOLD}"
GROUPS_ON=" ${ONLY:-main bcfcheck vcheck lrpanel} "
for g in $GROUPS_ON; do case $g in main|bcfcheck|vcheck|lrpanel) ;; *) echo "unknown group $g"; exit 2 ;; esac; done
on() { [[ "$GROUPS_ON" == *" $1 "* ]]; }
# sbatch --export=ALL passes this shell's environment on: no estimator knob may ride along (the sbatch files drop them
# too). NCPFOLD_BCF_CHAINS is withdrawn; CAUSALPFN_CONTEXT_CAP would subsample CausalPFN's context.
for v in $(compgen -e | grep -E '^(NCPFOLD_|CAUSALPFN_|PFN_)'); do unset "$v"; done
P=$HOME/Scratch/paperB_effest_30dec; SB=$P/code/neuro-causal-pfn-perfold/qsub/paperB_effest.sbatch
mkdir -p $P/logs
LOG="--output=$P/logs/%x-%j.out"           # built from $HOME: no user name in the repository's files
# resources per estimator (cpus, memory, time limit). From the timings of 30-31 Dec on synthetic trials of these sizes
# (paperB_effest_timing.sbatch): estimated wall per job (one seed, split and rule) causal_forest 1.3 h at 4 threads,
# bcf 2.3 h at 1 thread, xgb_tuned 1.8 h at 4, lr_tuned 0.2 h at 2, causalpfn 0.3 h at 4; limits about 4x that.
# The 1-cpu jobs (bcf and its check) go to QOS 1cpu72h: the sbatch header's highcpu48h needs at least 2 cpus
# (QOSMinCpuNotSatisfied at the 31 Dec 06:10 submission).
declare -A RES=(
  [causal_forest]="--cpus-per-task=4 --mem=16G --time=6:00:00"
  [bcf]="--qos=1cpu72h --cpus-per-task=1 --mem=8G --time=10:00:00"
  [xgb_tuned]="--cpus-per-task=4 --mem=16G --time=8:00:00"
  [lr_tuned]="--cpus-per-task=2 --mem=8G --time=2:00:00"
  [causalpfn]="--cpus-per-task=4 --mem=32G --time=3:00:00"
)
CHECK_RES="--qos=1cpu72h --cpus-per-task=1 --mem=8G --time=12:00:00"
VC=$P/code/neuro-causal-pfn-perfold/qsub/paperB_effest_version_check.sbatch     # 16 cpus, 32G, 3 h in its header
n=0
sub() {  # name resources script args...
  local name=$1 res=$2 script=$3; shift 3
  if [ "${DRY:-0}" = 1 ]; then
    echo "sbatch --parsable -J $name $res $LOG --export=ALL,CORE=$CORE,PERFOLD=$PERFOLD $script $*"
  else
    local j; j=$(sbatch --parsable -J "$name" $res "$LOG" --export=ALL,CORE=$CORE,PERFOLD=$PERFOLD "$script" "$@") \
      && { echo "$name $j"; n=$((n + 1)); }
  fi
}
if on main; then
  for E in causal_forest bcf xgb_tuned lr_tuned causalpfn; do
    for S in 0 1 2; do for M in receptor genetics; do for R in sharp null; do
      sub "pbe-$E-s$S-${M:0:3}-$R" "${RES[$E]}" "$SB" $E $S $M $R
    done; done; done
  done
fi
if on bcfcheck; then
  for M in receptor genetics; do for R in sharp null; do
    sub "pbe-bcfcheck-s0-${M:0:3}-$R" "$CHECK_RES" "$SB" bcf 0 $M $R check
  done; done
fi
if on vcheck; then
  for V in effest panel; do for M in receptor genetics; do
    sub "pbe-vcheck-$V-${M:0:3}" "" "$VC" $M $V
  done; done
fi
if on lrpanel; then
  for M in receptor genetics; do
    sub "pbe-lrpanel-s0-${M:0:3}-sharp" "${RES[lr_tuned]}" "$SB" lr_tuned 0 $M sharp panel
  done
fi
[ "${DRY:-0}" = 1 ] || { echo "submitted: $n"; squeue -u $USER -h -o "%T %P" | sort | uniq -c; }
