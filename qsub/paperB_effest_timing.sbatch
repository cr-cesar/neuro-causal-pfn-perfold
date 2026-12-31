#!/bin/bash -l
# Paper B's further estimators (30 Dec 2026): seconds per fit on SYNTHETIC trials of the validation sizes, one short
# CPU job, so the processor-hours can be estimated before any score. Reads no image and writes only timings (the
# sizes come from the n_train column of an earlier validation results file). Usage:
#   sbatch --export=ALL,SRC=<checkout with ncpfold and neuro-causal-pfn> paperB_effest_timing.sbatch
#SBATCH --partition=myriad
#SBATCH --qos=highcpu48h
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --job-name=pbe-timing
#SBATCH --output=/home/ucabcrc/Scratch/paperB_effest_30dec/logs/%x-%j.out
set -uo pipefail
umask 077
P=$HOME/Scratch/paperB_effest_30dec; SRC=${SRC:-$P/code}; O=$P/timing; mkdir -p $O
R=$HOME/Scratch/paperB_28dec/estcpu/E13a_s0
SIZES="$R/receptor/replica/E13a/E13a/seed0/disconnectome-validation/replica_results.csv $R/genetics/replica/E13a/E13a/seed0/disconnectome-validation/replica_results.csv"
module load python/3.11.6/gcc-12.3.0
cd $SRC/neuro-causal-pfn-perfold
echo "timing | host $(hostname) | $(nproc) cpus | core $(git -C ../neuro-causal-pfn rev-parse --short HEAD) perfold $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) modified"
run() {  # threads venv estimator  (two repeats: the faster one, so a first fit's start-up is not counted)
  local t=$1 v=$2 e=$3
  OMP_NUM_THREADS=$t MKL_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t NCPFOLD_THREADS=$t CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 \
    PYTHONPATH="../neuro-causal-pfn/src:." ~/venvs_ng/$v/bin/python qsub/paperB_effest_timing.py --estimators $e \
    --n 400 1150 2600 4470 --repeats 2 --sizes-from $SIZES --json $O/timing_${e}_t$t.json 2>&1 | grep -v -i warn
}
# the thread counts of paperB_effest_submit.sh
run 4 effest causal_forest
run 1 effest bcf
run 4 effest xgb_tuned
run 2 effest lr_tuned
run 4 neuro causalpfn
echo "done $(date +%FT%T)"
