#!/bin/bash -l
# Paper B external read (31 Dec 2026), one job = one (part, encoder seed) on the pooled external set (SOOP,
# ISLES 2022, ISLES-24). E13a (base, first training) seed S; the UCLH test read's trials; external latents read
# from Paper A's external read (nothing encoded), through the sha256-checked copies setup.sh made (copy_inputs.sh);
# Paper A's folder is never named here. Outputs on Myriad only; aggregates in the logs.
#   sharp_panel  sharp rule: TabPFN-3.5 and TabICLv2 as S, T, X and DR, the representation part (TabPFN-3.5's
#                regressor given the true effects), predicting no effect                         (GPU)
#   sharp_lret   sharp rule: logistic regression and ExtraTrees as S, T, X and DR                  (CPU)
#   linear       linear rule (coverage_s4): TabPFN-3.5 S, the representation part, no effect     (GPU)
#   nets         sharp rule: the 8 retrained networks of nets.txt by forward pass (seed 0 only: they were
#                trained on E13a seed 0's latents, as their validation scoring)                   (GPU)
# Usage: sbatch <resources> --job-name=pb-ext-<part>-s<S> ext_job.sbatch <part> <S>; the resources (GPU or CPU
# partition) are given by submit.sh ($GPU / $CPU there).
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH --time=06:00:00
#SBATCH --output=/home/ucabcrc/Scratch/paperB_31dec/external/logs/%x-%j.out
set -uo pipefail
umask 077
PART=$1; S=$2
H=$HOME/Scratch; P=$H/paperB_31dec/external; I=$P/inputs/paperA_ext_27dec; A=$H/v45_timing/phase1b/allsite
F=$H/v45_timing/out_siena/E13a/E13a/seed$S/folds; O=$P/out/$PART/E13a_s$S
source $P/code/COMMITS
module load python/3.11.6/gcc-12.3.0; source ~/venvs_ng/panel/bin/activate
export PYTHONPATH="$P/code/neuro-causal-pfn/src:$P/code/neuro-causal-pfn-perfold" OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
cd $P/code/neuro-causal-pfn-perfold
[ "$(git rev-parse --short HEAD)" = "$PERF" ] && [ "$(git -C $P/code/neuro-causal-pfn rev-parse --short HEAD)" = "$CORE" ] \
  && [ -z "$(git status --porcelain)" ] || { echo "commit mismatch"; exit 2; }
[ -f $O/DONE ] && { echo "$PART s$S already done"; exit 0; }
bash qsub/paperB_external/copy_inputs.sh --check $P || exit 2
COMMON=(--reps $F --pool $I/external_pool.tsv --data-dir "$A/Full data" --atlas-dir $H/neuro-causal-pfn/data/atlases
        --fold-table $A/fold_table_allsite.csv --labels-cache $P/labels --out $O
        --latents-from $I/score_ext/E13a_myr_s$S)
case $PART in
  sharp_panel) X=(--panel tabpfn tabicl --only-panel --learners one two x dr --dr-bases tabpfn tabicl
                  --representation-term tabpfn);;
  sharp_lret)  X=(--panel --learners one two x dr --dr-bases logistic_regression extra_trees --device cpu);;
  linear)      X=(--rule coverage_s4 --panel tabpfn --only-panel --learners one --representation-term tabpfn);;
  nets)        [ "$S" = 0 ] || { echo "the networks belong with seed 0"; exit 2; }
               mapfile -t NETS < $P/nets.txt
               [ ${#NETS[@]} -eq 8 ] || { echo "nets.txt lists ${#NETS[@]} networks, expected 8"; exit 2; }
               for n in "${NETS[@]}"; do [ -s "${n#*=}" ] || { echo "missing network ${n%%=*}"; exit 2; }; done
               X=(--panel --estimators "${NETS[@]}" --only-estimators);;
  *) echo "unknown part $PART"; exit 2;;
esac
echo "$PART s$S | $(hostname) | $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) | core $CORE perfold $PERF"
t0=$(date +%s)
python -m ncpfold.external "${COMMON[@]}" "${X[@]}"
rc=$?; echo "$PART s$S rc=$rc wall_s=$(( $(date +%s) - t0 ))"
[ $rc -eq 0 ] && date +%FT%T > $O/DONE
exit $rc
