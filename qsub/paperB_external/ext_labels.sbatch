#!/bin/bash -l
# Paper B external read: the coverage labels the linear rule (coverage_s4) reads, for the training maps and the
# pooled external maps, both splits (CPU). Aggregates only.
#SBATCH --partition=myriad
#SBATCH --qos=highcpu48h
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=/home/ucabcrc/Scratch/paperB_31dec/external/logs/%x-%j.out
set -uo pipefail
umask 077
H=$HOME/Scratch; P=$H/paperB_31dec/external; I=$P/inputs/paperA_ext_27dec; A=$H/v45_timing/phase1b/allsite
module load python/3.11.6/gcc-12.3.0; source ~/venvs_ng/panel/bin/activate
export PYTHONPATH="$P/code/neuro-causal-pfn/src:$P/code/neuro-causal-pfn-perfold" OMP_NUM_THREADS=4
cd $P/code/neuro-causal-pfn-perfold
bash qsub/paperB_external/copy_inputs.sh --check $P || exit 2   # the pool: the checked copy
t0=$(date +%s)
python -m ncpfold.external --labels-only --rule coverage_s4 --pool $I/external_pool.tsv --data-dir "$A/Full data" \
  --atlas-dir $H/neuro-causal-pfn/data/atlases --labels-cache $P/labels --out $P/out/labels_stage
echo "labels rc=$? wall_s=$(( $(date +%s) - t0 ))"
