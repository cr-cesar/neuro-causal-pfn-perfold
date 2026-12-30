#!/bin/bash
# Paper B external read: submit everything (run only after the Board entry and the go). Order: coverage labels
# (CPU) -> linear jobs held on them; sharp_panel s0-s2 and linear s0-s2 (GPU); sharp_lret s0-s2 (CPU); nets s0
# (GPU, only when nets.txt lists 8 networks that exist).
set -uo pipefail
P=$HOME/Scratch/paperB_31dec/external; cd $P/code/neuro-causal-pfn-perfold/qsub/paperB_external
[ -s $P/code/COMMITS ] || { echo "run setup.sh first"; exit 2; }
GPU=(--partition=gpu --qos=freegpu --gres=gpu:1 "--constraint=F|L|U|V|E")
CPU=(--partition=myriad --qos=highcpu48h --cpus-per-task=16 --mem-per-cpu=4G)
lj=$(sbatch --parsable --job-name=pb-ext-labels ext_labels.sbatch) || exit 1; echo "labels -> $lj"
for S in 0 1 2; do
  echo "sharp_panel s$S -> $(sbatch --parsable "${GPU[@]}" --time=06:00:00 --job-name=pb-ext-sharp_panel-s$S ext_job.sbatch sharp_panel $S)"
  echo "linear s$S -> $(sbatch --parsable "${GPU[@]}" --dependency=afterok:$lj --time=03:00:00 --job-name=pb-ext-linear-s$S ext_job.sbatch linear $S)"
  echo "sharp_lret s$S -> $(sbatch --parsable "${CPU[@]}" --time=08:00:00 --job-name=pb-ext-sharp_lret-s$S ext_job.sbatch sharp_lret $S)"
done
if [ "$(grep -c = $P/nets.txt)" -eq 8 ]; then
  echo "nets s0 -> $(sbatch --parsable "${GPU[@]}" --time=03:00:00 --job-name=pb-ext-nets-s0 ext_job.sbatch nets 0)"
else echo "nets: nets.txt lists $(grep -c = $P/nets.txt) of 8 networks; not submitted. When the 4 all-6,574 networks exist, append them (NAME=path) and run the nets line of this script."; fi
