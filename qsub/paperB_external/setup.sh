#!/bin/bash
# Paper B external read on Myriad NG (31 Dec 2026): checkout, checked copy of Paper A's inputs, network list.
# Login node, light work; scores nothing. Usage: bash setup.sh <core commit> <perfold commit>  (the merged ones)
set -euo pipefail
umask 077
CORE=${1:?core commit}; PERF=${2:?perfold commit}
H=$HOME/Scratch; P=$H/paperB_31dec/external; PA=$H/paperA_ext_27dec
mkdir -p $P/logs $P/code $P/labels $P/out; chmod 700 $H/paperB_31dec $P
for r in neuro-causal-pfn neuro-causal-pfn-perfold; do
  [ -d $P/code/$r/.git ] || git clone -q https://github.com/cr-cesar/$r.git $P/code/$r
  git -C $P/code/$r fetch -q origin
done
git -C $P/code/neuro-causal-pfn checkout -q $CORE
git -C $P/code/neuro-causal-pfn-perfold checkout -q $PERF
printf "CORE=%s\nPERF=%s\n" "$(git -C $P/code/neuro-causal-pfn rev-parse --short HEAD)" \
  "$(git -C $P/code/neuro-causal-pfn-perfold rev-parse --short HEAD)" > $P/code/COMMITS
cat $P/code/COMMITS
# Paper A's pool, sharp-rule labels and stored external latents: copied once, sha256-checked, read-only (the
# coverage labels: ext_labels.sbatch). From here on nothing reads Paper A's folder.
bash $P/code/neuro-causal-pfn-perfold/qsub/paperB_external/copy_inputs.sh $PA $P
# the networks: NAME=path, one per line. The 4 King's-lesion networks of the current prior (trained on E13a seed
# 0's KCH pool, 28-29 Dec) are listed here; the 4 networks on all 6,574 maps are appended when they exist.
N=$P/nets.txt
if [ ! -s $N ]; then
  for s in 0 1 2 3; do echo "kch_current_s$s=$H/paperB_28dec/bc_results/retrain/train/full_e13a0_s$s/pfn.pt"; done > $N
fi
while IFS== read -r name path; do [ -s "$path" ] && echo "net $name ok" || echo "net $name MISSING"; done < $N
for s in 0 1 2; do echo "E13a s$s: $(ls $P/inputs/paperA_ext_27dec/score_ext/E13a_myr_s$s/latents/fold?.npz | wc -l) stored external latent folds (copies)"; done
df -h $H | tail -1 | awk '{print "disk free: "$4}'
