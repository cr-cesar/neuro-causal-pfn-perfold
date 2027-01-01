#!/bin/bash
# Paper B, H2 in three parts on Myriad's processors (1 Jan 2027; BOARD 2, 23:03). Submits the chain of
# three_job_ng.sbatch, in this order, each step only if the one before succeeded (afterok):
#   2 label jobs (the coverage rules' labels, one per split)  ||  32 sharp-rule scorings (phase 0's)
#   -> phase 0 (every trial reproduces Paper A's ceiling run within 0.0005)
#   -> 160 scorings: coverage_s4, coverage_s3, coverage_s2, coverage_s1 and null x 32 trials (after phase 0 and the labels)
#   -> the reading (after all 192)
# Inputs already on Myriad: Paper A's 32 CEIL_truecov2 representations, the 18 H2 runs' predictions, the squares
# reading's table. Nothing is copied between machines. Usage: bash submit_ng.sh [--dry-run]
set -uo pipefail
DRY=0; [ "${1:-}" = --dry-run ] && DRY=1
H=$HOME/Scratch; P=$H/paperB_1jan_three; T=$P/code/neuro-causal-pfn-perfold; J=$T/qsub/paperB_three/three_job_ng.sbatch
C=$H/paperA_extclin_28dec/code; REPS=$H/paperA_floors_28dec/reps
ok=1
[ -z "$(git -C $T status --porcelain --untracked-files=no)" ] && git -C $T branch -r --contains HEAD | grep -q 'origin/main$' \
  || { echo "this checkout is not clean merged main"; ok=0; }
[ "$(git -C $C/neuro-causal-pfn-perfold rev-parse --short HEAD)" = abd8494 ] && [ "$(git -C $C/neuro-causal-pfn rev-parse --short HEAD)" = e8c3957 ] \
  || { echo "scorer commit mismatch"; ok=0; }
[ "$(ls -d $REPS/CEIL_truecov2_*_[0-9][0-9] 2>/dev/null | wc -l)" -eq 32 ] || { echo "Paper A's 32 representations are not all there"; ok=0; }
for p in $H/paperB_30dec/bc_results/h2 $H/paperB_31dec/squares/out_beachcomber/h2_squares_absolute.csv \
         $H/g1_rerun/in/export_bcb/fold_table.csv $H/v45_timing/out_siena/E13a/E13a/seed0/folds/meta.json; do
  [ -e "$p" ] || { echo "missing: $p"; ok=0; }; done
[ -e $P/cov ] && { echo "$P/cov exists: not submitting over an earlier run"; ok=0; }
[ $ok -eq 1 ] || { echo "checks failed; nothing submitted"; exit 2; }
echo "checks passed | reader $(git -C $T rev-parse --short HEAD) | scorer abd8494 + e8c3957"
[ $DRY -eq 1 ] && { echo "dry run: 2 label jobs + 32 sharp scorings -> phase 0 -> 160 scorings -> reading (196 jobs)"; exit 0; }
mkdir -p $P/logs; REC=$P/submit_record.txt; : > $REC
sub(){  # NAME sbatch-options...: submits, records, sets ID; stops the whole chain on any failure
  local name=$1; shift
  ID=$(sbatch --parsable -J "$name" "$@" $J) && [ -n "$ID" ] || { echo "sbatch failed: $name; see $REC for what was submitted"; exit 1; }
  echo "$name $ID" >> $REC; }
L=(); for m in receptor genetics; do sub p3-lab-${m:0:3} -t 02:00:00 --export=ALL,MODE=labels,M=$m; L+=($ID); done
D=(); for m in receptor genetics; do for k in $(seq 1 16); do
  sub p3-default-${m:0:3}-$k --export=ALL,MODE=score,RULE=default,M=$m,K=$k; D+=($ID); done; done
sub p3-phase0 -t 00:30:00 --cpus-per-task=2 --mem=8G --dependency=afterok:$(IFS=:; echo "${D[*]}") --export=ALL,MODE=phase0; P0=$ID
R=(); for rule in coverage_s4 coverage_s3 coverage_s2 coverage_s1 null; do for m in receptor genetics; do for k in $(seq 1 16); do
  dep=afterok:$P0; case $rule in coverage_*) dep=$dep:$(IFS=:; echo "${L[*]}");; esac
  sub p3-$rule-${m:0:3}-$k --dependency=$dep --export=ALL,MODE=score,RULE=$rule,M=$m,K=$k; R+=($ID); done; done; done
sub p3-read -t 12:00:00 --cpus-per-task=8 --mem=48G --dependency=afterok:$P0:$(IFS=:; echo "${R[*]}") --export=ALL,MODE=read
echo "submitted: ${#L[@]} label, ${#D[@]} sharp, phase 0, ${#R[@]} other, reading = $(wc -l < $REC) jobs; record $REC"
