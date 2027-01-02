#!/bin/bash
# Paper B, H2 in three parts on Myriad's processors (1 Jan 2027; BOARD 2, 23:03). Submits the chain of
# three_job_ng.sbatch, in this order, each step only if the one before succeeded (afterok):
#   2 label jobs (the coverage rules' labels, one per split)  ||  32 sharp-rule scorings (phase 0's)
#   -> phase 0 (every trial reproduces Paper A's ceiling run within 0.0005)
#   -> 160 scorings: coverage_s4, coverage_s3, coverage_s2, coverage_s1 and null x 32 trials (after phase 0 and the labels)
#   -> the reading (after all 192)
# Inputs already on Myriad: Paper A's 32 CEIL_truecov2 representations, the 18 H2 runs' predictions, the squares
# reading's table. Nothing is copied between machines. Every job runs on the standard nodes (feature D): Myriad
# rewrites --constraint, so every node of another type is excluded by name here, and each job checks its own node.
#   bash submit_ng.sh [--dry-run]              the whole chain (refused when cov/ exists)
#   bash submit_ng.sh --diag SPLIT K           2 Jan, BOARD 2, 00:26: score one sharp-rule trial again, once on a
#                                              standard node (diag/std) and once on a node of type T (diag/t_node)
#   bash submit_ng.sh --resume ["split:k ..."] after phase 0 stopped: phase 0 again (the named trials read against
#                                              their standard-node rerun in diag/std), then the 160 scorings and the
#                                              reading. Needs the 32 sharp-rule scorings and the labels done, and no
#                                              p3- job of the first chain left in the queue
set -uo pipefail
MODE=chain; DRY=0
case "${1:-}" in --dry-run) DRY=1;; --diag) MODE=diag; DS=${2:?split}; DK=${3:?k};; --resume) MODE=resume; ALT_TRIALS=${2:-};; "") ;; *) echo "unknown option $1"; exit 2;; esac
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
sharp_done=$(ls -d $P/cov/default/CEIL_truecov2_*/DONE 2>/dev/null | wc -l)
case $MODE in
  chain)  [ -e $P/cov ] && { echo "$P/cov exists: not submitting over an earlier run"; ok=0; };;
  diag)   case $DS in receptor|genetics) ;; *) echo "split must be receptor or genetics"; ok=0;; esac
          [ "$DK" -ge 1 ] 2>/dev/null && [ "$DK" -le 16 ] || { echo "k must be 1 to 16"; ok=0; }
          [ $sharp_done -eq 32 ] || { echo "the 32 sharp-rule scorings are not all done ($sharp_done)"; ok=0; }
          [ -e $P/diag ] && { echo "$P/diag exists: the diagnostic was already submitted"; ok=0; };;
  resume) [ $sharp_done -eq 32 ] || { echo "the 32 sharp-rule scorings are not all done ($sharp_done)"; ok=0; }
          for m in receptor genetics; do ls $P/labels_cov/$m/labels/*.csv > /dev/null 2>&1 || { echo "missing: coverage labels ($m)"; ok=0; }; done
          [ "$(ls -d $P/cov/*/CEIL_truecov2_*/DONE 2>/dev/null | wc -l)" -eq 32 ] || { echo "scorings beyond the sharp rule exist already"; ok=0; }
          [ "$(squeue -u $USER -h -o %j | grep -c '^p3-')" -eq 0 ] || { echo "p3- jobs are still in the queue: cancel the first chain's waiting jobs first"; ok=0; }
          P0_ALT=""; for t in $ALT_TRIALS; do sp=${t%%:*}; k=${t##*:}
            [ -f $P/diag/std/default/CEIL_truecov2_${sp}_$(printf %02d $k 2>/dev/null)/DONE ] || { echo "no finished standard-node rerun of $t"; ok=0; }
            P0_ALT="$P0_ALT $t=$P/diag/std"; done; P0_ALT=${P0_ALT# };;
esac
# the pin: nodes of the partition by type (names only); node-d00a-042 is the faulty node of 31 Dec
T_NODES=$(sinfo -h -p myriad -N -o "%N %f" | awk '$2 ~ /(^|,)T(,|$)/ {print $1}' | sort -u | paste -sd,)
NOT_T_NODES=$(sinfo -h -p myriad -N -o "%N %f" | awk '$2 !~ /(^|,)T(,|$)/ {print $1}' | sort -u | paste -sd,)
sinfo -h -p myriad -N -o "%f" | grep -q -E '(^|,)D(,|$)' || { echo "sinfo lists no standard node"; ok=0; }
[ $MODE = diag ] && [ -z "$T_NODES" ] && { echo "sinfo lists no node of type T"; ok=0; }
NOT_D_NODES=$(sinfo -h -p myriad -N -o "%N %f" | awk '$2 !~ /(^|,)D(,|$)/ {print $1}' | sort -u | paste -sd,)
PIN_STD="--exclude=node-d00a-042${NOT_D_NODES:+,$NOT_D_NODES}"
[ $ok -eq 1 ] || { echo "checks failed; nothing submitted"; exit 2; }
echo "checks passed | $MODE | reader $(git -C $T rev-parse --short HEAD) | scorer abd8494 + e8c3957"
[ $DRY -eq 1 ] && { echo "dry run: 2 label jobs + 32 sharp scorings -> phase 0 -> 160 scorings -> reading (196 jobs)"; exit 0; }
mkdir -p $P/logs
sub(){  # NAME sbatch-options...: submits (pinned to standard nodes unless PIN says otherwise), records, sets ID;
        # stops the whole chain on any failure
  local name=$1; shift
  ID=$(sbatch --parsable -J "$name" ${PIN:-$PIN_STD} "$@" $J) && [ -n "$ID" ] || { echo "sbatch failed: $name; see $REC for what was submitted"; exit 1; }
  echo "$name $ID" >> $REC; }
rest(){  # after phase 0 (job $P0): the 160 scorings and the reading; LDEP = ":id:id" of label jobs still to wait for
  R=(); for rule in coverage_s4 coverage_s3 coverage_s2 coverage_s1 null; do for m in receptor genetics; do for k in $(seq 1 16); do
    dep=afterok:$P0; case $rule in coverage_*) dep=$dep$LDEP;; esac
    sub p3-$rule-${m:0:3}-$k --dependency=$dep --export=ALL,MODE=score,RULE=$rule,M=$m,K=$k; R+=($ID); done; done; done
  sub p3-read -t 12:00:00 --cpus-per-task=8 --mem=48G --dependency=afterok:$P0:$(IFS=:; echo "${R[*]}") --export=ALL,MODE=read; }
case $MODE in
chain)
  REC=$P/submit_record.txt; : > $REC
  L=(); for m in receptor genetics; do sub p3-lab-${m:0:3} -t 02:00:00 --export=ALL,MODE=labels,M=$m; L+=($ID); done
  D=(); for m in receptor genetics; do for k in $(seq 1 16); do
    sub p3-default-${m:0:3}-$k --export=ALL,MODE=score,RULE=default,M=$m,K=$k; D+=($ID); done; done
  sub p3-phase0 -t 00:30:00 --cpus-per-task=2 --mem=8G --dependency=afterok:$(IFS=:; echo "${D[*]}") --export=ALL,MODE=phase0; P0=$ID
  LDEP=":$(IFS=:; echo "${L[*]}")"; rest
  echo "submitted: ${#L[@]} label, ${#D[@]} sharp, phase 0, ${#R[@]} other, reading = $(wc -l < $REC) jobs; record $REC";;
diag)
  REC=$P/diag_record.txt; : > $REC; mkdir -p $P/diag
  sub p3d-std-${DS:0:3}-$DK --export=ALL,MODE=score,RULE=default,M=$DS,K=$DK,OUTROOT=$P/diag/std
  PIN="--exclude=$NOT_T_NODES" sub p3d-tnode-${DS:0:3}-$DK --export=ALL,MODE=score,RULE=default,M=$DS,K=$DK,OUTROOT=$P/diag/t_node,NODE_TYPE=T
  echo "submitted: $(wc -l < $REC) diagnostic scorings of $DS $DK (standard node, type T node); record $REC";;
resume)
  REC=$P/resume_record.txt; : > $REC
  sub p3-phase0 -t 00:30:00 --cpus-per-task=2 --mem=8G "--export=ALL,MODE=phase0,P0_ALT=$P0_ALT"; P0=$ID
  LDEP=""; rest
  echo "submitted: phase 0 (other reference for: ${ALT_TRIALS:-none}), ${#R[@]} scorings, reading = $(wc -l < $REC) jobs; record $REC";;
esac
