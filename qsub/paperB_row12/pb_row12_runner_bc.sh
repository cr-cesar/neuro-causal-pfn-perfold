#!/bin/bash
# Paper B, row 12, on beachcomber's card (2 Jan 2027; design on BOARD 2, 1 Jan, 23:52; Gladys's yes in the Paper B
# session). The Neuro-CausalPFN against TabPFN-3.5 as S-learner with equal numbers of copies, on the validation
# images, encoder seed 0 (Paper A's base encoder, first training), both splits, the sharp rule and the rule with no
# effect. The network: retrained on all King's lesions, current prior (full) and second prior (nullweak), model
# seeds 0 to 3.
#   Scorer: the merged code of rows 5 and 6 and of the H2 runs (core e8c3957, perfold abd8494), unchanged. Its own
#   switches set the copies: TABPFN_N_ESTIMATORS=1 (TabPFN-3.5 with one copy; unset = its usual 8) and
#   PFN_ROTATIONS=K (the network averaged over the identity and K random rotations; unset = one pass).
#   Stage 1: TabPFN-3.5 with 8 copies and the networks' single pass, both rules; then the two checks: each must
#            reproduce its stored value within 0.0005 per rule, split and deficit, else nothing more runs.
#   Stage 2: TabPFN-3.5 with 1 copy; the networks with 8 copies (PFN_ROTATIONS=7) and with 2 (PFN_ROTATIONS=1, with
#            per-image predictions, for the 4 model seeds averaged).
#   Reading: ncpfold.row12_read (this repository's merged main): its checks first, then the tables.
# Card: the flag /scratch0/ccornejo/PAPERB_HAS_CARD while it runs; waits for a free card. Per-image predictions stay
# on beachcomber. Prints no patient-level names. Usage: bash pb_row12_runner_bc.sh [--dry-run]
set -uo pipefail
umask 077
DRY=0; [ "${1:-}" = --dry-run ] && DRY=1
B=/scratch0/ccornejo; MY=$B/my; P=$B/paperB_2jan_row12; SC=$B/scorecheck_22dec
C=$MY/paperA_extclin_28dec/code                         # the scorer
T=$P/code/neuro-causal-pfn-perfold                      # this repository, merged main (the reader)
F=$MY/v45_timing/out_siena/E13a/E13a/seed0/folds; NETS=$MY/paperB_28dec/bc_results/retrain/train
REFS=$MY/paperB_2jan_row12/refs/row12_refs.csv
MAPS="$MY/v45_timing/phase1b/allsite/Full data"; FTA=$MY/v45_timing/phase1b/allsite/fold_table_allsite.csv
FTV=$MY/g1_rerun/in/export_bcb/fold_table.csv; AT=$MY/neuro-causal-pfn/data/atlases; DEFLAB=$MY/v45_timing/score_val
FLAG=$B/PAPERB_HAS_CARD; LOG=$P/row12.log; RUNS=$P/runs; LANES=${LANES:-3}
ts(){ TZ=Europe/London date '+%F %T %Z'; }
say(){ echo "$(ts) $*" | tee -a $LOG; }
mkdir -p $P/logs $RUNS; touch $P/done.tsv
source $SC/venv/bin/activate
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TABPFN_MODEL_CACHE_DIR=$SC/tabpfn_cache
SCOREPATH="$C/neuro-causal-pfn/src:$C/neuro-causal-pfn-perfold"
unset TABPFN_N_ESTIMATORS PFN_ROTATIONS PFN_ARM_FLIP PFN_ROTATIONS_SEED PFN_CONTEXT_SELECT PFN_CONTEXT_REPEAT TABPFN_MODEL_PATH

# ---- checks (also the dry run) ----
ok=1
[ "$(git -C $C/neuro-causal-pfn-perfold rev-parse --short HEAD)" = abd8494 ] && [ "$(git -C $C/neuro-causal-pfn rev-parse --short HEAD)" = e8c3957 ] \
  && [ -z "$(git -C $C/neuro-causal-pfn-perfold status --porcelain --untracked-files=no)" ] \
  && [ -z "$(git -C $C/neuro-causal-pfn status --porcelain --untracked-files=no)" ] || { say "scorer: commit mismatch or local changes"; ok=0; }
[ -z "$(git -C $T status --porcelain --untracked-files=no)" ] && git -C $T branch -r --contains HEAD 2>/dev/null | grep -q 'origin/main$' \
  && [ -f $T/ncpfold/row12_read.py ] || { say "reader: not a clean checkout of merged main"; ok=0; }
[ "$(ls $F/fold?.npz 2>/dev/null | wc -l)" -eq 10 ] && [ -f $F/meta.json ] || { say "inputs incomplete: E13a seed 0"; ok=0; }
for V in full nullweak; do for s in 0 1 2 3; do [ -s $NETS/${V}_e13a0_s$s/pfn.pt ] || { say "missing: network $V seed $s"; ok=0; }; done; done
for m in receptor genetics; do ls $DEFLAB/$m/labels/labels_${m}_*.csv > /dev/null 2>&1 || { say "missing: default labels ($m)"; ok=0; }; done
for p in "$MAPS" $FTA $FTV $AT/2mm_parcellations $SC/tabpfn_cache $REFS; do [ -e "$p" ] || { say "missing: $(basename "$p")"; ok=0; }; done
[ "$(sha256sum $REFS 2>/dev/null | cut -c1-16)" = 3212bb559f1877c7 ] || { say "the reference table is not the one built on Myriad on 2 Jan"; ok=0; }
PYTHONPATH=$SCOREPATH python -c "import torch, tabpfn, ncpfold.score; from neurocausalpfn.pfn.estimator import PFNEstimator; from neurocausalpfn.prior import trial_rules; assert 'null' in trial_rules.RULES; assert torch.cuda.is_available()" 2>/dev/null \
  || { say "environment: imports or CUDA failed"; ok=0; }
[ $ok -eq 1 ] || { say "checks failed; nothing runs"; exit 2; }
NL=(); for V in full nullweak; do for s in 0 1 2 3; do NL+=("${V}_s$s"); done; done
S1=(); for R in sharp null; do S1+=("tab 8 $R tabpfn"); for n in "${NL[@]}"; do S1+=("net 1 $R $n"); done; done
S2=(); for R in sharp null; do S2+=("tab 1 $R tabpfn"); for c in 8 2; do for n in "${NL[@]}"; do S2+=("net $c $R $n"); done; done; done
say "checks passed | $(hostname) | scorer core e8c3957 perfold abd8494 | reader $(git -C $T rev-parse --short HEAD) | $(python -c 'import torch,tabpfn;print("torch",torch.__version__,"tabpfn",tabpfn.__version__)') | stage 1: ${#S1[@]} runs, stage 2: ${#S2[@]} runs, $LANES lanes"
if [ $DRY -eq 1 ]; then say "dry run: stage 1, the two checks, stage 2, the reading"; exit 0; fi

# ---- the card ----
touch $FLAG; trap 'rm -f $FLAG; say "flag removed (runner exit)"' EXIT; say "flag set"
while :; do
  busy=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l)
  [ "$busy" -eq 0 ] && { say "card free"; break; }; sleep 60
done

one(){  # KIND COPIES RULE NAME: receptor then genetics
  local K=$1 c=$2 R=$3 N=$4 m t rc ra="" O=$RUNS/${1}_c$2/$3/$4; local X=()
  [ -f $O/DONE ] && return 0
  [ $R = null ] && ra="--rule null"
  if [ $K = tab ]; then X=(--panel tabpfn --only-panel --learners one)
  else local V=${N%_s*} s=${N##*_s}; X=(--estimators $NETS/${V}_e13a0_s$s/pfn.pt --only-estimators); [ $c = 2 ] && X+=(--save-predictions); fi
  for m in receptor genetics; do mkdir -p $O/$m/labels
    cp -n $DEFLAB/$m/labels/labels_${m}_*.csv $O/$m/labels/ 2>/dev/null
    t=$(date +%s)
    ( cd $C/neuro-causal-pfn-perfold
      [ $K = tab ] && [ $c = 1 ] && export TABPFN_N_ESTIMATORS=1
      [ $K = net ] && [ $c != 1 ] && export PFN_ROTATIONS=$((c - 1))
      PYTHONPATH=$SCOREPATH python -m ncpfold.score --reps $F --data-dir "$MAPS" --atlas-dir $AT --fold-table $FTA \
        --score-on validation --validation-table $FTV --modality $m "${X[@]}" $ra --out-root $O/$m ) > $P/logs/${K}_c${c}_${R}_${N}_$m.txt 2>&1 < /dev/null
    rc=$?; printf '%s\t%s\t%s\t%s\n' "$K c$c $R $N" $m $rc $(( $(date +%s) - t )) >> $P/done.tsv
    [ $rc -ne 0 ] && { echo "$K c$c $R $N $m" >> $P/failed.txt; return 1; }
  done; touch $O/DONE; return 0; }
pool(){  # NAME-OF-ARRAY: its items dealt round-robin to LANES lanes
  local -n items=$1; local label=$1 t=$(date +%s) pids=() i j
  for ((j = 0; j < LANES; j++)); do ( for ((i = j; i < ${#items[@]}; i += LANES)); do one ${items[$i]}; done ) & pids+=($!); done
  for p in "${pids[@]}"; do wait $p; done
  local n=0 it; for it in "${items[@]}"; do set -- $it; [ -f $RUNS/${1}_c$2/$3/$4/DONE ] && n=$((n + 1)); done
  say "$label: $n of ${#items[@]} runs done, wall_s=$(( $(date +%s) - t ))"; [ $n -eq ${#items[@]} ]; }
reader(){ ( cd $T && CUDA_VISIBLE_DEVICES="" PYTHONPATH=$T python -m ncpfold.row12_read --runs $RUNS --refs $REFS --out $P/out "$@" ) >> $LOG 2>&1; }

# ---- stage 1 and the two checks ----
if [ ! -f $P/stage1.ok ]; then
  pool S1 || { say "stage 1: not every run finished; nothing more runs"; exit 1; }
  reader --stage 1 || { say "stage 1: a stored value is not reproduced; nothing more runs"; exit 1; }
  touch $P/stage1.ok; say "stage 1 passed: TabPFN-3.5 with 8 copies and the networks' single pass reproduce their stored values"
fi
# ---- stage 2 ----
pool S2 || { say "stage 2: not every run finished; nothing is read"; exit 1; }
rm -f $FLAG; trap - EXIT; say "flag removed: the card is free"
# ---- the reading (CPU) ----
t=$(date +%s)
reader || { say "reading: a check failed or the reading failed; nothing read"; exit 1; }
say "reading done, wall_s=$(( $(date +%s) - t ))"
