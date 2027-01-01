#!/bin/bash
# Paper B, H2 in three parts, on beachcomber's card (1 Jan 2027; proposed on BOARD 2 at 05:56; Gladys's yes in the
# Paper B session). TabPFN-3.5 as S-learner (learner one) and TabPFN's regressor fitted to the true effects (the
# representation term, learner oracle), each given the trial's own two true half coverages (no encoder), on the
# validation images, both splits, all six rules of H2; per-image predictions saved for the reading.
#   Scorer: the same merged code as the 18 H2 runs (core e8c3957, perfold abd8494), the same inputs and arguments,
#   plus --deficits k (one trial per representation). Builder and reader: this repository's merged main.
#   1. Build the 32 representations from the maps on beachcomber (CPU); their hashes must equal Paper A's folders
#      on Myriad (inputs/paperA_truecov2_sha.tsv), else nothing runs.
#   2. Phase 0: the sharp rule, all 32 trials; the S-learner per trial must reproduce Paper A's ceiling run
#      (inputs/paperA_truecov2_S.csv: split, k, s_learner) within 0.0005, else nothing more runs.
#   3. The five other rules x 32 trials, in LANES lanes side by side on the card (default 6).
#   4. The reading (ncpfold.h2_three_parts): checks first; it opens the numbers only if every check passes.
# Card: the flag /scratch0/ccornejo/PAPERB_HAS_CARD while it runs (Paper A's runner then starts nothing new); waits
# for a free card (no compute process over 1 GB). No new scoring after 1 Jan 21:00 London. Prints no patient-level
# names. Usage: bash pb_three_runner_bc.sh [--dry-run]   (dry run: checks only, no flag, nothing built or scored)
set -uo pipefail
umask 077
DRY=0; [ "${1:-}" = --dry-run ] && DRY=1
B=/scratch0/ccornejo; MY=$B/my; P=$B/paperB_1jan/three; IN=$P/inputs; SC=$B/scorecheck_22dec
C=$MY/paperA_extclin_28dec/code                        # the scorer of the H2 runs
T=$P/code/neuro-causal-pfn-perfold                     # this repository, merged main
BASE=$B/paperB_30dec/inputs/E13a/E13a/seed0/folds      # the base encoder folder of the H2 runs
MAPS="$MY/v45_timing/phase1b/allsite/Full data"; FTA=$MY/v45_timing/phase1b/allsite/fold_table_allsite.csv
FTV=$MY/g1_rerun/in/export_bcb/fold_table.csv; AT=$MY/neuro-causal-pfn/data/atlases; DEFLAB=$MY/v45_timing/score_val
COVLAB=$B/paperB_30dec/labels_cov; REPS=$P/reps; OUT=$P/cov
FLAG=$B/PAPERB_HAS_CARD; LOG=$P/three.log; STOP=$(TZ=Europe/London date -d "2027-01-01 21:00:00" +%s)
RULES=(coverage_s4 coverage_s3 coverage_s2 coverage_s1 null); LANES=${LANES:-6}
ts(){ TZ=Europe/London date '+%F %T %Z'; }
say(){ echo "$(ts) $*" | tee -a $LOG; }
mkdir -p $P/logs $OUT; touch $P/done.tsv
source $SC/venv/bin/activate
export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5 TABPFN_MODEL_CACHE_DIR=$SC/tabpfn_cache
SCOREPATH="$C/neuro-causal-pfn/src:$C/neuro-causal-pfn-perfold"

# ---- checks (also the dry run) ----
ok=1
[ "$(git -C $C/neuro-causal-pfn-perfold rev-parse --short HEAD)" = abd8494 ] && [ "$(git -C $C/neuro-causal-pfn rev-parse --short HEAD)" = e8c3957 ] \
  && [ -z "$(git -C $C/neuro-causal-pfn-perfold status --porcelain --untracked-files=no)" ] \
  && [ -z "$(git -C $C/neuro-causal-pfn status --porcelain --untracked-files=no)" ] || { say "scorer: commit mismatch or local changes"; ok=0; }
[ -z "$(git -C $T status --porcelain --untracked-files=no)" ] && git -C $T branch -r --contains HEAD 2>/dev/null | grep -q 'origin/main$' \
  && [ -f $T/ncpfold/h2_three_parts.py ] && [ -f $T/qsub/paperB_three/build_truecov2.py ] \
  || { say "builder/reader: not a clean checkout of merged main"; ok=0; }
[ "$(ls $BASE/fold?.npz 2>/dev/null | wc -l)" -eq 10 ] && [ -f $BASE/meta.json ] || { say "base encoder folder incomplete"; ok=0; }
for p in "$MAPS" $FTA $FTV $AT/2mm_parcellations $IN/paperA_truecov2_sha.tsv $IN/paperA_truecov2_S.csv $SC/tabpfn_cache \
         $B/paperB_30dec/h2 $B/paperB_31dec/squares/out/h2_squares_absolute.csv; do [ -e "$p" ] || { say "missing: $(basename "$p")"; ok=0; }; done
for m in receptor genetics; do ls $DEFLAB/$m/labels/labels_${m}_*.csv > /dev/null 2>&1 || { say "missing: default labels ($m)"; ok=0; }
  ls $COVLAB/$m/labels/*.csv > /dev/null 2>&1 || { say "missing: coverage labels ($m)"; ok=0; }; done
[ "$(wc -l < $IN/paperA_truecov2_sha.tsv)" -eq 32 ] || { say "the reference hashes are not 32 lines"; ok=0; }
PYTHONPATH=$SCOREPATH python -c "import torch, tabpfn, ncpfold.score; from neurocausalpfn.prior import trial_rules; assert torch.cuda.is_available()" 2>/dev/null \
  || { say "environment: imports or CUDA failed"; ok=0; }
[ $ok -eq 1 ] || { say "checks failed; nothing runs"; exit 2; }
say "checks passed | $(hostname) | scorer core e8c3957 perfold abd8494 | builder/reader $(git -C $T rev-parse --short HEAD) | $(python -c 'import torch,tabpfn;print("torch",torch.__version__,"tabpfn",tabpfn.__version__)') | 6 rules x 32 trials"
if [ $DRY -eq 1 ]; then say "dry run: build 32 representations, phase 0 = default x 32 trials, then ${RULES[*]} x 32 in $LANES lanes, then the reading"; exit 0; fi

# ---- 1. the 32 representations (CPU), compared with Paper A's by hash ----
if [ ! -f $P/reps.ok ]; then
  pids=(); for m in receptor genetics; do
    ( cd $T && PYTHONPATH="$C/neuro-causal-pfn/src" OMP_NUM_THREADS=8 python qsub/paperB_three/build_truecov2.py --base $BASE \
        --maps "$MAPS" --atlas-dir $AT --out $REPS --splits $m ) > $P/logs/build_$m.txt 2>&1 < /dev/null & pids+=($!); done
  bad=0; for p in "${pids[@]}"; do wait $p || bad=$((bad+1)); done
  [ $bad -eq 0 ] || { say "build: $bad of 2 splits failed; nothing runs"; exit 1; }
  cat $P/logs/build_receptor.txt $P/logs/build_genetics.txt | grep -P '^CEIL_truecov2_\w+\t[0-9a-f]{64}$' | sort > $P/reps_sha.tsv
  if ! diff -q <(sort $IN/paperA_truecov2_sha.tsv) $P/reps_sha.tsv > /dev/null; then
    say "the representations built here differ from Paper A's on Myriad in $(diff <(sort $IN/paperA_truecov2_sha.tsv) $P/reps_sha.tsv | grep -c '^>') of 32; nothing runs"; exit 1; fi
  touch $P/reps.ok; say "32 representations built; all 32 equal Paper A's by hash"
fi

# ---- the card ----
touch $FLAG; trap 'rm -f $FLAG; say "flag removed (runner exit)"' EXIT; say "flag set: Paper A's runner starts nothing new"
while :; do
  busy=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l)
  [ "$busy" -eq 0 ] && { say "card free"; break; }; sleep 60
done

one(){  # RULE SPLIT K
  local R=$1 m=$2 k=$3 ra="" t rc; local N=CEIL_truecov2_${m}_$(printf %02d $k); local O=$OUT/$R/$N
  [ -f $O/DONE ] && return 0
  [ "$(date +%s)" -gt $STOP ] && { echo "$R $N" >> $P/not_run.txt; return 1; }
  [ $R != default ] && ra="--rule $R"
  mkdir -p $O/$m/labels
  case $R in coverage_*) cp -n $COVLAB/$m/labels/*.csv $O/$m/labels/ 2>/dev/null;;
             *) cp -n $DEFLAB/$m/labels/labels_${m}_*.csv $O/$m/labels/ 2>/dev/null;; esac
  t=$(date +%s)
  ( cd $C/neuro-causal-pfn-perfold && PYTHONPATH=$SCOREPATH python -m ncpfold.score --reps $REPS/$N/$N/seed0/folds --data-dir "$MAPS" \
      --atlas-dir $AT --fold-table $FTA --score-on validation --validation-table $FTV --modality $m --panel tabpfn --only-panel \
      --learners one --representation-term tabpfn --save-predictions --deficits $k $ra --out-root $O/$m ) > $P/logs/${R}_$N.txt 2>&1 < /dev/null
  rc=$?; printf '%s\t%s\t%s\t%s\n' "$R" $N $rc $(( $(date +%s) - t )) >> $P/done.tsv
  [ $rc -eq 0 ] && touch $O/DONE || echo "$R $N" >> $P/failed.txt
  return $rc; }
pool(){  # RULE...: every (rule, split, trial) dealt round-robin to LANES lanes, each lane in turn
  local items=() R m k i j; for R in "$@"; do for m in receptor genetics; do for k in $(seq 1 16); do items+=("$R $m $k"); done; done; done
  local t=$(date +%s) pids=(); say "start: $* (${#items[@]} trials, $LANES lanes)"
  for ((j = 0; j < LANES; j++)); do
    ( for ((i = j; i < ${#items[@]}; i += LANES)); do one ${items[$i]}; done ) & pids+=($!); done
  for p in "${pids[@]}"; do wait $p; done
  local n=0; for R in "$@"; do n=$(( n + $(ls -d $OUT/$R/*/DONE 2>/dev/null | wc -l) )); done
  say "end: $*: $n of ${#items[@]} done, wall_s=$(( $(date +%s) - t ))"; [ $n -eq ${#items[@]} ]; }

# ---- 2. phase 0: the sharp rule reproduces Paper A's ceiling run ----
if [ ! -f $P/phase0.ok ]; then
  pool default || { say "phase 0: not all 32 trials scored; nothing more runs"; exit 1; }
  python - "$OUT/default" "$IN/paperA_truecov2_S.csv" <<'PY' >> $LOG 2>&1 || { say "phase 0: Paper A's ceiling is not reproduced; nothing more runs"; exit 1; }
import glob, sys, pandas as pd
o, ref = sys.argv[1], pd.read_csv(sys.argv[2]).set_index(["split", "k"])
mx, got = 0.0, {}
for (sp, k), row in ref.iterrows():
    n = f"CEIL_truecov2_{sp}_{int(k):02d}"
    f = glob.glob(f"{o}/{n}/{sp}/replica/{n}/{n}/seed0/disconnectome-validation/replica_results.csv"); assert len(f) == 1, n
    r = pd.read_csv(f[0]); r = r[(r.classifier == "tabpfn") & (r.learner == "one")]
    assert r.deficit.nunique() == 1 and r.fold.nunique() == 10, n
    got[(sp, k)] = float(r.pehe_paper.mean()); mx = max(mx, abs(got[(sp, k)] - float(row.s_learner)))
assert len(got) == 32
print(f"phase 0: 32 trials; largest difference from Paper A's ceiling run, S-learner per trial: {mx:.2e}; tolerance 0.0005")
sys.exit(0 if mx < 0.0005 else 1)
PY
  touch $P/phase0.ok; say "phase 0 passed"
fi

# ---- 3. the five other rules ----
pool "${RULES[@]}" || say "the five rules: not complete (see failed.txt / not_run.txt)"
rm -f $FLAG; trap - EXIT; say "flag removed: the card is free"
nd=$(ls -d $OUT/*/*/DONE 2>/dev/null | wc -l)
say "scorings end: $nd of 192 done, $(cat $P/failed.txt 2>/dev/null | wc -l) failed, $(cat $P/not_run.txt 2>/dev/null | wc -l) not run"
[ $nd -eq 192 ] || { say "not every scoring is done; nothing is read"; exit 1; }

# ---- 4. the reading (CPU) ----
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ARGS=(--lat-root $B/paperB_30dec/h2 --cov-root $OUT --out $P/out --patients $FTV --squares-table $B/paperB_31dec/squares/out/h2_squares_absolute.csv)
t=$(date +%s)   # the reader runs every check before it writes anything, and exits 1 if one fails
( cd $T && PYTHONPATH=$T python -m ncpfold.h2_three_parts "${ARGS[@]}" ) >> $LOG 2>&1 || { say "reading: a check failed or the reading failed; nothing read"; exit 1; }
say "reading done, wall_s=$(( $(date +%s) - t ))"
