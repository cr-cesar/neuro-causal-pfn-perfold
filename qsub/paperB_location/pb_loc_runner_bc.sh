#!/bin/bash
# Paper B on beachcomber (31 Dec 2026): trials whose allocation depends on lesion location (BOARD 2, 30 Dec 22:03).
# E13a seeds 0-2 (the inputs of the 30 Dec H2 runs), validation images only, both splits (the 32 trials),
# TabPFN-3.5 as S, T, X and DR, at location-bias strengths 0, 0.25, 0.4, 0.5 and 0.75 (scenarios ideal,
# location_bias_025/040/050/075), with the DR- and X-learners given each trial's propensity two ways:
#   estimated  from the 50 latents (cross-fitted logistic regression, clipped to [0.05, 0.95]);
#   simulator  the simulator's true propensity (the reference; clipped the same way).
# Each scoring also reports how well the latents predict the allocation (cross-fitted AUC; headline row).
# Merged code only (core and perfold with the Paper B propensity PRs; the commits are written in $C/COMMITS at clone
# time and checked here). Runs only after the Board entry and the go.
# Phase 0: strength 0 with the simulator's propensity (= 0.5, the fixed value) on seed 0 must reproduce the stored
# 28 Dec values (S, T and DR from the cross run, X from the est run) within 0.0005 per split and deficit; else
# nothing more runs. The reference is an aggregate table (split, deficit, mean over folds of one/two/dr/x), built on
# Myriad from the 28 Dec copies (~/Scratch/paperB_31dec/location_ref/loc_phase0_ref.csv) and staged to $IN. Card, flag and stop time as the 30 Dec runners: PAPERB_HAS_CARD set while this runs; the flag
# is owner-tagged and the runner never starts beside another job (see "the card" below); no new scoring, phase 0
# included, after 1 Jan 21:00 London. The reference's sha256 is checked.
# A failed item is logged and skipped. Prints no patient-level names.
# Usage: bash pb_loc_runner_bc.sh [--dry-run]   (dry run: checks and lists the queue, scores nothing, no flag)
set -uo pipefail
umask 077
DRY=0; [ "${1:-}" = --dry-run ] && DRY=1
B=/scratch0/ccornejo; MY=$B/my; P=$B/paperB_31dec/location; IN=$B/paperB_30dec/inputs; SC=$B/scorecheck_22dec
C=$B/code_location_31dec; REF=${REF:-$IN/loc_phase0_ref.csv}
MAPS="$MY/v45_timing/phase1b/allsite/Full data"; FTA=$MY/v45_timing/phase1b/allsite/fold_table_allsite.csv
FTV=$MY/g1_rerun/in/export_bcb/fold_table.csv; AT=$MY/neuro-causal-pfn/data/atlases; DEFLAB=$MY/v45_timing/score_val
FLAG=$B/PAPERB_HAS_CARD; LOG=$P/loc.log; STOP=$(TZ=Europe/London date -d "2027-01-01 21:00:00" +%s)
REF_SHA256=${REF_SHA256:-dba5790512a12c83ec8b652b20cd6c5ed103182c777c3f7d7cb4be089c051609}
NEED_CORE=${NEED_CORE:-ae9e929}; NEED_PERF=${NEED_PERF:-e12656c}   # the propensity PRs (core, perfold)
STRENGTHS=("0.4 location_bias_040" "0.25 location_bias_025" "0.5 location_bias_050" "0.75 location_bias_075" "0 ideal")
ts(){ TZ=Europe/London date '+%F %T %Z'; }
say(){ echo "$(ts) $*" | tee -a $LOG; }
mkdir -p $P/logs $P/loc; touch $P/started.txt $P/done.tsv
source $SC/venv/bin/activate
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TABPFN_MODEL_CACHE_DIR=$SC/tabpfn_cache HF_HOME=$SC/hf_home
export PYTHONPATH="$C/neuro-causal-pfn/src:$C/neuro-causal-pfn-perfold"

# ---- checks (also the dry run) ----
ok=1
if [ -s $C/COMMITS ]; then source $C/COMMITS
  [ "$(git -C $C/neuro-causal-pfn rev-parse --short HEAD)" = "$CORE" ] && [ "$(git -C $C/neuro-causal-pfn-perfold rev-parse --short HEAD)" = "$PERF" ] \
    && git -C $C/neuro-causal-pfn merge-base --is-ancestor $NEED_CORE HEAD 2>/dev/null \
    && git -C $C/neuro-causal-pfn-perfold merge-base --is-ancestor $NEED_PERF HEAD 2>/dev/null \
    && [ -z "$(git -C $C/neuro-causal-pfn status --porcelain --untracked-files=no)" ] \
    && [ -z "$(git -C $C/neuro-causal-pfn-perfold status --porcelain --untracked-files=no)" ] \
    || { say "code: not the merged commits with the propensity PRs, or local changes"; ok=0; }
else say "code: $C/COMMITS missing (clone both repos at merged main and write CORE=/PERF= there)"; ok=0; fi
for S in 0 1 2; do F=$IN/E13a/E13a/seed$S/folds
  [ "$(ls $F/fold?.npz 2>/dev/null | wc -l)" -eq 10 ] && [ -f $F/meta.json ] || { say "inputs incomplete: E13a seed $S"; ok=0; }; done
for p in "$MAPS" $FTA $FTV $AT/2mm_parcellations $SC/tabpfn_cache; do [ -e "$p" ] || { say "missing: $(basename "$p")"; ok=0; }; done
for m in receptor genetics; do ls $DEFLAB/$m/labels/labels_${m}_*.csv > /dev/null 2>&1 || { say "missing: default labels ($m)"; ok=0; }
  done
[ -s $REF ] || { say "missing: phase-0 reference $REF"; ok=0; }
[ -s $REF ] && [ "$(sha256sum $REF | cut -c1-64)" != "$REF_SHA256" ] && { say "phase-0 reference: sha256 differs from $REF_SHA256"; ok=0; }
python -c "import torch, tabpfn, ncpfold.score; from neurocausalpfn.prior import giles_replica as g; assert 'location_bias_040' in g.HEADLINE_SCENARIOS and hasattr(g, 'estimate_propensity'); assert torch.cuda.is_available()" 2>/dev/null \
  || { say "environment: imports, the propensity code or CUDA failed"; ok=0; }
[ $ok -eq 1 ] || { say "checks failed; nothing runs"; exit 2; }
# queue: estimated (S, T, X, DR) for every strength and seed; then simulator (X, DR); strength 0 estimated needs only
# X and DR (S and T at strength 0 are the stored cross values and phase 0's); simulator at strength 0 on seeds 1-2
# equals the fixed 0.5 (phase 0 checks it on seed 0), so those two go last
QUEUE=()
for S in 0 1 2; do for st in "${STRENGTHS[@]}"; do set -- $st
  [ $2 = ideal ] && QUEUE+=("$2 estimated $S x,dr") || QUEUE+=("$2 estimated $S one,two,x,dr"); done; done
for S in 0 1 2; do for st in "${STRENGTHS[@]}"; do set -- $st; [ $2 = ideal ] || QUEUE+=("$2 simulator $S x,dr"); done; done
QUEUE+=("ideal simulator 1 x,dr" "ideal simulator 2 x,dr")
say "checks passed | $(hostname) | core $CORE perfold $PERF | $(python -c 'import torch,tabpfn;print("torch",torch.__version__,"tabpfn",tabpfn.__version__)') | phase 0 + ${#QUEUE[@]} scorings"
if [ $DRY -eq 1 ]; then say "dry run: phase 0 = ideal simulator 0 one,two,x,dr; then: $(printf '%s; ' "${QUEUE[@]}")"; exit 0; fi

# ---- the card (audit of 31 Dec): the flag is taken atomically with an owner tag (host, PID, start time) and removed
# only if it is still ours, as the network's launcher does; then the runner waits until no Paper A scoring process
# (ncpfold.score) exists and no python process is on the card, on checks at least 3 minutes apart (a Paper A job can
# start on the processor just before the flag). It never starts beside another job and stops waiting at 1 Jan 21:00.
TAG="paperB location $(hostname -s) pid $$ $(date +%s)"
ours(){ [ -f "$FLAG" ] && [ "$(cat "$FLAG" 2>/dev/null)" = "$TAG" ]; }
release(){ if ours; then rm -f "$FLAG"; say "flag removed (runner exit)"; fi; }
trap 'release' EXIT
card_busy(){ [ "$(pgrep -u "$(id -u)" -f 'ncpfold[.]score' | wc -l)" -gt 0 ] \
  || [ "$(nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -c -i python)" -gt 0 ]; }
said=0
until ( set -C; echo "$TAG" > "$FLAG" ) 2>/dev/null; do
  [ "$(date +%s)" -gt $STOP ] && { say "1 Jan 21:00 reached while another Paper B job held the card flag; nothing runs"; exit 1; }
  [ $said = 0 ] && { say "another Paper B job holds the card flag ($(cat "$FLAG" 2>/dev/null)); waiting for it"; said=1; }
  sleep 60
done
say "flag set ($TAG): Paper A's runner starts nothing new"
t0=$(date +%s); free_since=0
while :; do
  if card_busy; then free_since=0
  elif [ $free_since -eq 0 ]; then free_since=$(date +%s)
  elif [ $(( $(date +%s) - free_since )) -ge 180 ]; then say "card free: no Paper A scoring process and no python on the card for 3 minutes"; break; fi
  [ "$(date +%s)" -gt $STOP ] && { say "1 Jan 21:00 reached while waiting for the card; nothing runs"; exit 1; }
  w=$(( $(date +%s) - t0 ))
  [ $w -ge 2400 ] && [ ! -f $P/wait40.logged ] && { touch $P/wait40.logged; say "card still in use after 40 minutes; still waiting (never starts beside another job)"; }
  sleep 60
done

score(){  # SCENARIO VERSION SEED LEARNERS(comma): receptor then genetics
  local SCN=$1 V=$2 S=$3 L=${4//,/ } m t rc O=$P/loc/$1/$2/E13a_s$3; local F=$IN/E13a/E13a/seed$S/folds
  for m in receptor genetics; do
    [ "$(date +%s)" -gt $STOP ] && { say "1 Jan 21:00 reached: $SCN $V s$S $m not started"; return 1; }
    mkdir -p $O/$m/labels; cp -n $DEFLAB/$m/labels/labels_${m}_*.csv $O/$m/labels/ 2>/dev/null
    t=$(date +%s)
    ( cd $C/neuro-causal-pfn-perfold && python -m ncpfold.score --reps $F --data-dir "$MAPS" --atlas-dir $AT \
        --fold-table $FTA --score-on validation --validation-table $FTV --modality $m --panel tabpfn --only-panel \
        --scenario $SCN --propensity $V --learners $L --save-predictions --out-root $O/$m ) > $P/logs/${SCN}_${V}_s${S}_$m.txt 2>&1 < /dev/null
    rc=$?; say "$SCN $V s$S $m rc=$rc wall_s=$(( $(date +%s) - t )) $(grep -o 'cross-fitted AUC [0-9.]* (true propensity [0-9.na]*)' $P/logs/${SCN}_${V}_s${S}_$m.txt | head -1)"
    [ $rc -ne 0 ] && return 1
  done; touch $O/DONE; return 0; }
item(){  # SCENARIO VERSION SEED LEARNERS
  local t=$(date +%s)
  echo "$*" >> $P/started.txt; say "start: $*"
  if score "$@"; then printf '%s\t%s\t%s\n' "$*" $(( $(date +%s) - t )) "$(TZ=Europe/London date '+%F %T')" >> $P/done.tsv; say "done: $*"; return 0
  else echo "$*" >> $P/failed.txt; say "FAILED: $* (logged; going on)"; return 1; fi; }

# ---- phase 0: strength 0, simulator propensity (= 0.5), seed 0 reproduces the stored 28 Dec values ----
if [ ! -f $P/phase0.ok ]; then
  [ "$(date +%s)" -gt $STOP ] && { say "1 Jan 21:00 reached: phase 0 not started; nothing runs"; exit 1; }
  item ideal simulator 0 one,two,x,dr || { say "phase 0: scoring failed; nothing more runs"; exit 1; }
  python - "$P/loc/ideal/simulator/E13a_s0" "$REF" <<'PY' >> $LOG 2>&1 || { say "phase 0: the stored values are not reproduced; nothing more runs"; exit 1; }
import glob, sys, pandas as pd
o, ref = sys.argv[1], pd.read_csv(sys.argv[2]).set_index(["split", "deficit"])
mx = {}
for m in ("receptor", "genetics"):
    f = glob.glob(f"{o}/{m}/replica/E13a/E13a/seed0/*+ideal+prop_simulator-validation/replica_results.csv"); assert len(f) == 1, f
    new = pd.read_csv(f[0]); new = new[new.classifier == "tabpfn"]
    for lrn in ("one", "two", "dr", "x"):
        a = new[new.learner == lrn].groupby("deficit").pehe_paper.mean(); b = ref.loc[m][lrn]
        assert len(a) == 16 and len(b) == 16, (m, lrn, len(a), len(b))
        d = (a - b.reindex(a.index)).abs()
        assert not d.isna().any(), (m, lrn, "a deficit is missing or NaN in the new values or the reference")
        mx[lrn] = max(mx.get(lrn, 0.0), float(d.max()))
print("phase 0: largest difference from the stored 28 Dec values: " + ", ".join(f"{k} {v:.2e}" for k, v in mx.items()) + "; tolerance 0.0005")
sys.exit(0 if max(mx.values()) < 0.0005 else 1)
PY
  touch $P/phase0.ok; say "phase 0 passed"
fi

# ---- the queue ----
for it in "${QUEUE[@]}"; do set -- $it
  [ -f $P/loc/$1/$2/E13a_s$3/DONE ] && continue
  [ "$(date +%s)" -gt $STOP ] && { say "1 Jan 21:00 reached: not starting $*"; echo "$*" >> $P/not_run.txt; continue; }
  item "$@"
done
say "runner ends: $(wc -l < $P/done.tsv) done, $(cat $P/failed.txt 2>/dev/null | wc -l) failed, $(cat $P/not_run.txt 2>/dev/null | wc -l) not run"
