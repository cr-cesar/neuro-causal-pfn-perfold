#!/bin/bash
# Paper B on beachcomber (31 Dec 2026), block C (Claude's BOARD 2 entry of 30 Dec 22:43, approved 22:58): the main
# estimators on the 2,828 UCLH TEST patients, for Paper B only. TabPFN-3.5 as S, T, X and DR; E13a (base, first
# training), seeds 0-2; the sharp rule (the default trial); each fold's stored test images.
# THIS IS A LATER PAPER B READ. It confirms nothing: Paper A's results stay those of its single test read on 28 Dec.
# Outputs go only to /scratch0/ccornejo/paperB_test_later_read; Paper A's test outputs (score_test_27dec and its
# copies) are never written or read here.
# Phase 0, every seed: S, T and DR must equal the aggregate reference (split x network means over folds, built on
# Myriad from the 28 Dec test read's copy: ~/Scratch/paperB_31dec/test_later_ref/test_phase0_ref.csv, staged to
# $IN) within 0.0005 -- a check that the trials and the code are the test read's; X is new. A seed that fails stops
# the runner. Merged code only (main with the X-learner: core ae1fc70, perfold 07d8ad2, or later; COMMITS file).
# Card, flag and stop time as the 30 Dec runners. Prints no patient-level names.
# Usage: bash pb_test_later_runner_bc.sh [--dry-run]
set -uo pipefail
umask 077
DRY=0; [ "${1:-}" = --dry-run ] && DRY=1
B=/scratch0/ccornejo; MY=$B/my; P=$B/paperB_test_later_read; IN=$B/paperB_30dec/inputs; SC=$B/scorecheck_22dec
C=$B/code_test_later_31dec; REF=${REF:-$IN/test_phase0_ref.csv}
MAPS="$MY/v45_timing/phase1b/allsite/Full data"; FTA=$MY/v45_timing/phase1b/allsite/fold_table_allsite.csv
AT=$MY/neuro-causal-pfn/data/atlases; DEFLAB=$MY/v45_timing/score_val
FLAG=$B/PAPERB_HAS_CARD; LOG=$P/test_later.log; STOP=$(TZ=Europe/London date -d "2027-01-01 21:00:00" +%s)
NEED_CORE=ae1fc70; NEED_PERF=07d8ad2
case "$P" in *score_test*) echo "refusing: output folder must not be Paper A's"; exit 2;; esac
ts(){ TZ=Europe/London date '+%F %T %Z'; }
say(){ echo "$(ts) $*" | tee -a $LOG; }
mkdir -p $P/logs; touch $P/done.tsv
source $SC/venv/bin/activate
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TABPFN_MODEL_CACHE_DIR=$SC/tabpfn_cache HF_HOME=$SC/hf_home
export PYTHONPATH="$C/neuro-causal-pfn/src:$C/neuro-causal-pfn-perfold"

ok=1
if [ -s $C/COMMITS ]; then source $C/COMMITS
  [ "$(git -C $C/neuro-causal-pfn rev-parse --short HEAD)" = "$CORE" ] && [ "$(git -C $C/neuro-causal-pfn-perfold rev-parse --short HEAD)" = "$PERF" ] \
    && git -C $C/neuro-causal-pfn merge-base --is-ancestor $NEED_CORE HEAD 2>/dev/null \
    && git -C $C/neuro-causal-pfn-perfold merge-base --is-ancestor $NEED_PERF HEAD 2>/dev/null \
    && [ -z "$(git -C $C/neuro-causal-pfn status --porcelain --untracked-files=no)" ] \
    && [ -z "$(git -C $C/neuro-causal-pfn-perfold status --porcelain --untracked-files=no)" ] \
    || { say "code: not merged main with the X-learner, or local changes"; ok=0; }
else say "code: $C/COMMITS missing (clone both repos at main and write CORE=/PERF= there)"; ok=0; fi
for S in 0 1 2; do F=$IN/E13a/E13a/seed$S/folds
  [ "$(ls $F/fold?.npz 2>/dev/null | wc -l)" -eq 10 ] && [ -f $F/meta.json ] || { say "inputs incomplete: E13a seed $S"; ok=0; }; done
for p in "$MAPS" $FTA $AT/2mm_parcellations $SC/tabpfn_cache; do [ -e "$p" ] || { say "missing: $(basename "$p")"; ok=0; }; done
for m in receptor genetics; do ls $DEFLAB/$m/labels/labels_${m}_*.csv > /dev/null 2>&1 || { say "missing: default labels ($m)"; ok=0; }; done
[ -s $REF ] || { say "missing: phase-0 reference $REF"; ok=0; }
python -c "import torch, tabpfn, ncpfold.score; from neurocausalpfn.prior import giles_replica as g; assert hasattr(g, '_fit_predict_x'); assert torch.cuda.is_available()" 2>/dev/null \
  || { say "environment: imports, the X-learner or CUDA failed"; ok=0; }
[ $ok -eq 1 ] || { say "checks failed; nothing runs"; exit 2; }
say "checks passed | $(hostname) | core $CORE perfold $PERF | 3 test scorings (E13a seeds 0-2), each checked against the 28 Dec test read's S, T and DR"
[ $DRY -eq 1 ] && { say "dry run: E13a s0, s1, s2 -> $P/E13a_s<S>; nothing scored"; exit 0; }

touch $FLAG; trap 'rm -f $FLAG; say "flag removed (runner exit)"' EXIT; say "flag set: Paper A's runner starts nothing new"
t0=$(date +%s)
while :; do
  busy=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l)
  [ "$busy" -eq 0 ] && { say "card free"; break; }
  w=$(( $(date +%s) - t0 ))
  [ $w -ge 2400 ] && [ ! -f $P/wait40.logged ] && { touch $P/wait40.logged; say "card still in use after 40 minutes; still waiting"; }
  [ $w -ge 10800 ] && { say "card still in use after 3 hours; starting beside it"; break; }
  sleep 60
done

for S in 0 1 2; do
  O=$P/E13a_s$S; F=$IN/E13a/E13a/seed$S/folds
  [ -f $O/DONE ] && continue
  [ "$(date +%s)" -gt $STOP ] && { say "1 Jan 21:00 reached: not starting seed $S"; echo "E13a $S" >> $P/not_run.txt; continue; }
  ts0=$(date +%s); say "start: E13a s$S"
  for m in receptor genetics; do mkdir -p $O/$m/labels; cp -n $DEFLAB/$m/labels/labels_${m}_*.csv $O/$m/labels/ 2>/dev/null
    t=$(date +%s)
    ( cd $C/neuro-causal-pfn-perfold && python -m ncpfold.score --reps $F --data-dir "$MAPS" --atlas-dir $AT \
        --fold-table $FTA --score-on test --modality $m --panel tabpfn --only-panel --learners one two x dr \
        --save-predictions --out-root $O/$m ) > $P/logs/E13a_s${S}_$m.txt 2>&1 < /dev/null
    rc=$?; say "E13a s$S $m rc=$rc wall_s=$(( $(date +%s) - t ))"; [ $rc -ne 0 ] && { say "FAILED: E13a s$S $m; runner stops"; exit 1; }
  done
  python - "$O" "$REF" "$S" <<'PY' >> $LOG 2>&1 || { say "phase 0 (seed $S): the test read's S, T, DR are not reproduced; runner stops"; exit 1; }
import glob, sys, pandas as pd
o, ref, s = sys.argv[1], pd.read_csv(sys.argv[2]), int(sys.argv[3])
ref = ref[ref.seed == s].set_index(["split", "deficit"])
mx = {}
for m in ("receptor", "genetics"):
    f = glob.glob(f"{o}/{m}/replica/E13a/E13a/seed{s}/disconnectome/replica_results.csv"); assert len(f) == 1, f
    new = pd.read_csv(f[0]); new = new[new.classifier == "tabpfn"]
    for lrn in ("one", "two", "dr"):
        a = new[new.learner == lrn].groupby("deficit").pehe_paper.mean(); b = ref.loc[m][lrn]
        assert len(a) == 16 and len(b) == 16, (m, lrn)
        mx[lrn] = max(mx.get(lrn, 0.0), float((a - b.reindex(a.index)).abs().max()))
    n_new = new[new.learner == "one"].groupby("deficit").n_test.sum(); assert (n_new == ref.loc[m]["n_test"].reindex(n_new.index)).all()
print(f"phase 0 (seed {s}): largest difference from the 28 Dec test read: " + ", ".join(f"{k} {v:.2e}" for k, v in mx.items()) + "; tolerance 0.0005; same images")
sys.exit(0 if max(mx.values()) < 0.0005 else 1)
PY
  touch $O/DONE; printf '%s\t%s\t%s\n' "E13a $S" $(( $(date +%s) - ts0 )) "$(TZ=Europe/London date '+%F %T')" >> $P/done.tsv
  say "done: E13a s$S (phase 0 passed)"
done
say "runner ends: $(wc -l < $P/done.tsv) done, $(cat $P/not_run.txt 2>/dev/null | wc -l) not run"
