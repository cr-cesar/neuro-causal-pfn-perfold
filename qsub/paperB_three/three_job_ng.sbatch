#!/bin/bash -l
# Paper B, H2 in three parts on Myriad's processors (1 Jan 2027; BOARD 2, 23:03; Gladys's yes in the Paper B
# session). One job of the chain that submit_ng.sh builds; MODE says which:
#   labels  the coverage rules' labels of one split (M), as the H2 runner built them (--labels-only, coverage_s1)
#   score   one trial: TabPFN-3.5 as S-learner and the fit to the true effects (representation term) on Paper A's
#           CEIL_truecov2_<M>_<K> representation, under RULE, validation images, predictions saved
#   phase0  under the sharp rule, every trial's S-learner reproduces Paper A's ceiling run within 0.0005
#   read    ncpfold.h2_three_parts (checks first; writes aggregates only if every check passes)
# Node type (2 Jan 2027, BOARD 2, 00:26 and 01:37): phase 0 found 31 of 32 trials identical to Paper A's ceiling run
# and one apart, the one Paper A had scored on a node of type T. Myriad rewrites --constraint to "[D|T]", so the
# pin is made by submit_ng.sh, which excludes the nodes of the other type, and checked here: a labels or score job
# stops (exit 3) before any fit unless its node has the feature NODE_TYPE (default D).
#   OUTROOT  (score) another output root than cov/, for the diagnostic scorings of that trial (submit_ng.sh --diag)
#   P0_ALT   (phase0) "split:k=ROOT ...": for these trials the reference is the scoring under ROOT (a standard-node
#            rerun) and not Paper A's run; such a trial must also DIFFER from Paper A's run, else the entry is refused
# Scorer: core e8c3957, perfold abd8494 (Paper A's ceiling runs and the H2 runs); reader: this repository's merged main.
#SBATCH --partition=myriad
#SBATCH --qos=highcpu48h
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --exclude=node-d00a-042
#SBATCH --output=/home/ucabcrc/Scratch/paperB_1jan_three/logs/%x-%j.out
set -uo pipefail
umask 077
module load python/3.11.6/gcc-12.3.0
source ~/venvs_ng/panel/bin/activate
H=$HOME/Scratch; A=$H/v45_timing/phase1b/allsite; C=$H/paperA_extclin_28dec/code; P=$H/paperB_1jan_three
T=$P/code/neuro-causal-pfn-perfold; REPS=$H/paperA_floors_28dec/reps; PA=$H/paperA_floors_28dec/score
AT=$H/neuro-causal-pfn/data/atlases; FTA=$A/fold_table_allsite.csv; FTV=$H/g1_rerun/in/export_bcb/fold_table.csv
DEFLAB=$H/v45_timing/score_val; BASE=$H/v45_timing/out_siena/E13a/E13a/seed0/folds
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=""
SCOREPATH="$C/neuro-causal-pfn/src:$C/neuro-causal-pfn-perfold"
[ "$(git -C $C/neuro-causal-pfn-perfold rev-parse --short HEAD)" = abd8494 ] && [ "$(git -C $C/neuro-causal-pfn rev-parse --short HEAD)" = e8c3957 ] \
  || { echo "scorer commit mismatch"; exit 2; }
echo "MODE=$MODE ${RULE:-} ${M:-} ${K:-} | host $(hostname) | $(date '+%F %T %Z')"
case $MODE in labels|score)
  NT=${NODE_TYPE:-D}; FEAT=$(scontrol show node "$(hostname -s)" 2>/dev/null | grep -o 'AvailableFeatures=[^ ]*' | cut -d= -f2)
  # without scontrol on the node: Myriad names a node after its type (node-d00a-010 is type D)
  [ -n "$FEAT" ] || FEAT=$(hostname -s | sed -n 's/^node-\([a-z]\).*/\1/p' | tr a-z A-Z)
  case ",$FEAT," in *",$NT,"*) echo "node type $NT confirmed ($FEAT)";; *) echo "this node is not of type $NT (features: ${FEAT:-unknown}); nothing is fitted"; exit 3;; esac;;
esac
t0=$(date +%s)
case $MODE in
labels)
  cd $C/neuro-causal-pfn-perfold && PYTHONPATH=$SCOREPATH python -m ncpfold.score --reps $BASE --data-dir "$A/Full data" \
    --atlas-dir $AT --fold-table $FTA --score-on validation --validation-table $FTV --modality $M --panel tabpfn \
    --only-panel --rule coverage_s1 --labels-only --out-root $P/labels_cov/$M
  rc=$?; [ $rc -eq 0 ] && [ -n "$(ls $P/labels_cov/$M/labels/*.csv 2>/dev/null)" ] || rc=1 ;;
score)
  N=CEIL_truecov2_${M}_$(printf %02d $K); O=${OUTROOT:-$P/cov}/$RULE/$N; ra=""; [ $RULE != default ] && ra="--rule $RULE"
  [ -f $O/DONE ] && { echo "$RULE $N already done"; exit 0; }
  mkdir -p $O/$M/labels
  case $RULE in coverage_*) cp -n $P/labels_cov/$M/labels/*.csv $O/$M/labels/ || exit 1;;
                *) cp -n $DEFLAB/$M/labels/labels_${M}_*.csv $O/$M/labels/ || exit 1;; esac
  cd $C/neuro-causal-pfn-perfold && PYTHONPATH=$SCOREPATH python -m ncpfold.score --reps $REPS/$N/$N/seed0/folds \
    --data-dir "$A/Full data" --atlas-dir $AT --fold-table $FTA --score-on validation --validation-table $FTV \
    --modality $M --panel tabpfn --only-panel --learners one --representation-term tabpfn --save-predictions \
    --deficits $K $ra --out-root $O/$M
  rc=$?; [ $rc -eq 0 ] && touch $O/DONE ;;
phase0)
  python - "$P/cov/default" "$PA" "${P0_ALT:-}" <<'PY'
import glob, sys, pandas as pd
o, pa = sys.argv[1], sys.argv[2]
alt = dict(e.split("=", 1) for e in sys.argv[3].split()) if sys.argv[3].strip() else {}
TOL = 0.0005
def s_learner(pattern, name):
    f = glob.glob(pattern); assert len(f) == 1, (name, pattern, len(f))
    x = pd.read_csv(f[0]); x = x[(x.classifier == "tabpfn") & (x.learner == "one")]
    assert x.deficit.nunique() == 1 and x.fold.nunique() == 10, name
    return x
mx, mx_alt, n, used = 0.0, 0.0, 0, []
for sp in ("receptor", "genetics"):
    for k in range(1, 17):
        name = f"CEIL_truecov2_{sp}_{k:02d}"
        sub = f"replica/{name}/{name}/seed0/disconnectome-validation/replica_results.csv"
        a = s_learner(f"{o}/{name}/{sp}/{sub}", name); b = s_learner(f"{pa}/{name}/one_two_dr/{sp}/{sub}", name)
        assert set(a.deficit) == set(b.deficit), name
        d_pa = abs(float(a.pehe_paper.mean()) - float(b.pehe_paper.mean()))
        if f"{sp}:{k}" in alt:
            c = s_learner(f"{alt[f'{sp}:{k}']}/default/{name}/{sp}/{sub}", name)
            assert set(a.deficit) == set(c.deficit), name
            if d_pa < TOL:
                print(f"phase 0: {sp} {k} reproduces Paper A's run; it needs no other reference"); sys.exit(1)
            mx_alt = max(mx_alt, abs(float(a.pehe_paper.mean()) - float(c.pehe_paper.mean()))); used.append(f"{sp} {k}")
        else:
            mx = max(mx, d_pa)
        n += 1
if set(alt) != {u.replace(" ", ":") for u in used}:
    print("phase 0: P0_ALT names a trial that does not exist"); sys.exit(1)
print(f"phase 0: {n} trials; largest difference from Paper A's ceiling run, S-learner per trial, over {n - len(used)} "
      f"trials: {mx:.2e}; tolerance {TOL}")
if used:
    print(f"phase 0: {len(used)} trial(s) read against a standard-node rerun ({', '.join(used)}): largest difference "
          f"{mx_alt:.2e}; tolerance {TOL}")
sys.exit(0 if n == 32 and mx < TOL and mx_alt < TOL else 1)
PY
  rc=$? ;;
read)
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
  cd $T && PYTHONPATH=$T python -m ncpfold.h2_three_parts --lat-root $H/paperB_30dec/bc_results/h2 --cov-root $P/cov \
    --out $P/out --patients $FTV --squares-table $H/paperB_31dec/squares/out_beachcomber/h2_squares_absolute.csv
  rc=$? ;;
*) echo "unknown MODE"; exit 2 ;;
esac
echo "MODE=$MODE ${RULE:-} ${M:-} ${K:-} rc=$rc wall_s=$(( $(date +%s) - t0 ))"
exit $rc
