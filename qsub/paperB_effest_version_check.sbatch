#!/bin/bash -l
# Paper B's further estimators (31 Dec 2026, asked by the Paper B session and announced on BOARD 2): the version check.
# The effest venv has scikit-learn 1.6.1; the stored Paper B values of 28 Dec came from the panel venv's 1.4.2.
# Re-scores the untuned logistic regression and ExtraTrees exactly as the 28 Dec job did (ng_cross_cpu: E13a seed 0,
# validation images, sharp rule, default learners S and T, 16 BLAS threads; same inputs and arguments) and compares
# every row with the stored 28 Dec replica_results.csv. The S-learner rows are the check; T rows are reported beside.
#   venv effest: the check (scikit-learn 1.6.1 against 1.4.2).
#   venv panel:  the control (same code, scikit-learn 1.4.2): any difference there comes from the code, not the version.
# Writes only the re-scored results table (no per-image predictions) and the comparison (aggregates).
# The tuned logistic regression's own version check is paperB_effest.sbatch lr_tuned ... panel.
# Usage (from paperB_effest_submit.sh, which passes the log path built from $HOME):
#   sbatch -J <name> --output=<log> --export=ALL,CORE=<sha>,PERFOLD=<sha> paperB_effest_version_check.sbatch <modality> <effest|panel>
#SBATCH --partition=myriad
#SBATCH --qos=highcpu48h
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=3:00:00
set -uo pipefail
umask 077
M=$1; V=$2
: "${CORE:?set CORE to the merged core commit}" "${PERFOLD:?set PERFOLD to the merged perfold commit}"
case $V in effest|panel) ;; *) echo "venv must be effest or panel"; exit 2 ;; esac
for v in $(compgen -e | grep -E '^(NCPFOLD_|CAUSALPFN_|PFN_)'); do unset "$v"; done   # knobs from --export=ALL
P=$HOME/Scratch/paperB_effest_30dec; SRC=$P/code; W=$HOME/Scratch/v45_timing; A=$W/phase1b/allsite
F=$W/out_siena/E13a/E13a/seed0/folds
STORED=$HOME/Scratch/paperB_28dec/cross_cpu/E13a_s0/$M/replica/E13a/E13a/seed0/disconnectome-validation/replica_results.csv
O=$P/version_check/$V/$M
module load python/3.11.6/gcc-12.3.0
source ~/venvs_ng/$V/bin/activate
WANT=$([ $V = effest ] && echo 1.6.1 || echo 1.4.2)
HAVE=$(python -c 'import sklearn; print(sklearn.__version__)')
[ "$HAVE" = "$WANT" ] || { echo "venv $V has scikit-learn $HAVE, not $WANT"; exit 2; }
# the 28 Dec job's thread settings (OMP and OpenBLAS at 16; logistic regression depends on them)
export PYTHONPATH="$SRC/neuro-causal-pfn/src:$SRC/neuro-causal-pfn-perfold" OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
cd $SRC/neuro-causal-pfn-perfold
[ "$(git rev-parse HEAD)" = "$(git rev-parse $PERFOLD)" ] && [ "$(git -C $SRC/neuro-causal-pfn rev-parse HEAD)" = "$(git -C $SRC/neuro-causal-pfn rev-parse $CORE)" ] \
  && [ -z "$(git status --porcelain --untracked-files=no)$(git -C $SRC/neuro-causal-pfn status --porcelain --untracked-files=no)" ] \
  || { echo "commit mismatch or modified checkout"; exit 2; }
[ -f $STORED ] || { echo "stored 28 Dec results missing: $STORED"; exit 2; }
mkdir -p "$(dirname $O)"; L=$O.lock          # one writer per output folder (as in paperB_effest.sbatch)
if ! mkdir $L 2>/dev/null; then
  h=$(cat $L/job 2>/dev/null)
  if [ -n "$h" ] && [ "$h" != "${SLURM_JOB_ID:-}" ] && squeue -h -j "$h" 2>/dev/null | grep -q .; then
    echo "job $h is writing $O: this duplicate stops"; exit 3
  fi
  echo "stale lock of job ${h:-unknown}: taken over"; rm -rf $L; mkdir $L || { echo "lock race on $O"; exit 3; }
fi
echo "${SLURM_JOB_ID:-$$}" > $L/job
trap 'rm -rf "$L"' EXIT
[ -f $O/DONE ] && { echo "version check $V $M already done"; exit 0; }
mkdir -p $O/labels; cp -n $W/score_val/$M/labels/*.csv $O/labels/ 2>/dev/null
echo "version check | venv $V (scikit-learn $HAVE) | $M | host $(hostname) | core $(git -C $SRC/neuro-causal-pfn rev-parse --short HEAD) perfold $(git rev-parse --short HEAD) | $(date +%FT%T)"
t0=$(date +%s)
python -m ncpfold.score --reps $F --data-dir "$A/Full data" \
  --atlas-dir $HOME/Scratch/neuro-causal-pfn/data/atlases --fold-table $A/fold_table_allsite.csv \
  --score-on validation --validation-table $HOME/Scratch/g1_rerun/in/export_bcb/fold_table.csv \
  --modality $M --out-root $O
rc=$?; echo "rc=$rc wall_s=$(( $(date +%s) - t0 ))"
[ $rc -eq 0 ] || exit $rc
NEW=$O/replica/E13a/E13a/seed0/disconnectome-validation/replica_results.csv
python qsub/paperB_effest_version_check.py --stored $STORED --new $NEW --json $O/version_check_all.json > /dev/null
rc1=$?
python qsub/paperB_effest_version_check.py --stored $STORED --new $NEW --learners one --json $O/version_check_S.json
rc=$?; [ $rc1 -eq 0 ] || rc=$rc1
[ $rc -eq 0 ] && date +%FT%T > $O/DONE; exit $rc
