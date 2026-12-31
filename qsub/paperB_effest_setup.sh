#!/bin/bash
# Paper B's further estimators (30 Dec 2026): code at the merged commits and the CPU venv, on Myriad NG's login node.
# Light: scores nothing, reads no image. Usage: CORE=<merged core sha> PERFOLD=<merged perfold sha> bash paperB_effest_setup.sh
# The venv ~/venvs_ng/effest is new (approved 30 Dec, Paper B session): the shared venvs (panel, neuro) are not touched.
# numpy, scipy, pandas, joblib and nibabel are pinned to the panel venv's versions (constraints from
# its pip freeze); xgboost to 2.1.4, the version of the 28 Dec XGBoost values (the panel venv has no xgboost). scikit-learn is 1.6.1, not the panel's 1.4.2: stochtree 0.4.5 imports functions that scikit-learn
# added in 1.5 and 1.6, and no stochtree release from 0.3.1 on imports with 1.4.2. Plus econml 0.16.0 (causal forest)
# and stochtree 0.4.5 (Bayesian causal forest). No torch: the scoring path does not import it.
set -euo pipefail
umask 077
: "${CORE:?set CORE}" "${PERFOLD:?set PERFOLD}"
P=$HOME/Scratch/paperB_effest_30dec; mkdir -p $P/logs $P/code $P/out $P/check
for r in neuro-causal-pfn neuro-causal-pfn-perfold; do
  [ -d $P/code/$r/.git ] || git clone -q https://github.com/cr-cesar/$r.git $P/code/$r
  git -C $P/code/$r fetch -q origin
done
git -C $P/code/neuro-causal-pfn checkout -q $CORE
git -C $P/code/neuro-causal-pfn-perfold checkout -q $PERFOLD
echo "core $(git -C $P/code/neuro-causal-pfn rev-parse --short HEAD), perfold $(git -C $P/code/neuro-causal-pfn-perfold rev-parse --short HEAD)"
module load python/3.11.6/gcc-12.3.0
V=$HOME/venvs_ng/effest
if [ ! -x $V/bin/python ]; then
  python3 -m venv $V
  $V/bin/pip install -q --upgrade pip
  ~/venvs_ng/panel/bin/pip freeze | grep -iE '^(numpy|scipy|pandas|joblib|threadpoolctl|xgboost|nibabel)==' > $P/constraints_panel.txt
  $V/bin/pip install -q -c $P/constraints_panel.txt numpy scipy pandas joblib nibabel typing_extensions "xgboost==2.1.4" \
    "scikit-learn==1.6.1" "econml==0.16.0" "stochtree==0.4.5"
fi
$V/bin/pip freeze > $P/venv_effest_freeze.txt
$V/bin/python - <<'PY'
import importlib.metadata as md
for d in ("numpy", "scipy", "scikit-learn", "pandas", "xgboost", "econml", "stochtree"):
    print(d, md.version(d))
import econml.dml, stochtree, xgboost  # noqa: F401
PY
~/venvs_ng/neuro/bin/python -c "import importlib.metadata as md; print('causalpfn (neuro venv)', md.version('causalpfn'))"
