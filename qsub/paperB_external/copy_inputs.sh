#!/bin/bash
# Paper B external read (audit of 31 Dec 2026, point 4): Paper A's external read is only READ, once, here. Its pool,
# its sharp-rule labels and its stored external latents (E13a seeds 0-2) are copied into $P/inputs/paperA_ext_27dec
# on Myriad (no copy between machines), checked by sha256 against Paper A's files and made read-only; the sharp-rule
# labels also go into the labels cache. The jobs read only the copies (ext_job.sbatch and ext_labels.sbatch check
# them with check_inputs) and never name Paper A's folder, so nothing can be written there by accident. The external
# maps themselves stay where the pool points (outside Paper A's folder), read through links as before.
# Usage: bash copy_inputs.sh <Paper A's external folder> <Paper B's external folder>     (setup.sh calls it)
#        bash copy_inputs.sh --check <Paper B's external folder>                         (the jobs call it)
set -euo pipefail
umask 077
check_inputs() {  # P
  local P=$1 I=$1/inputs
  [ -s $I/SHA256SUMS ] || { echo "inputs: no copy of Paper A's inputs in $I (run setup.sh)"; return 2; }
  ( cd $I/paperA_ext_27dec && sha256sum -c --quiet ../SHA256SUMS ) \
    || { echo "inputs: a copy differs from Paper A's file (sha256)"; return 2; }
  ( cd $P && grep -E '^[0-9a-f]{64} [ *]labels/' inputs/SHA256SUMS | sha256sum -c --quiet ) \
    || { echo "inputs: a sharp-rule label file in the labels cache differs from Paper A's (sha256)"; return 2; }
  echo "inputs: $(wc -l < $I/SHA256SUMS) files, sha256 as Paper A's"
}
if [ "${1:-}" = --check ]; then check_inputs "${2:?Paper B external folder}"; exit $?; fi
PA=${1:?Paper A external folder}; P=${2:?Paper B external folder}; I=$P/inputs; C=$I/paperA_ext_27dec
if [ ! -s $I/SHA256SUMS ]; then
  mkdir -p $C $P/labels
  ( cd $PA && ls external_pool.tsv labels/labels_*.csv score_ext/E13a_myr_s[012]/latents/fold?.npz ) > $I/FILES
  n=$(grep -c '/latents/fold' $I/FILES || true)
  [ "$n" -eq 30 ] || { echo "inputs: $n stored latent folds in Paper A's read, expected 30 (3 seeds x 10)"; rm -f $I/FILES; exit 2; }
  ( cd $PA && sha256sum $(cat $I/FILES) ) > $I/SHA256SUMS.tmp          # Paper A's files, read only
  ( cd $PA && cp --parents -p $(cat $I/FILES) $C/ )
  for f in $C/labels/labels_*.csv; do
    t=$P/labels/$(basename $f)
    [ -e $t ] || cp -p $f $t
  done
  chmod -R a-w $C
  mv $I/SHA256SUMS.tmp $I/SHA256SUMS
fi
check_inputs $P
