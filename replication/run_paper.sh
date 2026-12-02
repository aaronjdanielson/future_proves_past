#!/bin/sh
# Regenerate every number, table and figure of the SSAC 2027 paper and its supplement from the release files, then compile both
# and check the results against the submitted versions (D-155, 2026-11-30). No step reads the data hub or the model tables.
#
#   sh replication/run_paper.sh            # run from the repository root after unpacking the release assets (replication/README.md)
#   FPP_GUARD=0 sh replication/run_paper.sh   # without the guard that refuses reads outside the repository
#   STRICT_FIGURES=1 sh replication/run_paper.sh  # also require the figures and PDFs to match byte for byte (same software)
#   WRITE_MANIFEST=1 SKIP_ASSET_CHECK=1 sh replication/run_paper.sh   # authors only: record the outputs as the submitted version
#
# Steps (each generator asserts the claims its text makes; a failed assert stops the run):
#   1. check the release assets against replication/SHA256SUMS_PAPER
#   2. the generated text blocks, tables and figures (conference_paper/scripts)
#   3. the hand-typed numbers checked against the same files (check_hand_typed.py)
#   4. compile the paper and the supplement (pdflatex, three passes each, so a fresh copy settles)
#   5. compare every generated file with the submitted version (replication/PAPER_OUTPUTS.sha256)
set -eu
cd "$(dirname "$0")/.."
ROOT=$(pwd -P)
PY=${PYTHON:-python3}
export SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-1764460800}     # 2025-11-30 00:00 UTC: fixed dates inside the PDF figures
export MPLBACKEND=Agg
TMPD=$(mktemp -d); export MPLCONFIGDIR="$TMPD/mpl"; mkdir -p "$MPLCONFIGDIR"
LOGDIR=${LOGDIR:-replication/logs}; mkdir -p "$LOGDIR"
if [ "${FPP_GUARD:-1}" = 1 ]; then
  export FPP_GUARD_ROOT="$ROOT" FPP_GUARD_LOG="$ROOT/$LOGDIR/files_opened.log" PYTHONPATH="$ROOT/replication/guard${PYTHONPATH:+:$PYTHONPATH}"
  export FPP_GUARD_DENY="cache/:data/snapshots/" FPP_GUARD_EXCEPT="cache/runs/*/per_unit.csv"   # not in the release, even where present
  : > "$FPP_GUARD_LOG"
fi
DRAFT=conference_paper/Future_Proves_Past_Draft_4.tex
SUPP=conference_paper/Future_Proves_Past_Supplement.tex
S=conference_paper/scripts

step() { name=$1; shift; printf '%-34s' "$name"; if "$@" > "$LOGDIR/$name.log" 2>&1; then echo ok; else echo "FAILED (see $LOGDIR/$name.log)"; tail -20 "$LOGDIR/$name.log"; exit 1; fi; }

echo "1. release assets"
if [ "${SKIP_ASSET_CHECK:-0}" = 1 ]; then echo "   skipped (SKIP_ASSET_CHECK=1)"
elif [ ! -f replication/SHA256SUMS_PAPER ]; then echo "   no replication/SHA256SUMS_PAPER: unpack fpp_paper_inputs_v22.zip into the repository root first"; exit 1
else
  step check_assets shasum -a 256 -c replication/SHA256SUMS_PAPER
fi

echo "2. generated text, tables and figures"
step test_results_tex      $PY $S/test_results_tex.py
step walk_forward_tex      $PY $S/walk_forward_tex.py --draft $DRAFT
step figures_academic      $PY $S/figures_academic.py --data conference_paper/data/walk_forward_v22
step figures_gd            $PY $S/figures_gd.py
step context_tex           $PY $S/context_tex.py
step league_rules_tex      $PY $S/league_rules_tex.py --draft $DRAFT
step scorecard_tex         $PY $S/scorecard_tex.py
step destination_tex       $PY $S/destination_tex.py --draft $DRAFT
step figure7_2027          $PY $S/figure7_2027.py --draft $DRAFT --supplement $SUPP
step paired_careers_fig    $PY $S/paired_careers_fig.py
for f in context tasks2 architecture seasonlaw destination leagues rule; do
  step "make_figures_$f"   $PY $S/make_figures.py --only $f
done

echo "3. hand-typed numbers"
step check_hand_typed      $PY $S/check_hand_typed.py

echo "4. compile"
if command -v pdflatex > /dev/null 2>&1; then
  ( cd conference_paper; export FORCE_SOURCE_DATE=1
    for doc in Future_Proves_Past_Draft_4 Future_Proves_Past_Draft_4 Future_Proves_Past_Draft_4 \
               Future_Proves_Past_Supplement Future_Proves_Past_Supplement Future_Proves_Past_Supplement; do
      pdflatex -interaction=nonstopmode -halt-on-error "$doc.tex" > "$ROOT/$LOGDIR/pdflatex_$doc.log" 2>&1 || { echo "pdflatex failed on $doc (see $LOGDIR/pdflatex_$doc.log)"; exit 1; }
    done )
  for doc in Future_Proves_Past_Draft_4 Future_Proves_Past_Supplement; do
    u=$(grep -c "undefined" conference_paper/$doc.log || true); o=$(grep -c "^Overfull" conference_paper/$doc.log || true)
    p=$(grep -o "Output written on .*(\([0-9]*\) pages" conference_paper/$doc.log | grep -o "([0-9]*" | tr -d '(')
    echo "   $doc.pdf: $p pages, $u undefined references, $o overfull boxes"
  done
else
  echo "   pdflatex not found; skipped"
fi

echo "5. comparison with the submitted paper"
if [ "${WRITE_MANIFEST:-0}" = 1 ]; then
  [ "${FPP_GUARD:-1}" = 1 ] || { echo "WRITE_MANIFEST needs the guard's log of written files"; exit 1; }
  { grep '^W ' "$FPP_GUARD_LOG" | cut -c3- | grep -v -e '__pycache__' -e '\.pyc$' -e "^$LOGDIR/" -e '/$'
    echo "$SUPP"; echo conference_paper/Future_Proves_Past_Draft_4.pdf; echo conference_paper/Future_Proves_Past_Supplement.pdf; } | sort -u > "$TMPD/outputs.txt"
  $PY replication/compare_outputs.py --write replication/PAPER_OUTPUTS.sha256 --paths "$TMPD/outputs.txt"
else
  $PY replication/compare_outputs.py --check replication/PAPER_OUTPUTS.sha256 ${STRICT_FIGURES:+--strict-figures}
fi
if [ "${FPP_GUARD:-1}" = 1 ]; then
  b=$(grep -c "^BLOCKED" "$FPP_GUARD_LOG" || true)
  echo "   guard: $(grep -c '^R ' "$FPP_GUARD_LOG" || true) reads inside the repository, $b refused outside it"
  [ "$b" = 0 ] || { grep "^BLOCKED" "$FPP_GUARD_LOG" | sort -u | head; exit 1; }
fi
rm -rf "$TMPD"
echo "done"
