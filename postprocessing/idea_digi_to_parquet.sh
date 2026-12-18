#!/usr/bin/env bash
# IDEA one-step conversion: digi EDM4hep ROOT -> canonical training parquet.
# Internally: production/idea/src/process_tree.py (De Vita's converter, enriched; emits his
# graph format as an EPHEMERAL intermediate) -> postprocessing/idea.py (canonical schema).
# The intermediate exists only because we keep his converter minimally modified (upstream
# sync + GGTF compatibility); it is deleted on exit. Requires a key4hep env (podio).
#
# Usage: ./idea_digi_to_parquet.sh IN_digi.root OUT_canonical.parquet (--lcg DAY | --spack DATE) [--max-events N]
#   --lcg Tue: LCG devkey-head nightly view of that weekday; --spack 2026-09-13: spack nightly of
#   that date. It must be the environment already sourced (checked before the conversion).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
IN=$1; OUT=$2; shift 2
MAXEV=""; STACK=()
while [[ $# -gt 0 ]]; do
  case $1 in
    --max-events) MAXEV="--max-events $2"; shift 2;;
    --lcg|--spack) STACK=("$1" "$2"); shift 2;;
    *) echo "unknown arg $1"; exit 1;;
  esac
done
[ ${#STACK[@]} -eq 2 ] || { echo "give --lcg DAY or --spack DATE"; exit 1; }
python -c "import sys; sys.path.insert(0, '$HERE'); import schema, argparse; ap = argparse.ArgumentParser(); \
schema.add_stack_args(ap); a = ap.parse_args(sys.argv[1:]); print('stack:', schema.stack_label(a.lcg, a.spack))" "${STACK[@]}"
TMPD=$(mktemp -d)                  # a directory keeps the .parquet suffix portable (GNU/BSD)
TMP="$TMPD/graph.parquet"
trap 'rm -rf "$TMPD"' EXIT
python "$HERE/../production/idea/src/process_tree.py" "$IN" "$TMP" --file-number 0 $MAXEV
python "$HERE/idea.py" "$TMP" "$OUT" "${STACK[@]}"
python "$HERE/schema.py" "$OUT"
