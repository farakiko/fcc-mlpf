#!/usr/bin/env bash
# Condor runner for batch_convert.py: one condor job = one stripe of chunks.
# Usage (set by run_pp_*.sub): pp_convert.sh <adapter> <job_index> <num_jobs>
# Env (from the sub file): REPO (fcc-mlpf clone on afs/eos), INPUTS (glob), OUTDIR,
#                          FILES_PER_CHUNK, [MAX_FILES], [STAGES] (cld adapter column groups,
#                          e.g. T,C; default T), and the stack:
#   idea adapter: K4H_LCG=<Mon..Sat> (LCG devkey-head view of that day) or K4H_SPACK=<YYYY-MM-DD>
#                 (spack nightly of that date); the label, with the LCG build date, is derived
#   cld adapter : STACK_LABEL (the production release, recorded as given)
set -e
adapter=$1; job_index=$2; num_jobs=$3
: "${REPO:?}"; : "${INPUTS:?}"; : "${OUTDIR:?}"; : "${FILES_PER_CHUNK:?}"
setup_env() {
  if [ "$adapter" = "idea" ]; then
    if [ -n "${K4H_LCG:-}" ]; then
      source /cvmfs/sw-nightlies.hsf.org/key4hep/setup.sh --lcg -r "$K4H_LCG"; STACK_ARGS=(--lcg "$K4H_LCG")
    elif [ -n "${K4H_SPACK:-}" ]; then
      source /cvmfs/sw-nightlies.hsf.org/key4hep/setup.sh --spack -r "$K4H_SPACK"; STACK_ARGS=(--spack "$K4H_SPACK")
    else
      echo "idea adapter needs K4H_LCG or K4H_SPACK"; exit 1
    fi
  else
    STACK_ARGS=(--stack "${STACK_LABEL:?cld adapter needs STACK_LABEL}")
    source /cvmfs/sft.cern.ch/lcg/views/LCG_107/x86_64-el9-gcc13-opt/setup.sh
  fi
}
ORIG=("$@"); set --; setup_env; set -- "${ORIG[@]}"
python "$REPO/postprocessing/batch_convert.py" \
  --adapter "$adapter" --inputs "$INPUTS" --outdir "$OUTDIR" \
  --files-per-chunk "$FILES_PER_CHUNK" --nproc 1 \
  "${STACK_ARGS[@]}" ${MAX_FILES:+--max-files $MAX_FILES} ${STAGES:+--stages $STAGES} \
  --job-index "$job_index" --num-jobs "$num_jobs"
