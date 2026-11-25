#!/bin/bash
# S5.2 measurement runner: check and bytes once per arm, then three alternating timing runs
# (poly, tt, poly, tt, poly, tt) and one wake run per arm. Output in $OUT.
set -u
MAIN=~/Library/CloudStorage/OneDrive-UniversidadedeCoimbra/investigação/Bramble
ENV=~/bramble-scratch/s52-tt
OUT=${OUT:-$ENV/out}
cd "$(dirname "$0")/.."
run() { # arm task tag
    BRAMBLE_JULIA_SLOTS=4 "$MAIN/.claude/scripts/julia_slot.sh" 4 julia --startup-file=no \
        --threads=4 --project="$ENV" eval/threadteams_eval.jl "$1" "$2" > "$OUT/$2_$1$3.txt" 2>&1
    echo "DONE $1 $2$3 exit $?"
}
for task in ${TASKS:-check bytes}; do run poly $task ""; run tt $task ""; done
for r in ${RUNS:-1 2 3}; do run poly time "_$r"; run tt time "_$r"; done
for task in ${AFTER:-wake}; do run poly $task ""; run tt $task ""; done
echo ALLDONE
