#!/bin/sh
# Runs every test, three parts at a time so that the PC stays cool (sh gpu.sh long sh tests/all.sh waits its turn and rests when it gets hot). Prints one line per part; exit code 1 if anything failed.
cd "$(dirname "$0")"; out=$(mktemp -d); export out
{ ls test_*.py | sed 's/\.py$//' | grep -v '^test_stage$'; echo test_stage.WithoutBlender
  grep -oE 'def test_\w+' test_stage.py | sed 's/def //' | while read t; do grep -A 400 'class WithBlender' test_stage.py | grep -q "def $t(" && echo "test_stage.WithBlender.$t"; done; } > "$out/parts"
PYTHON="${PYTHON:-python3}"; export PYTHON
xargs -P 3 -I{} sh -c 'OMP_NUM_THREADS=2 nice timeout 1500 "$PYTHON" -m unittest "$1" > "$out/$1.log" 2>&1 && touch "$out/$1.ok"; echo "$1: $(tail -n 3 "$out/$1.log" | tr "\n" " ")"' _ {} < "$out/parts"
n=$(wc -l < "$out/parts")
[ "$(ls "$out"/*.ok | wc -l)" = "$n" ] && echo "all $n parts passed" || { echo "SOMETHING FAILED, see $out"; exit 1; }
