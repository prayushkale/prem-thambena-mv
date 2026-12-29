#!/bin/sh
# Builds the Sculta models into media/models: build.sh [NAME...]   Runs without network (when bwrap is available) and may write only there.
# Set SCULTA_BIN=/path/to/sculta if sculta is not on PATH. Stops at the first model that Sculta refuses or that isn't watertight.
set -eu
film=$(cd "$(dirname "$0")" && pwd); out="$film/../media/models"; mkdir -p "$out"; out=$(cd "$out" && pwd)
sculta="${SCULTA_BIN:-sculta}"
[ $# -gt 0 ] || set -- $(cd "$film/sculta" && ls *.sculta | sed 's/\.sculta$//')
run_sculta() {
  if command -v bwrap >/dev/null 2>&1; then
    bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --bind "$out" "$out" --unshare-net --die-with-parent "$sculta" "$@"
  else
    "$sculta" "$@"
  fi
}
for name in "$@"; do
  run_sculta eval --strict --profile visual --scene --out "$out/$name.glb" "$film/sculta/$name.sculta" > "$out/$name.log" 2>&1 \
    || { echo "$name: Sculta refused it"; grep -m 3 ERR "$out/$name.log"; exit 1; }
  if grep -q 'WT=no' "$out/$name.log"; then echo "$name: not watertight"; grep -m 3 'WT=no' "$out/$name.log"; exit 1; fi
  echo "$name ok"
done
