#!/bin/sh
# gpu.sh long|small COMMAND...   one heavy job at a time on this PC, never a hot one (cool.py); all others wait their turn. The PC cut out many times on 27 December
kind=$1; case $kind in long|small) shift;; *) echo "gpu.sh long|small COMMAND..."; exit 2;; esac
lock_dir="${GPU_LOCK_DIR:-$HOME/.cache/prem-thambena}"
mkdir -p "$lock_dir"
exec flock -o "$lock_dir/gpu.lock" python3 "$(dirname "$0")/cool.py" "$@"
