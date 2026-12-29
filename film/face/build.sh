#!/bin/sh
# From Tripo's rigged file to the woman who is filmed: build.sh WHO   (aboli or mogra; about a minute, no network, nothing paid)
# Needs media/face/WHO from open.py. Then: wear.py and swing.py again only if her skeleton or her head changed.
set -eu
cd "$(dirname "$0")/.."
who=$1; fold=
[ "$who" = mogra ] && fold=-1,22,60,.105,.207                # Tripo made a thin fold behind her right calf; it is laid inside the leg
PY="${PYTHON:-python3}"
"$PY" face/tuck.py "../media/face/$who" $fold
"$PY" face/face.py "../media/face/$who" "face/marks_$who.json" "../media/models/$who.glb" "../media/sheet/${who}_close.png"
