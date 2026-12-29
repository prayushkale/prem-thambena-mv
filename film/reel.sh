#!/bin/sh
# reel.sh OUT.mp4 [WIDTH SAMPLES]   the whole film rough with its sound: scene after scene, each one waiting its turn (gpu.sh). Pictures that are already there are skipped, so it can be stopped and started again.
# Don't change code, dances or cameras while it runs: a picture belongs to the state it was filmed in
cd "$(dirname "$0")" || exit 1; out=$1; w=${2:-640}; n=${3:-16}
for scene in $(python3 -c "import json; print(' '.join(dict.fromkeys(s['id'][0] for s in json.load(open('film.json'))['shots'])))"); do
  ids=$(python3 -c "import json, sys; print(','.join(s['id'] for s in json.load(open('film.json'))['shots'] if s['id'][0] == sys.argv[1]))" "$scene")
  for try in 1 2; do sh gpu.sh long blender -b --factory-startup -t 3 -P stage.py -- "$ids" "$w" "$n" > "/tmp/reel_$scene.log" 2>&1 && break; done; code=$?
  [ $code = 0 ] || for id in $(echo "$ids" | tr , ' '); do sh gpu.sh long blender -b --factory-startup -t 3 -P stage.py -- "$id" "$w" "$n" > "/tmp/reel_$id.log" 2>&1 || echo "$(date +%H:%M) $id FAILED: $(grep '^T ' "/tmp/reel_$id.log" | tail -1 | cut -c1-200)"; done          # one bad shot must not cost the others
  echo "$(date +%H:%M) scene $scene, exit $code: $(grep '^T ' "/tmp/reel_$scene.log" | tail -1 | cut -c1-200)"
done
python3 join.py "$out" all "$w" "$n"
