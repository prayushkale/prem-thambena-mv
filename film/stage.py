"""Films the shots: the two women in the room. It only loads, places, lights and films; every object comes from Sculta or Tripo.
blender -b --factory-startup -P stage.py -- SHOTS WIDTH SAMPLES [FIRST LAST | n1,n2,...] [part=0/2] [film=FILE] [out=FOLDER]
SHOTS: all, or names like c1a,c1b. Writes media/pictures/SHOT/FINGERPRINT/01417.png (film numbers) and skips what is already there."""
import importlib, pathlib, subprocess, sys, time
import bpy
import numpy as np
FILM = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import body as bodies, camera, floors, him, look, moves, pose, props, room, shots, woman


def stop(code, words): print('T', words, flush=True); sys.exit(code)


MORNING = (((1, .86, .70), .40), ((1, .93, .84), .12), ((.55, .70, 1), 1.7), ((1, .62, .26), 4.2))          # soft, glint, door, window in the last morning: gentle, the shade pale blue, the sun on their edges


def daylight(lamps, morning):
    """the four lamps that travel with the women, by the time of day. lamps: (lamp, its evening colour and power); before room.flicker() the evening, after it the morning"""
    for (l, color, energy), (c, e) in zip(lamps, MORNING): l.data.color, l.data.energy = (c, e) if morning else (color, energy)


def main(names, width, samples, *rest):
    opt = dict(a.split('=', 1) for a in rest if '=' in a); rest = [a for a in rest if '=' not in a]; film = shots.film(opt.get('film', shots.FILE)); plan = [s for s in shots.read(opt.get('film', shots.FILE)) if names == 'all' or s['id'] in names.split(',')]; t0 = time.time()
    if not plan or names != 'all' and len(plan) != len(names.split(',')): stop(2, f'film.json has no shot {names}')
    try: [shots.right_floor(s) for s in plan]
    except shots.WrongFloor as e: stop(2, e)
    if len(parts := list(dict.fromkeys((s['floor'], s['dance']) for s in plan))) > 1:          # one floor after the other, each in a Blender of its own
        for p in parts:
            ids = ','.join(s['id'] for s in plan if (s['floor'], s['dance']) == p); print('T', *p, ids, flush=True)
            if (code := subprocess.run([bpy.app.binary_path, *sys.argv[1:sys.argv.index('--') + 1], ids, width, samples, *rest, *(f'{k}={v}' for k, v in opt.items())]).returncode): sys.exit(code)
        sys.exit(0)
    gone = sorted({f.name for s in plan for f in shots.inputs(s, film) if not f.exists()})
    if gone: stop(2, 'Missing: ' + ', '.join(gone))
    want = (lambda n: n in {int(x) for x in rest[0].split(',') if x}) if rest and ',' in rest[0] else (lambda n: int(rest[0]) <= n <= int(rest[1])) if rest else (lambda n: True)
    to = {s['id']: shots.folder(s, film, width, samples, opt.get('out')) for s in plan}; todo = [(n, s, to[s['id']]) for s in plan for n in range(s['first'], s['last'] + 1) if want(n)]
    if 'part' in opt: i, k = map(int, opt['part'].split('/')); todo = todo[i::k]
    todo = [(n, s, f) for n, s, f in todo if not (f / f'{n:05d}.png').exists()]
    if not todo: stop(0, 'nothing to film')
    cast = sorted({w for s in plan for w in s['cast']}); C = importlib.import_module(plan[0]['dance']) if cast else None; floor = floors.of(C) if cast else floors.FLOORS[plan[0]['floor']]          # without dancers, only the place
    both = {who: (bodies.load(shots.MEDIA / film['women'][who]), dict(np.load(shots.motion(plan[0]['dance'], who)))) for who in film['women'] if cast}; every = shots.read(opt.get('film', shots.FILE)); here = [s for s in every if s['floor'] == plan[0]['floor']]
    for who, (_, m) in both.items():
        if str(m.get('steps')) != pose.steps(C, who) or str(m.get('body')) != pose.mark((shots.MEDIA / film['women'][who]).read_bytes()): stop(2, f"{who}'s dance file is older than her steps or her body. Run dance/clean.py, wear.py and swing.py for {plan[0]['dance']}.")
        off = [n for n, _, _ in todo if not 0 <= n - int(m['first']) < len(m['P'])]
        if off: stop(2, f"{who}'s dance goes from picture {int(m['first'])} to {int(m['first']) + len(m['P']) - 1}, but picture {off[0]} is to be filmed.")
    both = {who: (b, him.stone(C, who, look.breathe(C, who, b, m))) for who, (b, m) in both.items()}; calm = lambda who, face: {k: np.asarray(v)[him.rows(C.NAME, int(both[who][1]['first']), len(both[who][1]['P']))] for k, v in face.items()}          # while he can see them they are stone, eyes and lids too
    if any(s.get('him') for s in plan) and not (him.BODY.exists() and him.body_is_right()): stop(2, 'His body is missing, or another one than him.py was made for.')
    try: hub = room.open_room(int(width), int(width) * 9 // 16, int(samples), floor)
    except room.NoCard as e: stop(3, e)
    if cast: props.place(plan[0]['dance'], plan[0]['floor'], every, film.get('poses', 24))          # the flower, his glass, the garland
    if (hit := camera.in_the_way(plan)): stop(2, f'The camera of {hit[0]} runs into the {hit[2]} at picture {hit[1]}.')
    shown = {}
    for who, (_, m) in both.items():
        shown[who], m['freeze'] = woman.timing(C.NAME, every, int(m['first']), len(m['P']), film.get('poses', 24))
    try: women = [woman.Woman(who, shots.MEDIA / film['women'][who], *both[who], hub, calm(who, look.tracks(C, who, both, here)) if all('eyeL' in b.names for b, _ in both.values()) and not film.get('still_faces') else None, shown[who], film.get('wears', {}).get(who, []), (todo[0][0], todo[-1][0]), floor.home[who], floor.furnish == 'speaker') for who in cast]
    except woman.WrongDance as e: stop(2, e)
    [p.powder_faces(women) for p in room.POWDER if hasattr(p, 'powder_faces')]          # a touch of colour on cheek and nose
    soft = glint = door = window = None
    if cast:
        soft = room.lamp('AREA', (-.10, -.335, .235), .62, (1, .80, .60), .12, (0, 0, .080)); soft.parent = hub; soft.visible_glossy = False                    # a soft light that travels with the dancers
        glint = room.lamp('AREA', (.06, -.36, .30), .16, (1, .90, .76), .035, (0, 0, .090)); glint.parent = hub                                                # shines in gold and eyes; small, else it hides the iris
        door, window = room.lamp('AREA', (-.05, -1.0, .55), 4.0, (.26, .42, 1), .30, (-.05, 0, .19)), room.lamp('AREA', (.40, .95, .55), 3.6, (1, .22, .42), .30, (-.05, 0, .19))          # evening from the door and neon from the window run along their edges as the record turns
        only = bpy.data.collections.new('women'); [only.objects.link(o) for o in {o for w in women for o in w.rig.parent.children_recursive if o.type == 'MESH'}]
        for l in (glint, door, window): l.light_linking.receiver_collection = only          # these three reach only the women; the room keeps its own light
    he = him.Him() if any(s.get('him') for s in plan) else None
    theirs = [(l, tuple(l.data.color), l.data.energy) for l in (soft, glint, door, window) if l]
    known = {f.resolve() for s in plan for f in (*shots.inputs(s, film), *shots.code(*shots.unseen(floor)), him.BODY)}; loaded = {*room.LOADED, *(pathlib.Path(bpy.path.abspath(i.filepath)) for i in bpy.data.images if i.source == 'FILE' and not i.packed_file), *(pathlib.Path(m.__file__) for m in list(sys.modules.values()) if FILM in pathlib.Path(getattr(m, '__file__', None) or '/').parents)}; strange = [f.name for f in loaded if f.resolve() not in known]
    if strange: stop(2, 'shots.inputs() does not know these files, so a change in them would go unnoticed: ' + ', '.join(sorted(strange)))
    S = bpy.context.scene; cams = camera.place(plan, hub, {w.who: w.rig for w in women}, film.get('poses', 24)); S.render.image_settings.file_format = 'PNG'; print(f'T ready {time.time() - t0:.1f}s, {len(todo)} pictures', flush=True)
    S.frame_set(todo[0][0]); worst = max((w.off(todo[0][0]) for w in women), default=0)
    if worst > .05: stop(2, f'Her bones are {worst:.2f} mm away from where the dance wants them.')
    start = int(both[cast[0]][1]['first']) if cast else 0; held = shown[cast[0]] if cast else None          # the powder shows the same pose as the dolls
    for n, s, folder in todo:
        S.camera = camera.at(cams, n); S.render.motion_blur_shutter = s['camera'].get('shutter', .35); daylight(theirs, False); room.flicker(n, None if held is None else start + int(held[n - start]), s['dance'])
        if moves.morning(n): daylight(theirs, True)
        him.things(n)
        if he: he.show(n, s)
        S.frame_set(n); folder.mkdir(parents=True, exist_ok=True); part = folder / f'part_{n:05d}.png'; S.render.filepath = str(part); t = time.time()
        try: bpy.ops.render.render(write_still=True)
        except RuntimeError as e: stop(3, f'The graphics card gave up at picture {n}: {str(e).strip().splitlines()[-1]}. Start again later, it goes on from there.')
        part.rename(folder / f'{n:05d}.png'); print(f'T {n} {time.time() - t:.1f}s {part.parent}', flush=True)


if __name__ == '__main__': main(*sys.argv[sys.argv.index('--') + 1:])
