"""The things that move with the dancers or stand in one scene only: the white flower, his water glass, the marigold garland they slide down.
The numbers are pure (no Blender, for the tests): flower(picture) says where the flower is, how it is turned and who has it. place() puts everything of a
dance's scene into Blender. Metres on the doll, in the room, z up. Each dance that sees the flower has its motion file; the flower follows her bones in it."""
import functools
import numpy as np
import arm, body as bodies, floors, hang, shots, song

UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.]])          # Y up -> Z up
BAR = dict(flower=72, lantern=78, fugdi=88, morning=101)     # only 'flower' counts beats here; the tests hold these against the dances
WEARS_IT = ('lantern', 'fugdi', 'morning')                   # after verse 3 it stays in Aboli's bun
LIFT, PUT = (3.8, 6.0), (14.0, 15.7)                         # beats of dance/flower.py: from the floor into Mogra's hands, from her hands into the bun
REST = np.array((.094, -.040, .0068)), np.array((-.75, -.35, .56)), np.array((.6, -.8, 0))          # on the floor beside Mogra: place, which way it looks, its own x
IN_HANDS = np.array((0, -.45, 1.)), np.array((1., 0, 0))
IN_BUN = np.array((-.072, .030, -.012)), np.array((-.75, .55, -.20))          # in the bun's own file: her right side and upwards, so that it peeks out past her head; which way it looks
GLASS_AT = (.128, -.091, .0892)                              # on the deck's front right, clear of the record, the playing needle arm and the dancers
GARLAND_GRIP = (.456, -.024, .397), .80                      # a point of the straight stretch and its rise, z per x: through their knuckles in dance/push.py
GARLAND = ((1.02, .375, 1.145), (1.00, .25, 1.02), (.93, .09, .83), (.82, -.010, .690), (.700, -.024, .592),          # tied to the window's swag, down to the straight stretch
           (.370, -.024, .328), (.345, -.022, .304), (.335, -.020, .255), (.335, -.020, .192))          # and its loose end hangs past the record player
SIZE, STEP = .42, .0068                                      # a marigold head is then 15 mm wide, their hands go round it; one every STEP along the rope


def unit(v): return v / np.linalg.norm(v)


def frame(n, x):
    """a turn whose z looks along n and whose x is as near x as that allows"""
    n = unit(np.asarray(n, float)); x = np.asarray(x, float); x = unit(x - n * (n @ x)); return np.stack([x, np.cross(n, x), n], 1)


def smooth(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


def motion(dance, who):
    m = np.load(shots.motion(dance, who)); return int(m['first']), [str(n) for n in m['names']], m['P'], m['R']


def base(dance, who):
    """where her motion file counts from, in the room"""
    f = floors.FLOORS[FLOOR_OF[dance]]; return np.array(f.middle, float) + [*f.home[who][:2], 0]


FLOOR_OF = dict(flower='doorstep', lantern='lantern', fugdi='doorstep', morning='cabinet')


@functools.lru_cache(maxsize=None)
def aboli(): return bodies.load(shots.MEDIA / shots.film()['women']['aboli'])


def bun(dance):
    """the flower's place and turn in Aboli's bun, for every row of her motion file -> (first picture, at (F, 3), looks (F, 3), x (F, 3))"""
    first, names, P, R = motion(dance, 'aboli'); b = aboli(); at, Q = hang.nape(b, .05); M = hang.on_bone(b, R, P, 'Head', at + Q[:, 2] * .010, Q)[:, 0]          # as woman.bun hangs it
    p = base(dance, 'aboli') + (M[:, :3, :3] @ (IN_BUN[0] * 1.35) + M[:, :3, 3]) @ UP.T * arm.SMALL; return first, p, M[:, :3, :3] @ unit(IN_BUN[1]) @ UP.T, M[:, :3, 1] @ UP.T


def hands():
    """the middle between Mogra's two cupped hands in every row of the flower dance"""
    first, names, P, _ = motion('flower', 'mogra'); k = [names.index(s + 'HandMiddle2') for s in ('Left', 'Right')]; return first, base('flower', 'mogra') + P[:, k].mean(1) @ UP.T * arm.SMALL


@functools.lru_cache(maxsize=None)
def track(dance):
    """-> (first picture, at (F, 3), turns (F, 3, 3), who has it (F,): 'floor', 'hands', 'lift', 'put' or 'bun'), one row for every row of the motion files"""
    first, p, looks, x = bun(dance)
    if dance != 'flower': return first, p, np.array([frame(n, q) for n, q in zip(looks, x)]), np.full(len(p), 'bun')
    f, h = hands(); at, turns, who = [], [], []; assert f == first
    for i in range(len(p)):
        beat = float(song.beat_at(first + i, BAR['flower'])); lift, put = smooth((beat - LIFT[0]) / (LIFT[1] - LIFT[0])), smooth((beat - PUT[0]) / (PUT[1] - PUT[0]))
        a, n, q = REST[0] + (h[i] - REST[0]) * lift, unit(REST[1]) * (1 - lift) + unit(IN_HANDS[0]) * lift, REST[2] * (1 - lift) + IN_HANDS[1] * lift
        a = a + (p[i] - a) * put + np.array((0, 0, .006)) * np.sin(np.pi * put); n = n * (1 - put) + looks[i] * put; q = q * (1 - put) + x[i] * put
        at.append(a); turns.append(frame(n, q)); who.append('bun' if put >= 1 else 'put' if put > 0 else 'hands' if lift >= 1 else 'lift' if lift > 0 else 'floor')
    return first, np.array(at), np.array(turns), np.array(who)


def dance_at(picture):
    """the dance that is filmed in this picture, if it has the flower in it, else None"""
    for s in shots.read(drafts=True):
        if s['first'] <= picture <= s['last']: return s['dance'] if s['cast'] and s['dance'] in FLOOR_OF else None


def flower(picture):
    """-> (place (3,), turn (3, 3): its z is the way the bloom looks, holder) in this picture of the film, or None while there is no flower to see"""
    dance = dance_at(picture)
    if dance is None: return None
    first, at, turns, who = track(dance); i = min(max(picture - first, 0), len(at) - 1); return at[i], turns[i], str(who[i])


def garland():
    """-> (N, 3) the places of its marigold heads, from the knot at the window down to the loose end"""
    p = np.array(GARLAND, float); (x, y, z), rise = GARLAND_GRIP; p[4:6, 2] = z + rise * (p[4:6, 0] - x); p[4:6, 1] = y          # the two ends of the straight stretch lie exactly on their line
    fine = []
    for i in range(len(p) - 1):                             # through all the points, smoothly, but straight between the two ends of the slide
        a, b, c, d = p[max(i - 1, 0)], p[i], p[i + 1], p[min(i + 2, len(p) - 1)]; t = np.linspace(0, 1, 200, endpoint=False)[:, None]
        fine.append(b + (c - b) * t if i == 4 else .5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    q = np.concatenate([*fine, p[-1:]]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; at = np.arange(0, s[-1], STEP)
    return np.stack([np.interp(at, s, q[:, k]) for k in range(3)], 1)


# ---- in Blender ----
def petals(m):
    """thin petals let light through"""
    n, l = m.node_tree.nodes, m.node_tree.links; b = next(x for x in n if x.type == 'BSDF_PRINCIPLED'); out = next(x for x in n if x.type == 'OUTPUT_MATERIAL'); through, mix = n.new('ShaderNodeBsdfTranslucent'), n.new('ShaderNodeMixShader')
    b.inputs['Sheen Weight'].default_value = .3; through.inputs['Color'].default_value = (.92, .90, .80, 1); mix.inputs[0].default_value = .30
    l.new(b.outputs[0], mix.inputs[1]); l.new(through.outputs[0], mix.inputs[2]); l.new(mix.outputs[0], out.inputs['Surface'])


def clear(m):
    """lamps shine through glass and water, else they would throw black shadows (the film has no caustics)"""
    n, l = m.node_tree.nodes, m.node_tree.links; b = next(x for x in n if x.type == 'BSDF_PRINCIPLED'); out = next(x for x in n if x.type == 'OUTPUT_MATERIAL'); see, path, mix = n.new('ShaderNodeBsdfTransparent'), n.new('ShaderNodeLightPath'), n.new('ShaderNodeMixShader')
    see.inputs['Color'].default_value = (.9, .95, .95, 1); l.new(path.outputs['Is Shadow Ray'], mix.inputs[0]); l.new(b.outputs[0], mix.inputs[1]); l.new(see.outputs[0], mix.inputs[2]); l.new(mix.outputs[0], out.inputs['Surface'])


def place(dance, floor, every=None, poses=24):
    """puts into the open room what this dance's scene has of these things. every: shots.read(), poses: film.json's, for shots.held"""
    import bpy, room
    def looked(name, fn, keys):
        for m in {m for o in room.model(name).objects if o.type == 'MESH' for m in o.data.materials}:
            if m.name.split('.')[0] in keys: fn(m)
    if dance == 'needle':
        room.put('glass', GLASS_AT, 25); looked('glass', clear, ('tumbler_glass', 'water', 'condense'))
    if dance == 'push':
        rnd = np.random.default_rng(3)
        for p in garland():
            room.put('marigold', tuple(p), rnd.uniform(0, 360), SIZE * rnd.uniform(.93, 1.07), (rnd.uniform(-30, 30), rnd.uniform(-30, 30)))
    if FLOOR_OF.get(dance) == floor:
        first, at, turns, _ = track(dance); e = room.put('flower'); e.rotation_mode = 'QUATERNION'
        room.keys(e, first, {'location': at, 'rotation_quaternion': room.quaternions(turns)}, None if every is None else shots.held(every, first, len(at), poses))
        looked('flower', petals, ('petal', 'petal_heart')); return e
