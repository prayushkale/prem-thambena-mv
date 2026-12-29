"""He: a man of 26, 1.75 m tall, in a house where the dolls are 15 cm. track(name, picture) says how he stands in any picture of the film; nothing else is needed, so he is the same however often it is asked.
Metres in the room as it is (he is no doll): places are (x to our right, y away from us, z up). Facing: degrees to his left, 0 = towards us (-y), 90 = to our right (+x), 180 = away from us. Always 24 poses a second.
A shot in film.json names what he does: "him": "leans". The numbers need no Blender; class Him at the end puts him into the scene."""
import functools, hashlib, pathlib, sys, types
from dataclasses import dataclass, field, replace
import numpy as np
FILM = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [p for p in (str(FILM), str(FILM / 'dance')) if p not in sys.path]
import arm, body as bodies, floors, moves, props, song
from pose import bend, rx, ry, two_bones, unit

BODY = FILM.parent / 'media/tripo/him_rigged/him.glb'
MARK = 'd7cf4af43eb9'                                       # how that file's sha256 begins: stage.py refuses another body, so that old and new pictures never mix
HEIGHT = 1.75
ROOM = -.76                                                 # the floor of the room with the table and the showcase; the doorstep's stone is 0
SIDES = ('Left', 'Right')
FINGERS = bodies.FINGERS


@dataclass(frozen=True)
class Hand:
    at: tuple = None                                        # the wrist in the room; None: the arm hangs
    palm: tuple = (0, 1, 0); tips: tuple = (0, 0, 1)        # which way the palm looks and the fingers point, in the room
    elbow: tuple = (0, 0, -1)                               # which way the elbow goes
    swing: float = 0; out: float = 9; fold: float = 14      # a hanging arm: degrees forward, away from the body, bent at the elbow
    curl: tuple = (12, 16, 19, 22)                          # degrees at every joint of index, middle, ring and little finger; 0 = flat
    spread: float = 0; thumb: tuple = None                  # degrees between the fingers; where the thumb points: along the fingers, towards the little finger, out of the palm. None: as at rest
@dataclass(frozen=True)
class Foot:
    at: tuple; facing: float = None; heel: float = 0; up: float = 0; toe: float = 0          # under the ankle: x, y; degrees the heel is lifted (less than 0: the toes); metres above the floor; degrees turned out
    knee: tuple = None
@dataclass(frozen=True)
class Pose:
    hips: tuple                                             # x, y in the room, and how much lower than standing straight
    facing: float = 0
    tilt: tuple = (0, 0); chest: tuple = (0, 0, 0); head: tuple = (0, 0, 0)          # as in dance/pose.py: forward, side, turn
    lh: Hand = Hand(); rh: Hand = Hand()
    lf: Foot = None; rf: Foot = None                        # None: under the hips
    floor: float = ROOM
    but = replace


def own(v): return np.array((v[0], v[2], -v[1]), float)     # the room's axes -> y up, he faces +z
def room(v): v = np.asarray(v, float); return np.stack([v[..., 0], -v[..., 2], v[..., 1]], -1)
def ease(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)
def about(axis, degrees):
    a, (x, y, z) = np.radians(degrees), unit(axis); K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]); return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
def between(a, b):
    """the shortest turn from one direction to another"""
    a, b = unit(a), unit(b); v = np.cross(a, b); n = np.linalg.norm(v); return np.eye(3) if n < 1e-7 else about(v, np.degrees(np.arctan2(n, a @ b)))
def axes(a, h): a = unit(a); h = unit(h - a * (a @ h)); return np.stack([a, h, np.cross(a, h)], 1)


@functools.lru_cache(maxsize=None)
def man(): return bodies.load(BODY, HEIGHT)


@functools.lru_cache(maxsize=None)
def rest():
    """what the solver needs to know of his body at rest"""
    b = man(); i = {n: k for k, n in enumerate(b.names)}; P = b.rest_P; r = dict(i=i, P=P, parents=b.parents)
    for s in SIDES:
        a, e, w = (P[i[s + n]] for n in ('Arm', 'ForeArm', 'Hand')); r[s + 'elbow'] = unit(np.cross(e - a, w - e)); tips = unit(P[i[s + 'HandMiddle1']] - w); n = np.cross(P[i[s + 'HandIndex1']] - w, P[i[s + 'HandPinky1']] - w); n = unit(n - tips * (n @ tips)); r[s + 'palm'] = n if n[2] > 0 else -n; r[s + 'tips'] = tips          # the drawing shows his palms to us
    return r


def solve(p):
    """a Pose -> how far every bone is turned from rest (B, 3, 3) and where it is (B, 3), y up, metres in the room"""
    r = rest(); i, P0 = r['i'], r['P']; D = np.tile(np.eye(3), (len(P0), 1, 1)); P = np.zeros_like(P0); done = set(); off = lambda n: P0[i[n]] - P0[r['parents'][i[n]]]
    def put(n, turn): k, q = i[n], r['parents'][i[n]]; D[k] = turn; P[k] = P[q] + D[q] @ (P0[k] - P0[q]); done.add(n)
    F = ry(p.facing); k = i['Hips']; D[k] = F @ bend(*p.tilt); P[k] = own((p.hips[0], p.hips[1], p.floor + P0[k, 1] - p.hips[2])); done.add('Hips'); Q = D[k]
    for n in ('Spine', 'Spine1', 'Spine2'): Q = Q @ bend(*(c / 3 for c in p.chest)); put(n, Q)
    C = Q
    for n in ('Neck', 'Head'): Q = Q @ bend(*(c / 2 for c in p.head)); put(n, Q)
    put('HeadTop_End', Q)
    for s, g, h in (('Left', 1, p.lh), ('Right', -1, p.rh)):
        put(s + 'Shoulder', C); a0, e0, w0 = (P0[i[s + n]] for n in ('Arm', 'ForeArm', 'Hand')); hinge0 = r[s + 'elbow']; u0, f0 = e0 - a0, w0 - e0
        if h.at is None:
            put(s + 'Arm', C); a = P[i[s + 'Arm']]; T = F @ bend(p.tilt[0] * .4, 0) ; sw, o = np.radians(h.swing), np.radians(h.out); u = T @ np.array((g * np.sin(o), -np.cos(o) * np.cos(sw), np.cos(o) * np.sin(sw))); hinge = unit(np.cross(u, T @ np.array((-g * .25, 0, 1.)))); el = a + u * np.linalg.norm(u0); f = about(hinge, h.fold) @ u; wr = el + f * np.linalg.norm(f0)
        else:
            goal = own(h.at); up = C.T @ (goal - P[i[s + 'Shoulder']]); S = C @ about((0, 0, g), np.clip(np.degrees(np.arctan2(up[1], np.hypot(up[0], up[2]) + .15)), -8, 60) * .35) @ ry(-g * np.clip(up[2], -.2, .55) * 26); put(s + 'Shoulder', S); put(s + 'Arm', C); a = P[i[s + 'Arm']]; pole = unit(own(h.elbow)); el, wr = two_bones(a, goal, np.linalg.norm(u0), np.linalg.norm(f0), pole); hinge = unit(np.cross(pole, wr - a)); u, f = el - a, wr - el
        put(s + 'Arm', axes(u, hinge) @ axes(u0, hinge0).T); fore = axes(f, hinge) @ axes(f0, hinge0).T; t0, n0 = r[s + 'tips'], r[s + 'palm']
        if h.at is None: H = fore @ about(f0, -g * 62)          # the palm of a hanging hand looks at the thigh
        else: H = axes(own(h.tips), own(h.palm)) @ axes(t0, n0).T
        rel = fore.T @ H; v = np.array((rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1])); twist = 2 * np.degrees(np.arctan2(v @ unit(f0), 1 + np.trace(rel)))          # half of the hand's turn is made by the forearm
        put(s + 'ForeArm', fore @ about(f0, twist / 2)); put(s + 'Hand', H); side = np.cross(t0, n0); side = side if side @ (P0[i[s + 'HandPinky1']] - P0[i[s + 'HandIndex1']]) > 0 else -side
        for m, q in enumerate(FINGERS):
            c = [P0[i[f'{s}Hand{q}{j}']] for j in (1, 2, 3, 4)]; base = c[3] - c[0]
            if q == 'Thumb':
                turn = np.eye(3) if h.thumb is None else between(base, np.stack([t0, side, n0], 1) @ h.thumb)
                for j in (1, 2, 3, 4): put(f'{s}Hand{q}{j}', H @ turn)
                continue
            base = unit(base - n0 * (base @ n0)); base = about(np.cross(t0, side), (m - 2.5) * h.spread) @ base; bow = np.cross(base, n0)
            for j in (1, 2, 3): put(f'{s}Hand{q}{j}', H @ between(c[j] - c[j - 1], about(bow, h.curl[m - 1] * j) @ base))
            put(f'{s}Hand{q}4', D[i[f'{s}Hand{q}3']])
    for s, g, q in (('Left', 1, p.lf), ('Right', -1, p.rf)):
        if q is None: d = F @ np.array((P0[i[s + 'Foot']][0], 0, P0[i[s + 'Foot']][2])); q = Foot((p.hips[0] + d[0], p.hips[1] - d[2]))
        way = p.facing if q.facing is None else q.facing; Y = ry(way + g * q.toe); X = Y @ rx(q.heel); ankle0, ball0 = P0[i[s + 'Foot']], P0[i[s + 'ToeBase']]; back0 = np.array((ankle0[0], .012, ankle0[2] - .045)); pivot0 = ball0 if q.heel > 0 else back0
        ground = own((q.at[0], q.at[1], p.floor + q.up)); under = np.array((ankle0[0], 0, ankle0[2])); ankle = ground + Y @ (pivot0 - under) + X @ (ankle0 - pivot0)
        put(s + 'UpLeg', D[k]); a = P[i[s + 'UpLeg']]; t0, l0 = P0[i[s + 'Leg']] - P0[i[s + 'UpLeg']], ankle0 - P0[i[s + 'Leg']]; pole = own(q.knee) if q.knee else ry((way + p.facing) / 2 + g * (q.toe + 6)) @ np.array((0, 0, 1.)); kn, an = two_bones(a, ankle, np.linalg.norm(t0), np.linalg.norm(l0), pole)
        hinge = unit(np.cross(pole, an - a)); x0 = np.cross((0, 0, 1.), t0); put(s + 'UpLeg', axes(kn - a, hinge) @ axes(t0, x0).T); put(s + 'Leg', axes(an - kn, hinge) @ axes(l0, x0).T); put(s + 'Foot', X); toes = Y if q.heel > 0 else X; put(s + 'ToeBase', toes); put(s + 'Toe_End', toes)
    assert len(done) == len(P0); return D, P


def turns(b, D):
    """each bone's turn against its rest, seen from its parent (F, B, 3, 3): what Blender's pose bones want (as wear.turns, which Blender can't load)"""
    return np.stack([b.rest_R[k].T @ (D[:, k] if p < 0 else D[:, p].transpose(0, 2, 1) @ D[:, k]) @ b.rest_R[k] for k, p in enumerate(b.parents)], 1)


# ---- walking ----
STEP, STAND = .49, .60                                      # metres a step, one on every beat; the part of two steps a foot stays on the floor
SPEED = STEP / song.BEAT                                    # metres a second, a man at home in the evening


def walk(t, at, facing, stop=None, floor=ROOM, start=None, **k):
    """he goes straight on. t: beats since he was at `at` (x, y); a foot comes down on every beat. stop, start: he comes to rest at this t, or sets off at it"""
    way = np.radians(facing); along, left = np.array((np.sin(way), -np.cos(way))), np.array((np.cos(way), np.sin(way)))
    def gone(u):                                            # steps he has gone; the last one before a stop and the first one after a start take twice as long
        if start is not None: d = u - start; u = start + (0 if d <= 0 else d * d / 4 if d < 2 else d - 1)
        if stop is not None: d = stop - u; u = stop - (0 if d <= 0 else d * d / 4 if d < 2 else d - 1)
        return u
    s = float(gone(t)); feet = {}; lo = -np.inf if start is None else start; hi = np.inf if stop is None else stop
    for name, phase in (('lf', 0), ('rf', 1)):
        c = (s - phase) / 2 + STAND / 2; n = np.floor(c); u = c - n; here = lambda m: float(np.clip(2 * m + phase, lo, hi))          # the step count at which this foot is right under him
        if u < STAND or here(n) == here(n + 1): spot, up = here(n), 0; heel = -16 * (1 - ease(u / .09)) if u < .09 else 40 * ease((u - .36) / (STAND - .36))
        else: v = (u - STAND) / (1 - STAND); spot = here(n) + (here(n + 1) - here(n)) * ease(v); up = .055 * np.sin(np.pi * v); heel = 40 - 56 * ease(v)
        calm = min(1, abs(hi - s), abs(s - lo)); place = np.array(at) + along * (spot * STEP - .015) + left * (.085 if name == 'lf' else -.085); feet[name] = Foot(tuple(place), facing, heel * calm, up * calm)
    calm = min(1, abs(hi - s), abs(s - lo)); beat = np.cos(np.pi * s); mid = np.array(at) + along * s * STEP + left * .018 * beat * calm
    p = Pose((*mid, .026 + calm * (.034 - .012 * np.cos(2 * np.pi * s))), facing, (2.5 * calm, 0), (1.5, 0, 0), (2, 0, 0), Hand(swing=2 - 20 * calm * beat, fold=16 + 8 * calm), Hand(swing=2 + 20 * calm * beat, fold=16 + 8 * calm), feet['lf'], feet['rf'], floor); return replace(p, **k)


# ---- his hands on things ----
# his right hand flat on the pane, fitted to his skin and cuff in these two poses, so that all five fingers and the ball of the hand touch: how deep it lies from the wrist, degrees it leans and rolls, the joints, the thumb
FLAT = dict(leans=(.0422, 8.22, -2.14, (2.67, 3.27, 4.47, 6.96), (.62, -.75, .10)), kneels=(.0484, 10.69, -2.55, (2.44, 2.72, 4.06, 7.26), (.56, -.78, .16)))
def pane(x): h, _, out = moves.panel(int(x > -.929), 0); return float(h[1] + .0008 * out[1])          # the outer face of the showcase's glass at this place, y in the room


def flat(how, x, z, turn=0, off=0., **k):
    """his right hand flat on the pane, its wrist at x, z; turn: degrees the fingers lean to our right; off: metres before it touches"""
    deep, lean, roll, curl, thumb = FLAT[how]; a, t, c = np.radians((lean, roll, turn)); n, u = np.array((np.sin(t), np.cos(a), -np.sin(a))), np.array((0, np.sin(a), np.cos(a)))
    w = lambda v: tuple(float(q) for q in (v[0] * np.cos(c) + v[2] * np.sin(c), v[1], v[2] * np.cos(c) - v[0] * np.sin(c))); return Hand((x, pane(x) - deep - off, z), w(n), w(u), k.pop('elbow', (0, -.35, -1)), curl=curl, spread=7, thumb=thumb)


GRIP = (.0545, -.0905), (31.5, 35.5, 31., 18.), (.156, -.15, .90)          # his right hand round the tumbler: the wrist from its middle (fingers away from us, palm to our left), the joints, the thumb
def held(turn, off=0., open_=0., up=0.):
    """his right hand round the glass of water, from `turn` degrees further round it; off: metres away, open_ 0..1; up: how high he has lifted it"""
    (x, y), curl, thumb = GRIP; c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn)); w = lambda x, y: (x * c - y * s, x * s + y * c); d = np.array(w(x, y)); d = d + np.array(w(.55, -.83)) * off; g = props.GLASS_AT
    return Hand((float(g[0] + d[0]), float(g[1] + d[1]), g[2] + .068 + up), (*w(-1, 0), 0), (*w(0, 1), 0), (.6, -.5, -.8), curl=tuple(q * (1 - .75 * open_) for q in curl), spread=1 + 5 * open_, thumb=tuple(np.array(thumb) * (1 - open_) + np.array((.6, -.5, .45)) * open_))


# ---- from pose to pose ----
def hanging(p, side):
    """this hanging arm said as a place for the wrist, so that it can go somewhere"""
    h = p.lh if side == 'Left' else p.rh
    if h.at is not None: return h
    r = rest(); D, P = solve(p); H, F = (r['i'][side + n] for n in ('Hand', 'ForeArm')); v = lambda q: tuple(room(q).tolist()); return replace(h, at=v(P[H]), palm=v(D[H] @ r[side + 'palm']), tips=v(D[H] @ r[side + 'tips']), elbow=v(P[F] - (P[r['i'][side + 'Arm']] + P[H]) / 2 + D[r['i']['Spine2']] @ np.array((0, 0, -.02))))


def mix(a, b, u):
    """between two of anything: numbers, places, whole poses"""
    if isinstance(a, Pose):
        if u <= 0: return a
        if u >= 1: return b
        a = replace(a, lh=a.lh if b.lh.at is None else hanging(a, 'Left'), rh=a.rh if b.rh.at is None else hanging(a, 'Right')); b = replace(b, lh=b.lh if a.lh.at is None else hanging(b, 'Left'), rh=b.rh if a.rh.at is None else hanging(b, 'Right'))
    if isinstance(a, Hand) and a.at is not None and b.at is not None:          # the hand turns the short way, else its palm could flip on the way
        A, B = (axes(np.array(h.tips, float), np.array(h.palm, float)) for h in (a, b)); rel = B @ A.T; angle = np.degrees(np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1))); T = about((rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]), angle * u) @ A; way = dict(tips=tuple(T[:, 0]), palm=tuple(T[:, 1]))
        return Hand(**{f: way.get(f) or mix(getattr(a, f), getattr(b, f), u) for f in a.__dataclass_fields__})
    if isinstance(a, (Pose, Hand, Foot)): return type(a)(*(mix(getattr(a, f), getattr(b, f), u) for f in a.__dataclass_fields__))
    if isinstance(a, tuple) and isinstance(b, tuple): return tuple(mix(x, y, u) for x, y in zip(a, b))
    return (a if u < .5 else b) if a is None or b is None else a + (b - a) * u


def through(keys, t):
    """keys: [(when, Pose)]; he rests at each of them. A foot that is somewhere else in the next one is lifted over"""
    for (a, p), (b, q) in zip(keys, keys[1:]):
        if t <= b:
            u = float(ease((t - a) / (b - a))); m = mix(p, q, u); arch = np.sin(np.pi * u)
            for f in ('lf', 'rf'):
                far = 0 if getattr(p, f) is None or getattr(q, f) is None else np.hypot(*np.subtract(getattr(p, f).at, getattr(q, f).at)); m = replace(m, **{f: replace(getattr(m, f), up=getattr(m, f).up + .25 * min(far, .2) * arch)}) if far > .01 else m
            return m
    return keys[-1][1]


def alive(p, n, much=1.):
    """he breathes and his weight goes a little from one foot to the other; feet and hands stay where they are"""
    t = n / song.FPS; b, w = np.sin(2 * np.pi * t / 3.6), np.sin(2 * np.pi * t / 5.3 + .7); return replace(p, hips=(p.hips[0] + .004 * much * w, p.hips[1], p.hips[2] + .002 * much * b), chest=(p.chest[0] - .9 * much * b, p.chest[1] - .5 * much * w, p.chest[2]), head=(p.head[0] + .6 * much * b, p.head[1], p.head[2] + 1.2 * much * w))


# ---- what he does ----
P = song.picture_of
def walks_past(n):
    """0:00 past the showcase and on to the door. In k02 only the pane shows him: he stands where his picture in it has to come from"""
    if n < P(2, 3): return walk(song.beat_at(n) - 2.25, (-.94, -.50), 90)          # close by the pane: in the middle between the dolls at picture 38
    return walk(song.beat_at(n) - 7.3, (-1.35, -2.0), 94)          # to the door


FALL, HEAP, DUST = 1500, 1700, 420          # grains in his trickle


def drawn_at(n): t = n / song.FPS; return np.array((-.007 + .003 * np.sin(2.1 * t), -.190 + .002 * np.sin(1.3 * t + 1), .052 + .003 * np.sin(3.1 * t)))          # where the colour runs out of his fingers, on the next petal of his ring


def trickle(n):
    """the colour between his fingers and the ground in this picture -> places (N, 3), z above what lies there, sizes, how much longer than wide, how pale. First the falling grains, a little wider the lower; then the heap they make; then the dust round it. When he is called no more falls, and the heap stays"""
    r = np.random.default_rng(5); t, end = (n - P(5, 3)) / song.FPS, (P(7) - 6 - P(5, 3)) / song.FPS; grown = np.clip(min(t, end) / 2.2, 0, 1) ** (1 / 3); R, H = .0038 + .0042 * grown, .0012 + .0022 * grown; x, y, top = drawn_at(n); round_ = lambda a, q: np.stack((q * np.cos(a), q * np.sin(a)), 1)
    a, u, v = 2 * np.pi * r.random(FALL), (r.random(FALL) + t / .17) % 1, r.normal(size=FALL); fall = np.c_[round_(a, (.0006 + .0026 * u ** 1.5) * abs(v)) + (x, y), top - (top - H) * u ** 1.2]
    a, u = 2 * np.pi * r.random(HEAP), np.sqrt(r.random(HEAP)) * (1 + .9 * (r.random(HEAP) > .86) * r.random(HEAP)); heap = np.c_[round_(a, R * u) + (-.007, -.190), H * np.clip(1 - u, 0, 1) + .0001]
    a, u, v = 2 * np.pi * r.random(DUST) + .5 * t, r.random(DUST), r.random(DUST); dust = np.c_[round_(a, .003 + .010 * u) + (-.007, -.190), .0004 + .009 * v ** 2 * (1 - .6 * u) * (1 + .25 * np.sin(5 * t + 9 * u))]
    k = FALL, HEAP, DUST; size = np.repeat((.00021, .00027, .00009), k) * r.uniform(.6, 1.4, sum(k)); late = (fall[:, 2] - H) / (top - H); size[:FALL] *= t - .17 * (1 - late) ** (1 / 1.2) <= end; size[-DUST:] *= np.clip(1 - 2 * (t - end), 0, 1)
    return np.r_[fall, heap, dust], size, np.repeat((2.5, 1, 1), k), np.repeat((.15, 0, .35), k)


def starts_rangoli(n):
    """0:06 on his knees on the doorstep, drawing; he is called and gets up"""
    if n < P(5, 3): c, face, floor = np.array((-.02, -2.18)), 0, ROOM          # seen from the showcase: at the open house door, his back to us
    else: c, face, floor = np.array((.30, -.56)), 215, 0
    a = np.radians(face); on, left = np.array((np.sin(a), -np.cos(a))), np.array((np.cos(a), np.sin(a))); at = lambda f, l: tuple((c + on * f + left * l).tolist())
    low = dict(lf=Foot(at(-.24, .10), None, 62), rf=Foot(at(-.24, -.10), None, 62)); b = song.beat_at(n, 5)
    goal = drawn_at(n) if floor == 0 else np.array((*at(.40, -.10), floor + .24)) + (.02 * np.sin(2.1 * n / song.FPS), 0, 0)
    draw = Hand((*(goal[:2] - on * .0595 - left * .0407).tolist(), goal[2] + .1085), (*(on * .35 + left * .25).tolist(), -.9), (*(on * .9).tolist(), -.5), (*(-left * .9 - on * .2).tolist(), .1), curl=(41, 43, 46, 48), thumb=(.73, .11, .61)); prop = Hand((*at(.18, .20), floor + .30), (*(-left * .2).tolist(), -1), (*on.tolist(), -.2), (*(left - on * .3).tolist(), -.1), curl=(14, 16, 18, 20))
    knees = Pose((*c.tolist(), .47), face, (54, 0), (34, 0, -4), (4, 0, 0), prop, draw, floor=floor, **low)
    if floor: return alive(knees.but(hips=(*c.tolist(), .42), tilt=(30, 0), chest=(17, 0, -4), head=(10, 0, -8), lh=Hand(swing=24, fold=28)), n, 1.5)          # from behind: the head stays in sight over his shoulders
    if n < P(7): return alive(knees, n, 1.5)
    up = knees.but(chest=(14, 0, 0), head=(-14, 0, 32), rh=replace(draw, at=(*at(.25, -.26), floor + .34), tips=(*on.tolist(), -.2), curl=(14, 17, 20, 22)))          # somebody calls
    lunge = Pose((*at(.02, 0), .34), face, (24, 0), (8, 0, 0), (-6, 0, 30), Hand(swing=24, fold=30), Hand(swing=10, fold=30), Foot(at(.22, .10)), Foot(at(-.24, -.10), None, 58), floor)
    high = Pose((*at(.10, 0), .0), face, (2, 0), (0, 0, 0), (2, 0, 40), Hand(), Hand(), Foot(at(.12, .09)), Foot(at(.10, -.09)), floor); return alive(through([(8, knees), (8.9, up), (9.9, lunge), (11.4, high)], b), n)


REACH, SHUT, LIFT = 6.0, 7.25, 7.5                             # beats of the needle dance (bar 37): the hand comes, is round the glass, lifts it
def drinks(n):
    b = song.beat_at(n, 37); come, shut, up = ease((b - REACH + .6) / 1.5), ease((b - 6.8) / (SHUT - 6.8)), lifted(n)
    return alive(Pose((.545, -.615, .03), 212, (23, 0), (14, 0, 6), (6, 0, -8), Hand(swing=4), held(24, .34 * (1 - come), 1 - shut, up)), n)


def lifted(n): return .05 * float(ease((song.beat_at(n, 37) - LIFT) / 1.2))
def glass(n):
    """where the tumbler is, or None while he has it: he drinks with his back to them, and puts it back when they are gone"""
    b = song.beat_at(n, 37); return None if n >= P(39) and b < 14 else (props.GLASS_AT[0], props.GLASS_AT[1], props.GLASS_AT[2] + (lifted(n) if b < 10 else 0))


def stops(n): return walk(song.beat_at(n, 40) - 20.7, (.62, -.56), -90, stop=0)          # along the table, and there he stands


def leans(n):
    """1:36 one palm on the pane, where hers will be, and he looks the other way"""
    p = Pose((-.925, -.50, .035), 270, (3, -8), (0, -6, 5), (2, 2, 46), Hand(swing=5), flat('leans', -.990, .503, -8, elbow=(.25, -1, -.45)), Foot((-1.0, -.57), 282), Foot((-.90, -.36))); b = song.beat_at(n, 48)          # the right hand: its thumb is on the far side of the seam between the doors, the right one stands 12 mm nearer to him
    if b < 2.6: far = p.but(hips=(-.89, -.55, .02), tilt=(2, 0), chest=(0, 0, 0), rh=replace(flat('leans', -.97, .43, -8, .13), curl=(13, 15, 17, 19))); p = mix(far, p, float(ease((b - .2) / 2.2)))
    return alive(p, n)


def shadow(n):
    """2:18 he comes to the open house door behind them, and goes: his shadow falls over the floor and leaves it"""
    b = song.beat_at(n, 60); return walk(b - 35.5, (-.03, 1.02), -90, stop=0, floor=.031) if b < 37 else walk(b - 38., (-.03, 1.02), 90, start=0, floor=.031)


def stands(n): return alive(Pose((.17, .70, .0), 0, (2, 0), (4, 0, 0), (24, 0, 6), Hand(swing=2), Hand(swing=4), Foot((.255, .655), 4), Foot((.085, .665), -4), .031), n)


def kneels(n):
    """3:26 he goes down before the glass until his eyes are where theirs are. His knees don't reach the floor: the shelf is higher than a kneeling man"""
    u = float(ease((song.beat_at(n, 103) - 1.4) / 1.5)); hand = flat('kneels', -.785, .478, 5, elbow=(.7, -.3, -1))
    low = Pose((-.945, -.36, .175), 180, (20, 0), (8, 0, 0), (-28, -5, 4), Hand(swing=16, fold=30), hand, Foot((-1.05, -.20), 172), Foot((-.83, -.46), 190, 24)); return alive(mix(low.but(hips=(-.945, -.40, .09), tilt=(26, 0), chest=(12, 0, 0), head=(-16, -3, 2), rh=replace(hand, at=(-.785, hand.at[1] - .05, .44))), low, u), n, .6)


TRACKS = dict(walks_past=walks_past, starts_rangoli=starts_rangoli, drinks=drinks, stops=stops, leans=leans, shadow=shadow, stands=stands, kneels=kneels)
MIRRORED = 'k02',                                            # shots in which only the panes see him


def body_is_right(): return hashlib.sha256(BODY.read_bytes()).hexdigest().startswith(MARK)


def track(name, picture):
    """how he stands in this picture, a Pose; a pure function of the two"""
    return TRACKS[name](picture)


# ---- what he can see ----
SEES = dict(needle=(6, 8), mirror=(22, 26.2), doorstep=(35.7, 39.3), morning=(10, 12))          # beats of these dances: his hand beside them; from the mirror's edge, until he looks up at the fireworks; from the door; on his knees


def he_sees(dance, picture):
    if dance not in SEES: return False
    import importlib
    b = song.beat_at(picture, importlib.import_module(dance).BAR); return SEES[dance][0] <= b < SEES[dance][1]


def rows(dance, first, F):
    """which row of a dance (F rows, the first one is picture `first`) the dolls show: always the first one in which he saw them, as long as he does"""
    k = np.arange(F)
    for i in range(1, F):
        if he_sees(dance, first + i) and he_sees(dance, first + i - 1): k[i] = k[i - 1]
    return k


def stone(C, who, m):
    """her motion file, but still like stone while he can see her: joints, cloth and plait. Only what carries her (the glass of the mirror) goes on"""
    first, F = int(m['first']), len(m['P']); k = rows(C.NAME, first, F); m = dict(m); live = m['P']
    for q in ('turns', 'root', 'R', 'P', 'braid', 'saree_end'):
        if q in m: m[q] = m[q][k]
    way = np.array([(*q, 0, 0)[:6] for q in getattr(C, 'PATH', {}).get(who, [(0,) * 4])], float)
    for i in np.nonzero(k != np.arange(F))[0]:
        a, b = (song.beat_at(first + j, C.BAR) for j in (k[i], i)); on = [[np.interp(t, way[:, 0], v) for v in way.T[1:]] for t in (a, b, *(t for t in way[:, 0] if a < t < b))]
        if np.ptp(on, axis=0).max() < 1e-6: continue
        p, q = m['P'][i], live[i]; c, d = p.mean(0), q.mean(0); u, v = p - c, q - d; t = np.degrees(np.arctan2((u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2]).sum(), (u[:, 0] * v[:, 0] + u[:, 2] * v[:, 2]).sum())); Y = ry(t); go = lambda z: (z - c) @ Y.T + (d[0], c[1], d[2])          # how the floor has carried her since
        m['P'][i], m['R'][i], m['root'][i] = go(p), Y @ m['R'][i], go(m['root'][i]); j = [str(n) for n in m['names']].index('Hips'); m['turns'][i, j] = m['turns'][i, j] @ (m['R'][k[i], j].T @ m['R'][i, j])
        for z in ('braid', 'saree_end'):
            if z in m: m[z][i] = go(m[z][i])
    return m


# ---- in Blender ----
# lamps of his own, burning only while he does this: (kind, place, power, colour, size, towards, only on him?)
WARM, BLUE, SUN = (1, .62, .32), (.34, .48, 1), (1, .66, .34)
LAMPS = dict(walks_past=[('AREA', (-.35, .12, 1.45), 7, WARM, .3, (-.9, -.5, .5), True), ('AREA', (.35, -2.0, 1.45), 60, WARM, .3, (-.9, -.5, .6), True), ('AREA', (-2.3, -1.7, 1.45), 45, (1, .72, .42), .3, (-.9, -.5, .6), True),          # his face, and an edge of light down either side of the white kurta
                         ('POINT', (.75, -2.3, .95), 16, WARM, .12, None, False), ('POINT', (-1.9, -2.3, 1.2), 7, WARM, .15, None, False),          # the evening room: a lamp by the door, and the string of lights
                         ('AREA', (-.94, .245, .78), .10, (1, .74, .46), .05, (-.94, .36, .60), False)],          # over the dolls, from the pane: an edge on hair and shoulders
             mirrored=[('AREA', (-.7, .9, 1.3), 380, WARM, .4, (-.8, -1.5, .1), True), ('AREA', (-1.9, -1.0, .9), 110, BLUE, .4, (-.8, -1.6, .1), True)],
             starts_rangoli=[('AREA', (.75, -1.6, .55), 14, WARM, .35, (0, -2.3, -.4), True)],
             draws=[('AREA', (-.42, -.62, .48), 1.6, WARM, .16, (0, -.2, .08), True), ('AREA', (-.9, -1.3, .9), 8, WARM, .4, (.3, -.5, .4), True)],
             drinks=[('AREA', (-.35, -.75, .75), 2.2, WARM, .2, (.2, -.25, .15), True)],
             stops=[('AREA', (.1, .30, .55), 3, WARM, .25, (.6, -.55, .1), True), ('AREA', (1.3, -1.4, 1.2), 9, BLUE, .5, (.6, -.55, .1), True)],
             leans=[('AREA', (-.55, -.10, .95), 1.6, WARM, .15, (-1.0, .1, .55), True), ('AREA', (-1.7, -1.3, 1.2), 9, BLUE, .5, (-1.1, -.3, .5), True)],
             shadow=[('AREA', (-.20, 2.5, 3.1), 23, (1, .68, .36), .045, (.09, -.04, 0), False)],
             stands=[],
             kneels=[('AREA', (-.35, -.05, 1.0), 3.0, SUN, .25, (-.94, -.15, .6), True), ('AREA', (-1.12, .14, .80), .55, (1, .84, .68), .30, (-.94, -.12, .60), True), ('AREA', (-1.6, -.9, 1.1), 7, SUN, .25, (-.94, -.3, .6), True)])


class Him:
    """his body, set anew for every picture; it is hidden in shots he isn't in"""
    def __init__(s):
        import bpy, woman
        from mathutils import Matrix
        s.b, s.woman = man(), woman; before = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=str(BODY)); new = [o for o in bpy.data.objects if o not in before]; s.rig = next(o for o in new if o.type == 'ARMATURE'); s.parts = []
        for o in new:
            if o.type != 'MESH': continue
            if o.parent is None: bpy.data.objects.remove(o); continue          # the little ball Blender draws bones with
            s.parts.append(o)
            for m in o.modifiers:
                if m.type == 'ARMATURE': m.use_deform_preserve_volume = True
        root = bpy.data.objects.new('him', None); bpy.context.scene.collection.objects.link(root); root.scale = (1 / arm.SMALL,) * 3; s.root = root; s.names = {x.name.split(':')[-1]: x.name for x in s.rig.pose.bones}          # woman.bones makes a doll of everybody; this makes him a man again
        for x in s.rig.pose.bones: x.rotation_mode = 'QUATERNION'
        s.file = types.SimpleNamespace(matrix_world=s.rig.matrix_world.copy(), data=s.rig.data); place, _, _ = woman.bones(s.b, s.file, np.tile(np.eye(3), (1, len(s.b.names), 1, 1)), s.b.rest_P[:1]); s.rig.parent = root; s.rig.matrix_basis = Matrix(place.tolist()); s.surfaces(); s.lamps, s.grains = {}, (); s.areas = [o for o in bpy.context.scene.objects if o.type == 'LIGHT' and o.visible_transmission]; s.boxes = [o for o in bpy.context.scene.objects if o.type == 'LIGHT' and o.data.type == 'AREA' and o.visible_glossy]

    def surfaces(s):
        for m in {m for o in s.parts for m in o.data.materials}:
            i = next(x for x in m.node_tree.nodes if x.type == 'BSDF_PRINCIPLED').inputs; i['Subsurface Weight'].default_value = .12; i['Subsurface Radius'].default_value = (.011, .0046, .0023); i['Subsurface Scale'].default_value = 1; i['Specular IOR Level'].default_value = .3

    def pour(s, picture, shot):
        """the colour that runs out between his fingers while he draws"""
        import bpy, room as place
        on = shot.get('him') == 'starts_rangoli' and shot['floor'] == 'doorstep'
        if on and not s.grains:
            one = next(o for o in place.model('powder').objects if o.name.startswith('grain')); o, shape = place.Strewn.heap(None, one); bpy.context.scene.collection.objects.link(o); s.grains = o, shape; t = o.data.materials[0].node_tree; i = next(x for x in t.nodes if x.type == 'BSDF_PRINCIPLED').inputs; t.links.new(next(x for x in t.nodes if x.type == 'ATTRIBUTE').outputs['Color'], i['Emission Color']); i['Emission Strength'].default_value = .3
        if not s.grains: return
        o, shape = s.grains; o.hide_render = not on
        if not on: return
        at, size, long, pale = trickle(picture); N = place.powder.MOST; at[:, 2] += np.maximum(place.powder.height(place.POWDER[0].skin, at[:, 0], at[:, 1]), 0) * (at[:, 2] < .02)
        co = np.zeros((N, len(shape), 3), 'f4'); co[..., 2] = -.05; co[:len(at)] = at[:, None] + size[:, None, None] * shape * np.stack((long * 0 + 1, long * 0 + 1, long), 1)[:, None]
        hue = np.ones((N, len(shape), 4), 'f4'); hue[:len(at), :, :3] = (np.array(place.rangoli.COLOURS[place.rangoli.PINK][:3]) * (1 - pale[:, None]) + pale[:, None])[:, None]
        o.data.vertices.foreach_set('co', co.ravel()); o.data.attributes['colour'].data.foreach_set('color', hue.ravel()); o.data.update()

    def light(s, what):
        """the lamps that belong to what he does, and no others of his"""
        import bpy, room as place
        if what and what not in s.lamps:
            only = bpy.data.collections.new('him'); [only.objects.link(o) for o in s.parts]; s.lamps[what] = []
            for kind, at, power, color, size, to, his in LAMPS[what]:
                l = place.lamp(kind, at, power, color, size, to); s.lamps[what].append(l); l.visible_glossy = l.visible_transmission = False
                if what == 'shadow': l.data.spread = np.radians(28)          # a shaft across the rangoli, cut by his body as he reaches the door
                if his: l.light_linking.receiver_collection = only
        for k, q in s.lamps.items():
            for l in q: l.hide_render = k != what

    def show(s, picture, shot):
        """as he is in this picture, with the one before and the one after for the blur; hidden in a shot without him. After room.flicker()"""
        import bpy, room as place
        name = shot.get('him'); only_mirrored = shot['id'] in MIRRORED; s.light('mirrored' if only_mirrored else 'draws' if name == 'starts_rangoli' and shot['floor'] == 'doorstep' else name); s.pour(picture, shot)
        for o in s.parts: o.hide_render = name is None; o.visible_camera = o.visible_diffuse = o.visible_transmission = o.visible_shadow = not only_mirrored
        for o in s.areas: o.visible_transmission = name is None          # through the pane the camera would see the room's lamps themselves, white squares
        for o in s.boxes: o.visible_glossy = shot['id'] != 'k01'          # their white squares would hang mirrored among the lights
        if name is None: return
        D, P = map(np.array, zip(*(solve(track(name, n)) for n in (picture - 1, picture, picture + 1)))); _, T, hips = s.woman.bones(s.b, s.file, turns(s.b, D), P[:, s.b.names.index('Hips')]); bone = 'pose.bones["{}"].{}'.format
        place.keys(s.rig, picture - 1, {**{bone(s.names[n], 'rotation_quaternion'): place.quaternions(T[:, k]) for k, n in enumerate(s.b.names)}, bone(s.names['Hips'], 'location'): hips})


def things(picture):
    """what he moves: the glass of water. For every shot of its dance, with him or without"""
    import bpy
    for o in bpy.context.scene.objects:
        if o.instance_type == 'COLLECTION' and o.instance_collection and o.instance_collection.name == 'glass': g = glass(picture); o.hide_render = g is None; o.location = g or o.location
