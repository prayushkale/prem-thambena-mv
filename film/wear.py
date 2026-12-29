"""Puts a dance onto her own skeleton. Every bone points where the dance tool's bone points. Then her feet go to the same spots on the record,
hands near the body keep their place at her own body, and a palm that lies on something is moved until it touches her skin.
wear.py MODULE WHO BODY FIRST LAST   (film pictures) -> media/motion/MODULE_WHO.npz, 24 pictures a second"""
import importlib, pathlib, sys
from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter, minimum_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
HERE = pathlib.Path(__file__).resolve().parent; MEDIA = HERE.parent / 'media'; sys.path[:0] = [str(HERE), str(HERE / 'dance')]
import arm, floors, body as bodies
from pose import I, OFF, SOLE, ry
SIDES = (('Left', 1), ('Right', -1))
MAP = dict(Hips='Hips', Spine='Spine1', Spine1='Spine2', Spine2='Chest', Neck='Neck1', Head='Head')            # Tripo's bone -> the dance tool's
for _s, _ in SIDES: MAP.update({_s + a: _s + b for a, b in dict(Shoulder='Shoulder', Arm='Arm', ForeArm='ForeArm', Hand='Hand', UpLeg='Leg', Leg='Shin', Foot='Foot', ToeBase='ToeBase').items()})
TRUNK = ('Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'Head')
CARRIES = dict(chest='Spine2', hip='Hips', ear='Head')                              # what a palm can lie on, and the bone that carries it
SKIN_OF = dict(chest=('Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'LeftShoulder', 'RightShoulder'), hip=('Hips', 'Spine', 'Spine1', 'LeftUpLeg', 'RightUpLeg'), ear=('Head', 'Neck'))
TOUCH = .003                                                                        # a palm lies this far above the skin, metres at human size

# ---- hands: how far each joint is bent, degrees; fan: towards the thumb; the thumb's three parts as (along the hand, towards the thumb's side, out of the palm)
SHAPES = dict(
    soft=(dict(Index=(8, 14, 8), Middle=(13, 18, 10), Ring=(17, 21, 12), Pinky=(20, 22, 12)), (5, 0, -4, -9), ((.62, .70, .35), (.80, .52, .30), (.90, .35, .25))),
    flat=(dict(Index=(0, 2, 1), Middle=(1, 2, 1), Ring=(1, 2, 1), Pinky=(1, 2, 1)), (1, 0, -1, -3), ((.72, .62, .30), (.93, .30, .20), (.98, .10, .15))),
    cup=(dict(Index=(24, 26, 16), Middle=(27, 28, 18), Ring=(29, 30, 18), Pinky=(30, 30, 18)), (3, 0, -3, -7), ((.55, .65, .52), (.72, .40, .56), (.80, .18, .57))),
    point=(dict(Index=(-2, 2, 1), Middle=(76, 92, 50), Ring=(80, 94, 50), Pinky=(80, 90, 50)), (0, 0, 0, 0), ((.60, .48, .64), (.72, -.10, .68), (.55, -.60, .58))),
    closed=(dict(Index=(72, 92, 52), Middle=(78, 94, 52), Ring=(80, 94, 52), Pinky=(80, 90, 52)), (0, 0, 0, 0), ((.62, .45, .64), (.62, -.25, .74), (.38, -.76, .52))),
    flower=(dict(Index=(-9, 3, 2), Middle=(2, 8, 5), Ring=(18, 14, 8), Pinky=(34, 16, 8)), (17, 3, -11, -27), ((.45, .86, .24), (.52, .84, .14), (.56, .83, .05))))


def norm(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
def times(R, v): return np.einsum('...ij,...j->...i', R, v)
def smooth(u): u = np.clip(u, 0, 1); return u * u * (3 - 2 * u)


def turn(a, b):
    """the smallest turn that takes direction a to direction b"""
    a, b = np.broadcast_arrays(norm(a), norm(b)); c = np.cross(a, b); z = np.zeros(c.shape[:-1]); K = np.stack([np.stack([z, -c[..., 2], c[..., 1]], -1), np.stack([c[..., 2], z, -c[..., 0]], -1), np.stack([-c[..., 1], c[..., 0], z], -1)], -2)
    return np.eye(3) + K + K @ K / (1 + (a * b).sum(-1) + 1e-9)[..., None, None]


def frame(x, y): x = norm(x); y = norm(y - x * (x @ y)); return np.stack([x, y, np.cross(x, y)], 1)


def fit(b):
    """-> per bone the turn A with which hers = the dance tool's @ A, and the hands' directions at rest: along, out of the palm, towards the thumb"""
    at, r = dict(zip(b.names, b.rest_P)), dict(zip(b.names, b.rest_R)); A = {n: r[n] for n in TRUNK}; hands = {}; front = np.array([0, 0, 1.])
    for s, g in SIDES:
        u, f, h = (norm(at[s + q] - at[s + p]) for p, q in (('Arm', 'ForeArm'), ('ForeArm', 'Hand'), ('Hand', 'HandMiddle1'))); n = g * np.cross(h, at[s + 'HandIndex1'] - at[s + 'HandPinky1']); n = norm(n - h * (h @ n)); hands[s] = (h, n, g * np.cross(n, h))
        hinge = lambda d: np.stack([g * d, np.cross(norm(front - d * (d @ front)), g * d), norm(front - d * (d @ front))], 1); palm = norm(-n + f * (f @ n))
        A[s + 'Shoulder'] = r[s + 'Shoulder']; A[s + 'Arm'] = hinge(u).T @ r[s + 'Arm']; A[s + 'ForeArm'] = frame(g * f, norm(hinge(f)[:, 1] + palm)).T @ r[s + 'ForeArm']; A[s + 'Hand'] = frame(g * h, -n).T @ r[s + 'Hand']
        for ours, below, tools in (('UpLeg', 'Leg', 'Shin'), ('Leg', 'Foot', 'Foot')): A[s + ours] = turn(at[s + below] - at[s + ours], OFF[I[s + tools]]) @ r[s + ours]
        t = at[s + 'ToeBase'] - at[s + 'Foot']; yaw = ry(-np.degrees(np.arctan2(t[0], t[2]))); A[s + 'Foot'], A[s + 'ToeBase'] = yaw @ r[s + 'Foot'], yaw @ r[s + 'ToeBase']
    return A, hands


@dataclass
class Worn:
    """her bones in every picture: turns R (F, B, 3, 3), places P (F, B, 3)"""
    body: object; R: np.ndarray; P: np.ndarray; hands: dict
    def __post_init__(s): b = s.body; s.i = {n: k for k, n in enumerate(b.names)}; s.off = np.array([b.rest_P[k] if p < 0 else b.rest_R[p].T @ (b.rest_P[k] - b.rest_P[p]) for k, p in enumerate(b.parents)])
    def lay(s):                                             # places follow from the turns, from the hips outwards
        for k, p in enumerate(s.body.parents):
            if p >= 0: s.P[:, k] = s.P[:, p] + times(s.R[:, p], s.off[k])
    def at(s, n): return s.P[:, s.i[n]]
    def of(s, side): return s.R[:, s.i[side + 'Hand']] @ s.body.rest_R[s.i[side + 'Hand']].T        # the hand's turn since rest
    def palm(s, side): return times(s.of(side), s.hands[side][1])                                   # where the palm looks
    def middle(s, side): return s.at(side + 'Hand') + times(s.of(side), s.reach(side) * s.hands[side][0])      # the middle of the palm
    def reach(s, side): return .45 * np.linalg.norm(s.body.rest_P[s.i[side + 'HandMiddle4']] - s.body.rest_P[s.i[side + 'Hand']])
    def ear(s, side):                                       # the point of her head that stands out most to the side, at ear height
        b, k = s.body, s.i['Head']; q = b.points[share(b, ['Head']) > .8]; q = q[(q[:, 0] * (1 if side == 'Left' else -1) > 0) & (abs(q[:, 1] - b.rest_P[k][1] - .07) < .06)]; e = q[abs(q[:, 0]) > .92 * abs(q[:, 0]).max()].mean(0); return s.P[:, k] + times(s.R[:, k], b.rest_R[k].T @ (e - b.rest_P[k]))
    def limb(s, a, m, e, goal, forward=0.):
        """the ankle or wrist goes to its goal; the middle joint turns along with the limb, so it never flips to the other side"""
        a, m, e = s.i[a], s.i[m], s.i[e]; l1, l2 = np.linalg.norm(s.off[m]), np.linalg.norm(s.off[e]); A, M, E = s.P[:, a], s.P[:, m], s.P[:, e]; d = goal - A; n = np.linalg.norm(d, axis=1, keepdims=True); reach = np.minimum(n, (l1 + l2) * .9985); u = d / np.maximum(n, 1e-9)
        c = np.clip((l1 ** 2 + reach ** 2 - l2 ** 2) / (2 * l1 * reach), -1, 1); was = norm(E - A); q = M - A; q = norm(q - was * (q * was).sum(1, keepdims=True) + forward); q = times(turn(was, u), q); q = norm(q - u * (q * u).sum(1, keepdims=True)); mid = A + u * l1 * c + q * l1 * np.sqrt(1 - c * c); end = A + u * reach
        s.R[:, a] = turn(M - A, mid - A) @ s.R[:, a]; s.R[:, m] = turn(E - M, end - mid) @ s.R[:, m]; s.lay()


def wear(b, R, P, holds=(), shapes=None, beat=None, who=None, M=None, skin=True):
    """R (F, 30, 3, 3), P (F, 30, 3): the dance on the tool's skeleton, already turned towards the other dancer. holds: which palm lies on what, from holds(). shapes: {side: [(picture, hand shape)]}.
    With beat, who and the needle arm's height map her feet also keep clear of the arm. skin=False: only the skeleton counts"""
    A, hands = fit(b); F = len(R); w = Worn(b, np.empty((F, len(b.names), 3, 3)), np.zeros((F, len(b.names), 3)), hands); i, at = w.i, dict(zip(b.names, b.rest_P))
    for k, n in enumerate(b.names): w.R[:, k] = R[:, I[MAP[n]]] @ A[n] if n in MAP else w.R[:, b.parents[k]] @ b.rest_R[b.parents[k]].T @ b.rest_R[k]
    small = legs_against_the_tool(b); v = P[:, I['Head']] - P[:, I['Neck1']]; w.R[:, i['Neck']] = turn(times(R[:, I['Neck1']], OFF[I['Neck2']] + OFF[I['Head']]), v) @ w.R[:, i['Neck']]
    rise = P[:, 0, 1] - SOLE
    w.P[:, i['Hips']] = np.stack([P[:, 0, 0] * small, at['Hips'][1] + np.where(rise > 0, rise, rise * small), P[:, 0, 2] * small], 1); fingers(w, shapes or {}); w.lay(); legs(w, P); arms(w, P)
    if holds: touch(w, holds)
    if skin: keep_out(w, holds)
    if holds: settle(w, holds)
    if M is not None: step_over(w, beat, who, M)
    return w


def legs_against_the_tool(b):
    """how long her legs are next to the dance tool's. The whole pattern on the floor grows or shrinks with them, so planted feet stay planted and no step gets too wide"""
    at = dict(zip(b.names, b.rest_P)); return (np.linalg.norm(at['LeftLeg'] - at['LeftUpLeg']) + np.linalg.norm(at['LeftFoot'] - at['LeftLeg'])) / (np.linalg.norm(OFF[I['LeftShin']]) + np.linalg.norm(OFF[I['LeftFoot']]))


def ankles(w, P):
    """where her ankles have to be: the balls of her feet stand where the dance tool's stand"""
    small = legs_against_the_tool(w.body); return {s: P[:, I[s + 'ToeBase']] * [small, 1, small] + [0, w.body.rest_P[w.i[s + 'ToeBase'], 1] - .024, 0] - times(w.R[:, w.i[s + 'Foot']], w.off[w.i[s + 'ToeBase']]) for s, _ in SIDES}


def legs(w, P):
    goal = ankles(w, P); down = np.zeros(len(P))
    for s, _ in SIDES:                                      # a planted foot she can't reach: the hips come down
        k, m, e = (w.i[s + n] for n in ('UpLeg', 'Leg', 'Foot')); reach = (np.linalg.norm(w.off[m]) + np.linalg.norm(w.off[e])) * .997; d = w.P[:, k] - goal[s]; flat = np.minimum(np.hypot(d[:, 0], d[:, 2]), reach * .98); down = np.maximum(down, np.where(P[:, I[s + 'ToeBase'], 1] < .05, d[:, 1] - np.sqrt(reach ** 2 - flat ** 2), 0))
    if down.max() > 0: w.P[:, w.i['Hips'], 1] -= np.maximum(gaussian_filter1d(maximum_filter1d(down, 5), 1.5), down); w.lay()
    for s, _ in SIDES: w.limb(s + 'UpLeg', s + 'Leg', s + 'Foot', goal[s], w.R[:, w.i[s + 'Foot']] @ w.body.rest_R[w.i[s + 'Foot']].T @ np.array([0, 0, 1e-3]))


def nearest(line, p):
    """line (F, K, 3), p (F, 3) -> which stretch of the line is nearest, how far along it, and the point there"""
    a, d = line[:, :-1], np.diff(line, axis=1); u = np.clip(((p[:, None] - a) * d).sum(2) / (d ** 2).sum(2), 0, 1); q = a + d * u[..., None]; k = np.linalg.norm(q - p[:, None], axis=2).argmin(1); f = np.arange(len(p)); return k, u[f, k], q[f, k]


def arms(w, P, near=.20, far=.40):
    """far from the body her arms point like the dance tool's; close to it her palm keeps its place next to her own trunk or head"""
    top = lambda head, turn_: head + times(turn_, np.array([0, .12, 0])); tool = np.stack([P[:, I[MAP[n]]] for n in TRUNK], 1); R = w.R; hers = np.stack([w.at(n) for n in TRUNK], 1); nod = R[:, w.i['Head']] @ w.body.rest_R[w.i['Head']].T
    tool, hers = np.concatenate([tool, top(tool[:, -1], nod)[:, None]], 1), np.concatenate([hers, top(hers[:, -1], nod)[:, None]], 1); f = np.arange(len(P))
    for s, _ in SIDES:
        wrist, end = P[:, I[s + 'Hand']], P[:, I[s + 'HandMiddleEnd']]; p = wrist + .45 * (end - wrist); k, u, q = nearest(tool, p); spot = hers[f, k] + (hers[f, k + 1] - hers[f, k]) * u[:, None] + p - q - (w.middle(s) - w.at(s + 'Hand')); c = smooth((far - np.linalg.norm(p - q, axis=1)) / (far - near))[:, None]; w.limb(s + 'Arm', s + 'ForeArm', s + 'Hand', w.at(s + 'Hand') * (1 - c) + spot * c)


def holds(keys):
    """keys: [(time, Pose)] -> [(side, what the palm lies on, metres above it, [times])]: one entry as long as the same palm stays there"""
    out, going = [], {}
    for t, p in keys:
        for s, h in (('Left', p.lh), ('Right', p.rh)):
            if h.on and going.get(s, (0, 0))[1:3] == (h.on, h.lift): going[s][3].append(t)
            elif h.on: going[s] = (s, h.on, h.lift, [t]); out.append(going[s])
            else: going.pop(s, None)
    return out


def share(b, names): return (b.weights * np.isin(b.joints, [k for k, n in enumerate(b.names) if n in names])).sum(1)


def normals(b):
    if not hasattr(b, 'normal'): f = b.points[b.faces]; c = np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]); n = np.zeros_like(b.points); [np.add.at(n, b.faces[:, k], c) for k in range(3)]; b.normal = norm(n)
    return b.normal


def palm_side(b, s, n): return np.nonzero((share(b, [x for x in b.names if x.startswith(s + 'Hand')]) > .6) & (normals(b) @ n > .35))[0]


def travel(hand, skin, n, cell=.006):
    """how far the points of a hand can go in direction n until the first one meets the skin"""
    a = norm(np.cross(n, [0, 1, 0] if abs(n[1]) < .9 else [1, 0, 0])); a = np.stack([a, np.cross(n, a)], 1); u, v = hand @ a, skin @ a; low = u.min(0) - .02; size = np.ceil((np.ptp(u, axis=0) + .04) / cell).astype(int) + 1; k = np.floor((v - low) / cell).astype(int); ok = np.all((k >= 0) & (k < size), 1); H = np.full(size, 9.)
    np.minimum.at(H, tuple(k[ok].T), skin[ok] @ n); H = minimum_filter(H, 3); return float((H[tuple(np.floor((u - low) / cell).astype(int).T)] - hand @ n).min())


def distance(b, w, f, side, on):
    """how far a palm is from the skin it should lie on, in picture f"""
    n = w.hands[side][1]; one = lambda k: bodies.skin(b, w.R[f:f + 1], w.P[f:f + 1], k)[0]; return travel(one(palm_side(b, side, n)), one(np.nonzero(share(b, SKIN_OF[on]) > .6)[0]), w.palm(side)[f])


def touch(w, held, ramp=4.5):
    """palms go to the skin they lie on, a few pictures early, and stay there as long as the poses say so"""
    b, F = w.body, len(w.R); f = np.arange(F)
    for s, on, lift, times_ in held:
        a, z = times_[0], times_[-1]; which = np.nonzero((f > a - ramp) & (f < z + ramp))[0]
        if not len(which): continue
        h, c, e = w.i[s + 'Hand'], w.i[CARRIES[on]], np.clip(np.round(times_).astype(int), 0, F - 1); weight = smooth(np.minimum(f - a + ramp, z + ramp - f) / ramp); goal = w.P[:, h].copy()
        if len(e) > 1:                                      # between two poses the palm stays where it lies on her, instead of wandering
            frame_ = w.R[:, c] @ b.rest_R[c].T; place = np.einsum('fji,fj->fi', frame_, w.P[:, h] - w.P[:, c]); k = np.clip(np.searchsorted(e, f, 'right') - 1, 0, len(e) - 2); u = smooth((f - e[k]) / np.maximum(e[k + 1] - e[k], 1))[:, None]; stay = w.P[:, c] + times(frame_, place[e[k]] * (1 - u) + place[e[k + 1]] * u)
            goal[e[0]:e[-1] + 1] = stay[e[0]:e[-1] + 1]
        if on != 'chest':                                   # over the ear itself, and at the side of the hip instead of before the belly
            palm = w.middle(s) - w.P[:, h] + goal; ahead = times(w.R[:, w.i['Hips']] @ b.rest_R[w.i['Hips']].T, np.array([0, 0, 1.])); z = ((palm - w.P[:, w.i['Hips']]) * ahead).sum(1, keepdims=True); slide = w.ear(s) - palm if on == 'ear' else ahead * (np.clip(z, -.04, .02) - z); n = w.palm(s); goal += (slide - n * (slide * n).sum(1, keepdims=True)) * weight[:, None]
        w.limb(s + 'Arm', s + 'ForeArm', s + 'Hand', goal)
        far = np.array([distance(b, w, k, s, on) for k in which]); met = abs(far) < .15            # on the way in or out the palm may meet nothing
        if not met.any(): continue
        way = np.interp(f, which[met], far[met]); way = gaussian_filter1d(way, 1.) if len(e) > 1 else way; w.limb(s + 'Arm', s + 'ForeArm', s + 'Hand', w.P[:, h] + w.palm(s) * (weight * (way - TOUCH - lift))[:, None])


class Trunk:
    """the skin of her trunk, head and thighs in some pictures, and how far a hand has to go to get out of it"""
    def __init__(t, w, frames):
        b = w.body; t.w, t.frames = w, frames; k = np.nonzero(share(b, [*TRUNK, 'LeftUpLeg', 'RightUpLeg']) > .75)[0]; k = bodies.thin(b, k, 7000); t.N = normals(b)[k]; t.main = b.joints[k, b.weights[k].argmax(1)]; t.skin = bodies.skin(b, w.R[frames], w.P[frames], k); t.trees = [cKDTree(x) for x in t.skin]; t.D = w.R[frames] @ b.rest_R.transpose(0, 2, 1)
    def hand(t, s):                                         # the points of a hand and the front half of its forearm
        b, i = t.w.body, t.w.i; e, h = i[s + 'ForeArm'], i[s + 'Hand']; u = norm(b.rest_P[h] - b.rest_P[e]); along = (b.points - b.rest_P[e]) @ u / np.linalg.norm(b.rest_P[h] - b.rest_P[e]); k = np.nonzero((share(b, [n for n in b.names if n.startswith(s + 'Hand')]) > .5) | (share(b, [s + 'ForeArm']) > .8) & (along > .45))[0]; return bodies.thin(b, k, 700)
    def push(t, k, free, room):
        """the way out of the skin for these points, where free (one per picture)"""
        w = t.w; p = bodies.skin(w.body, w.R[t.frames], w.P[t.frames], k); push = np.zeros((len(t.frames), 3))
        for f in np.nonzero(free)[0]:
            d, j = t.trees[f].query(p[f], distance_upper_bound=.08); ok = np.isfinite(d)
            if not ok.any(): continue
            n = times(t.D[f, t.main[j[ok]]], t.N[j[ok]]); need = room - ((p[f][ok] - t.skin[f][j[ok]]) * n).sum(1); m = need.argmax()
            if need[m] > 0: push[f] = n[m] * need[m]
        return push


def keep_out(w, held=(), room=.004, rounds=4):
    """hands and forearms never go into her trunk, head or thighs"""
    F = len(w.R); trunk = Trunk(w, np.arange(F))
    for s, _ in SIDES:
        h = w.i[s + 'Hand']; k = trunk.hand(s); free = np.ones(F, bool)
        for side, _, _, t in held:
            if side == s: free &= (np.arange(F) < t[0] - 1.5) | (np.arange(F) > t[-1] + 1.5)
        open_ = gaussian_filter1d(minimum_filter1d(free.astype(float), 3), 1.) if F > 3 else free.astype(float)          # a hand that lies on something is left alone
        for _ in range(rounds):
            push = trunk.push(k, free, room)
            if np.linalg.norm(push, axis=1).max() < .001: break
            size = np.linalg.norm(push, axis=1); size = np.maximum(gaussian_filter1d(maximum_filter1d(size, 9), 2.), 0) * 1.05; way = norm(gaussian_filter1d(push, 3., axis=0)); w.limb(s + 'Arm', s + 'ForeArm', s + 'Hand', w.P[:, h] + way * (size * open_)[:, None])          # the way round starts early and ends late, so nothing twitches


def settle(w, held, band=(-.0115, .021), ramp=5, rounds=10):
    """a hold whose palm still sinks in or hovers in some picture is laid again: between two poses the palm keeps its turn on her as well as its place, and where the arm is too short
    to get out to the skin the hand slides up along it. On the way in and out it only gives way outwards. A hold inside `band` (metres at human size; a little tighter than test_real, whose skin grid differs by .3 mm on the doll once she is turned) is left alone"""
    b, F = w.body, len(w.R)
    for s, on, lift, times_ in held:
        e = np.unique([int(round(t)) for t in times_ if -.5 <= t < F - .5]).astype(int)
        if not len(e): continue
        a, z = e[0], e[-1]; f = np.arange(max(a - ramp, 0), min(z + ramp + 1, F)); on_it = (f >= a) & (f <= z); far = lambda: np.array([distance(b, w, k, s, on) for k in f]) - lift; d = far()
        if band[0] <= d[on_it].min() and d[on_it].max() <= band[1]: continue
        h, c = w.i[s + 'Hand'], w.i[CARRIES[on]]; arm_, fore = w.i[s + 'Arm'], w.i[s + 'ForeArm']; goal = w.P[:, h].copy(); full = (np.linalg.norm(w.off[fore]) + np.linalg.norm(w.off[h])) * .99
        if len(e) > 1:
            g = np.arange(a, z + 1); C = w.R[:, c] @ b.rest_R[c].T; k = np.clip(np.searchsorted(e, g, 'right') - 1, 0, len(e) - 2); u = smooth((g - e[k]) / (e[k + 1] - e[k])); place = np.einsum('fji,fj->fi', C[e], w.P[e, h] - w.P[e, c]); goal[g] = w.P[g, c] + times(C[g], place[k] * (1 - u[:, None]) + place[k + 1] * u[:, None])
            on_her = C[e].transpose(0, 2, 1) @ w.R[e, h]; step = Rotation.from_matrix(on_her[:-1].transpose(0, 2, 1) @ on_her[1:]).as_rotvec(); new = C[g] @ on_her[k] @ Rotation.from_rotvec(step[k] * u[:, None]).as_matrix(); Q = new @ w.R[g, h].transpose(0, 2, 1)
            for j, n in enumerate(b.names):
                if n.startswith(s + 'Hand'): w.R[g, j] = Q @ w.R[g, j]
        trunk = Trunk(w, f); points = trunk.hand(s)
        for _ in range(rounds):
            v = goal - w.P[:, arm_]; n = w.palm(s); out = (v * n).sum(1, keepdims=True) * n; flat = v - out; room = np.sqrt(np.maximum(full ** 2 - (out ** 2).sum(1), 0)); goal[a:z + 1] = (w.P[:, arm_] + out + flat * np.minimum(room / np.maximum(np.linalg.norm(flat, axis=1), 1e-9), 1)[:, None])[a:z + 1]
            w.limb(s + 'Arm', s + 'ForeArm', s + 'Hand', goal); d = far(); met = on_it & (abs(d) < .15); need = np.interp(f, f[met], d[met] - TOUCH) * on_it if met.any() else 0 * d
            away = trunk.push(points, ~on_it, 0.); lies = np.zeros((F, 3)); lies[f] = n[f] * need[:, None] * on_it[:, None] + away
            if max(abs(need[on_it]).max(), np.linalg.norm(away, axis=1).max()) < .004: break
            goal = w.P[:, h] + gaussian_filter1d(lies, .7, axis=0)


def carry(w, by):
    """what carries her (a slide, a swing) takes her whole body along. by (F, 5): what floors.carried() gives. w: anything with P, the places of joints in metres on a person, and R, their turns"""
    way = np.stack([by[:, 0], by[:, 3], -by[:, 1]], 1) / arm.SMALL; a = np.radians(by[:, 4]); c, s, o, i = np.cos(a), np.sin(a), 0 * a, 0 * a + 1; Q = np.stack([c, s, o, -s, c, o, o, o, i], -1).reshape(-1, 3, 3)
    w.P = np.einsum('fab,fjb->fja', Q, w.P) + way[:, None]; w.R = np.einsum('fab,fjbc->fjac', Q, w.R)


def feet_of(b): return {s: np.nonzero(share(b, [s + 'Foot', s + 'ToeBase', s + 'Toe_End', s + 'Leg']) > .9)[0] for s, _ in SIDES}


def step_over(w, beat, who, M, room=.064, rounds=6):
    """the whole skin of her feet and shins stays 5.5 mm above the needle arm, measured on the doll"""
    b = w.body; which = {s: k[b.points[k, 1] < .30][::4] for s, k in feet_of(b).items()}
    for _ in range(rounds):
        need = {}
        for s, _ in SIDES: p = bodies.skin(b, w.R, w.P, which[s]).astype(float); g = np.min([arm.gap(p, beat + e, who, M, facing=0).min(1) for e in (-.05, -.025, 0, .025, .05)], 0); need[s] = np.maximum(room - g, 0)
        if max(n.max() for n in need.values()) < .002: break
        for s, n in need.items():
            if n.max() > 1e-4: up = np.maximum(gaussian_filter1d(n, 1.4) * 1.15, n); w.limb(s + 'UpLeg', s + 'Leg', s + 'Foot', w.at(s + 'Foot') + up[:, None] * [0, 1, 0], np.array([0, 0, .02]))


def fingers(w, shapes):
    b, F = w.body, len(w.R); r = b.rest_R
    for s, _ in SIDES:
        h, n, side = w.hands[s]; keys = sorted(shapes.get(s) or [(0, 'soft')], key=lambda k: k[0]); t = np.array([k for k, _ in keys], float); f = np.arange(F, dtype=float); k = np.clip(np.searchsorted(t, f, 'right') - 1, 0, max(len(t) - 2, 0)); gap = np.maximum(t[np.minimum(k + 1, len(t) - 1)] - t[k], 1e-6); u = smooth(((f - t[k]) / gap - .25) / .65) if len(t) > 1 else np.zeros(F)
        mix = lambda pick: np.array([pick(SHAPES[q]) for _, q in keys], float)[k] * (1 - u.reshape(-1, *[1] * np.ndim(pick(SHAPES['soft'])))) + np.array([pick(SHAPES[q]) for _, q in keys], float)[np.minimum(k + 1, len(t) - 1)] * u.reshape(-1, *[1] * np.ndim(pick(SHAPES['soft']))); E = w.of(s)
        for j, name in enumerate(bodies.FINGERS):
            if name == 'Thumb': to = norm(mix(lambda q: q[2]) @ np.array([h, side, n]))
            else: fan = np.radians(mix(lambda q: q[1][j - 1])); d = h * np.cos(fan)[:, None] + side * np.sin(fan)[:, None]; c = np.radians(np.cumsum(mix(lambda q: q[0][name]), 1)); to = d[:, None] * np.cos(c)[..., None] + n * np.sin(c)[..., None]
            for part in (1, 2, 3): i, nxt = w.i[f'{s}Hand{name}{part}'], w.i[f'{s}Hand{name}{part + 1}']; w.R[:, i] = E @ turn(b.rest_P[nxt] - b.rest_P[i], to[:, part - 1]) @ r[i]
            w.R[:, nxt] = w.R[:, i] @ r[i].T @ r[nxt]


def apart(b, R, one, other):
    """how far two bones are turned against each other, seen from rest: degrees, one per picture. The film bends her skin with "preserve volume": where two bones share skin and get past half a turn (180), it jumps to the other side"""
    D = [R[:, b.names.index(n)] @ b.rest_R[b.names.index(n)].T for n in (one, other)]; return np.degrees(np.arccos(np.clip((np.einsum('fij,fij->f', *D) - 1) / 2, -1, 1)))


def unwind(w, step=10, reach=3, hinge=1., calm=1.):
    """arms held up for long are wound up: shoulder, elbow and wrist each turned nearly half round, so that her sleeves flip inside out and back. Here upper arm and forearm roll about their own length
    until none of the three is near half a turn. No joint moves. In every picture the cheapest pair of rolls is taken, and the cheapest way from picture to picture, at most reach * step degrees each.
    hinge: how much an elbow costs that bends another way than its skin was made for. For dances that say UNWIND = True; grip.py does it last"""
    b, i, F = w.body, w.i, len(w.R); a = np.radians(np.arange(-180, 180, step)); n = len(a); since = lambda k: w.R[:, k] @ b.rest_R[k].T; dear = lambda trace: (np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1))) / 110) ** 6
    moves = sorted(((p, q) for p in range(-reach, reach + 1) for q in range(-reach, reach + 1)), key=lambda m: (abs(m[0]) + abs(m[1]), m)); pay = .05 * np.array([p * p + q * q for p, q in moves])[:, None, None]
    for s, _ in SIDES:
        A, E, H = (i[s + x] for x in ('Arm', 'ForeArm', 'Hand')); u, f = norm(w.P[:, E] - w.P[:, A]), norm(w.P[:, H] - w.P[:, E]); rolled = lambda axis, k: np.stack([Rotation.from_rotvec(axis * t).as_matrix() @ since(k) for t in a]); U, V = rolled(u, A), rolled(f, E)
        shoulder = sum(k * dear(np.einsum('fij,nfij->nf', since(i[x]), U)) for x, k in (('Spine1', .5), ('Spine2', .3), (s + 'Shoulder', .7))) + hinge * (1 - np.cos(a))[:, None] / 2 * (1 - (u * f).sum(1) ** 2)
        cost = (shoulder[:, None] + dear(np.einsum('nfij,mfij->nmf', U, V)) + dear(np.einsum('nfij,fij->nf', V, since(H)))[None]).transpose(2, 0, 1); best, came = cost[0], []
        for k in range(1, F): x = np.stack([np.roll(best, m, (0, 1)) for m in moves]) + pay; came.append(x.argmin(0)); best = x.min(0) + cost[k]
        at = [np.unravel_index(best.argmin(), best.shape)]
        for c in came[::-1]: p, q = at[-1]; m = moves[c[p, q]]; at.append(((p - m[0]) % n, (q - m[1]) % n))
        roll = gaussian_filter1d(np.unwrap(a[np.array(at[::-1])], axis=0), calm, axis=0)
        for k, axis, r in ((A, u, roll[:, 0]), (E, f, roll[:, 1])): w.R[:, k] = Rotation.from_rotvec(axis * r[:, None]).as_matrix() @ w.R[:, k]


def turns(b, R):
    """each bone's turn against its rest, seen from its parent: what Blender's pose bones want"""
    return np.stack([(b.rest_R[k].T @ R[:, k]) if p < 0 else (b.rest_R[p].T @ b.rest_R[k]).T @ R[:, p].transpose(0, 2, 1) @ R[:, k] for k, p in enumerate(b.parents)], 1)


def rebuild(b, T, root):
    R, P = np.empty_like(T), np.zeros((*T.shape[:2], 3))
    for k, p in enumerate(b.parents): R[:, k] = b.rest_R[k] @ T[:, k] if p < 0 else R[:, p] @ b.rest_R[p].T @ b.rest_R[k] @ T[:, k]; P[:, k] = root if p < 0 else P[:, p] + times(R[:, p], b.rest_R[p].T @ (b.rest_P[k] - b.rest_P[p]))
    return R, P


def main(module, who, path, first, last):
    from clean import fk, on_film
    import pose, song
    C = importlib.import_module(module); made = np.load(MEDIA / f'dance/{module}_{who}.npz')
    if 'steps' not in made or str(made['steps']) != pose.steps(C, who): raise SystemExit(f"The steps of {who} in {module} have changed. Run dance/clean.py {module} first.")
    b = bodies.load(path); pictures = range(first, last + 1); L, root = on_film(C, who, pictures); R, P = fk(L, root); beat = np.array([song.beat_at(p, C.BAR) for p in pictures]); when = lambda q: song.picture_of(C.BAR, 1 + q) - first
    keys = [(when(q), p) for q, p in C.WHO[who]]; M = arm.height_map(MEDIA / 'models/turntable.glb') if floors.of(C).arm else None; w = wear(b, R, P, holds([k for k in keys if -30 < k[0] < len(R) + 30]), {s: [(t, getattr(p, h).fingers) for t, p in keys] for s, h in (('Left', 'lh'), ('Right', 'rh'))}, beat, who, M); by = floors.carried(C, who, beat, 1 / song.FPS); legs = legs_against_the_tool(b); want = SimpleNamespace(P=P * legs, R=R); carry(w, by); carry(want, by); return C, b, w, want.P / legs, beat, M


if __name__ == '__main__':
    import pose
    module, who, path, first, last = sys.argv[1:]; C, b, w, P, beat, M = main(module, who, path, int(first), int(last)); (MEDIA / 'motion').mkdir(exist_ok=True); np.savez(MEDIA / f'motion/{module}_{who}.npz', names=np.array(b.names), turns=turns(b, w.R), root=w.P[:, 0], R=w.R, P=w.P, first=int(first), steps=pose.steps(C, who), body=pose.mark(pathlib.Path(path).read_bytes()))
    foot = np.concatenate(list(feet_of(b).values())); g = arm.gap(bodies.skin(b, w.R, w.P, foot).astype(float), beat, who, M, facing=0).min() if floors.of(C).arm else 0; drift = max(np.linalg.norm((w.at(s + 'ToeBase') - P[:, I[s + 'ToeBase']] * legs_against_the_tool(b))[:, [0, 2]], axis=1).max() for s, _ in SIDES)
    print(f'{module} {who}: {len(w.R)} pictures, ' + f'feet at least {g * arm.SMALL * 1000:.1f} mm above the arm, ' * floors.of(C).arm + f'at most {drift * 100:.1f} cm away from where the dance wants them (human size)')
