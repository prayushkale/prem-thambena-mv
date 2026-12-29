"""Chorus 3, 2:38 to 2:57, in the air outside the window. Beats count from beat 1 of bar 78. They are alive now and laugh.
Each hangs by her hands on a long paper tail of the star lantern and swings over the lit lane, two beats each way. Signs are made with the one hand that lets go: dance (2), the whole town (7), love (10 and 13.2), stop (11.2).
First they swing side by side. Then towards each other: their toes meet (18) and push off. They let go at 21.15, fly past each other, Aboli nearer to us, Mogra turning once around herself, and each catches the other one's tail (22.85).
Dhak dhak is kicked into the air (26.5 to 28), one palm of each claps against the other's on the beat (30) and stays there most of a beat, Aboli hangs on one hand, the other on her heart (33), one long swing (34 to 36), and Aboli lets go with both hands (38.4) and flies until the cut (40).
The tail always hangs beside the head, never before the face: on Aboli's left, on Mogra's right. That is the near hand; it holds higher and is the one that stays when the other one makes a sign."""
import math, pathlib, sys
from dataclasses import replace
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
import numpy as np
from chorus1 import BEAT, FPS, HIGH, SKY, WIDE, chest, flick, one, show, two
from pose import I, OFF, Foot, Hand, Pose, flip, rz, solve

NAME, BAR, LEAD, LAST, FLOOR = 'lantern', 78, 0, 41.5, 'lantern'
PIECES = ((0, 15), (13.5, 28.5), (27, 41.5))
PASSES = dict(aboli=(), mogra=()); LANDS = dict(aboli=[], mogra=[])
NEAR = .7                                                   # palm to palm they come closer than two who stand
UNWIND = True                                               # arms held up all through: rolled back so that no shoulder is turned half round, where the skin flips over (wear.unwind)
SNAP = 1.                                                   # no GROOVE: a body that bobs would slide up and down the paper


def frame_of(beat): return round((LEAD + beat) * BEAT * FPS)


# ---- the swing. A tail is called after the one who hangs on it first; from CATCH on the other one has it ----
TAILS = dict(aboli=-.07, mogra=.07)                         # x of the knots, metres on the doll
LONG, LET_GO, CATCH, LEAVES = .27, 21.15, 22.85, 38.4       # knot to soles; the change in the air; Aboli's last touch
MEET = (30, 30.75)                                          # palm to palm
_START, _END = [(0, -4), (2, 5), (4, -7), (6, 9), (8, -11), (10, 13), (12, -14)], [(34, -36), (36, 38), (37.5, -30), (39.3, 30), (41.5, -26)]
TOPS = dict(aboli=_START + [(14, 14), (16, -12), (18, 3), (20, -20), (22, 14), (24, -20), (26, 5), (28, -16), (30, 7), (30.5, 7), (32, -16)] + _END,
            mogra=_START + [(14, 3), (16, 12), (18, -3), (20, 20), (22, -14), (24, 20), (26, -5), (28, 16), (30, -7), (30.5, -7), (32, 16)] + _END)          # beat, degrees: where the swing turns round


def sway(tail, beat):
    """degrees this paper tail hangs out of the vertical at this beat, + = its lower end is to our right. Plain numbers only, so that Blender can use it too"""
    q = TOPS[tail]
    if beat <= q[0][0]: return float(q[0][1])
    for (a, u), (b, v) in zip(q, q[1:]):
        if beat <= b: return u + (v - u) * (1 - math.cos(math.pi * (beat - a) / (b - a))) / 2
    return float(q[-1][1])


def tail_of(who, beat): return who if beat < (LET_GO + CATCH) / 2 else ('mogra' if who == 'aboli' else 'aboli')
def hung(who, beat):                                        # x, y, facing, up, lean while she hangs
    t = tail_of(who, beat); a = sway(t, beat); r = math.radians(a); return TAILS[t] + LONG * math.sin(r), 0., 360. if who == 'mogra' and beat > 22 else 0., LONG * (1 - math.cos(r)), -a


def way(who):
    last = LEAVES if who == 'aboli' else LAST; m = 1 if who == 'aboli' else -1
    out = [(b, *hung(who, b)) for b in [i / 8 for i in range(int(LAST * 8) + 1)] + [LET_GO - .06, LET_GO, CATCH, CATCH + .06, last - .06, last] if (b <= LET_GO or b >= CATCH) and b <= last]
    p, q = hung(who, LET_GO), hung(who, CATCH)
    for i in range(1, 8):                                   # past each other, both to be seen: Mogra high over the top and further back, Aboli low and nearer to us
        s = i / 8; g = math.sin(math.pi * s) ** 2; e = s * s * (3 - 2 * s) if m < 0 else s
        out.append((LET_GO + (CATCH - LET_GO) * s, p[0] + (q[0] - p[0]) * s, -.046 * m * g, 360 * e if m < 0 else 0, p[3] + (q[3] - p[3]) * s + (-.012 if m > 0 else .080) * 4 * s * (1 - s), p[4] + (q[4] - p[4]) * s + 12 * m * g))
    if who == 'aboli':                                      # she lets go on the way up and flies on the way the swing threw her
        x, y, f, up, lean = hung(who, LEAVES); n = 8
        for i in range(1, n + 1): s = i / n; out.append((LEAVES + (LAST - LEAVES) * s, x + .40 * s, 0, f, up + .24 * s - .13 * s * s, lean * (1 - s) ** 2))
    return sorted(set(out))


PATH = {w: way(w) for w in TAILS}


# ---- hanging: her wrists stay where the paper is, the body hangs from them ----
SIDE = dict(l='Left', r='Right'); NEAR_HAND = dict(aboli='l', mogra='r'); BESIDE, BEFORE = .15, .21          # how far beside the tail her neck is, and how far she hangs before it, so that the arm that comes across passes behind her head: not over her face, not through her hair
_HIGH, _LOW = 2.16, 2.09                                    # height of the near and the far palm on the paper, metres on a person
HOLD = {w: {s: _HIGH if s == n else _LOW for s in 'lr'} for w, n in NEAR_HAND.items()}
GRIP = {w: dict(l=(.035, HOLD[w]['l'] + .09, .035), r=(-.035, HOLD[w]['r'] + .09, .035)) for w in TAILS}     # the dance tool's wrists, seen from the point under her
SKIN = .012                                                 # how far the skin of a palm is from the middle of the paper's two hands
# Her own shoulders are lower than the dance tool's and her arms shorter, so hang() measures with hers: arm, wrist to palm, legs against the tool's, and her shoulder seen from the tool's
REAL = dict(aboli=(.522, .074, .891, (.007, -.140, -.040)), mogra=(.496, .083, .860, (.006, -.150, -.052)))


DROP = .04                                                  # in the filled movement her shoulders sit a little lower than in the key poses: the paper is held this much lower than planned, so that every hand reaches
def palm_at(who, s): return np.array([GRIP[who][s][0] - (1 if s == 'l' else -1) * SKIN, HOLD[who][s], GRIP[who][s][2] + .048])
def hang(p, who, on='lr', arm=.86, by=BESIDE):
    """the pose beside the tail, lifted or lowered until the longest holding arm of her real body is this much stretched (1 = straight; less = she pulls herself up). on: which hands hold"""
    near = 1 if NEAR_HAND[who] == 'l' else -1; t = math.radians(p.turn); neck = solve(p)[1][I['Neck1']][0] - p.hips[0] * math.cos(t); dx = -near * by - neck; x, z = dx * math.cos(t) - BEFORE * math.sin(t), dx * math.sin(t) + BEFORE * math.cos(t); long_, reach, small, off = REAL[who]
    go = lambda v, up=0.: (round(v[0] + x, 4), round(v[1] + up, 4), round(v[2] + z, 4)); feet = lambda q, f: {n: replace(getattr(q, n), at=f(getattr(q, n).at)) for n in ('lf', 'rf')}
    p = replace(p, hips=go(p.hips), head=(p.head[0], p.head[1] - near * 8, p.head[2]), **feet(p, go))          # the head leans away from the paper
    for _ in range(14):
        R, P = solve(p); C = R[I['Chest']]; mid = P[I['Chest']] + C @ [0, .20, .02]; far = []
        for s in on:
            k = 1 if s == 'l' else -1; d = lambda v: tuple((C.T @ np.array(v, float)).round(4)); n, tips = np.array([-k, 0, .15]), np.array([-.1 * k, 1, .75]); n = n / np.linalg.norm(n); tips = tips - n * (n @ tips); tips /= np.linalg.norm(tips)
            p = replace(p, **{s + 'h': Hand(d(np.array(GRIP[who][s]) - mid), d(n), d(tips), d((k, .1, -1)), 'closed')})
            shoulder = P[I[SIDE[s] + 'Arm']] + C @ [off[0] * k, *off[1:]] + P[0] * [small - 1, 0, small - 1]; far.append(np.linalg.norm(palm_at(who, s) - tips * reach - n * SKIN - shoulder))
        up = (max(far) - arm * long_) * .9; p = replace(p, hips=(p.hips[0], round(p.hips[1] + up, 4), p.hips[2]), **feet(p, lambda v: (v[0], round(v[1] + up, 4), v[2])))
    return p


def at_world(p, who, beat, point, way=False):
    """a point outside, metres on a person from the floor's middle, seen from her chest at this beat; way: a direction instead"""
    x, _, _, up, lean = hung(who, beat)
    if way: return tuple((solve(p)[0][I['Chest']].T @ rz(lean) @ np.array(point, float)).round(4))
    q = rz(lean) @ (np.array(point, float) - [x / .0865, up / .0865, 0]); R, P = solve(p); C = R[I['Chest']]; return tuple((C.T @ (q - P[I['Chest']] - C @ [0, .20, .02])).round(4))


# ---- bodies in the air. Feet are given as if her hips were as high as when she stands; hang() moves them along ----
def body(lf, rf, bow=0, side=0, look=0, nod=-4, roll=0, **k): return Pose(hips=(0, 0, 0), tilt=(bow, side * .4), chest=(-bow * .4, side * .6, 0), head=(nod, roll, look), lf=lf, rf=rf).but(**k)
def long(p, feet='lr', much=.985):
    """these legs as good as straight: the feet go down as far as they reach"""
    n = np.linalg.norm(OFF[I['LeftShin']]) + np.linalg.norm(OFF[I['LeftFoot']])
    for _ in range(25):
        P = solve(p)[1]
        for s in feet: q = getattr(p, s + 'f'); far = np.linalg.norm(P[I[SIDE[s] + 'Foot']] - P[I[SIDE[s] + 'Leg']]); p = replace(p, **{s + 'f': replace(q, at=(q.at[0], round(q.at[1] + (far - much * n) * .9, 4), q.at[2]))})
    return p
def m_(s, p): return p if s == 'l' else flip(p)
def cross(s, **k): return long(m_(s, body(Foot((-.05, .05, .20), 10, 50), Foot((.05, .04, .08), 10, 55), 2)).but(**k))          # ankles crossed
def line(s, far=.30, **k):                                  # one long line; the feet trail to side s, a little before her, so that the saree never hides them
    return long(m_(s, body(Foot((far + .09, .11, .08), 6, 55), Foot((far - .06, .06, .16), 6, 55), 0, -9)).but(**k))
def split(wide=.70, **k): return long(body(Foot((wide, .30, .03), 60, 50), Foot((-wide, .30, .03), 60, 50), 3).but(**k))
def away(s, **k): return long(m_(s, body(Foot((.76, .30, .03), 60, 50), Foot((-.06, .34, .02), 24, 55, (-.4, 0, 1)), 3)), s).but(**k)         # one long leg out to side s, the other one bent under her
def leap(s, **k): return long(m_(s, body(Foot((.09, .34, .66), 4, 40), Foot((-.09, .36, -.56), 4, 74), 0)).but(**k))         # split to the front and back; turned, so that we see it
def tuck(**k): return body(Foot((.11, .52, .20), 10, 40, (.25, .3, 1)), Foot((-.11, .52, .20), 10, 40, (-.25, .3, 1)), 12).but(**k)   # knees up
def sit(**k): return body(Foot((-.04, .40, .52), 6, 48), Foot((.05, .30, .46), 6, 52), 8).but(**k)          # as on a swing: legs out in front, ankles crossed
def pedal(s, **k): return m_(s, body(Foot((.10, .52, .26), 8, 30), Foot((-.10, .14, .06), 8, 58), 5)).but(**k)
def kick(s, **k): return m_(s, body(Foot((.13, .62, .74), 10, 12), Foot((-.11, .30, .10), 12, 55), 10)).but(**k)          # one leg straight out at us, the other one bent
def side_kick(s, up=.42, far=.62, **k): return m_(s, body(Foot((far, up, .06), 70, 30), Foot((-.10, .24, .10), 14, 55, (-.4, 0, 1)), 2, -6)).but(**k)
def stop(s): return one(s, .30, .06, .42, (.1, .05, 1), (-.1, 1, .05), (.8, -1, -.1), 'flat')
def lit(s): return one(s, .56, -.10, .20, (.1, 1, .5), (1, -.05, .35), (.2, -1, -.2), 'flower')          # over the whole town below


LOW = (.6, -.8, -.2)                                        # an elbow that hangs down
def round_(s, out, up, elbow=(1, -.45, -.2)): return one(s, out, up, .16, (0, 0, 1), (.35, 1, .1), elbow, 'flat')          # on its way back to the paper a hand goes round outside, never through the other arm


OPEN = two(.24, .50, .16, (0, 0, 1), (.35, 1, 0), (1, -.1, -.1), 'flat')          # both hands just off the paper, wide open


def dance(who):
    a = who == 'aboli'; o, i = ('r', 'l') if a else ('l', 'r')          # her outer and her inner hand and foot; after the change it's the other way round
    H, k = (lambda p, *on, **how: hang(p, who, *on, **how)), 1 if a else -1                             # k: her head turned to the other one is + for Aboli on our left
    # side by side. dance (2), the whole town (7)
    keys = [(0, H(cross('l' if a else 'r'))), (1, H(line('r', .12), arm=.82))]
    if a: keys += [(2, H(split(.52, **flick(o)), i)), (3, H(tuck(), arm=.85)), (4, H(cross('l', head=(0, 0, 26)))), (5, H(line('l', .16))), (6, H(pedal('l', head=(-2, 0, 20)))), (7, H(leap('r', turn=-48, head=(14, 0, 24), **lit(o)), i)), (8, H(line('r', .26)))]
    else: keys += [(2, H(leap('l', turn=48, head=(-4, 0, -34), **flick(o)), i)), (3, H(pedal('r'))), (3.5, H(pedal('l'))), (4, H(pedal('r', head=(-2, 0, -24)))), (5, H(sit(), arm=.85)), (6, H(split(.66))), (7, H(side_kick('l', head=(12, 0, 16), **lit(o)), i)), (8, H(line('r', .30)))]
    # love (10), won't stop (11.2)
    keys += [(9, H(tuck() if a else sit(), arm=.85)), (10, H(cross(i, head=(4, 8 * k, 14 * k), **chest(o)), i)), (11.2, H(split(.70, **stop(o)), i)), (12, H(line('r', .32, turn=-14, head=(-4, 0, -8), **one(o, .40, -.16, .16, (0, 0, 1), (.8, -.5, .3), (.2, -1, -.4), 'flower')), i, arm=.84) if a else H(line('r', .32)))]
    # love once more (13.2), how long can I hide it
    if a: keys += [(13.2, H(pedal('r', turn=-10, head=(6, -6, 0), **chest(o)), i, arm=.84)), (14.1, H(line('l', .32, turn=-14, head=(-10, 0, -6), **round_(o, 0.34, 0.34, LOW)), i, arm=.84)), (14.7, H(line('l', .16, turn=-6, head=(-6, 0, -3)), arm=.85)), (15.3, H(sit(), arm=.85)), (16, H(line('r', .30)))]
    else: keys += [(13, H(cross('r'))), (14, H(pedal('l'))), (15, H(pedal('r'))), (16, H(line('l', .30)))]
    # towards each other: toes meet and push off
    keys += [(17, H(tuck(head=(-4, 0, 26 * k)), arm=.88, by=.08)), (18, H(side_kick(i, .36, .47, head=(6, 0, 34 * k)), by=.05)), (18.7, H(tuck(head=(-4, 0, 24 * k)), arm=.88, by=.08)), (20, H(line(o, .36, head=(-8, 0, 18 * k))))]
    # they change tails
    keys += [(20.7, H(sit(head=(-6, 0, 20 * k)), arm=.85)), (LET_GO, H(line(o, .10, head=(-10, 0, 14 * k))))]
    keys += [(22, split(.76, hips=(0, .24, 0), **WIDE) if a else body(Foot((.09, .74, .16), 6, 50), Foot((-.09, .64, .06), 6, 55), 8, hips=(0, .24, 0), **SKY))]
    o, i, k = i, o, -k; keys += [(CATCH, H(line(i, .22, head=(-14, 0, 0)), arm=.84))]
    # caught, and laughing. Then dhak dhak, dhak dhak: four kicks
    keys += [(24, H(leap('l' if a else 'r', turn=-48 * k, head=(-10, 0, 40 * k)), arm=.82))]
    if a: keys += [(25, H(pedal('l'))), (25.7, H(tuck(), arm=.85))]
    else: keys += [(24.8, H(sit(head=(-16, 10, 0)), arm=.85)), (25.7, H(tuck(head=(2, -12, 14 * k)), arm=.85))]
    keys += [(26.5 + n / 2, H(kick('lr'[(n + a) % 2], head=(8, 0, 0)), arm=.84)) for n in range(4)]
    # against each other: palm to palm, and off again
    q = H(line(o, .16, head=(-2, 0, 34 * k)), o, by=.10); s = 1 if i == 'l' else -1; out = lambda b, *v: at_world(q, who, b, v, True)
    palms = [(b, q.but(**{i + 'h': Hand(at_world(q, who, b, (-s * .025, 1.56, .33)), out(b, s, 0, 0), out(b, 0, 1, .1), out(b, .2 * -s, -1, -.2), 'flat')})) for b in (MEET[0], 30.25, 30.5, MEET[1])]          # so close together that nothing filled in between can part them
    keys += [(29, H(tuck(head=(-4, 0, 28 * k), **one(i, .30, .10, .24, (1, 0, .2), (0, 1, .1), (.3, -1, -.3), 'flat')), o, arm=.86, by=.08)), *palms, (31.2, H(side_kick(i, .50, .44, head=(-6, 0, 24 * k), **({} if a else flick(i))), o, by=.10))]
    # not without you: one hand holds, the other one lies on her heart
    if a: keys += [(32, H(line(o, .30, turn=-8, head=(-4, 0, -4), **show(i)), o)), (32.8, H(cross('l', head=(10, -12, 0), **chest(i)), o)), (33.4, H(cross('l', head=(-10, -14, 12 * k), **chest(i)), o, arm=.84))]
    else: keys += [(32, H(line(o, .34))), (33, H(pedal('l')))]
    # one long swing out over the lane
    if a: keys += [(33.75, H(line('r', .16, head=(-10, -6, 4 * k), **round_(i, .40, .12, LOW)), o, arm=.84)), (34.2, H(line('r', .40, head=(-12, 0, 0), **round_(i, .30, .52, LOW)), o, arm=.86))]
    else: keys += [(34, H(line('r', .40, head=(-12, 0, 0)), arm=.86))]
    keys += [(35, H(tuck() if a else sit(), arm=.82)), (36, H(leap('l', turn=48, head=(-14, 0, -30)) if a else away(o, head=(-14, 0, 0)), arm=.83))]
    if a: keys += [(37, H(cross('l', head=(-4, 0, 0)))), (37.7, H(line('r', .30, turn=-8, head=(-6, 0, 0)), arm=.84)), (LEAVES, H(line('r', .16, turn=-8, head=(-16, 0, 0)))), (38.8, line('r', .20, hips=(-BESIDE, .27, BEFORE), head=(-14, 0, 0), **OPEN)), (39.3, split(.62, head=(-14, 0, 0), hips=(0, .24, 0), **HIGH)), (40.3, leap('l', turn=40, head=(-10, 0, -26), hips=(0, .24, 0), **HIGH)), (41.5, leap('l', turn=48, head=(-6, 0, -30), hips=(0, .24, 0), **WIDE))]
    else: keys += [(37, H(pedal('r'))), (37.7, H(line('r', .34))), (38.5, H(pedal('l', head=(-4, 0, 24)))), (39.3, H(side_kick('l', head=(-6, 0, 30), **show('l')), 'r')), (41.5, H(cross('r', head=(4, 0, 26), **show('l')), 'r'))]
    return keys


WHO = {w: dance(w) for w in TAILS}
# from one pose to the next without a knee at her shoulder on the way (clean.direct): the stretches where the dance tool threw it up 9 cm or more higher than in both poses
DIRECT = dict(aboli=[(a, b, s) for a, b, w in ((13.2, 14.1, 'RightArm'), (14.1, 14.7, 'RightArm'), (2, 3, 'Left'), (6, 7, 'Right'), (8, 9, 'Left'), (10, 11.2, 'Left'), (11.2, 12, 'Left'), (14.7, 15.3, 'Left'), (16, 17, 'both'), (18.7, 20, 'both'), (22.85, 24, 'both'), (28, 29, 'Left'), (36, 37, 'Left'), (40.3, 41.5, 'Left')) for s in (('Left', 'Right') if w == 'both' else (w,))],
              mogra=[(a, b, s) for a, b, w in ((0, 1, 'Right'), (1, 2, 'Left'), (5, 6, 'both'), (6, 7, 'Right'), (7, 8, 'Left'), (8, 9, 'Right'), (10, 11.2, 'Right'), (11.2, 12, 'Left'), (12, 13, 'Right'), (16, 17, 'both'), (18.7, 20, 'both'), (22.85, 24, 'both'), (24, 24.8, 'both'), (28, 29, 'Right'), (35, 36, 'both'), (36, 37, 'Left'), (38.5, 39.3, 'Left')) for s in (('Left', 'Right') if w == 'both' else (w,))])
LOOKS = dict(aboli=[(-1, 'lens'), (3.6, 'her'), (6.5, 'down'), (8, 'lens'), (12, 'up'), (13, 'lens'), (17, 'her'), (20.6, 'ahead'), (22.4, 'up'), (24, 'her'), (26, 'down'), (28.5, 'her'), (32, 'down'), (33.3, 'lens'), (34, 'up'), (36.5, 'lens'), (38.2, 'up')],
             mogra=[(-1, 'her'), (2, 'lens'), (6.5, 'down'), (8, 'her'), (10, 'lens'), (17, 'her'), (20.6, 'ahead'), (22.4, 'up'), (24, 'lens'), (26.2, 'down'), (28.5, 'her'), (32, 'lens'), (34, 'up'), (36.5, 'lens'), (38.6, 'her')])
BLINKS = dict(aboli=(4, 9, 16, 26, 32.2, 37), mogra=(3, 8.5, 16, 25.6, 34))
JOY, LAUGH = dict(smile=.85, browL=.3, browR=.3), dict(smile=1., aa=.35, browL=.5, browR=.5)
MOODS = dict(aboli=[(0, JOY), (17, JOY), (18, LAUGH), (19.5, JOY), (21, LAUGH), (24, LAUGH), (26, JOY), (29.5, LAUGH), (31, JOY), (32.5, dict(smile=.7, browL=.6, browR=.6)), (34, LAUGH), (37, JOY), (LEAVES, LAUGH)],
             mogra=[(0, JOY), (17, JOY), (18, LAUGH), (19.5, JOY), (21, LAUGH), (26, LAUGH), (27, JOY), (29.5, LAUGH), (31, JOY), (34, LAUGH), (37, JOY), (39.5, LAUGH)])


# ---- held in every picture, not only at the keys (grip.py): the palm on the paper, from the first key of a run of hanging ones to the last ----

def on_paper(who, s):
    """-> function(beat): where her palm lies on the tail she hangs on, metres on the doll from the floor's middle; beside where hang() puts it, carried as hung() carries her"""
    at = [float(v) for v in palm_at(who, s)]; at[1] -= DROP
    def point(beat):
        x, y, _, up, lean = hung(who, beat); c, n = math.cos(math.radians(lean)), math.sin(math.radians(lean)); return x + .0865 * (c * at[0] + n * at[1]), y - .0865 * at[2], up + .0865 * (c * at[1] - n * at[0])
    return point


def held(who, p, s): h = getattr(p, s + 'h'); return h.fingers == 'closed' and np.linalg.norm(solve(p)[1][I[SIDE[s] + 'Hand']] - GRIP[who][s]) < .04


def runs(who, s):
    """-> [(first beat, last beat)] in which this hand hangs on the paper. They change tails between LET_GO and CATCH, so no run goes across"""
    out, open_ = [], False
    for b, p in WHO[who]:
        on = held(who, p, s)
        if on and open_ and not (out[-1][1] <= LET_GO < b): out[-1] = (out[-1][0], b)
        elif on: out.append((b, b))
        open_ = on
    return out


GRIPS = [(a, z, who, SIDE[s], on_paper(who, s)) for who in WHO for s in SIDE for a, z in runs(who, s)] + [(*MEET, 'aboli', 'Right', ('mogra', 'Left'))]
