"""The last chorus, 2:56 to 3:23, on the doorstep: fugdi, the Maharashtrian whirl of two. Beats count from beat 1 of bar 88. They are alive now: big, free, laughing.
Their feet finish the writing (0 to 7.4: Mogra draws the last line, Aboli dots it), the light in the empty circle makes them jump (8.5), they find each other: right hands (12), left hands (13), one look.
Then the whirl (16 to 35): crossed hands gripped, feet close to the middle, both hanging far out, faster and faster, down to the floor (30) and up again (32).
On dhak dhak (35.95 and 36.7) they stop dead: each beat is a tap on the heart and a stamp at once. Then the whirl the other way (38 to 47), and on love (48.5) both palms and the last hop.
How the whirl is made: PATH turns each one round the floor's middle and turns her with it, so whatever the two poses hold together stays together. grip() puts the palms there."""
import math, pathlib, sys
from dataclasses import replace
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
import numpy as np
import arm
from chorus1 import BEAT, FPS, HEART, HIGH, PRESS, STAR, STOP, TUCK, WIDE, WINGS, both, chest, flick, hip, one, over, reach, show, two
from doorstep import air, dip, go, knee, stamp, stand, tap, trot
from pose import I, Foot, Hand, Pose, flip, solve

UNWIND = True                                               # raised, joined arms: elbows and wrists no longer near half a turn (wear.unwind)
NAME, BAR, LEAD, LAST, FLOOR = 'fugdi', 88, 1.5, 56, 'doorstep'
PIECES = ((-1.5, 15.5), (14, 33), (31.5, 47), (45.5, 56)); NEAR = .2          # the common test does not turn her poses with her path, so its number says nothing here; test Fugdi measures it on both real bodies: hips .6 m apart or more
HOPS = (.5, 8.5, 48.5); PASSES = dict(aboli=HOPS, mogra=HOPS); LANDS = dict(aboli=[], mogra=[])
GROOVE, SNAP = (.018, 2.5, -2.), 1.25
AWAY = .060; HOME = AWAY / arm.SMALL                        # each one's place from the middle: metres on the doll, and on a person
TOGETHER = (12, 34.95), (37.9, 47.1)                        # from the first hand to the last moment before they let go


def frame_of(beat): return round((LEAD + beat) * BEAT * FPS)


# ---- how far they have turned round the middle, in whole turns so that both come out where they went in ----
def ease(t): t = min(max(t, 0), 1); return t * t * (3 - 2 * t)
def whirl(start, full, brake, stop, turns):
    """-> [(beat, degrees)]: slowly faster from start to full, even until brake, dead at stop"""
    t = np.linspace(start, stop, round((stop - start) * 16) + 1); fine = np.linspace(start, stop, 4001); v = np.array([ease((b - start) / (full - start)) * (1 - ease((b - brake) / (stop - brake))) for b in fine])
    a = np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2)]); return [(float(b), float(np.interp(b, fine, a / a[-1]) * 360 * turns)) for b in t]
ROUND = [(-1.5, 0.)] + whirl(16, 29.4, 34.3, 35, 6) + [(b, 2160 + a) for b, a in whirl(38, 43.6, 46.5, 47.2, -3)] + [(56, 1080.)]
def circle(side): return [(b, side * AWAY * math.cos(math.radians(a)), side * AWAY * math.sin(math.radians(a)), a) for b, a in ROUND]
PATH = dict(aboli=circle(-1), mogra=circle(1))


# ---- the grip: right hand to right hand, left to left, one above the other, exactly over the middle ----
PALM, SKIN = .095, .012                                     # wrist to the middle of the palm, and from there to its skin
CROSS = .8                                                  # how steeply the hands cross: the upper two point up, the lower two down, so that the fingers close round the other hand
def grip(p, far, high, hands='rl', apart=.04):
    """p looks at the other one, who is far metres in front of the middle's other side; the palms meet high above the floor. hands: which ones hold, the others stay as they are"""
    R, P = solve(p); C = R[I['Chest']]; mid = P[I['Chest']] + C @ [0, .20, .02]; m = lambda v: tuple(float(x) for x in C.T @ np.array(v, float)); out = {}
    for s, g, up in (('r', -1, apart), ('l', 1, -apart)):
        if s in hands: tips = np.array([0, -g * CROSS, 1.]); tips /= np.linalg.norm(tips); at = np.array([g * SKIN, high + up, far]) - tips * PALM; out[s + 'h'] = Hand(m(at - mid), m((-g, 0, 0)), m(tips), m((g * .8, -1, -.1)), 'closed')
    return p.but(**out)
FAR, GRIP = .33, 1.19                                       # her hips from the middle while they hold hands, and how high the hands are. On the real bodies: hips .40 m from the middle, hands before the chest
LOWEST = .6                                                 # of a full crouch: deeper, and a thigh runs into the other one's lap
DOWN = .23                                                  # how much lower the hands are in the crouch
def facing(p, m, far=FAR): return go(p.but(turn=-90 * m), -m * (HOME - far))          # p is written looking at the middle; m: 1 for Mogra (our right), -1 for Aboli


def hang(step, m, lean=1., low=0., nod=-6, side=0, look=0, fly=False, tight=False):
    """the whirl: toes almost touching in the middle, the body one long line that hangs out behind them on straight arms. lean: 0 upright, 1 as far as the arms let her. low: 1 = a deep crouch, knees turned out so that they pass the other one's.
    step: the foot in the air, l, r or none; fly: its heel flies up behind her; tight: both feet a little further from the middle, the one in the air low and behind the other, so that no knee runs into the other one's lap"""
    far = FAR - .055 * lean + .10 * low; z = far - .14 - .09 * low; wide = low ** .5; out = 26 + 28 * wide; lf, rf = Foot((.085 + .06 * wide, 0, z), out), Foot((-.085 - .06 * wide, 0, z), out); up = Foot((.12, .24, z - .42), 14, 62, (.25, 0, 1)) if fly else Foot((.11 + .05 * wide, .10, z - .03), out, 20)
    if tight: z -= .07; lf, rf = (replace(q, at=(q.at[0], 0, z)) for q in (lf, rf)); up = Foot((.13 + .06 * wide, .05, z - .12), out, 34, (.3, 0, 1))
    if step == 'l': lf = up
    if step == 'r': rf = flip(Pose(lf=up)).rf
    return facing(grip(Pose(hips=(0, -.026 - .012 * lean - .30 * low, 0), tilt=(-16.5 * lean * (1 - .7 * low), 0), chest=(5, 0, 0), head=(nod, side, look), lf=lf, rf=rf), far, GRIP - DOWN * low), m, far)


# ---- bodies of the writing. s: the leg that carries her, the other foot draws ----
def draw(s, where, deep=.20, **k):
    at, toe, heel = dict(front=((.10, 0, .50), 10, 0), side=((.56, 0, .10), 34, 0), back=((.02, 0, -.46), 12, 46))[where]
    q = Pose(hips=(-.10, -deep, -.02), tilt=(9 if where != 'back' else 17, 5), chest=(4, 8, 0), head=(6, 0, 14), lf=Foot(at, toe, heel), rf=Foot((-.13, 0, 0), 26)); return (q if s == 'r' else flip(q)).but(**k)
PALMS = two(.36, -.05, .34, (0, .05, 1), (.12, 1, .05), (.8, -1, -.1), 'flat')          # stop! with both palms beside the face, never before it
TIPTOE = dict(hips=(0, .045, .01), lf=Foot((.09, 0, 0), 14, 40), rf=Foot((-.09, 0, 0), 14, 40))
DEEP = Pose(hips=(0, -.34, -.05), tilt=(16, 0), chest=(8, 0, 0), head=(-14, 0, 0), lf=Foot((.24, 0, 0), 38), rf=Foot((-.24, 0, 0), 38))


def dance(who):
    m = 1 if who == 'mogra' else -1; a = who == 'aboli'; near, far = ('r', 'l') if m > 0 else ('l', 'r')          # near: the side next to the other one
    # love won't stop: a hop, then the feet write
    keys = [(-1.5, draw(far, 'side', **WINGS)), (-.4, dip(hips=(0, -.28, -.04), **WINGS)), (.5, air(.26, **TUCK, **HIGH)), (1.15, DEEP.but(**PRESS))]
    keys += [(1.8, draw(far, 'front', **both(hip(far), flick(near)))), (2.45, draw(far, 'side', **WIDE)), (3.1, draw(far, 'back', **both(over(near), flick(far)))), (3.75, draw(near, 'front', **both(hip(near), flick(far)))), (4.4, draw(near, 'side', .26, **WIDE))]
    if a: keys += [(5.1, stand(-6, head=(12, 0, 26), **both(hip('l'), hip('r')))), (6.4, stand(6, head=(12, 0, 26), **both(chest('r'), hip('l')))), (7, knee('r', head=(20, 0, 10), **WINGS)), (7.4, draw('r', 'front', .10, head=(20, 0, 0), **WINGS))]          # she watches, and then puts the dot
    else: keys += [(5.1, draw('l', 'front', .28, **both(hip('l'), flick('r')))), (5.9, draw('l', 'side', .32, **WIDE)), (6.7, draw('l', 'back', .22, **both(over('l'), flick('r')))), (7.4, stand(0, head=(14, 0, -10), **both(hip('l'), hip('r'))))]          # the last line
    # the light in the circle: a jump, a laugh, and there you are
    keys += [(8, dip(**WINGS)), (8.5, air(.24, **STAR, **HIGH)), (9.15, DEEP.but(hips=(0, -.24, -.05), head=(0, 0, -20 * m), **HEART)), (10, stand(5 * m, turn=-35 * m, head=(-4, 5 * m, -20 * m), **HEART))]
    keys += [(10.6, go(trot(far, -70 * m, **both(show(near), hip(far))), -.06 * m)), (11.2, go(trot(near, -88 * m, **both(reach('r'), flick('l'))), -.11 * m))]
    S = Pose(hips=(0, -.05, 0), tilt=(1, 0), chest=(2, 0, 0), head=(0, 0, 0), lf=Foot((.10, 0, .05), 14), rf=Foot((-.10, 0, .05), 14))          # she stands and holds hands
    keys += [(12, facing(grip(S.but(**hip('l')), FAR, GRIP, 'r'), m)), (13, facing(grip(S.but(hips=(.02, -.09, 0), head=(6, 0, 0)), FAR, GRIP), m)), (14, facing(grip(S.but(head=(-3, 7, 0)), FAR, GRIP), m)), (15.2, facing(grip(S.but(hips=(0, -.03, .02), head=(-3, 9, 0)), FAR, GRIP), m))]
    # the whirl: feet patter round, the bodies hang out more and more
    def turn(beats, order, form): return [(b, hang(order[i % 2], m, **form(b))) for i, b in enumerate(beats)]
    def first(b):
        low = LOWEST * ease((b - 28.6) / 1.4) * (1 - ease((b - 30.4) / 1.6)); k = dict(lean=.35 + .65 * ease((b - 16) / 7), low=low, tight=b >= 28)
        if 26 <= b < 28: return dict(k, nod=-6, side=6 * m) if a else dict(k, nod=-12)
        return dict(k, nod=-10 - 10 * ease((b - 20) / 6), side=(6 if int(b) // 4 % 2 else -6) * m)
    keys += turn((16, 17, 18, 19, 20, 21), 'rl', first) + turn(np.arange(22, 34.6, .5).tolist(), 'rl', first)
    # dhak dhak: dead stop. a tap and a stamp on each
    keys += [(34.95, hang('', m, .2, nod=6))]; T, O = both(tap('r'), hip('l')), both(tap('r', .15), hip('l')); at = lambda p, x: go(p.but(turn=-24 * m), -m * x)
    keys += [(35.5, at(knee(near, **O), .12)), (35.95, at(stamp(near, **T), .10)), (36.33, at(knee(far, **O), .10)), (36.7, at(stamp(far, hips=(-.05 * m, -.31, -.04), **T), .10)), (37.15, at(stamp(far, hips=(-.05 * m, -.20, -.04), head=(-8, 0, -30 * m), **T), .10))]
    # the other way round, now with heels that fly up behind them
    keys += [(37.9, facing(grip(S.but(hips=(0, -.12, 0), tilt=(-3, 0), lf=Foot((.10, 0, .16), 12), rf=Foot((-.10, 0, .16), 12)), FAR, GRIP), m))]
    def second(b):
        k = dict(lean=.4 + .6 * ease((b - 38) / 4), fly=b >= 40)
        if 41.6 <= b <= 44.4: return dict(k, nod=-10, side=-8) if a else dict(k, nod=-34)          # Mogra throws her head back
        return dict(k, nod=-14 - 6 * ease((b - 44) / 2), side=(-6 if int(b) // 4 % 2 else 6) * m)
    keys += turn(np.arange(38.5, 46.6, .5).tolist(), 'lr', second) + [(47.1, hang('', m, .3, nod=0))]
    # love: both palms and the last hop. won't stop: up on their toes, and there they stay until the light goes out
    keys += [(47.75, go(dip(hips=(0, -.30, -.05), turn=-15 * m, **WINGS), -.05 * m)), (48.5, air(.32, **STAR, **PALMS)), (49.2, DEEP.but(hips=(0, -.38, -.05), **PALMS)), (50.5, stand(0, head=(-4, 5 * m, 0), **{**TIPTOE, **PALMS})), (51.5, stand(0, head=(-4, 5 * m, -24 * m), **{**TIPTOE, **HIGH}))]
    E = stand(7 * m, hips=(-.05 * m, -.06, 0), head=(-2, 7 * m, -26 * m), **both(chest(far), show(near))); return keys + [(52.2, DEEP.but(hips=(0, -.20, -.04), head=(-6, 0, -24 * m), **HEART)), (53.2, E), (56, E)]


WHO = {w: dance(w) for w in ('aboli', 'mogra')}
LOOKS = dict(aboli=[(-2, 'down'), (.5, 'lens'), (1.5, 'down'), (5, 'her'), (6.8, 'down'), (8.5, 'down'), (9.4, 'her'), (22, 'ahead'), (26, 'her'), (31, 'up'), (32, 'her'), (35.4, 'lens'), (37.2, 'her'), (48, 'lens'), (51.5, 'her')],
             mogra=[(-2, 'down'), (.5, 'lens'), (1.5, 'down'), (8.5, 'down'), (9.4, 'her'), (24, 'up'), (28, 'her'), (35.4, 'lens'), (37.2, 'her'), (41.6, 'up'), (44.5, 'her'), (48, 'lens'), (51.5, 'her')])
BLINKS = dict(aboli=(1.3, 5, 9.2, 15.6, 24, 31, 37.3, 49.3, 52.4), mogra=(1.3, 7.6, 9.2, 15, 23, 33, 37.3, 45, 49.3, 52.8))
LAUGH = dict(smile=1, aa=.45)
MOODS = {w: [(-2, dict(smile=.9)), (8, dict(smile=.9)), (8.7, LAUGH), (11, dict(smile=.9)), (15.5, dict(smile=.9)), (19, LAUGH), (34.6, LAUGH), (35.4, dict(smile=.7, browL=.6, browR=.6)), (37.2, dict(smile=.8)), (39, LAUGH), (47, LAUGH), (48.5, dict(smile=1, aa=.3)), (52, dict(smile=.9))] for w in WHO}


# ---- held in every picture, not only at the keys (grip.py): right to right from 12, left to left from 13, through both whirls ----
GRIPS = [(a, z, 'aboli', s, ('mogra', s)) for a, z, s in ((12, TOGETHER[0][1], 'Right'), (13, TOGETHER[0][1], 'Left'), (*TOGETHER[1], 'Right'), (*TOGETHER[1], 'Left'))]
