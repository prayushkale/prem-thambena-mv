"""The way into chorus 1, 0:52.9 to 0:59, on the record player. Beats count from beat 1 of bar 27.
Down the marigold garland, Mogra first, Aboli behind her (to 4.2 and 5.1). On "won't stop" (6.7) all four palms hit the needle arm; it jerks and sticks. They push, and their feet run away backwards,
one after the other: Aboli's at 7.3, 8.6 and 9.7, Mogra's at 8 and 9.2. Every time they are lower and longer. At 10.2 it gives way, both stumble after it with empty hands, and at 11.3 the needle is in the groove."""
import pathlib, sys
from dataclasses import fields, is_dataclass, replace
import numpy as np
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
import arm, floors
from chorus1 import BEAT, FPS, STOP, WINGS, both, flick, two
from doorstep import stand
from pose import I, Foot, Hand, Pose, solve

NAME, BAR, LEAD, LAST, FLOOR = 'push', 27, 1, 13, 'deck'
PIECES = ((-1, 13),)
PASSES = dict(aboli=(), mogra=()); LANDS = dict(aboli=[], mogra=[])
GROOVE, SNAP = 0, 1.2
GIVE, IN = 10.2, 11.3                                       # the arm gives way; the needle is in the groove
ARM = [(-1, 37), (6.65, 37), (6.9, 34.5), (8.2, 34.5), (8.5, 33.5), (GIVE, 33.5), (10.5, 28), (10.9, 11), (IN, 0), (13, 0)]          # degrees the arm still is from playing; straight lines between them


def frame_of(beat): return round((LEAD + beat) * BEAT * FPS)


GRIP = two(.075, .56, .14, (0, .1, 1), (-.1, 1, .1), (1, .1, .1), 'closed')          # on the garland above her head
def plain(v):                                               # every number of a pose to 5 digits: Blender's Python and ours differ in the last ones, and the mark in pose.steps() must not
    if is_dataclass(v): return replace(v, **{f.name: plain(getattr(v, f.name)) for f in fields(v)})
    return tuple(plain(x) for x in v) if isinstance(v, tuple) else v if v is None or isinstance(v, str) else round(float(v), 5) + 0.
# where the four palms lie on the tube, on the side the women stand on, halfway up: metres in the room with the arm at 34.5 degrees, and the way they push there, seen from above. Measured on the model, tests/test_dances.py measures again
HOLD = {('aboli', 'Left'): (-0.0324, -0.0535, 0.0308, 142.0), ('aboli', 'Right'): (-0.0207, -0.038, 0.0319, 144.0), ('mogra', 'Left'): (0.0081, 0.036, 0.0362, 184.0), ('mogra', 'Right'): (0.0044, 0.054, 0.037, 198.0)}
def on_metal(who, side, beat):                              # -> this place at this beat (x, y, z from the deck's middle) and the way the palm looks: they turn with the arm
    x, y, z, way = HOLD[who, side]; a = np.radians(np.interp(beat, *zip(*ARM)) - 34.5); c, s = np.cos(a), np.sin(a); u, v = np.array([x, y]) + floors.FLOORS[FLOOR].middle[:2] - arm.PIVOT; q = np.array([c * u - s * v, s * u + c * v]) + arm.PIVOT - floors.FLOORS[FLOOR].middle[:2]; w = np.radians(way) + a
    return np.array([*q, z]), np.array([np.cos(w), np.sin(w), 0])
def on_arm(p, who, beat):                                   # both palms on the needle arm, wherever her body is
    x, y, turned = spot(who, beat)[:3]; R, P = solve(p); C = R[I['Chest']]; mid = P[I['Chest']] + C @ [0, .20, .02]; c, s = np.cos(np.radians(turned)), np.sin(np.radians(turned)); out = {}
    own = lambda q: np.array([c * q[0] + s * q[1], q[2], s * q[0] - c * q[1]])          # the room, seen by her
    for k, side, g in (('lh', 'Left', 1), ('rh', 'Right', -1)):
        at, way = on_metal(who, side, beat); at, way = own((at - [x, y, 0]) / arm.SMALL), own(way); wrist = at - way * .03 - [0, .08, 0]
        out[k] = Hand(tuple(C.T @ (wrist - mid)), tuple(C.T @ way), tuple(C.T @ np.array([0, 1, .1])), (g, .3, -.4), 'flat')
    return p.but(**out)
def hang(kick, **k): return Pose(hips=(0, .16, 0), tilt=(-14, 0), chest=(2, 0, 0), head=(4, 0, 0), lf=Foot((.10, .34 + kick, .42), 6, -8), rf=Foot((-.10, .28 + kick, .34), 6, -8), **GRIP).but(**k)
def land(deep, **k): return Pose(hips=(0, -deep, -.06), tilt=(24, 0), chest=(10, 0, 0), head=(-22, 0, 0), lf=Foot((.17, 0, .04), 24), rf=Foot((-.17, 0, -.02), 24), **WINGS).but(**k)
def press(who, beat, low, step, give=0, turn=0, **k):                       # her whole weight against the arm. low: 0 bent over it, 1 a plank. Her feet stay where they are in her own frame, PATH pulls them away under her. give: her knees give way so far, turn: she looks to her left
    f, b = Foot((.12 * step, 0, .16), 10, 14 + 18 * low), Foot((-.12 * step, 0, -.50 if who == 'aboli' else -.40), 10, 34 + 16 * low); far = SLID(who, beat) / arm.SMALL
    return on_arm(Pose(**{**dict(hips=(0, -.27 - .13 * low - give, (.04 if who == 'aboli' else .01) - .16 * low + far), tilt=(72 + 14 * low, 0), chest=(14 - 8 * low, 0, 0), head=(-38 - 8 * low, 0, turn)), **dict(zip(('lf', 'rf') if step > 0 else ('rf', 'lf'), (f, b))), **k}), who, beat)
def fall(at, ahead, behind, step, low=.24, **k):            # nothing there any more: one long step, the arms row. at, ahead, behind: hips and feet, metres before the place where they stood
    f, b = Foot((.13 * step, 0, ahead), 8), Foot((-.13 * step, 0, behind), 8, 52); return Pose(hips=(0, -low, at), tilt=(38, 0), chest=(14, 0, 0), head=(-30, 0, 0), **dict(zip(('lf', 'rf') if step > 0 else ('rf', 'lf'), (f, b))), **both(flick('l'), flick('r'))).but(**k)

def END(deep, k, **q): return land(deep, **{**dict(hips=(0, -deep, .98 * k), tilt=(24 * deep / .34, 0), chest=(10 * deep / .34, 0, 0), lf=Foot((.17, 0, 1.06 * k), 24), rf=Foot((-.17, 0, 1.00 * k), 24)), **q})          # caught, both feet down, empty hands


# ---- where they stand and slip: a slip starts at this beat, takes RUN beats and goes this far, metres on the doll
RUN, SLIPS = .3, dict(aboli=((7.3, .0150), (8.6, .0165), (9.7, .0150)), mogra=((8, .0140), (9.2, .0140)))
TO, AFTER, STAND = dict(aboli=-110, mogra=-78), dict(aboli=-96, mogra=-86), dict(aboli=(.024, -.0600), mogra=(.054, .0545))          # each faces her piece of the arm
def SLID(who, beat): return sum(d * min(max((beat - b) / RUN, 0), 1) for b, d in SLIPS[who])
def spot(who, beat): a = np.radians(TO[who]); d = SLID(who, beat); return STAND[who][0] - np.sin(a) * d, STAND[who][1] + np.cos(a) * d, TO[who]


def dance(who):
    a = who == 'aboli'; m = -1 if a else 1; t = 5.1 if a else 4.2; s = m; k = 1 if a else .8
    keys = [(-1, hang(0)), (t - 3.2, hang(.12 if a else 0, head=(-8 if a else 4, 0, 0))), (t - 1.6, hang(.02 if a else .14)), (t - .5, hang(-.04, tilt=(0, 0), lf=Foot((.13, .22, .12), 12, 10), rf=Foot((-.13, .20, .06), 12, 10))), (t, land(.36 if a else .28))]
    if not a: keys.append((5, stand(0, head=(0, 0, 24), **WINGS)))          # she looks round for Aboli, who comes down just then
    keys += [(5.85, stand(0, hips=(0, -.10, -.12), tilt=(-4, 0), chest=(-4, 0, 0), head=(4, 0, 0), **STOP))]
    n = len(SLIPS[who]); keys += [(6.7, press(who, 6.7, 0, s))]; last = 6.7
    for i, (b, _) in enumerate(SLIPS[who]):                 # she strains, her feet run away, she catches herself lower
        mids = [last + (b - last) * u for u in ((1 / 3, 2 / 3) if b - last > .85 else (.5,))]; keys += [(q, press(who, q, i / n, s, .03 * (j + 1), 24 * m if i == 1 else 0)) for j, q in enumerate(mids)] + [(b, press(who, b, i / n, s)), (b + RUN, press(who, b + RUN, (i + 1) / n, s))]; last = b + RUN
    if a: keys.append((GIVE + .05, press(who, GIVE, 1, s)))
    else: keys += [(9.85, press(who, 9.85, 1, s, .02)), (GIVE + .05, press(who, GIVE, 1, s))]
    keys += [(10.6, fall(.36 * k, .60 * k, .16, -s, .34)), (10.95, fall(.76 * k, 1.02 * k, .60 * k, s, .22)), (11.3, END(.34, k, head=(-14, 0, 0))), (11.65, END(.30, k, head=(-10, 0, -20 * m)))]
    return [(b, plain(p)) for b, p in keys + [(12.1, END(.12, k, head=(0, 0, -20 * m))), (12.55, END(.07, k)), (13, END(.06, k))]]


WHO = {w: dance(w) for w in ('aboli', 'mogra')}
# both come down the same line from our right and swing off it to the two sides. While they push, only the slips move them, backwards; after the arm they go on their own feet
def way(who, down): x, y = STAND[who]; return down + [(4.2 if who == 'mogra' else 5.1, x, y, -90), (5.85, x, y, -90), (6.6, x, y, TO[who])] + [(q, *spot(who, q)) for b, _ in SLIPS[who] for q in (b, b + RUN)] + [(GIVE + .1, *spot(who, GIVE)), (11, *spot(who, 13)[:2], AFTER[who]), (13, *spot(who, 13)[:2], AFTER[who])]          # and straight on, so that their rowing arms don't meet
PATH = dict(mogra=way('mogra', [(-1, .423, -.004, -90, .300, 16), (0, .354, -.004, -90, .243, 16), (1, .285, -.004, -90, .185, 14), (2, .216, -.004, -90, .128, 12), (3, .147, .006, -90, .070, 8)]),
            aboli=way('aboli', [(-1, .506, -.004, -90, .369, 16), (1, .368, -.004, -90, .254, 16), (2, .299, -.004, -90, .197, 14), (3, .230, -.004, -90, .139, 12), (3.9, .147, -.012, -90, .070, 8)]))
GRIPS = [(6.7, GIVE, who, side, lambda beat, who=who, side=side: tuple(on_metal(who, side, beat)[0])) for who in WHO for side in ('Left', 'Right')]
LOOKS = dict(aboli=[(-2, 'down'), (1.5, 'ahead'), (3, 'down'), (5.4, 'her'), (6, 'ahead'), (8.1, 'her'), (8.7, 'down'), (10.3, 'ahead')], mogra=[(-2, 'ahead'), (3.4, 'down'), (4.8, 'her'), (5.7, 'ahead'), (8.1, 'her'), (8.7, 'down'), (10.3, 'ahead')])
BLINKS = dict(aboli=(.5, 5.1, 8.4, 11.6), mogra=(1, 4.2, 8.7, 11.5))
MOODS = {w: [(-1, dict(browL=.8, browR=.8)), (5.5, {}), (7.4, dict(browL=0, browR=0)), (10, dict(browL=0, browR=0)), (10.4, dict(browL=1, browR=1)), (12.8, {})] for w in WHO}
