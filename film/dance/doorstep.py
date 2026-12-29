"""The dance break, 1:59.7 to 2:25, twelve and a half bars side by side on the doorstep. Beats count from beat 1 of bar 60. Nobody sings after beat 5.
They have landed on the floor he left half done and draw his rangoli with their feet. One phrase of twelve beats, danced twice, the second time the other way round:
    run (4 beats, two steps on each; the second time the last two beats have three steps each, low and to the front), tap tap on the heart, stamp stamp, slide (2), both palms: stop!, and a hop.
Tap tap, stamp stamp, stop, hop is the part anybody can copy. The second time a shadow falls over them just as they come down from the hop: they stand on one leg until it has gone (36 to 40).
Then one last run hand in hand and the biggest leap of the film. Straight faces all through: they are still dolls."""
import pathlib, sys
from dataclasses import replace
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
import numpy as np
from chorus1 import BEAT, FPS, HIGH, PRESS, STOP, WIDE, WINGS, both, chest, flick, hip, one
from pose import Foot, Hand, Pose, flip, ry

NAME, BAR, LEAD, LAST, FLOOR = 'doorstep', 60, 1.5, 51.5, 'doorstep'
PIECES = ((-1.5, 16.5), (15, 33), (31.5, 45.5), (44, 51.5))  # the tool does 10 seconds at most
HOPS = (15, 18, 35, 47); PASSES = dict(aboli=HOPS, mogra=HOPS); LANDS = dict(aboli=[], mogra=[])
GROOVE, SNAP = (.022, 2.5, -2.), 1.3


def frame_of(beat): return round((LEAD + beat) * BEAT * FPS)


def go(p, x, z=0.):
    """the same pose somewhere else on the floor: x to her left, z towards us, metres on a person"""
    d = ry(-p.turn) @ np.array([x, 0, z]); m = lambda q: (q[0] + d[0], q[1], q[2] + d[2]); return replace(p, hips=m(p.hips), lf=replace(p.lf, at=m(p.lf.at)), rf=replace(p.rf, at=m(p.rf.at)))


# ---- hands ----
def tap(s, out=0.): return one(s, -.040, -.075 + out * .3, .170 + out, (0, 0, -1), (-1, .25, 0), (1, -.1, .10), on='' if out else 'chest')
def fist(s, high): return one(s, .30, -.30 + high, .10 + high * .3, (-1, 0, 0), (0, -.2 + high, 1), (.7, -.4, -.8), 'closed')
STAMP = both(hip('l'), hip('r'))
def hold(s): return one(s, .545, -.02, .06, (0, -1, .2), (1, -.1, .1), (.2, -1, -.3), 'soft')                 # out to the other one's hand
def clasp(s, back): return one(s, .50, -.13, .08, (0, 0, back), (.75, -.66, 0), (.3, -1, -.3), 'closed')          # round the other one's hand: one palm looks back, the other one forward, the hands cross
# ---- bodies. s: the leg that carries her ----
def trot(s, turn, look=0, **k):                             # one step of the run: the other knee is high
    q = Pose(hips=(.02, -.045, .03), turn=turn, tilt=(9, 0), chest=(3, 0, 0), head=(-7, 0, look), lf=Foot((.065, 0, -.02), 4, 14), rf=Foot((-.085, .27, .20), 4, 34)); return (q if s == 'l' else flip(q.but(turn=-turn, head=(-7, 0, -look)))).but(**k)
def patter(s, **k):                                        # the same way in quick small steps: low, to the front, knees out
    q = Pose(hips=(.03, -.20, -.03), tilt=(12, 0), chest=(-2, -7, 0), head=(-8, 9, 0), lf=Foot((.15, 0, 0), 36), rf=Foot((-.20, .15, .04), 40, 24)); return (q if s == 'l' else flip(q)).but(**k)
def stand(tip=0, **k): return Pose(hips=(0, -.05, 0), tilt=(2, 0), chest=(-3, 0, 0), head=(0, tip, 0), lf=Foot((.12, 0, 0), 18), rf=Foot((-.12, 0, 0), 18)).but(**k)
def knee(s, **k):                                           # before a stamp
    q = Pose(hips=(-.07, -.05, 0), tilt=(3, 4), chest=(0, -6, 0), head=(4, 4, 0), rf=Foot((-.10, 0, 0), 20), lf=Foot((.17, .36, .20), 22, 12)); return (q if s == 'l' else flip(q)).but(**k)
def stamp(s, **k):                                          # low and wide, the weight goes into the foot that came down
    q = Pose(hips=(.05, -.23, -.04), tilt=(13, -4), chest=(6, 6, 0), head=(-8, -6, 0), lf=Foot((.24, 0, .04), 34), rf=Foot((-.22, 0, -.02), 34)); return (q if s == 'l' else flip(q)).but(**k)
def slide(s, deep=.34, long=.60, **k):                      # deep on one leg, the other one long: the long foot draws a line
    q = Pose(hips=(-.17, -deep, -.02), tilt=(9, 6), chest=(2, 10, 0), head=(-6, 0, 22), lf=Foot((long, 0, .08), 26, 0, (.3, .4, 1)), rf=Foot((-.22, 0, -.02), 42, 0, (-.75, 0, 1))); return (q if s == 'r' else flip(q)).but(**k)
def dip(**k): return Pose(hips=(0, -.21, -.03), tilt=(15, 0), chest=(10, 0, 0), head=(-12, 0, 0), lf=Foot((.12, 0, 0), 16), rf=Foot((-.12, 0, 0), 16)).but(**k)
def air(up=.22, **k): return Pose(hips=(0, up, .02), tilt=(3, 0), chest=(-4, 0, 0), head=(-6, 0, 0), lf=Foot((.10, up + .13, -.15), 8, 44), rf=Foot((-.10, up + .13, -.15), 8, 44)).but(**k)
OPEN = dict(lf=Foot((.52, .42, .04), 40, 30), rf=Foot((-.52, .42, .04), 40, 30))
LEAP = dict(lf=Foot((.09, .42, .46), 4, 12), rf=Foot((-.09, .50, -.46), 4, 72))
ONE_LEG = Pose(hips=(-.055, -.07, 0), tilt=(4, 5), chest=(-2, -9, 0), head=(-4, 6, 0), rf=Foot((-.085, 0, 0), 14), lf=Foot((.13, .42, .24), 14, 18), **STOP)          # caught by the shadow


def phrase(b, x, way, faster=False):
    """twelve beats. way -1: the run goes to her right (our left). x: where it starts. faster: the second half of the run is three steps a beat, arms wide. -> keys and where she is afterwards"""
    out, step, turn = [], .20, 62 * way; near, far = ('r', 'l') if way < 0 else ('l', 'r')
    for i in range(8): out.append((b + i / 2, go(trot('rl'[i % 2] if way < 0 else 'lr'[i % 2], turn, -34 * way, **both(hip(near), flick(far))), x + way * step * i)))
    if faster: out[4:] = [(round(b + 2 + i / 3, 3), go(patter('lr'[i % 2] if way > 0 else 'rl'[i % 2], **WIDE), x + way * step * (4 + i * 2 / 3))) for i in range(6)]
    x += way * step * 7.6; T, O = both(tap('r'), hip('l')), both(tap('r', .15), hip('l'))
    out += [(b + 4, go(stand(8, **T), x)), (b + 4.5, go(stand(0, **O), x)), (b + 5, go(stand(8, **T), x)), (b + 5.55, go(knee(near, **STAMP), x)), (b + 6, go(stamp(near, **STAMP), x)), (b + 6.55, go(knee(far, **STAMP), x)), (b + 7, go(stamp(far, **STAMP), x))]
    out += [(b + 8, go(slide(near, **both(hip(near), flick(far))), x)), (b + 9.2, go(slide(near, .30, .46, **WIDE), x)), (b + 10, go(stamp(far, hips=(0, -.17, -.02), tilt=(6, 0), chest=(-2, 0, 0), head=(0, 0, 0), **STOP), x)), (b + 10.6, go(dip(**STOP), x)), (b + 11, go(air(.24, **STOP), x))]; return out, x


CLOSER = .07                                                # each one this much nearer to the other while they run hand in hand, metres on a person
HELD = (40, 43.5)
A, X = phrase(4, .75, -1); B, Y = phrase(24, -.30, 1, faster=True)
def dance(who):
    m = 1 if who == 'mogra' else -1; inner, outer = ('r', 'l') if m > 0 else ('l', 'r')          # Mogra stands on our right, her right hand is next to Aboli
    HAND = both(clasp(inner, m), hip(outer)); keys = [(-1.5, stand(**WIDE)), (-.62, air(.30, **WINGS)), (0, Pose(hips=(0, -.36, -.05), tilt=(16, 0), chest=(8, 0, 0), head=(-14, 0, 0), lf=Foot((.24, 0, 0), 38), rf=Foot((-.24, 0, 0), 38), **PRESS)),
        (1, stand(6, **both(tap('r'), hip('l')))), (2, stand(0, **STOP)), (3, go(stand(0, head=(6, 0, 38), **WINGS), .35)), (3.5, go(trot('l', -30, 20, **both(hip('r'), flick('l'))), .60))]
    keys += A; x = X; keys += [(16, go(trot('l', 45, -20, **WINGS), x + .06)), (16.5, go(trot('r', 45, -20, **WINGS), x + .20)), (17, go(trot('l', 45, -20, **WINGS), x + .34)), (17.5, go(dip(turn=30, **WINGS), x + .40)), (18, go(air(.30, turn=30, **LEAP, **HIGH), x + .62))]; x += .80
    # out of the cloud: she who is brave turns once around herself, she who is shy looks what the powder did to her hands
    keys += [(19, go(stamp('l', **WINGS), x)), (20, go(stand(0, **HIGH), x)), (21, go(stand(0, turn=0, head=(0, 0, -30 * m), **both(flick(outer), hip(inner))), x))] if m > 0 else [(19, go(stamp('l', **WINGS), x)), (20, go(stand(0, head=(22, 0, 0), **LOOK_AT_HANDS), x)), (21, go(stand(0, head=(6, 0, 34), **LOOK_AT_HANDS), x))]
    keys += [(22, go(stand(10 * m, **both(tap('r'), hip('l'))), x)), (23, go(stand(0, **STAMP), -.16)), (23.5, go(trot('r', 40, -20, **both(hip('l'), flick('r'))), -.28))]
    keys += B; x = Y; F = go(ONE_LEG.but(head=(-4, 6, 26 * -m)), x); keys += [(35.6, F), (39.4, F)]
    for i in range(8): keys.append((40 + i / 2, go(trot('lr'[i % 2], 0, -14 * m, **HAND), x - .10 * i - CLOSER * m, .16 * i)))
    x, z = x - .75, 1.20; keys += [(44, go(stand(0, hips=(0, .01, 0), head=(-10, 0, 0), lf=Foot((.11, 0, 0), 12, 24), rf=Foot((-.11, 0, 0), 12, 24), **HIGH), x, z)), (45.4, go(stand(0, head=(-8, 0, 0), **HIGH), x, z)), (46.35, go(dip(hips=(0, -.30, -.05), **WINGS), x, z)), (47, go(air(.40, **OPEN, **HIGH), x, z)),
        (48, go(Pose(hips=(0, -.40, -.05), tilt=(18, 0), chest=(10, 0, 0), head=(-14, 0, 0), lf=Foot((.25, 0, 0), 38), rf=Foot((-.25, 0, 0), 38), **PRESS), x, z)), (49.5, go(stand(6 * m, head=(8, 6 * m, 0), **both(tap('r'), hip('l'))), x, z)), (51.5, go(stand(-6 * m, head=(4, -6 * m, -20 * m), **both(tap('r'), hip('l'))), x, z))]
    return keys


LOOK_AT_HANDS = dict(lh=Hand((.13, -.12, .36), (0, 1, -.3), (-.3, .1, 1), (.7, -1, 0), 'soft'), rh=Hand((-.13, -.12, .36), (0, 1, -.3), (.3, .1, 1), (-.7, -1, 0), 'soft'))
WHO = {w: dance(w) for w in ('aboli', 'mogra')}
# the slide carries them (the powder is slippery): metres on the doll, 4 cm and back in the pause after the leap and before the last run
def way(x): return [(-1.5, x, 0, 0), (12, x, 0, 0), (13.4, x + .042, 0, 0), (32, x + .042, 0, 0), (33.4, x, 0, 0), (51.5, x, 0, 0)]
PATH = dict(aboli=way(-.060), mogra=way(.060))
LOOKS = dict(aboli=[(-2, 'ahead'), (1, 'her'), (2, 'lens'), (3, 'down'), (4, 'ahead'), (8, 'lens'), (12, 'down'), (14, 'lens'), (16, 'ahead'), (20, 'down'), (21, 'her'), (22, 'lens'), (24, 'ahead'), (28, 'lens'), (32, 'down'), (34, 'lens'), (36, 'up'), (40, 'her'), (42, 'lens'), (44, 'up'), (48, 'down'), (49.5, 'her')],
             mogra=[(-2, 'ahead'), (1, 'lens'), (3, 'down'), (4, 'ahead'), (8, 'lens'), (12, 'down'), (14, 'lens'), (16, 'ahead'), (20, 'lens'), (24, 'ahead'), (28, 'lens'), (32, 'down'), (34, 'lens'), (36, 'up'), (40, 'her'), (42, 'lens'), (44, 'up'), (48, 'down'), (49.5, 'her')])
BLINKS = dict(aboli=(3, 12, 20, 28, 40, 48), mogra=(3, 12, 22, 28, 40, 49))
MOODS = {w: [(35, {}), (36, dict(browL=.8, browR=.8)), (40, {})] for w in ('aboli', 'mogra')}
# held in every picture, not only at the keys (grip.py): the last run hand in hand
GRIPS = [(*HELD, 'aboli', 'Left', ('mogra', 'Right'))]
