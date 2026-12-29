"""Verse 3, 2:25 to 2:37, on the doorstep: hardly a step. Beats count from beat 1 of bar 72.
They sit at the edge of the pattern, out of breath. Mogra gets up with a white flower as big as her head (6), walks round behind Aboli (9 to 13) and puts it into her bun (15). Aboli stands up; one small step, the ankle bells ring (18.5).
And on the word smile (21.5) the painted smile becomes a real one."""
import pathlib, sys
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
from chorus1 import BEAT, FPS, both, chest, hip, one, show, two
from doorstep import dip, stand
from pose import Foot, Hand, Pose, flip

NAME, BAR, LEAD, LAST, FLOOR = 'flower', 72, 1.5, 27.5, 'doorstep'
PIECES = ((-1.5, 10), (8.5, 19), (17.5, 27.5)); NEAR = .38          # Mogra stands right behind her
PASSES = dict(aboli=(), mogra=()); LANDS = dict(aboli=[], mogra=[])
GROOVE, SNAP = (0., 2.5, -2.), .9
CARRY = two(.105, -.16, .34, (-1, .15, .1), (-.1, .15, 1), (.8, -1, -.3), 'cup')          # both hands round the big flower
PUT = two(.10, -.28, .36, (-1, 0, .1), (-.1, -.1, 1), (.8, -1, -.2), 'cup')
KNEES = two(.135, -.24, .36, (0, -1, .2), (-.2, -.1, 1), (.9, -.2, -.5), 'soft')
SIT = dict(hips=(0, -.80, -.06), tilt=(-9, 0), chest=(12, 0, 0), lf=Foot((.11, 0, .52), 8, 0, (.15, 1, .6)), rf=Foot((-.13, 0, .45), 10, 0, (-.15, 1, .6)))


def frame_of(beat): return round((LEAD + beat) * BEAT * FPS)
def step(s, at, **k):                                       # a slow step: the body is over leg s, the other heel comes up
    x, z, turn = at; import math; c, n = math.cos(math.radians(turn)), math.sin(math.radians(turn)); q = Pose(hips=(.045, -.035, .02), tilt=(3, -2), chest=(0, 2, 0), lf=Foot((.075, 0, .10), 10), rf=Foot((-.085, .03, -.20), 12, 40)); q = q if s == 'l' else flip(q)
    r = lambda p: (p[0] + c * x - n * z, p[1], p[2] + n * x + c * z); return q.but(turn=turn, hips=r(q.hips), lf=Foot(r(q.lf.at), q.lf.toe, q.lf.heel), rf=Foot(r(q.rf.at), q.rf.toe, q.rf.heel), **k)


def dance(who):
    if who == 'aboli':
        S = Pose(**SIT, head=(4, 0, 0), **KNEES); up = both(show('l'), hip('r')); H = both(chest('r'), one('l', .27, -.36, .10, (-1, 0, .1), (0, -1, .2), (.5, 0, -1)))
        return [(-1.5, S), (1, S.but(chest=(8, 0, 0))), (2.5, S.but(chest=(14, 0, 0))), (4, S.but(chest=(8, 0, 0))), (6, S.but(chest=(11, 0, 0), head=(0, 0, 26))), (9, S.but(head=(0, 0, 26))), (12, S.but(head=(2, 0, 0))), (15.2, S.but(chest=(9, 0, 0), head=(-4, 0, 0))), (16.4, Pose(hips=(0, -.45, .12), tilt=(30, 0), chest=(12, 0, 0), head=(-20, 0, 0), lf=Foot((.10, 0, .34), 8), rf=Foot((-.10, 0, .22), 8, 20), **KNEES)),
                (17.3, stand(0, hips=(0, -.03, .28), lf=Foot((.09, 0, .32), 14), rf=Foot((-.09, 0, .26), 14), **H)), (18.1, stand(0, hips=(-.05, -.04, .30), lf=Foot((.09, .13, .46), 10, 10), rf=Foot((-.09, 0, .26), 14), **H)), (18.6, stand(0, hips=(.03, -.05, .40), lf=Foot((.09, 0, .52), 12), rf=Foot((-.09, 0, .26), 14, 20), **H)), (20, stand(4, hips=(.02, -.03, .42), lf=Foot((.09, 0, .50), 14), rf=Foot((-.09, 0, .40), 14), **H)), (21.5, stand(5, hips=(.02, -.03, .42), head=(0, 1, 1), lf=Foot((.09, 0, .50), 14), rf=Foot((-.09, 0, .40), 14), **H)), (23, stand(5, hips=(.02, -.03, .42), head=(-6, 4, -9), lf=Foot((.09, 0, .50), 14), rf=Foot((-.09, 0, .40), 14), **H)), (27.5, stand(-3, hips=(-.02, -.03, .42), head=(-6, -3, -4), lf=Foot((.09, 0, .50), 14), rf=Foot((-.09, 0, .40), 14), **H))]
    S = Pose(**SIT, head=(4, 0, 0), **KNEES)
    keys = [(-1.5, S.but(chest=(14, 0, 0))), (1, S.but(chest=(9, 0, 0))), (3, S.but(chest=(13, 0, 0), head=(4, 0, -20))), (4.6, S.but(chest=(10, 0, 0), head=(8, 0, 30))), (5.6, Pose(hips=(0, -.45, .10), tilt=(30, 0), chest=(16, 0, 0), head=(-14, 0, 0), lf=Foot((.10, 0, .32), 8), rf=Foot((-.10, 0, .20), 8, 20), **CARRY)), (6.8, stand(0, hips=(0, -.03, .26), head=(12, 0, 0), lf=Foot((.09, 0, .30), 14), rf=Foot((-.09, 0, .22), 14), **CARRY)), (8.4, stand(0, hips=(0, -.03, .26), head=(4, 0, -26), lf=Foot((.09, 0, .30), 14), rf=Foot((-.09, 0, .22), 14), **CARRY))]
    # round behind Aboli: x to our right, z towards us, metres on a person, counted from her own place
    for i, (x, z, t) in enumerate(((.10, .10, 150), (.12, -.22, 185), (-.02, -.50, 220), (-.32, -.64, 262), (-.66, -.70, 290), (-.95, -.62, 330))): keys.append((9.2 + i * .75, step('lr'[i % 2], (x, z, t), head=(4, 0, 0), **CARRY)))
    B = dict(turn=360, lf=Foot((.08, 0, 0), 14), rf=Foot((-.08, 0, 0), 14)); there = lambda p: p.but(hips=(p.hips[0] - 1.27, p.hips[1], p.hips[2] - .52), lf=Foot((p.lf.at[0] - 1.27, 0, p.lf.at[2] - .52), p.lf.toe, p.lf.heel), rf=Foot((p.rf.at[0] - 1.27, 0, p.rf.at[2] - .52), p.rf.toe, p.rf.heel))
    H = both(hip('r'), hip('l')); return keys + [(14, there(Pose(hips=(0, -.05, 0), tilt=(6, 0), head=(12, 0, 0), **B, **CARRY))), (15, there(Pose(hips=(0, -.15, -.06), tilt=(24, 0), chest=(6, 0, 0), head=(6, 0, 0), **B, **PUT))), (15.7, there(Pose(hips=(0, -.13, -.05), tilt=(21, 0), chest=(6, 0, 0), head=(6, 0, 0), **B, **PUT))), (17.2, there(Pose(hips=(0, -.03, 0), head=(4, 8, 0), **B, **H))), (27.5, there(Pose(hips=(.02, -.03, 0), head=(2, -8, 0), **B, **H)))]


WHO = {w: dance(w) for w in ('aboli', 'mogra')}
PATH = dict(aboli=[(-1.5, -.055, 0, 0)], mogra=[(-1.5, .055, 0, 0)])
LOOKS = dict(aboli=[(-2, 'ahead'), (6, 'her'), (12, 'ahead'), (15, 'up'), (18, 'down'), (20, 'ahead'), (22, 'lens')], mogra=[(-2, 'ahead'), (3, 'her'), (4.6, 'down'), (8, 'her'), (17, 'her')])
BLINKS = dict(aboli=(1, 5.8, 11, 15.4, 19.2, 21.1, 24.6), mogra=(2, 6.4, 12, 16.6, 23))
# Up to the word smile (21.5) both wear the painted smile. A blink and lifted brows, as if she were surprised, then the mouth follows and the eyes smile with it; Mogra half a beat later, because she sees it
# the open, happy smile grows over .8 s from the word on: corners first, then the lips part and the cheeks push the lids up
OPENING = (dict(smile=.65, aa=.05, squintL=.12, squintR=.12, browL=.55, browR=.55), dict(smile=.9, aa=.13, squintL=.22, squintR=.22, browL=.5, browR=.5))
REAL = dict(smile=1., aa=.18, squintL=.3, squintR=.3, browL=.45, browR=.45)
def grow(beat): return [(beat, OPENING[0]), (beat + .45, OPENING[1]), (beat + .9, REAL)]
MOODS = dict(aboli=[(21.4, dict(browL=.6, browR=.6)), *grow(22.2)], mogra=grow(22.8))
