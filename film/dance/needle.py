"""The band alone, 1:13.2 to 1:19.8: he comes in for a glass of water. Beats count from beat 1 of bar 37.
Light from the door: both heads turn (0 to 2). Two leaps bring them to the middle of the record, back to back (Mogra's first goes straight up, over the needle arm, her second all the way in), and they freeze like the figures of a music box, one foot forward on the edge of the label, while the record turns on (3.9 to 11.2).
The needle passes Aboli's toes at 4.5 and 8.5, Mogra's at 6.5 and 10.5, each time closer (moves.needle). Their heads follow it slowly, their chests breathe, nothing else;
at 10 Mogra draws her toes back just before it is there. The needle hangs under a cartridge 6 mm wider to each side: that one, not the tip, is what nearly touches. He turns away: one hop (12)."""
import pathlib, sys
from dataclasses import replace
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
import numpy as np
from chorus1 import BEAT, FPS, HIGH, STOP, WINGS, both, flick, hip, over, two
from doorstep import LEAP, air, dip, stand
from pose import Foot, Pose, flip

NAME, BAR, LEAD, LAST, FLOOR = 'needle', 37, 1.5, 14, 'label'
PIECES = ((-1.5, 14),); NEAR = .30                          # back to back
PASSES = dict(aboli=(0, 2.2, 3.2, 12), mogra=(2, 3.25, 12)); LANDS = dict(aboli=[], mogra=[])
GROOVE, SNAP = (.010, 2.5, -2.), 1.3
FIGURE = Pose(hips=(-.03, -.015, 0), tilt=(1, 2), chest=(-3, -5, 0), head=(-3, 4, 0), rf=Foot((-.05, 0, 0), 26), lf=Foot((.07, 0, .055), 30, 40, (.3, 0, 1)), **both(over('l'), hip('r')))          # cabinet.py's figure: one arm a curve above the head, one foot on its tip
LOW_ARMS = two(.085, -.31, .235, (0, .5, -1), (-.8, -.6, .1), (1, .1, -.1))          # a round low ring, the hands almost meet: nothing in front of a face
FROZEN = Pose(hips=(-.05, -.045, 0), tilt=(1, 2), chest=(-3, -4, 0), head=(-2, 3, 0), rf=Foot((-.07, 0, -.02), 24), lf=Foot((.045, 0, .125), 6), **LOW_ARMS)          # the weight on the back foot; the other one stands forward, flat, its toes at the label's edge
FREEZE, THAW, KEYS, DRAWN = 3.9, 11.2, 29, .030          # KEYS steps between the two; DRAWN: metres on a person Mogra's toes go back
HEADS = dict(aboli=((3.9, 0), (4.1, -20), (5.3, 24), (6.6, 0), (7.9, -14), (9.3, 34), (10.6, 0)), mogra=((3.9, 0), (6.1, -20), (7.3, 24), (8.6, 0), (9.0, -8), (9.9, -34), (10.4, -14), (11.2, 0)))          # degrees to her left: the needle comes from her right and goes to her left


def frame_of(beat): return round((LEAD + beat) * BEAT * FPS)


LOW = dip(hips=(0, -.24, -.03), **WINGS)
BACK = dict(lf=Foot((.12, 0, -.035), 16), rf=Foot((-.12, 0, -.035), 16))          # a little back at the end: the needle is close by then
OVER = air(.42, lf=Foot((.10, .60, -.10), 8, 40), rf=Foot((-.10, .60, -.10), 8, 40), **HIGH)          # high over the arm, both feet drawn up
INTO = dict(aboli=[(2.2, air(.26, **LEAP, **HIGH)), (2.7, LOW), (3.2, air(.24, **HIGH))], mogra=[(2, OVER), (2.6, LOW), (3.25, air(.28, **LEAP, **HIGH))])


def frozen(who, beat):
    """the doll at this beat of the freeze: her head, a breath every four beats, and once her toes"""
    turn = float(np.interp(beat, *zip(*HEADS[who]))); breath = 1.2 * np.sin(np.pi * (beat - FREEZE) / 2); q = FROZEN if who == 'aboli' else flip(FROZEN); q = q.but(chest=(q.chest[0] - breath, *q.chest[1:]), head=(q.head[0] + breath, q.head[1], turn))
    back = DRAWN * float(np.interp(beat, (9.75, 10.1), (0, 1))) if who == 'mogra' else 0; return q.but(rf=replace(q.rf, at=(q.rf.at[0], 0, q.rf.at[2] - back))) if back else q


HELD = [float(b) for b in np.linspace(FREEZE, THAW, KEYS + 1)]; STILL = tuple((b, b) for b in HELD)          # keys this close leave the dance tool no room for a step, and at each one she is exactly the pose


def dance(who):
    m = 1 if who == 'mogra' else -1; last = frozen(who, THAW); quick = dict(hips=(0, -.24, -.03))
    keys = [(-1.5, stand(**STOP)), (-.6, dip(**STOP)), (0, air(.28, **STOP))] if who == 'aboli' else [(-1.5, stand(**STOP)), (-.4, dip(**STOP)), (.1, stand(0, **STOP))]
    keys += [(.75, dip(hips=(0, -.12, 0), head=(-4, 0, -34), **STOP)), (1.35, dip(head=(-4, 0, -34), **quick, **WINGS)), *INTO[who]]
    return keys + [(b, frozen(who, b)) for b in HELD] + [(11.6, dip(**quick, **WINGS).but(lf=last.lf, rf=last.rf)), (12, air(.30, **HIGH)), (12.6, LOW.but(**BACK)), (14, stand(0, **BACK, **WINGS))]


WHO = {w: dance(w) for w in ('aboli', 'mogra')}
OUT, EDGE = .022, .0007          # metres on the doll: how far from the middle they stand; how thick the label is
def way(m, *into): return [(-1.5, .120 * m, 0, -14 * m), *into, (3.65, OUT * m, 0, 90 * m, EDGE), (11.6, OUT * m, 0, 90 * m, EDGE), (12.4, .019 * m, 0, 90 * m, EDGE), (14, .019 * m, 0, 90 * m, EDGE)]          # m: -1 for Aboli, 1 for Mogra. To the middle; there each looks away from the other
# the needle arm sweeps over Mogra's side from beat 1.8 to 2.8, from outside inwards. She waits outside, where it has gone by at 2.3
PATH = dict(aboli=way(-1, (1.7, -.120, 0, 14), (2.65, -.066, 0, -20), (2.8, -.066, 0, -20)), mogra=way(1, (1.7, .120, 0, -14), (2.4, .124, 0, 4), (2.9, .124, 0, 14)))
LOOKS = dict(aboli=[(-2, 'lens'), (.6, 'ahead'), (4.1, 'right'), (4.5, 'down'), (5, 'left'), (6, 'ahead'), (8, 'right'), (8.9, 'left'), (10.2, 'ahead'), (12, 'down'), (13, 'ahead')],
             mogra=[(-2, 'lens'), (.6, 'ahead'), (6.1, 'right'), (6.5, 'down'), (7, 'left'), (8, 'ahead'), (9.2, 'right'), (10.3, 'down'), (10.9, 'left'), (12, 'down'), (13, 'ahead')])          # only the eyes hurry after the needle
BLINKS = dict(aboli=(.4, 12.8), mogra=(.5, 12.7))
MOODS = {w: [(.5, {}), (.9, dict(browL=.8, browR=.8)), (11.5, dict(browL=.8, browR=.8)), (12.5, {})] for w in WHO}
