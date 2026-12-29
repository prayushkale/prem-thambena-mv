"""Your palm there, my palm here, 1:36 to 1:43.5, behind the glass of the showcase. Beats count from beat 1 of bar 48.
They are back just in time and stand like dolls. He leans on the glass with one hand and looks the other way. One hand moves and nothing else (5 to 9): Aboli's palm meets his from the inside.
Then her other hand goes to her own heart (13), and she listens."""
import importlib.util, pathlib, sys
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
import numpy as np
import arm, moves, song
from chorus1 import BEAT, FPS, both, one
from pose import Foot, Hand, I, Pose, rx, ry, solve

NAME, BAR, LEAD, LAST, FLOOR = 'palm', 48, 1.5, 18.5, 'cabinet'
PIECES = ((-1.5, 11), (9.3, 18.5))
PASSES = dict(aboli=(), mogra=()); LANDS = dict(aboli=[], mogra=[])
GROOVE, SNAP = (0., 2.5, -2.), .85                          # she holds her breath
DOLL = dict(hips=(-.012, -.012, 0), tilt=(1, 2), chest=(0, -3, 0), lf=Foot((.10, 0, .05), 22), rf=Foot((-.09, 0, -.01), 20))
def side(s): return one(s, .235, -.42, .10, (-1, 0, .1), (-.05, -1, .25), (.6, .1, -1))
SPREAD = (dict(Index=(0, 1, 0), Middle=(0, 1, 0), Ring=(0, 1, 0), Pinky=(0, 1, 0)), (11, 2, -8, -19), ((.62, .78, .06), (.70, .70, .04), (.74, .66, .02)))          # a hand pressed flat on glass, for wear.py's SHAPES
if importlib.util.find_spec('scipy'): importlib.import_module('wear')          # not in Blender: it has no scipy, and doesn't bend fingers
for _m in ('__main__', 'wear'): getattr(sys.modules.get(_m), 'SHAPES', {}).setdefault('spread', SPREAD)
GAP, TILT = .0015, (13, -4)                                 # measured on her real hands: from where grip.py thinks their skin is to the pane, metres on the doll; and how far a hand must nod and turn so that heel and all five fingers touch
def flat_on(p, s, at, stands):
    """-> this hand of pose p flat on a pane that faces her, however she leans. at: where on it, stands: where she stands (x, y, up), metres on the doll from the middle of the floor"""
    R, P = solve(p); C = R[I['Chest']]; mid = P[I['Chest']] + C @ [0, .20, .02]; sg = 1 if s == 'l' else -1; skin = np.array([at[0] - stands[0], at[2] - stands[2], stands[1] - at[1]]) / arm.SMALL
    H = ry(TILT[1] * sg) @ rx(TILT[0]); palm, tips = H @ [0, 0, 1.], H @ [sg * .06, 1., 0]; own = lambda q: tuple(float(k) for k in C.T @ q)
    return {s + 'h': Hand(own(skin - .012 * palm - .085 * tips - mid), own(palm), own(tips), (sg * .8, -1, -.35), 'spread')}
STANDS = -.058, -.090, -.0165                               # Aboli: down from the red stand, her heels clear of its front
MEET = -.0469, .1064                                        # her palm on the pane: to our right, and above the red stand. His hand lies against it from outside (him.py)
def meets(beat): return moves.on_pane(*MEET, song.time_of(48, 1 + beat) * song.FPS, GAP)

def heart(s): return one(s, .03, -.13, .17, (0, 0, -1), (-1, .30, 0), (.7, -1, .1), 'flat', on='chest')          # the whole palm on the heart, not on the shoulder; the elbow hangs


def frame_of(beat): return round((LEAD + beat) * BEAT * FPS)


def dance(who):
    if who == 'mogra': D = Pose(**DOLL, **both(side('l'), side('r'))); return [(-1.5, D), (0, D), (9, D), (18.5, D)]
    D = Pose(**DOLL, head=(0, 0, 0), **both(side('l'), side('r'))); half = one('l', .20, -.14, .20, (-.3, .2, .8), (-.05, .7, .6), (.6, -.8, -.4), 'soft'); T = lambda **k: (lambda p: p.but(**flat_on(p, 'l', meets(10), STANDS)))(D.but(**k)); H = lambda **k: T(**k, **heart('r'))
    return [(-1.5, D), (0, D), (5, D), (7, D.but(head=(-2, 0, 0), **both(half, side('r')))), *((b, T(head=(-6, 0, 10))) for b in (8.8, 10, 11.2, 12.4)), (14, H(head=(4, 6, 6))), (18.5, H(head=(6, 8, 6)))]


WHO = {w: dance(w) for w in ('aboli', 'mogra')}
GRIPS = [(8.8, 18.5, 'aboli', 'Left', meets)]              # it stays there
PATH = dict(aboli=[(-1.5, *STANDS[:2], 0, STANDS[2])], mogra=[(-1.5, .066, .004, -10)])          # Aboli stands down from the red stand, an arm's length from the glass
LOOKS = dict(aboli=[(-2, 'ahead'), (5, 'up'), (12.6, 'down')], mogra=[(-2, 'ahead'), (6, 'her'), (7.5, 'ahead'), (13.5, 'her')])
BLINKS = dict(aboli=(4.8, 12.6, 16), mogra=(5.8,))
MOODS = {w: [(0, {})] for w in WHO}
