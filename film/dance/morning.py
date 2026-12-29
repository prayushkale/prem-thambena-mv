"""The last morning, 3:22.6 to the end, behind the glass: dolls again. Beats count from beat 1 of bar 101.
He kneels before them and looks at last. Nothing moves, not a hand, not a lid. On the very last beat Aboli shuts one eye: a wink, and the film is over (picture 5048 is beat 15.3)."""
import pathlib, sys
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
from chorus1 import BEAT, FPS, both
from palm import DOLL, side
from pose import Pose

NAME, BAR, LEAD, LAST, FLOOR = 'morning', 101, 0, 16, 'cabinet'
PIECES = ((0, 16),)
PASSES = dict(aboli=(), mogra=()); LANDS = dict(aboli=[], mogra=[])
GROOVE, SNAP = 0, .85                                       # not even a bounce
STILL = ((0, 16),)                                          # dolls from the first picture to the last


def frame_of(beat): return round((LEAD + beat) * BEAT * FPS)


D = Pose(**DOLL, **both(side('l'), side('r')))
WHO = {w: [(0, D), (16, D)] for w in ('aboli', 'mogra')}
PATH = dict(aboli=[(0, -.058, 0, 0)], mogra=[(0, .066, .004, -10)])          # where they stood on the first evening
LOOKS = dict(aboli=[(-1, 'ahead'), (13.9, 'lens')], mogra=[(-1, 'ahead')])
BLINKS = dict(aboli=(), mogra=())
MOODS = dict(aboli=[(13.9, {}), (14.8, dict(blinkL=1, smile=.75, browR=.5))], mogra=[(0, {})])          # one eye alone: a mood may name blinkL, look.py eases it over 8 pictures. It stays shut to the last picture
