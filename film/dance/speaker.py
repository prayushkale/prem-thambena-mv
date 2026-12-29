"""Chorus 2, 1:43.5 to 1:59.7, on the cloth of the open radio's loudspeaker. Beats count from beat 1 of bar 52.
The drum throws them up on every second beat, and they come down in the signs of the chorus, right on the words: love (heart), won't stop (palms), I hide it (hands before the face), dhak dhak (two stamps),
my mind does not listen (ears). Then they fly in turn, like scales, and one last beat throws both out of the picture."""
import pathlib, sys
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
from chorus1 import BEAT, EARS, FPS, HEART, HIDE, HIGH, PEEK, PRESS, SKY, STOP, WIDE, WINGS, both, flick, hip, over
from doorstep import LEAP, OPEN, STAMP, air, dip, knee, stamp, stand, tap
from pose import Foot, Pose

NAME, BAR, LEAD, LAST, FLOOR = 'speaker', 52, 1.5, 33.5, 'speaker'
PIECES = ((-1.5, 16.5), (15, 33.5))
GROOVE, SNAP = (.022, 2.5, -2.), 1.3
TUCK = dict(lf=Foot((.10, .40, -.10), 14, 40), rf=Foot((-.10, .40, -.10), 14, 40))
# when the cloth throws her: (she leaves it, she is back, metres she flies higher than she could jump)
BOTH = [(0, 2, .05), (2.3, 4, .05), (4.3, 6, .055), (6.3, 8, .055), (10.3, 12, .06), (12.3, 14, .055), (14.3, 16, .06), (16.3, 17.6, .03)]
THROWS = dict(aboli=[*BOTH, (23.2, 24.8, .07), (25.2, 26.8, .07), (27.2, 29, .06)], mogra=[*BOTH, (22.4, 24, .07), (24.3, 26, .07), (26.3, 28, .07)])


def frame_of(beat): return round((LEAD + beat) * BEAT * FPS)
def low(**k): return Pose(hips=(0, -.33, -.04), tilt=(12, 0), chest=(4, 0, 0), head=(-10, 0, 0), lf=Foot((.19, 0, .02), 34), rf=Foot((-.19, 0, .02), 34)).but(**k)


def dance(who):
    m = 1 if who == 'mogra' else -1; a = who == 'aboli'; up = lambda t: next((x + y) / 2 for x, y, _ in THROWS[who] if x < t < y)
    keys = [(-1.5, stand(**WINGS)), (-.5, dip(hips=(0, -.30, -.05), **WINGS)), (up(1), air(.30, **OPEN, **HIGH))]
    keys += [(2, low(**HEART)), (up(3), air(.26, **TUCK, **HEART)), (4, low(**STOP)), (up(5), air(.30, **OPEN, **WIDE)), (6, low(turn=20 * m, **HEART)), (up(7), air(.28, turn=-20 * m, **LEAP, **HIGH))]
    keys += [(8, low(**HIDE)), (9, stand(5 * m, **HIDE)), (9.8, dip(**HIDE)), (up(11), air(.30, **TUCK, **HIDE)), (12, low(**PEEK)), (up(13), air(.30, **OPEN, **WIDE)), (14, low(**HEART)), (up(15), air(.32, **LEAP, **HIGH)), (16, low(**STOP)), (up(17), air(.22, **STAMP))]
    keys += [(17.75, low(**STAMP)), (18.4, knee('l', **STAMP)), (18.9, stamp('l', **STAMP)), (19.4, knee('r', **STAMP)), (19.9, stamp('r', **STAMP)), (20.7, stand(6, **both(tap('r'), hip('l'))))]
    keys += [(21.6, stand(0, head=(6, 9 * m, 0), **EARS))]
    if a:
        keys += [(22.3, stand(0, head=(6, 9, 16), **EARS)), (22.9, stand(0, head=(6, -9, -16), **EARS)), (up(24), air(.30, **OPEN, **HIGH)), (24.95, low(**WIDE)), (up(26), air(.32, **LEAP, **HIGH)), (26.95, low(turn=-15, **WIDE)), (up(28), air(.30, head=(-14, 0, 0), **TUCK, **SKY)), (29.1, low(hips=(0, -.40, -.05), **PRESS))]
    else:
        keys += [(22.2, low(**EARS)), (up(23), air(.30, **OPEN, **HIGH)), (24.1, low(**WIDE)), (up(25), air(.32, **LEAP, **HIGH)), (26.1, low(turn=15, **WIDE)), (up(27), air(.30, **OPEN, **SKY)), (28.1, low(**WIDE)), (29.1, low(hips=(0, -.40, -.05), **PRESS))]
    return keys + [(29.8, low(hips=(0, -.42, -.05), **PRESS)), (31, air(.34, **OPEN, **HIGH)), (33.5, air(.30, **TUCK, **HIGH))]


WHO = {w: dance(w) for w in ('aboli', 'mogra')}
PASSES = {w: tuple((a + b) / 2 for a, b, _ in THROWS[w]) + (31,) for w in WHO}; LANDS = dict(aboli=[], mogra=[])


def way(who):
    """up like a thrown ball, down again, and at the end up and away"""
    x = -.058 if who == 'aboli' else .058; n = 8; w = [(-1.5, x, 0, 0, 0)]
    for a, b, h in THROWS[who]: w += [(a + (b - a) * i / n, x, 0, 0, 4 * h * i / n * (1 - i / n)) for i in range(n + 1)]
    return w + [(29.9 + i * .2, x * (1 + .05 * i), 0, 0, .30 * (1 - (1 - i / 18) ** 2)) for i in range(19)]


PATH = {w: way(w) for w in WHO}
LOOKS = {w: [(-2, 'ahead'), (1, 'up'), (2, 'lens'), (5, 'her'), (6, 'lens'), (8, 'down'), (12, 'lens'), (17, 'down'), (20.5, 'her'), (21.5, 'lens'), (24, 'her'), (26, 'up'), (29, 'down'), (30, 'up')] for w in WHO}
BLINKS = dict(aboli=(2, 6, 14, 20.4, 25), mogra=(2, 6, 14, 20.6, 24))
MOODS = {w: [(8, {})] for w in WHO}
