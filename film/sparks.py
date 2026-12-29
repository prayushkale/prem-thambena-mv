"""The fireworks over the lane, seen through the window and in the big mirror. Each one opens on a beat; how it looks depends only on the picture's number.
room.py puts the Sculta models firework_gold, firework_pink and firework_green where alive() says."""
import math
from dataclasses import dataclass
import song
LIFE = 2.6                                                  # seconds until the last spark is out
COLOR = dict(gold=(1, .62, .22), pink=(1, .16, .42), green=(.20, 1, .45))


@dataclass(frozen=True)
class Burst:
    bar: int
    beat: int
    kind: str
    at: tuple                                               # metres in the room; the window looks towards +y and the roofs end at about z 4.7 there
    wide: float                                             # metres from the middle to the farthest spark


_PLACES = ((1.2, 8.0, 5.3), (3.1, 8.6, 7.6), (.3, 8.3, 8.6), (2.2, 7.8, 6.6), (3.0, 8.8, 9.4), (1.7, 8.4, 5.0))          # the low ones are seen from the table, the high ones in the mirror
_KINDS = ('gold', 'pink', 'gold', 'green', 'gold', 'pink', 'green')
SHOW = [Burst(bar, beat, _KINDS[i % 7], _PLACES[i * 5 % 6], 1.5 + .2 * (i * 3 % 4)) for i, (bar, beat) in enumerate((b, q) for b in range(40, 49) for q in ((1, 3) if b % 4 else (1, 3, 4)))]

# the third chorus, in the air outside the window: lower ones, over the gaps between the roofs
_LOW = ((-1.6, 7.0, 4.4), (5.6, 7.4, 4.8), (.9, 8.0, 5.8), (3.4, 7.6, 5.4), (-.6, 8.2, 6.4), (2.0, 7.2, 4.9))
SHOW += [Burst(bar, beat, _KINDS[(bar + beat) % 7], _LOW[(3 * bar + beat) % 6], 1.3 + .2 * ((bar + beat) % 3)) for bar in range(78, 88) for beat in (1, 3)]


def burst(t):
    """t seconds after it opens -> how far open (0 to 1), how far it has sunk (metres), how bright (0 to 1). None while there is nothing to see"""
    if not 0 <= t <= LIFE: return None
    return 1 - math.exp(-t / .30), .16 * t * t, min(1, t / .02) * math.exp(-max(0, t - .12) / .60)


def alive(picture):
    """-> [(burst, how far open, how far sunk, how bright)] at this film picture"""
    got = ((s, burst(picture / song.FPS - song.time_of(s.bar, s.beat))) for s in SHOW); return [(s, *b) for s, b in got if b]
