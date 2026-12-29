"""Every dance floor of the film: which models stand around it, where its middle is, whether it turns, and what the dancers must step over.
A choreography names its floor with FLOOR = 'mirror' (missing: record). When something carries her (she slides, she is swung), it also has
PATH = {who: [(beat, x, y, facing, up, lean)]}: metres from the floor's middle on the doll's own scale, seen from above, the degrees she is turned (to her left is more), how high above
the floor she is, and the degrees she leans over to our right around the point under her feet. up and lean may be left out.
Movement she makes with her own feet belongs in the poses, not in the path."""
from dataclasses import dataclass, field
import numpy as np
import arm
FASTEST = .9                                                # metres a second on the doll, 10 for a person
HOME = ('room', 'turntable', 'showcase', 'silk', 'lace', 'elephant', 'street', 'lantern', 'samai', 'steel', 'thali', 'front', 'diya', 'marigold', 'books')          # the Sculta models of the room with the table
STILL = dict(aboli=(-arm.SPOT, 0, 0), mogra=(arm.SPOT, 0, 0))


class TooFast(ValueError): pass


@dataclass(frozen=True)
class Floor:
    models: tuple                                           # Sculta models, files in media/models
    middle: tuple                                           # where in the room, as high as her soles
    furnish: str = 'home'                                   # which way room.py sets the room up
    spins: bool = False                                     # once per bar, with the record
    arm: bool = False                                       # the needle arm comes by
    home: dict = field(default_factory=lambda: dict(STILL))          # where each one stands when nothing carries her: x, y, facing

    def turned(s, beat): return arm.turned(beat) if s.spins else np.zeros(np.shape(beat))

    def path(s, who, beat, way=None):
        """-> x, y, facing, up and lean at these beats. way: this dancer's PATH; it holds still where two points are the same and never swings past a point"""
        beat = np.asarray(beat, float); w = np.array([(*q, 0, 0)[:6] for q in sorted(way or [(0, *s.home[who])])], float)
        if len(w) == 1: return np.broadcast_to(w[0, 1:], (*beat.shape, 5)).copy()
        from scipy.interpolate import PchipInterpolator     # Blender's own Python has no scipy, and doesn't need this part
        return PchipInterpolator(w[:, 0], w[:, 1:], axis=0)(np.clip(beat, w[0, 0], w[-1, 0]))


FLOORS = dict(record=Floor(HOME, tuple(arm.MIDDLE), spins=True, arm=True, home=dict(aboli=(-arm.SPOT, 0, arm.FACING), mogra=(arm.SPOT, 0, -arm.FACING))),
              doorstep=Floor(('doorstep', 'bowls', 'sandals', 'diya', 'marigold', 'chakri', 'chakri_sparks', 'powder', 'footprint', 'haze', 'smoke', 'street'), (0, 0, 0), 'doorstep', home=dict(aboli=(-.060, 0, 0), mogra=(.060, 0, 0))),
              mirror=Floor(('room', 'showcase', 'silk', 'street', 'lantern', 'front', 'mirror', 'elephant', 'diya', 'marigold', 'firework_gold', 'firework_pink', 'firework_green', 'mist'), (.45, .06, .012), 'mirror', home=dict(aboli=(-.090, 0, 0), mogra=(.090, 0, 0))),
              label=Floor(HOME, tuple(arm.MIDDLE), 'label', spins=True, home=dict(aboli=(-arm.SPOT, 0, arm.FACING), mogra=(arm.SPOT, 0, -arm.FACING))),          # the record too, but they leave their spots for its middle
              cabinet=Floor(HOME + ('treasures', 'footprint', 'haze', 'smoke'), (-.940, .348, .4850), 'cabinet', home=dict(aboli=(-.060, 0, 0), mogra=(.060, 0, 0))),          # their red stand on the shelf of the showcase
              deck=Floor(HOME, (.182, -.020, .0892), 'deck', home=dict(aboli=(0, -.045, -90), mogra=(0, .045, -90))),          # on the record player, right of the parked needle arm; both face it (our left)
              lantern=Floor(HOME + ('paper_tail', 'firework_gold', 'firework_pink', 'firework_green'), (.80, .80, .42), 'lantern', home=dict(aboli=(-.07, 0, 0), mogra=(.07, 0, 0))),          # in the air outside the window: they hang on the star's paper tails, which are tied .27 m above this
              speaker=Floor(('room', 'showcase', 'silk', 'street', 'lantern', 'front', 'radio_open', 'diya', 'marigold', 'powder'), (0, 0, .12), 'speaker', home=dict(aboli=(-.058, 0, 0), mogra=(.058, 0, 0))))          # the woven cloth of the open radio's loudspeaker, at rest


def name(C): return getattr(C, 'FLOOR', 'record')
def of(C): return FLOORS[name(C)]
def way(C, who): return getattr(C, 'PATH', {}).get(who)


def carried(C, who, beat, seconds):
    """how her path carries her: x and y away from her home, facing, up and lean, one row per picture. seconds: between two pictures"""
    f = of(C); p = f.path(who, beat, way(C, who)); v = np.linalg.norm(np.diff(p[:, [0, 1, 3]], axis=0), axis=1) / seconds
    if len(v) and v.max() > FASTEST: raise TooFast(f'{who} is carried at {v.max():.2f} m/s at beat {beat[v.argmax()]:.1f}, at most {FASTEST} looks right')
    return p - [*f.home[who][:2], 0, 0, 0]
