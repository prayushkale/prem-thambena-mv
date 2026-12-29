"""Chorus 1 on the record, 0:59.04 to 1:13.19, seven bars for two. Beats count from beat 1 of bar 30.
The needle passes under Aboli on beat 1 of every bar and under Mogra on beat 3. It works like a see-saw: whoever is low presses the other one up,
and both hit the same gesture on 2 and 4. The gestures follow the words: love (heart), won't stop (palms), how long can I hide it (covers her face),
it won't be hidden (opens), dhak dhak (the heart beats), the heart won't listen (ears), without you (reaches out)."""
import pathlib, sys
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
from pose import Foot, Hand, Pose, flip
from song import BEAT

NAME, BAR, LEAD, LAST = 'chorus1', 30, 1.5, 28.6            # first bar; beats of run-up before it; last beat
FPS = 30                                                    # the dance tool's own speed
PIECES = ((-1.5, 14.45), (13, 28.6))                        # the tool does 10 seconds at most
PASSES = dict(aboli=(0, 4, 8, 12, 16, 20, 24), mogra=(2, 6, 10, 14, 18, 22, 26))


def frame_of(beat): return round((LEAD + beat) * BEAT * FPS)


# ---- hands: wrist from the middle of the chest, where the palm looks, where the fingers point, where the elbow goes ----
def two(x, y, z, palm, tips, elbow, fingers='soft', **k):
    m = lambda v: (-v[0], v[1], v[2]); return dict(lh=Hand((x, y, z), palm, tips, elbow, fingers, **k), rh=Hand((-x, y, z), m(palm), m(tips), m(elbow), fingers, **k))
def one(side, x, y, z, palm, tips, elbow, fingers='soft', **k):          # x and directions count outwards from the body
    s = 1 if side == 'l' else -1; m = lambda v: (s * v[0], v[1], v[2]); return {side + 'h': Hand((s * x, y, z), m(palm), m(tips), m(elbow), fingers, **k)}
def both(a, b): return {**a, **b}


STOP = two(.17, .06, .44, (0, .05, 1), (-.12, 1, .05), (.8, -1, -.1), 'flat')
DRAW = two(.25, -.06, .15, (0, .1, 1), (0, 1, .1), (.8, -1, -.5), 'cup')
HEART = dict(lh=Hand((.115, -.055, .185), (0, 0, -1), (-1, .30, 0), (1, -.35, .15), on='chest', lift=.024), rh=Hand((-.045, -.085, .165), (0, 0, -1), (1, .32, 0), (-1, -.35, .15), on='chest'))
BEATING = dict(lh=Hand((.125, -.035, .285), (0, 0, -1), (-1, .30, .1), (1, -.25, .15)), rh=Hand((-.035, -.065, .265), (0, 0, -1), (1, .32, .1), (-1, -.25, .15)))
HIDE = two(.065, .085, .20, (0, 0, -1), (-.10, 1, -.05), (.6, -1, .35), 'flat')
PEEK = two(.235, .13, .15, (-.6, 0, -1), (.2, 1, -.05), (1, -.8, .1), 'flat')
HIGH = two(.27, .50, .08, (0, .1, 1), (.25, 1, .05), (1, -.1, -.1), 'flower')
SKY = two(.07, .62, .06, (0, .1, 1), (-.25, 1, 0), (1, .1, 0), 'flat')
WIDE = two(.52, .04, .14, (.1, 1, .4), (1, .25, .35), (.3, -1, -.3), 'flower')
EARS = two(.155, .235, .045, (-1, 0, 0), (-.15, 1, -.25), (1, -.12, .1), 'cup', on='ear')
WINGS = two(.23, -.23, .05, (0, 0, -1), (-.5, -.7, .2), (1, .25, -.35), 'flat')
PRESS = two(.285, -.30, .22, (0, -1, .1), (.5, 0, 1), (1, .5, -.2), 'flat')
def hip(s): return one(s, .215, -.325, .03, (-1, 0, .2), (-.35, -.45, .8), (1, .1, -.55), on='hip')
def over(s): return one(s, .13, .56, .10, (.1, 1, .2), (-1, .15, .25), (1, .2, .15), 'flower')            # curved over the head
def flick(s): return one(s, .50, .10, .20, (.2, 0, 1), (.5, 1, .1), (.4, -1, -.3), 'flower')              # flicked out to the side
def wag(s): return one(s, .20, .10, .36, (0, 0, 1), (0, 1, .05), (.8, -1, 0), 'point')          # a finger: no, no
def reach(s): return one(s, .10, .02, .52, (0, 1, .15), (-.05, .1, 1), (.5, -1, 0), 'flower')             # out to you
def chest(s): return one(s, -.045, -.075, .170, (0, 0, -1), (-1, .32, 0), (1, -.45, .15), on='chest')       # one hand on the heart
def show(s): return one(s, .46, .12, .22, (0, 1, .2), (1, .35, .25), (.2, -1, 0), 'flower')               # an open hand shows the other dancer


# ---- bodies: side 'r' has the weight on her right leg ----
def lean(side, deep=0, **k):                                # hip pushed out
    q = Pose(hips=(-.085, -.075 - deep, 0), tilt=(2, 11), chest=(-3, -17, 0), head=(0, 9, 0), lf=Foot((.17, 0, .13), 30, 30, (.45, 0, 1)), rf=Foot((-.10, 0, -.02), 16)); return (q if side == 'r' else flip(q)).but(**k)
def lunge(side, **k):                                       # deep on one leg, the other one long to the side
    q = Pose(hips=(-.19, -.36, -.02), tilt=(9, 6), chest=(2, 9, 0), head=(-6, 0, 24), lf=Foot((.57, 0, .06), 22, 0, (.3, .4, 1)), rf=Foot((-.22, 0, -.02), 42, 0, (-.75, 0, 1))); return (q if side == 'r' else flip(q)).but(**k)
def cross(side, **k):                                       # one foot slips behind the other
    q = Pose(hips=(-.05, -.25, -.02), turn=-14, tilt=(7, 9), chest=(0, -20, 6), head=(-6, 10, 26), lf=Foot((-.21, 0, -.25), -6, 48, (.35, 0, 1)), rf=Foot((-.02, 0, .10), 34, 0, (-.35, 0, 1))); return (q if side == 'r' else flip(q)).but(**k)
def press(turn, twist, look): return Pose(hips=(0, -.36, -.05), turn=turn, tilt=(16, 0), chest=(8, 0, twist), head=(-14, 0, look), lf=Foot((.24, 0, 0), 38), rf=Foot((-.24, 0, 0), 38), **PRESS)
def dip(look=0, **k): return Pose(hips=(0, -.20, -.03), tilt=(15, 0), chest=(12, 0, look * .25), head=(-12, 0, look), lf=Foot((.12, 0, 0), 16), rf=Foot((-.12, 0, 0), 16), **DRAW).but(**k)
def air(legs, up=.22, **k): return Pose(hips=(0, up, .02), tilt=(4, 0), chest=(2, 0, 0), head=(-6, 0, 0), **legs).but(**k)
def spin(turn): return Pose(hips=(0, .235, .01), turn=turn, tilt=(2, 0), chest=(-2, 0, 0), head=(-4, 0, 0), lf=Foot((.07, .33, .02), 6, 55), rf=Foot((-.05, .40, -.16), 6, 60, (-.35, 0, 1)), **SKY)
def mirror(legs): p = flip(Pose(**legs)); return dict(lf=p.lf, rf=p.rf)


TUCK = dict(lf=Foot((.10, .36, -.17), 8, 42), rf=Foot((-.10, .36, -.17), 8, 42))
STAR = dict(lf=Foot((.40, .29, 0), 30, 30), rf=Foot((-.40, .29, 0), 30, 30))
KNEE = dict(lf=Foot((.10, .50, .17), 10, 30), rf=Foot((-.09, .32, -.26), 8, 55))
BELL = dict(lf=Foot((.36, .40, -.06), 5, 45), rf=Foot((.14, .36, -.10), 5, 45))
FROG = dict(lf=Foot((.20, .34, -.02), 40, 35), rf=Foot((-.20, .34, -.02), 40, 35))
RUN = dict(lf=Foot((.09, .34, .34), 5, 10), rf=Foot((-.09, .38, -.42), 5, 70))

ABOLI = [
    (-1.5, lean('r', **both(hip('r'), hip('l')), head=(0, 9, 22))), (-.72, dip(28)),
    # love won't stop
    (0, air(TUCK, **STOP)), (1, lean('r', **HEART, head=(6, 12, 6))), (2, press(12, 10, 32)), (3, lean('l', **STOP, head=(0, -8, -14))), (3.28, dip(26)),
    # how long can I hide it
    (4, air(KNEE, .21, **HIGH)), (5, lean('r', **both(hip('r'), over('l')), head=(-4, 14, 12))), (6, lunge('r', **both(hip('r'), show('l')))), (7, lean('l', **HIDE, head=(14, -4, 0))), (7.28, dip(20, **HIDE)),
    # it won't be hidden
    (8, air(STAR, **HIGH, head=(-14, 0, 0))), (9, lean('r', **PEEK, head=(0, 14, 14))), (10, cross('r', **both(hip('r'), flick('l')))), (11, lean('l', **WIDE, head=(-6, -10, 0))), (11.28, dip(26)),
    # dhak dhak, dhak dhak
    (12, air(BELL, .23, **both(over('r'), flick('l')), chest=(0, -12, 0))), (13, lean('r', **BEATING, head=(4, 8, 0))), (14, lean('r', .04, **HEART, head=(8, 10, 8))), (14.5, lean('l', **BEATING, head=(0, -4, 0))), (15, lean('l', .04, **HEART, head=(8, -10, -8))), (15.28, dip(22, **HEART)),
    (16, air(TUCK, .21, **BEATING)), (17, lean('r', .03, **HEART, head=(8, 10, 8))), (17.5, lean('l', **BEATING, head=(0, -4, 0))), (18, press(14, 10, 32)), (19, lean('l', .02, **HEART, head=(8, -10, -8))), (19.28, dip(24)),
    # the heart won't listen
    (20, air(FROG, .20, **EARS)), (21, lean('r', **EARS, head=(4, 14, 18))), (22, cross('r', **EARS, head=(-4, 6, -20))), (23, lean('l', **both(hip('l'), wag('r')), head=(0, -12, -16))), (23.28, dip(24)),
    # without you
    (24, air(RUN, .23, **both(over('r'), reach('l')))), (25, lean('r', **both(reach('r'), chest('l')), chest=(8, -8, 0), head=(-8, 10, 0))), (26, lunge('r', **both(chest('r'), show('l')))), (27, lean('l', **STOP, head=(0, -8, -14))), (27.3, dip(24)),
    (28, air(TUCK, **HIGH)),
]
MOGRA = [
    (-1.5, lean('l', **both(hip('r'), hip('l')), head=(0, -9, -30))), (0, press(-12, -10, -34).but(head=(-16, 0, -34))),
    (1, lean('l', **HEART, head=(6, -12, -6))), (1.3, dip(-12)), (2, air(mirror(KNEE), .23, **HIGH)), (3, lean('r', **STOP, head=(0, 8, 14))), (4, lunge('l', **both(hip('l'), show('r')))),
    (5, lean('l', **both(hip('l'), over('r')), head=(-4, -14, -12))), (5.3, dip(-10)), (6, air(STAR, .23, **PEEK, head=(-10, 0, 0))), (7, lean('r', **HIDE, head=(14, 4, 0))), (8, cross('l', **both(hip('l'), flick('r')))),
    (9, lean('l', **PEEK, head=(0, -14, -14))), (9.3, dip(-10)), (10, air(FROG, .22, **WINGS, head=(-10, 0, -20))), (11, lean('r', **WIDE, head=(-6, 10, 0))), (12, press(-12, -12, -32)),
    (13, lean('l', **BEATING, head=(4, -8, 0))), (13.3, dip(-8, **BEATING)), (14, air(TUCK, .23, **HEART)), (15, lean('r', .04, **HEART, head=(8, 10, 8))), (15.5, lean('l', **BEATING, head=(0, -4, 0))), (16, press(-14, -10, -32)),
    (17, lean('l', .03, **HEART, head=(8, -10, -8))), (17.3, dip(-10, **HEART)), (18, air(mirror(BELL), .24, **BEATING, chest=(0, 12, 0))), (19, lean('r', .02, **HEART, head=(8, 10, 8))), (20, cross('l', **EARS, head=(-4, -6, 20))),
    (21, lean('l', **EARS, head=(4, -14, -18))), (21.3, dip(-8, **EARS)), (22, air(STAR, .23, **HIGH)), (23, lean('r', **both(hip('r'), wag('l')), head=(0, 12, 16))), (24, lunge('l', **both(chest('l'), show('r')))),
    # she shows off: a full turn over the needle
    (25, lean('l', **both(reach('l'), chest('r')), chest=(8, 8, 0), head=(-8, -10, 0))), (25.3, dip(-10, turn=28)), (26, spin(194)), (27, lean('r', **STOP, head=(0, 8, 14))), (28, press(-10, -8, -20)),
]
WHO = dict(aboli=ABOLI, mogra=MOGRA)
# half a beat after every pass the arm's head goes by on the inner side: land on the outer foot, inner knee up. Only the feet are given
_LAND = Pose(hips=(-.05, -.10, -.02), tilt=(6, 4), chest=(4, -4, 0), rf=Foot((-.11, 0, -.02), 14), lf=Foot((.10, .37, .10), 8, 35))
LANDS = dict(aboli=[(b + .5, _LAND) for b in PASSES['aboli']], mogra=[(b + .5, flip(_LAND)) for b in PASSES['mogra']])

# ---- eyes: painted dolls, only the eyes and lids move. Both look at us on "won't stop" (5 and 27) whenever the camera rides along; in between each keeps an eye on the needle or on the other one ----
LOOKS = dict(
    aboli=[(-2, 'ahead'), (1, 'her'), (3, 'ahead'), (4, 'down'), (5, 'lens'), (6, 'her'), (7, 'ahead'), (9, 'lens'), (11, 'lens'), (12, 'ahead'), (13, 'down'), (15, 'her'), (16, 'down'), (17, 'her'), (19, 'lens'), (20, 'ahead'), (21, 'up'), (23, 'her'), (24, 'ahead'), (25, 'her'), (27, 'lens')],
    mogra=[(-2, 'ahead'), (1, 'ahead'), (2, 'down'), (3, 'her'), (5, 'lens'), (6, 'down'), (7, 'ahead'), (9, 'lens'), (10, 'ahead'), (11, 'lens'), (13, 'down'), (14, 'her'), (15, 'down'), (17, 'down'), (18, 'her'), (19, 'lens'), (21, 'up'), (23, 'her'), (25, 'her'), (27, 'lens')])
BLINKS = dict(aboli=(2, 8, 14, 20, 24), mogra=(0, 4, 12, 16, 22))
MOODS = dict(aboli=[(8, {}), (9, dict(browL=.4, browR=.4)), (12, {})], mogra=[(8, {}), (9, dict(browL=.4, browR=.4)), (12, {})])
