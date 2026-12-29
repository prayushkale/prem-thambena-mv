"""Chorus 1 again, seven bars for two, another character: string puppets. Same record, same needle, same words.
One string is tied to the heart, others to elbows, wrists and knees. On every odd beat the strings go tight and both strike the same picture;
on the even beats the heart pulls one of them over the needle while the other one's strings go slack. When "love won't stop" is sung (0, 2, 24, 26)
the other one is the reason: she pulls at a string nobody sees. Straight faces, sharp arms, no swing.
The hands say what is being sung at that moment (SUNG); while nobody sings (1) they just dangle. Before the last line the band hits three times, 22.5, 23 and 23.5, with silence in between: three sharp pictures."""
import pathlib, sys
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
from chorus1 import BAR, BEAT, FPS, LANDS, LAST, LEAD, PASSES, PIECES, both, chest, frame_of, one, reach, two
from pose import Foot, Hand, Pose

NAME = 'chorus1_b'
SUNG = dict(stop=-.8, hide=2.9, this=5.5, hidden=8, dhak=(11, 12, 12.8), heart=13.7, listen=14.8, without=17.5, bear=19.9, love=24.4, stop2=25.4)      # when each word begins, in this dance's beats (0 = beat 1 of bar 30), measured on the voice alone
GROOVE = (.030, 3.5, -3.)                                 # on every beat, also while a picture is held: hips down (m), chest forward, head up (degrees)
SNAP = 2.0                                                  # arms, chest and head wait at every picture and hurry to the next

# ---- hands: elbows hang from strings at shoulder height ----
def down(s): return one(s, .43, -.20, .07, (0, 0, -1), (0, -1, .08), (1, .8, 0), 'soft')                 # forearm dangles from the elbow
def up(s): return one(s, .43, .27, .07, (0, .05, 1), (0, 1, 0), (1, -.45, 0), 'flat')                      # forearm stands up
PUPPET, OPEN = both(down('l'), down('r')), both(up('l'), up('r'))
STOP = two(.150, .02, .50, (0, .05, 1), (-.05, 1, .1), (.9, -.5, 0), 'flat')                              # both palms far out: stop!
def heart(out=0.): return one('r', -.040, -.075 + out * .2, .170 + out, (0, 0, -1), (-1, .20, 0), (1, .12, .10), 'soft', on='' if out else 'chest')
HEART, POP = both(heart(), down('l')), both(heart(.19), up('l'))                                   # hand on the heart; it beats so hard that it throws the hand off
SHUT = two(.080, .115, .190, (0, 0, -1), (-.45, 1, 0), (1, .10, .10), 'flat')                              # shutters before the face
AJAR = both(one('l', .080, .115, .190, (0, 0, -1), (-.45, 1, 0), (1, .10, .10), 'flat'), up('r'))          # one shutter open
AJAR2 = both(one('r', .080, .115, .190, (0, 0, -1), (-.45, 1, 0), (1, .10, .10), 'flat'), up('l'))         # the other one open
SWOON = both(one('r', .085, .295, .165, (0, .1, 1), (-1, .15, 0), (1, .25, -.1), 'soft'), down('l'))         # the back of a hand on her brow: I can't bear it
EARS = two(.155, .235, .045, (-1, 0, 0), (-.15, 1, -.25), (1, .12, .1), 'cup', on='ear')
TRAIL = two(.270, -.330, -.200, (0, 0, -1), (.15, -.85, -.5), (.9, .1, -.6))                       # arms left behind when the heart flies up
LIMP = two(.200, -.390, .270, (-1, 0, .2), (0, -.77, .64), (.4, -.5, -.7))
def slack(s): return {k: v for k, v in LIMP.items() if k[0] == s}


# ---- bodies ----
NARROW = dict(lf=Foot((.085, 0, 0), 6), rf=Foot((-.085, 0, 0), 6))
SHY = dict(lf=Foot((.130, 0, 0), -16, 0, (-.22, 0, 1)), rf=Foot((-.130, 0, 0), -16, 0, (.22, 0, 1)))                   # toes in, knees together
WIDE = dict(lf=Foot((.250, 0, 0), 18), rf=Foot((-.250, 0, 0), 18))
TIPTOE = dict(lf=Foot((.085, 0, 0), 6, 28), rf=Foot((-.085, 0, 0), 6, 28))
BIG = dict(lf=Foot((.260, 0, 0), 18, 26), rf=Foot((-.260, 0, 0), 18, 26))
def knee(s):                                                # a string pulls this knee up, the foot dangles
    k, st = Foot((.115, .43, .215), 6, 40), Foot((.040, 0, 0), 4); m = lambda f: Foot((-f.at[0], *f.at[1:]), f.toe, f.heel); return dict(lf=k, rf=m(st)) if s == 'l' else dict(lf=st, rf=m(k))
def tight(tip=0, legs=NARROW, **k):                         # hangs from the string on her head: straight and still. tip > 0 leans the head to her left
    high = {id(TIPTOE): .030, id(BIG): -.010, id(WIDE): -.055, id(SHY): -.060}.get(id(legs), -.030); return Pose(hips=(0, high, 0), tilt=(1, 0), chest=(-3, 0, 0), head=(0, tip, 0), **legs).but(**k)
def drop(side=0, **k):                                      # the strings go slack: knees knock, back curls, arms swing down. side: this side's strings still hold
    q = Pose(hips=(0, -.27, -.07), tilt=(20, 0), chest=(24, 0, 0), head=(26, 0, 0), lf=Foot((.175, 0, 0), -10, 0, (-.30, 0, 1)), rf=Foot((-.175, 0, 0), -10, 0, (.30, 0, 1)), **LIMP)
    if side: s = 'l' if side > 0 else 'r'; q = q.but(tilt=(12, -9 * side), chest=(12, -16 * side, 0), head=(12, -20 * side, 0), hips=(.05 * side, -.24, -.05), **both(slack('r' if side > 0 else 'l'), down(s)))
    return q.but(**k)
def dip(tip=0, **k): return Pose(hips=(0, -.20, -.03), tilt=(13, 0), chest=(8, 0, 0), head=(-8, tip, 0), lf=Foot((.10, 0, 0), 10), rf=Foot((-.10, 0, 0), 10)).but(**k)
def hang(legs=None, high=.43, **k): return Pose(hips=(0, high, .01), tilt=(2, 0), chest=(-4, 0, 0), head=(-4, 0, 0), **(legs or DANGLE)).but(**k)
DANGLE = dict(lf=Foot((.085, .435, -.03), 4, 46), rf=Foot((-.085, .435, -.05), 4, 46))
APART = dict(lf=Foot((.27, .435, -.02), 16, 44), rf=Foot((-.27, .435, -.02), 16, 44))
KNEE_L = dict(lf=Foot((.10, .66, .22), 8, 34), rf=Foot((-.08, .435, -.06), 4, 48))
KNEE_R = dict(lf=Foot((.08, .435, -.06), 4, 48), rf=Foot((-.10, .66, .22), 8, 34))
HEART_UP = hang(dict(lf=Foot((.075, .435, -.20), 4, 50), rf=Foot((-.075, .435, -.26), 4, 54)), .435, tilt=(-6, 0), chest=(-17, 0, 0), head=(4, 0, 0), **TRAIL)      # the heart leads, everything else is left behind

# ---- why anybody flies: the one on the ground pulls at a string nobody sees, and up goes the other one ----
def rope(high): return dict(lh=Hand((.020, high + .13, .20), (-1, 0, 0), (-.1, .5, 1), (1, -.35, .1), 'closed'), rh=Hand((-.020, high, .22), (1, 0, 0), (.1, .5, 1), (-1, -.35, .1), 'closed'))          # one fist above the other
def grip(side): return tight(0, TIPTOE, chest=(-6, 0, 0), head=(-12, 0, 34 * side), **rope(.36))                 # side 1: the other one is to her left (Aboli), -1: to her right (Mogra)
def pull(side): return Pose(hips=(0, -.30, -.08), tilt=(16, 0), chest=(8, 0, 0), head=(-20, 0, 34 * side), lf=Foot((.26, 0, 0), 24), rf=Foot((-.26, 0, 0), 24), **rope(-.30))

# ---- the odd beats: both the same ----
ASK, ASK2 = both(up('l'), down('r')), both(down('l'), up('r'))                                       # one forearm up, one down: a puppet waiting
def you(s): return both(reach(s), chest('l' if s == 'r' else 'r'))                                 # one hand to you, one on the heart
SAME = {
    1: tight(16, TIPTOE, **PUPPET), 3: tight(0, SHY, head=(12, 0, 0), **SHUT),                       # nobody sings / how long can I hide
    5: tight(18, SHY, **AJAR), 7: tight(-18, SHY, **AJAR2), 9: tight(0, BIG, **OPEN),                # me / it won't / be hidden
    11: tight(0, TIPTOE, chest=(8, 0, 0), head=(16, 0, 0), **POP), 12.8: tight(0, TIPTOE, chest=(8, 0, 0), head=(16, 0, 0), **POP),       # dhak, (dhak,) dhak
    15: tight(16, SHY, **EARS), 17: tight(-12, **you('r')), 19: tight(12, **you('l')),               # my heart won't listen / without you
    21: tight(14, SHY, head=(-12, 14, 0), **SWOON),                                                  # I can't bear it
    22.5: tight(20, **ASK), 23: tight(-20, SHY, **ASK2), 23.5: tight(0, BIG, hips=(0, -.16, -.02), head=(-6, 0, 0), **OPEN),       # nobody sings, but the band hits three times: three jerks at the strings
    25: tight(0, TIPTOE, **HEART), 27: tight(0, WIDE, **STOP),                                       # love / won't stop
}
def arms(p): return dict(lh=p.lh, rh=p.rh)


def beats(own, passes):
    """own: a dancer's hops, slack beats and half beats. Before each of her hops comes a dip with the arms of the picture before"""
    d = {**SAME, **own}
    for b in passes:
        if b - 1 in SAME and not any(b - 1 < q < b for q in d): d[b - .71] = dip(**arms(SAME[b - 1]))
    return sorted(d.items())


def pop(side=0):                                            # she looks down at what is beating there
    legs = knee(side) if side else NARROW; return tight(0, legs, chest=(8, 0, 0), head=(16, 6, 16), **POP)


ABOLI = beats({
    -1.5: tight(0, **STOP), -.71: dip(**STOP), 0: HEART_UP, 1.5: grip(1), 2: pull(1), 4: hang(**SHUT), 5.5: tight(16, knee('r'), **AJAR), 6: drop(1), 8: hang(APART, **OPEN),
    9.5: tight(-18, knee('l'), **OPEN), 10: drop(-1), 10.5: tight(14, **HEART), 11.29: dip(**HEART), 12: HEART_UP, 12.5: tight(0, **HEART), 13.3: tight(14, **HEART), 13.7: tight(-14, TIPTOE, chest=(-9, 0, 0), **HEART), 14: tight(10, **HEART),
    16: hang(KNEE_L, **EARS), 17.5: tight(-16, knee('r'), **you('r')), 18: drop(), 20: hang(APART, **SWOON), 21.5: tight(14, knee('r'), head=(-12, 14, 0), **SWOON), 22: drop(1),
    24: HEART_UP, 25.5: grip(1), 26: pull(1), 28: HEART_UP}, PASSES['aboli'] + (28,))
MOGRA = beats({
    -1.5: tight(0, **STOP), -.5: grip(-1), 0: pull(-1), 2: HEART_UP, 3.5: tight(0, knee('r'), head=(12, 14, 0), **SHUT), 4: drop(-1), 6: hang(KNEE_R, **AJAR), 7.5: tight(-10, knee('l'), **AJAR2), 8: drop(),
    10: hang(**OPEN), 10.5: tight(-14, **HEART), 11.5: tight(0, **HEART), 12: pop('l'), 12.4: tight(0, **HEART), 13.29: dip(**HEART), 14: hang(**HEART), 15.5: tight(0, head=(0, 0, -36), **EARS), 16: tight(0, head=(0, 0, 34), **EARS),
    18: HEART_UP, 19.5: tight(12, knee('l'), **you('l')), 20: drop(-1), 22: hang(KNEE_R, **SWOON), 24: pull(-1),
    26: hang(KNEE_L, **HEART), 27.5: tight(0, knee('r'), head=(0, 0, 30), **STOP), 28: pull(-1)}, PASSES['mogra'])
WHO = dict(aboli=ABOLI, mogra=MOGRA)

# ---- eyes: painted dolls, only the eyes and lids move. They peep at us through the one open shutter (7), look at us when nothing can be hidden (9), at "without you" (19), on the band's three hits (22.5 to 23.5), each in her own close-up (Mogra also at 14)
# and at the last "won't stop" (27), always while the camera rides along. They look down at the beating heart and roll their eyes when it won't listen ----
LOOKS = dict(
    aboli=[(-2, 'ahead'), (1.5, 'her'), (3, 'ahead'), (6, 'her'), (7, 'lens'), (8, 'ahead'), (9, 'lens'), (10, 'down'), (13, 'ahead'), (15, 'up'), (17, 'ahead'), (19, 'lens'), (20, 'ahead'), (21, 'up'), (22.5, 'lens'), (24, 'ahead'), (25.5, 'her'), (27, 'lens')],
    mogra=[(-2, 'ahead'), (-.5, 'her'), (1, 'ahead'), (7, 'lens'), (8, 'ahead'), (9, 'lens'), (10, 'down'), (14, 'lens'), (15, 'up'), (17, 'ahead'), (19, 'lens'), (20, 'ahead'), (21, 'up'), (23, 'lens'), (24, 'her'), (25, 'down'), (27, 'lens')])
BLINKS = dict(aboli=(2, 8, 13, 18, 22), mogra=(2, 8, 13, 18, 22))                                     # together, like dolls whose lids click
MOODS = {w: [(4, {}), (5, dict(browL=.6, browR=.6)), (10, {})] for w in ('aboli', 'mogra')}
