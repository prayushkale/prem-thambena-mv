"""Verse 2, 1:19.8 to 1:36, eight bars on the big mirror under the window. Beats count from beat 1 of bar 40; they land at 1.6.
The glass is as slippery as ice. They skate: two long slides to our right, a turn, two back; Aboli stops for one wish (one look from him, and it's Diwali); both spin, seen from above.
Then his steps come (18). They want to run and their feet find no hold. The steps stop (20.7) and so do they, like stone: but the glass carries them on, slowly turning, straight-faced.
Mogra is caught on one leg, hands open, and stays so until he goes on (28.4): only the glass moves her. Aboli's deep step gives way at once (21 to 21.9): on her knees, low on her forearms, chin forward, her face over her own.
She breathes on it (27) and looks up (28). He goes on (28.5), and they run on the spot first and then really: Mogra ahead, Aboli after her with one hand in her saree and the other one out: wait!"""
import pathlib, sys
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
from dataclasses import replace
import numpy as np
import arm, floors
from chorus1 import BEAT, FPS, HEART, HIGH, PEEK, SKY, STOP, WIDE, WINGS, both, chest, flick, hip, one, reach, show, two
from doorstep import air, dip, stand, tap, trot
from pose import I, Foot, Hand, Pose, flip, solve

NAME, BAR, LEAD, LAST, FLOOR = 'mirror', 40, 1.5, 34.5, 'mirror'
PIECES = ((-1.5, 16.5), (15, 34.5))
HOPS = (1,); PASSES = dict(aboli=HOPS, mogra=HOPS); LANDS = dict(aboli=[], mogra=[])
GROOVE, SNAP = (.012, 2.5, -2.), 1.15
RUN = [29.390625 + i / 2 for i in range(10)]                   # beats on which a foot pushes off. Not on the half beats: the dolls show 12 poses a second, and this way two of every three show the push and one the foot under her, never both feet in the air
STILL = ((21, 21), (21.45, 21.45), (21.9, 26.2), (26.6, 26.6), (27, 27.5), (27.9, 28.4), *((b, b) for b in RUN))      # a single beat: exactly the key pose there, so the foot that pushes off is on the glass. Without this the dance tool goes on running between two equal keys: her feet then hang over the glass


def frame_of(beat): return round((LEAD + beat) * BEAT * FPS)


# ---- bodies. s: the leg she glides on ----
def glide(s, deep=.17, high=.26, **k):                      # a skater: low on one leg, the other one long behind her
    q = Pose(hips=(.05, -deep, .02), tilt=(20, 0), chest=(3, 0, 0), head=(-18, 0, 0), lf=Foot((.055, 0, .05), 8), rf=Foot((-.13, high, -.62), 14, 58, (-.1, -.2, 1))); return (q if s == 'l' else flip(q)).but(**k)
def push(s, **k):                                           # both feet down, about to push off
    q = Pose(hips=(.03, -.24, 0), tilt=(17, 0), chest=(5, 0, 0), head=(-15, 0, 0), lf=Foot((.11, 0, .10), 12), rf=Foot((-.17, 0, -.16), 40, 24)); return (q if s == 'l' else flip(q)).but(**k)
def turning(s, **k):                                        # on the ball of one foot, the other foot at her knee
    q = Pose(hips=(.02, .02, 0), tilt=(1, 0), chest=(-3, 0, 0), head=(-3, 0, 0), lf=Foot((.035, 0, 0), 10, 34), rf=Foot((-.07, .36, .09), 46, 40, (-.8, 0, .7)), **SKY); return (q if s == 'l' else flip(q)).but(**k)
def slip(s, **k):                                           # a run that goes nowhere: she leans into it and the feet fly away behind her
    q = Pose(hips=(.02, -.10, .06), tilt=(22, 0), chest=(4, 0, 0), head=(-20, 0, 0), lf=Foot((.08, 0, -.20), 6, 30), rf=Foot((-.09, .30, .26), 6, 20)); return (q if s == 'l' else flip(q)).but(**k)
def swing(s): return both(one(s, .17, -.10, .36, (-1, 0, .1), (-.1, .5, 1), (.5, -1, -.5), 'soft'), one('r' if s == 'l' else 'l', .27, -.24, -.24, (-1, 0, 0), (.1, -1, -.3), (.4, .1, -1), 'soft'))          # arms of a run, s: the one in front
AFTER = both(one('l', .14, .10, .52, (0, -.6, 1), (0, .8, 1), (.6, -1, 0), 'flat'), one('r', .24, -.36, .10, (-1, 0, 0), (0, -1, .3), (.6, 0, -1), 'closed'))          # wait for me! The other hand holds the saree out of the way
def off(s, **k):                                            # pushes off with s: that leg long behind her, its toes on the glass; the other knee far ahead; the trunk leans into the run
    q = Pose(hips=(0, -.14, .07), tilt=(27, 0), chest=(5, 0, 0), head=(-24, 0, 0), lf=Foot((.06, 0, -.50), 4, 48), rf=Foot((-.08, .46, .40), 4, 8)); return (q if s == 'l' else flip(q)).but(**k)
def under(s, **k):                                          # between two pushes: low over s, the other foot folded behind her
    q = Pose(hips=(.02, -.13, .02), tilt=(24, 0), chest=(5, 0, 0), head=(-22, 0, 0), lf=Foot((.06, 0, .08), 6), rf=Foot((-.08, .42, -.36), 4, 70)); return (q if s == 'l' else flip(q)).but(**k)
BACK = two(.30, -.16, -.26, (0, .2, 1), (.55, -.35, -1), (.5, .2, -1), 'flower')          # arms long behind her, like wings
LOW = Pose(hips=(.02, -.46, -.05), tilt=(42, 0), chest=(10, 0, 0), head=(-50, 0, 0), lf=Foot((.12, 0, .30), 10, 0), rf=Foot((-.12, 0, -.62), 8, 62), **BACK)          # caught: a deep step, arms like wings, chin up: her face is seen
STORK = Pose(hips=(.055, -.05, 0), tilt=(7, -4), chest=(-4, 7, 0), head=(-2, -5, 0), lf=Foot((.08, 0, 0), 10), rf=Foot((-.10, .44, .22), 10, 16), **both(flick('l'), one('r', .30, .26, .22, (0, .1, 1), (-.2, 1, .1), (-.0 + .9, -.6, 0), 'flower')))          # caught on one leg, in the middle of a step

SINK = Pose(hips=(.01, -.56, -.20), tilt=(66, 0), chest=(0, 0, 0), head=(-56, 0, 0), lf=Foot((.10, 0, -.08), 6, 45), rf=Foot((-.11, 0, -.54), 6, 68), **two(.27, -.10, .42, (0, -.5, 1), (.2, 1, .5), (1, .2, -.6), 'flat'))          # the step gives way, her hands go ahead; the chin stays up
PALMS = ((.20, .50), (-.34, .36))                           # where her left and right wrist lie on the glass while she kneels: to her left, before her. The right one lies wide, so that a camera on that side sees the face in the glass
SOCKETS = np.array([0, .28, -.271])                         # the middle between her hip joints while she kneels, back over her heels: it stays there, so her knees and feet do too
def plain(v): return tuple(round(float(x), 5) + 0. for x in v)          # Blender's Python and ours differ in the last digits; the mark in pose.steps() must not. + 0. makes -0. into 0.
def kneel(back, arch, nod, sit=0):                                 # on her knees, low on her forearms. back: how far the trunk is bent forward; arch: the chest bends up again; nod: the head, back so that the chin goes ahead; sit: metres lower, until the knees of her real body touch
    p = Pose(tilt=(back, 0), chest=(arch, 0, 0), head=(nod, 3, -8), lf=Foot((.10, 0, -.45), 4, 72), rf=Foot((-.10, 0, -.45), 4, 72)); P = solve(p)[1]
    p = replace(p, hips=plain(np.array(p.hips) + SOCKETS - [0, sit, 0] - (P[I['LeftLeg']] + P[I['RightLeg']]) / 2)); R, P = solve(p); C = R[I['Chest']]; mid = P[I['Chest']] + C @ [0, .20, .02]; own = lambda *v: plain(C.T @ np.array(v, float))
    lh, rh = (Hand(own(*(np.array([x, .035, z]) - mid)), own(0, -1, 0), own(-.15 * g, 0, 1), own(g, .45, -.6), 'flat') for g, (x, z) in zip((1, -1), PALMS)); return replace(p, lh=lh, rh=rh)
OVER, IN, BREATH, UP = kneel(114, -20, -68, .017), kneel(110, -24, -66, .022), kneel(121, -22, -74, .009), kneel(108, -24, -80, .024)          # over her own face; breathes in; breathes on it; looks up
RISE = LOW.but(hips=(.02, -.36, -.05), tilt=(34, 0), chest=(8, 0, 0), head=(-26, 0, 0), rf=Foot((-.12, 0, -.60), 8, 62), **WINGS)


def dance(who):
    m = 1 if who == 'mogra' else -1; a = who == 'aboli'
    keys = [(-1.5, stand(**WINGS)), (-.5, dip(**WINGS)), (0, dip(hips=(0, -.30, -.05), **WINGS)), (1, air(.30, **HIGH)), (1.7, push('l', hips=(.03, -.34, -.02), **WIDE))]
    keys += [(2.5, glide('l', **both(reach('l'), flick('r')))), (3.4, glide('l', **both(reach('l'), flick('r')))), (4, push('r', **WIDE)), (4.8, glide('r', **both(flick('l'), reach('r')))), (5.5, push('l', **WIDE))]
    keys += [(6.4, glide('l', **WIDE)), (7.2, glide('l', **both(reach('l'), flick('r')))), (7.8, push('r', **WIDE)), (8.6, glide('r', **both(flick('l'), reach('r'))))]
    if a: keys += [(9.4, stand(6, **both(tap('r'), hip('l')))), (10.4, stand(-4, head=(-4, -4, -14), **both(tap('r'), hip('l')))), (11.4, stand(0, head=(-10, 0, 0), **PEEK)), (12, push('l', **WIDE))]
    else: keys += [(9.4, glide('r', **WIDE)), (10.4, push('l', **WIDE)), (11.2, glide('l', .13, .34, **HIGH)), (12, push('l', **WIDE))]
    keys += [(12.7, turning('l')), (15.2, turning('l')), (16, push('l', hips=(0, -.20, 0), **WIDE)), (17, stand(4 * m, head=(-6, 4 * m, 0), **both(tap('r'), hip('l')))), (17.6, stand(0, **both(tap('r'), hip('l'))))]
    keys += [(18, dip(hips=(0, -.27, -.04), head=(-20, 0, -22 * m), **STOP)), (18.6, stand(0, head=(0, 0, -30 * m), **STOP))]          # his first step shakes them; they look at each other
    keys += [(19 + i / 3, slip('lr'[i % 2], **both(flick('l'), hip('r')) if i % 2 else both(hip('l'), flick('r')))) for i in range(5)]
    if a: keys += [(21, LOW), (21.45, SINK), (21.9, OVER), (26.2, OVER), (26.6, IN), (27, BREATH), (27.5, BREATH), (27.9, UP), (28.4, UP), (28.95, RISE)]
    else: keys += [(b, STORK) for b in dict.fromkeys(e for q in STILL for e in q) if 21 <= b <= 28.4] + [(28.95, under('l', **WINGS))]
    for i, b in enumerate(RUN):                             # Mogra begins with the left foot, Aboli with the right one
        s, o = 'rl' if (i % 2 == 0) == a else 'lr'; hands = (lambda f: AFTER) if a else swing; keys += [(b, off(s, **hands(s))), (b + .25, under(o, **hands(o)))]
    keys += [(34.5, stand(0, **WINGS))]; return keys


WHO = {w: dance(w) for w in ('aboli', 'mogra')}
# where the glass carries them: beat, x, y (metres on the doll, from the middle of the mirror), and how far they are turned to their left
PATH = dict(
    aboli=[(-1.5, -.285, -.055, 62), (1, -.265, -.055, 62), (2.2, -.17, -.055, 66), (5, .02, -.060, 66), (6.2, .055, -.055, -30), (6.8, .040, -.055, -66), (9.2, -.110, -.045, -40), (10, -.120, -.045, 0), (12, -.120, -.045, 0), (15.6, -.105, -.045, -720), (17, -.105, -.045, -720), (20.6, -.100, -.050, -715), (22.5, -.045, -.070, -700), (25, .000, -.080, -684), (28.4, .012, -.082, -680), (30, .016, -.080, -645), (34.5, .190, -.060, -640)],
    mogra=[(-1.5, -.150, .035, 62), (1, -.130, .035, 62), (2.2, -.035, .035, 66), (5, .165, .030, 66), (6.2, .195, .035, -30), (6.8, .180, .035, -66), (9.2, .030, .055, -66), (10.4, .010, .060, 20), (12, .110, .000, 0), (15.6, .105, -.005, 720), (17, .105, -.005, 720), (20.6, .100, .010, 716), (22.5, .128, .022, 726), (24, .146, .030, 734), (25.2, .178, .035, 738), (28.4, .195, .036, 741), (30, .200, .034, 795), (34.5, .310, .010, 800)])
def palm(k):                                                # -> beat -> where this palm lies on the glass: it slides along with her
    x, z = PALMS[k]
    def at(beat): u, v, a = floors.FLOORS[FLOOR].path('aboli', beat, PATH['aboli'])[:3]; c, s = np.cos(np.radians(a)), np.sin(np.radians(a)); z_ = z + .04; return u + (x * c + z_ * s) * arm.SMALL, v + (x * s - z_ * c) * arm.SMALL, .002          # the heel of the hand is 2 mm thicker than its middle
    return at
LIES = [(21.45, 28.6, 'aboli')]                               # while she kneels, the saree end stays lying on her back (swing.py), or it would slide over her neck into her face
GRIPS = [(21.9, 28.4, 'aboli', side, palm(k)) for k, side in enumerate(('Left', 'Right'))]
LOOKS = dict(aboli=[(-2, 'ahead'), (1.6, 'down'), (3, 'ahead'), (5, 'her'), (7, 'ahead'), (9.4, 'down'), (11, 'up'), (12, 'ahead'), (16, 'up'), (18, 'her'), (19, 'ahead'), (21, 'ahead'), (21.6, 'down'), (27.8, 'up'), (28.5, 'her'), (29.5, 'ahead')],
             mogra=[(-2, 'ahead'), (1.6, 'her'), (3, 'ahead'), (5, 'lens'), (7, 'ahead'), (11, 'her'), (12, 'ahead'), (16, 'up'), (18, 'her'), (19, 'ahead'), (21, 'ahead'), (22.5, 'her'), (29.5, 'ahead')])
BLINKS = dict(aboli=(2, 6, 10, 16.5, 25, 29), mogra=(2.2, 6, 16.4, 29))
MOODS = {w: [(17.8, {}), (18, dict(browL=.8, browR=.8)), (28.4, dict(browL=.8, browR=.8)), (29, {})] for w in ('aboli', 'mogra')}
