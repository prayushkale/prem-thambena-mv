"""Verse 1 in the glass showcase, 0:00 to 0:53. Beats count from beat 1 of bar 1, so a sung word is on the beat words.json gives it.
Two dolls stand like stone (to 36; only Aboli's eyes move). dhak dhak: two taps on the heart (38.45), one small hop (50), and they turn like the figures of a music box, quarter by quarter,
Aboli a beat behind, until she whirls on to the house door he left by and stays there (56). Mogra dances for two, her face to us, and nudges her once (58): Aboli sways and goes on watching. Cold (61.4): arms round themselves. Aboli walks to the edge, hops down and lays both palms on the glass (68.6).
She wants out: she pushes with her whole weight (70), eases, tries again on her toes (72 to 74). The pane only shivers, and her head sinks (75).
Her head goes along with his feet (81 to 84), the mirrored flame stops over her heart and she holds her hands under it, looks down at it, then up (90.4 to 93.1). Mogra pulls at her hand (94, 95, 96), one palm sticks to the glass.
The finger on the painted lips (99), and her heart throws her out through the open door, chest first, with Mogra on her hand like a flag (102.9); in the air she already reaches up for the garland."""
import pathlib, sys
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
from chorus1 import BEAT, FPS, WINGS, both, chest, flick, hip, one, over, reach, two
import numpy as np
import arm, moves, song
from doorstep import air, dip, go, stand, tap
from needle import FIGURE
from palm import DOLL, GAP, flat_on, side
from pose import Foot, Pose, flip

NAME, BAR, LEAD, LAST, FLOOR = 'cabinet', 1, .9, 105, 'cabinet'
PIECES = ((-.9, 14), (12.4, 30.9), (29.4, 47.4), (45.9, 63.8), (62.3, 80), (78.5, 87.5), (86, 105))          # every seam lies where both stand still
PASSES = dict(aboli=(50,), mogra=(50,)); LANDS = dict(aboli=[], mogra=[])
GROOVE, SNAP = 0, 1.5                                       # no bounce at all: they are dolls
STILL = ((-.9, 36), (77.7, 80.4), (85.5, 89.4), (98.96, 100.95))                        # in the showcase: nothing moves but the heads, as LOOKS says; and the finger stays on her lips until the cut (without this the tool's own movement carries it 2 cm off); and both stand while he passes and while the flame finds her heart: the tool walked them back through the red stand
EDGE, FRONT, NEXT = 1.04, 1.12, -.24                        # person metres: how far Aboli and Mogra walk to the glass, so that their heels are clear of the red stand's front; Mogra also comes closer to Aboli


def frame_of(beat): return round((LEAD + beat) * BEAT * FPS)


HUG = both(one('l', -.055, -.01, .225, (-.25, 0, -1), (-.75, .75, -.15), (.5, -1, .1)), one('r', -.055, -.05, .175, (-.25, 0, -1), (-.75, .75, -.15), (.5, -1, .1)))
CUP = two(.055, -.20, .25, (-.25, 1, -.1), (-.5, .15, 1), (.8, -.8, -.2), 'cup')          # both hands under the flame on her heart
def lips(s): return one(s, 0., .007, .231, (.15, -.5, -1), (-.12, 1, -.5), (.8, -1, .1), 'point')          # psst: the tip stands on the middle of her closed lips, the nail outwards, the fist under her chin. Measured on her real body, tests measure again
def says(s): return one(s, .05, -.03, .33, (0, 1, -.1), (.05, .1, 1), (.6, -1, 0), 'soft')          # the words are on her hand and don't fly
def back(s): return one(s, .42, -.10, -.24, (0, -1, -.2), (.8, -.1, -.7), (.4, .1, -1), 'flower')          # left behind by her own chest
def hold(s): return one(s, .545, -.02, .06, (0, -1, .2), (1, -.1, .1), (.2, -1, -.3), 'soft')          # out to the other one's hand
def tow(s): return one(s, .50, .02, -.16, (0, -1, .2), (.9, 0, -.5), (.2, -1, -.3), 'soft')          # behind her, in the other one's hand
def ahead(s): return one(s, .12, .36, .40, (0, -.6, 1), (-.05, 1, .6), (.7, -.6, .1), 'flower')          # up and forward: something to hold on to!
def creep(s, **k):                                          # a careful step on her toes: s carries her, the other knee is up
    q = Pose(hips=(.04, -.05, .02), tilt=(5, 0), chest=(4, 0, 0), head=(-6, 0, 0), lf=Foot((.07, 0, -.02), 8, 12), rf=Foot((-.09, .20, .16), 8, 22)); return (q if s == 'l' else flip(q)).but(**k)
def rest(a, b, p, step=.7):                                 # the same pose from a to b, said again and again: with two keys alone the dance tool goes for a walk in between, back into the red stand
    n = max(1, round((b - a) / step)); return [(round(a + (b - a) * i / n, 3), p) for i in range(n + 1)]
def onto(p, sides='lr'): return p.but(**{k: v for s in sides for k, v in flat_on(p, s, spot(s, 68), (PLACE, 0, DOWN)).items()})          # these palms flat on the pane, however she leans
def tug(way, deep, **k):                                    # way 1: hips far to her left, away from the hand that is held or holding
    return Pose(hips=(.13 * way, -.10 - deep, -.03), tilt=(3, 9 * way), chest=(0, 5 * way, 0), lf=Foot((.24 if way > 0 else .12, 0, .02), 30), rf=Foot((-.12 if way > 0 else -.24, 0, .02), 24)).but(**k)


PLACE, DOWN = -.058, -.0165                                  # metres on the doll: where Aboli stands, and from the red stand down to the shelf
APART, HIGH_UP = .0165, .100                                # her palms on the pane: from her middle, above the red stand
def spot(s, beat): return moves.on_pane(PLACE + (APART if s == 'l' else -APART), HIGH_UP, song.time_of(1, 1 + beat) * song.FPS, GAP)


SIDES = both(side('l'), side('r')); D = Pose(**DOLL, **SIDES)
def left(s, low=0.): return one(s, .27, -.13 - low, .27, (0, .8, .6), (.35, .5, .8), (.7, -1, -.2), 'flower')          # a gesture she began and forgot
WATCH = D.but(head=(-3, 0, 0), **both(side('l'), left('r'))); SUNK = WATCH.but(**both(side('l'), left('r', .10)))
SWAY = SUNK.but(hips=(-.09, -.03, 0), tilt=(1, -6), chest=(0, -8, 0), head=(-3, 9, 0))          # nudged: the body gives, the face stays on the door
POKE = Pose(hips=(-.13, -.09, .01), tilt=(3, -7), chest=(2, -9, 0), head=(0, 8, -28), lf=Foot((.20, 0, .04), 28, 34), rf=Foot((-.13, 0, 0), 22), **both(over('l'), one('r', .47, .03, .04, (-.1, -.2, 1), (1, .1, 0), (.2, -1, -.4), 'flat')))
SWEEP = Pose(hips=(.15, -.24, 0), tilt=(5, -4), chest=(0, 14, 0), head=(-2, -6, -26), lf=Foot((.19, 0, 0), 36), rf=Foot((-.36, 0, .05), 24, 12), **both(flick('l'), over('r')))
CROWN = Pose(hips=(.055, -.03, 0), tilt=(1, 3), chest=(-4, -5, 0), head=(-3, 5, -26), lf=Foot((.07, 0, 0), 18), rf=Foot((-.17, .34, .12), 40, 40, (-.8, 0, 1)), **two(.29, .36, .10, (0, .1, 1), (.15, 1, .05), (1, -.3, -.1), 'flower'))
def hearts(m):                                              # dhak dhak, the hop and the first turn: the same for both. m: 1 Mogra, -1 Aboli
    T, O = both(tap('r'), side('l')), both(tap('r', .15), side('l')); LOOK = D.but(head=(2, 0, -30), **T) if m > 0 else D.but(head=(4, 0, 0), **T); F = FIGURE if m < 0 else flip(FIGURE)
    return [(-.9, D), (36, D), (37.6, D.but(**O)), (38.45, D.but(head=(7, 0, 0), **T)), (38.83, D.but(head=(0, 0, 0), **O)), (39.2, D.but(head=(7, 0, 0), **T)), (40.2, D.but(head=(2, 0, 0), **T)), (41, LOOK), (42, LOOK.but(head=(-4, 7, -34)) if m > 0 else LOOK), (47.4, LOOK.but(head=(-4, 7, -34)) if m > 0 else LOOK),
        (48.3, stand(0, head=(4, 0, -26 * m), **SIDES)), (49.3, dip(**WINGS)), (50, air(.22, **WINGS)), (50.7, dip(hips=(0, -.16, -.02), **WINGS)), (51.5, F)], F


def dance(who):
    if who == 'aboli':
        K, F = hearts(-1); at = lambda p, z=EDGE: go(p, 0, z); G = dict(lf=Foot((.10, 0, .02), 16), rf=Foot((-.10, 0, -.02), 14)); W = lambda **k: at(stand(0, **G).but(**k)); T = lambda **k: onto(W(**k)); HAND = lambda **k: onto(W(**k, **hold('l')), 'r')
        K += [(55, F), (56, WATCH), (57, WATCH), (57.8, SUNK), (58.25, SWAY), (59, SUNK), (60.6, SUNK), (61.42, stand(0, hips=(0, -.07, 0), tilt=(5, 0), chest=(7, 0, 0), head=(12, 6, 0), **HUG)), (63.9, stand(0, hips=(0, -.07, 0), tilt=(5, 0), chest=(7, 0, 0), head=(12, 6, 0), **HUG))]
        K += [(64.5, at(creep('r', **SIDES), .12)), (65.05, at(creep('l', **SIDES), .34)), (65.6, at(creep('r', **SIDES), .54)), (66.2, at(creep('l', head=(22, 0, 0), **WINGS), .66)), (66.6, at(Pose(hips=(0, .02, -.10), tilt=(9, 0), chest=(4, 0, 0), head=(16, 0, 0), lf=Foot((.10, .19, -.01), 14, 22), rf=Foot((-.10, .19, .01), 14, 22), **WINGS))), (66.95, at(dip(hips=(0, -.16, -.02), **WINGS))), (67.8, W(**both(one('l', .19, -.12, .32, (-.2, .3, .8), (-.05, .7, .6), (.6, -.8, -.4)), one('r', .19, -.12, .32, (-.2, .3, .8), (-.05, .7, .6), (.6, -.8, -.4)))))]
        TOES = dict(lf=Foot((.10, 0, .02), 16, 20), rf=Foot((-.10, 0, -.02), 14, 20)); UPON = T(head=(-6, 0, 0)); TRY = T(hips=(0, -.07, .05), tilt=(7, 0), chest=(5, 0, 0), head=(-16, 0, 0)); AGAIN = T(hips=(0, -.06, .085), tilt=(9, 0), chest=(6, 0, 0), head=(-20, 0, 0), **TOES); SAD = T(head=(20, 0, 0), chest=(5, 0, 0))
        K += [*rest(68.63, 69.3, UPON), (69.65, T(hips=(0, -.06, .025), tilt=(4.5, 0), chest=(1, 0, 0), head=(-11, 0, 0))), *rest(70, 70.7, TRY), *rest(71.2, 71.5, UPON), *rest(72, 74, AGAIN), *rest(75, 76.8, SAD)]
        K += [*rest(77.6, 81.1, T(head=(8, 0, 34))), (81.96, T(head=(8, 3, 14))), (82.94, T(head=(8, 0, -20))), *rest(83.7, 84.7, T(head=(6, -6, -38)))]
        H = lambda **k: onto(W(**k, **chest('r')), 'l'); K += [*rest(85.4, 89.4, H(head=(10, 5, 0))), (90.44, W(head=(17, 0, 0), **CUP)), (91.47, W(head=(24, 6, 0), chest=(4, 0, 0), **CUP)), (92.1, W(head=(24, 6, 0), chest=(4, 0, 0), **CUP)), (92.6, W(head=(-3, 0, -4), **CUP)), (93.1, W(head=(-3, 0, -4), **CUP))]          # the cut is at 93
        K += [(93.6, HAND(head=(-2, 0, 14)))]
        for i, b in enumerate((94, 95, 96)): K += [(b, onto(at(tug(1, .02 * i, hips=(.05 + .02 * i, -.09, 0), head=(-4, -8 - 3 * i, -10), **one('l', .50, .19, .06, (0, -1, .2), (1, .1, .1), (.2, -1, -.3)))), 'r')), (b + .5, HAND(head=(-4, 0, 0)))]
        S = both(hold('l'), says('r')); L = both(hold('l'), lips('r'))
        K += [(97.17, W(head=(-6, 0, 0), **S)), (98.3, W(head=(-8, 4, 0), **S)), (98.96, W(head=(5, -7, 0), **L)), (100.95, W(head=(5, -7, 0), **L)), (101.5, W(head=(12, 0, 0), **both(hold('l'), chest('r'))))]
        return K + [(102.3, at(dip(hips=(0, -.22, -.07), tilt=(18, 0), chest=(16, 0, 0), head=(2, 0, 0), **both(hold('l'), chest('r'))))),
            (102.6, at(Pose(hips=(0, -.10, .12), tilt=(26, 0), chest=(-10, 0, 0), head=(-8, 0, 0), lf=Foot((.09, 0, .02), 10, 30), rf=Foot((-.09, .30, -.06), 10, 50), **both(hold('l'), one('r', .10, -.12, .26, (-.3, 0, -1), (-.8, .5, .2), (.6, -1, .1), 'soft'))))),          # the free foot goes up before it goes back over the stand, the hand is just coming off her heart
            (102.92, at(Pose(hips=(0, -.03, .32), tilt=(34, 0), chest=(-36, 0, 0), head=(-18, 0, 0), lf=Foot((.08, .03, -.10), 6, 58), rf=Foot((-.08, .34, -.56), 6, 82), **both(tow('l'), back('r'))))),          # her heart is out already, one foot still on the edge
            (103.4, at(Pose(hips=(0, .10, .30), tilt=(64, 0), chest=(-32, 0, 0), head=(-40, 0, 0), lf=Foot((.08, .60, -.66), 6, 88), rf=Foot((-.08, .74, -.64), 6, 88), **both(tow('l'), back('r'))))),
            (103.85, at(Pose(hips=(0, .10, .30), tilt=(56, 0), chest=(-28, 0, 0), head=(-36, 0, 0), lf=Foot((.09, .50, -.64), 6, 86), rf=Foot((-.09, .66, -.62), 6, 88), **both(tow('l'), ahead('r'))))), (105, at(Pose(hips=(0, .10, .30), tilt=(48, 0), chest=(-26, 0, 0), head=(-32, 0, 0), lf=Foot((.09, .42, -.58), 6, 84), rf=Foot((-.09, .56, -.58), 6, 86), **both(tow('l'), ahead('r')))))]
    K, F = hearts(1); near = lambda p, u=1.: go(p, NEXT * u, FRONT * u)
    K += [(55.4, F), (56, F.but(head=(-3, -4, -22))), (57, SWEEP), (57.3, SWEEP), (58, POKE), (58.3, POKE), (59, CROWN), (59.3, CROWN), (60, stand(0, head=(-6, 8, -24), **both(flick('l'), flick('r')))), (60.6, stand(0, head=(-6, 8, -24), **both(flick('l'), flick('r'))))]
    C = stand(0, hips=(0, -.07, 0), tilt=(5, 0), chest=(7, 0, 0), head=(10, -8, 0), **HUG); N = D.but(head=(4, 0, -34)); K += [(61.42, C), (63.9, C), (65.2, stand(0, tilt=(5, 0), head=(0, 0, -30), **both(reach('r'), side('l')))), (66.4, stand(0, tilt=(5, 0), head=(0, 0, -30), **both(reach('r'), side('l')))), *rest(67.4, 80.4, N)]
    for i, b in enumerate((81, 81.6, 82.2, 82.8, 83.4)): K.append((b, near(creep('rl'[i % 2], head=(8, 0, -14), **WINGS), (.083, .235, .38, .53, .645)[i])))
    HAND = both(hold('r'), side('l')); R = near(stand(0, head=(4, 0, -34), **SIDES)); K += [(83.78, near(Pose(hips=(0, .02, -.10), tilt=(9, 0), chest=(4, 0, 0), head=(4, 0, -14), lf=Foot((.10, .19, .01), 14, 22), rf=Foot((-.10, .19, .01), 14, 22), **WINGS))), (84.15, near(dip(hips=(0, -.16, -.02), **WINGS))), *rest(85, 93, R), (93.6, near(stand(0, head=(0, 0, -34), **HAND)))]
    for i, b in enumerate((94, 95, 96)): K += [(b, near(tug(1, .10 + .07 * i, head=(-4, 6 + 3 * i, -34), **both(hold('r'), hip('l'))))), (b + .5, near(tug(1, .02 + .03 * i, hips=(.04, -.10, 0), head=(0, 0, -34), **both(hold('r'), hip('l')))))]
    Q = near(stand(0, head=(4, -8, -36), **both(hold('r'), hip('l')))); PULL = one('r', .40, .10, .34, (0, -1, .2), (.6, .1, 1), (.4, -1, -.2), 'soft')          # stretched out after her
    return K + [*rest(97.5, 102.45, Q), (102.75, near(Pose(hips=(-.06, -.10, .06), tilt=(14, -5), chest=(2, -4, -8), head=(-8, -2, -20), lf=Foot((.10, .30, -.04), 16, 40), rf=Foot((-.12, 0, .02), 12, 16), **both(hold('r'), flick('l'))))), (103.05, near(Pose(hips=(-.14, -.14, .12), tilt=(24, -10), chest=(4, -8, -16), head=(-18, 0, -8), lf=Foot((.10, .27, -.34), 16, 60), rf=Foot((-.12, 0, .02), 12, 30), **both(PULL, flick('l'))))),          # her arm is gone before she is
        (103.6, near(Pose(hips=(-.14, .08, .24), tilt=(66, -6), chest=(-24, -4, -12), head=(-38, 0, 0), lf=Foot((.10, .76, -.70), 8, 88), rf=Foot((-.10, .60, -.70), 8, 88), **both(PULL, back('l'))))), (105, near(Pose(hips=(-.14, .08, .24), tilt=(56, -6), chest=(-20, -4, -12), head=(-34, 0, 0), lf=Foot((.10, .66, -.66), 8, 88), rf=Foot((-.10, .48, -.66), 8, 86), **both(PULL, back('l')))))]


WHO = {w: dance(w) for w in ('aboli', 'mogra')}
UNWIND = True                                               # the raised arm of the music box figure: without it her shoulder is wound past half a turn and the skin flips
GRIPS = [(68.63, 84.85, 'aboli', 'Right', lambda b: spot('r', b)), (68.63, 89.4, 'aboli', 'Left', lambda b: spot('l', b)), (93.6, 96.5, 'aboli', 'Right', lambda b: spot('r', b)),          # both palms stay on the pane, wherever her body goes
         (101, 105, 'aboli', 'Left', ('mogra', 'Right'))]          # through the leap grip.py keeps palm in palm


def clicks(x, y, first, angles):                            # stands, turns within a third of a beat, stands: every angle is reached on its beat
    out = []
    for i, a in enumerate(angles[1:]): out += [(first + i - .34, x, y, angles[i]), (first + i, x, y, a)]
    return out
DOOR = 19                                                   # degrees to Aboli's left: the open double door of the room (front.sculta, x 0, y -2.6)
PATH = dict(aboli=[(-.9, -.058, 0, 0), *clicks(-.058, 0, 54, (0, 90, 180)), (55.2, -.058, 0, 180), (56, -.058, 0, 360 + DOOR), (60.6, -.058, 0, 360 + DOOR), (61.4, -.058, 0, 360), (66.6, -.058, 0, 360), (66.95, -.058, 0, 360, DOWN), (102.7, -.058, 0, 360, DOWN), (103.4, -.058, -.058, 360, .000), (104.1, -.058, -.128, 360, .004), (105, -.058, -.215, 360, -.030)],
            mogra=[(-.9, .066, .004, -10), *clicks(.066, .004, 53, (-10, 80, 170, 260, 350)), (57.3, .066, .004, 350), (58, .038, .014, 360), (58.3, .038, .014, 360), (59, .066, .004, 350), (60.6, .066, .004, 350), (61.4, .066, .004, 360), (83.78, .066, .004, 360), (84.15, .066, .004, 360, DOWN), (102.9, .066, .004, 360, DOWN), (103.6, .061, -.050, 360, -.004), (104.1, .060, -.098, 360, .000), (105, .060, -.180, 360, -.030)])
LOOKS = dict(aboli=[(-2, 'ahead'), (6.8, 'right'), (7.3, 'ahead'), (7.6, 'left'), (8.3, 'ahead'), (29, 'up'), (32, 'left'), (33, 'right'), (34, 'ahead'), (38.4, 'down'), (40, 'ahead'), (42, 'her'), (44, 'ahead'), (50.7, 'her'), (51.5, 'ahead'), (56, (0, -2.6, .6)), (61.4, 'down'), (64, 'ahead'), (66, 'down'), (67.5, 'ahead'), (73.5, 'down'), (77.4, 'left'), (82, 'ahead'), (82.7, 'right'), (84.7, 'down'), (87, 'ahead'), (88.5, 'down'), (92.5, 'ahead'), (93.3, 'her'), (93.9, 'ahead'), (95, 'her'), (95.6, 'ahead'), (98.5, 'left'), (99, 'down'), (100, 'lens'), (101.4, 'down'), (102.6, 'ahead')],
             mogra=[(-2, 'ahead'), (38.4, 'down'), (39.6, 'ahead'), (40.6, 'her'), (48.5, 'ahead'), (50.7, 'her'), (51.5, 'ahead'), (56, 'lens'), (57.8, 'her'), (58.6, 'lens'), (61.4, 'down'), (64, 'her'), (81, 'down'), (84.5, 'her'), (96, 'lens'), (96.6, 'her'), (103, 'ahead')])
BLINKS = dict(aboli=(36.4, 37, 41, 48, 57.6, 64, 73.4, 77, 84.7, 91.5, 97, 98.6, 102.4), mogra=(36.6, 37.2, 41.8, 48, 60.8, 64, 76, 84.6, 93, 97.4, 103))
MOODS = dict(aboli=[(36, {}), (48, dict(browL=.6, browR=.6)), (51, {}), (77, dict(browL=.5, browR=.5)), (85, {}), (98.5, dict(browL=.9, browR=.9)), (101.4, {}), (102.9, dict(browL=1, browR=1))],
             mogra=[(40.5, {}), (41.2, dict(browL=.9)), (43.5, {}), (94, dict(browL=.6, browR=.6)), (97.4, {}), (103.1, dict(browL=1, browR=1))])
