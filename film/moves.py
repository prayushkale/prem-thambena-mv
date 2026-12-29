"""The small moving things: the needle arm, the drum cloth under their feet, her breath on the mirror, the spinner beside the whirl, the showcase's
doors and little lamps, the flame on her heart, the light from the room's door. Plain numbers from the picture number, no Blender here."""
import math, pathlib, sys
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parent / 'dance')]
import numpy as np
import arm, body as bodies, drum, floors, fugdi, mirror, pose, push, song

GROOVE = ((0, 0), (.9, -.25), (1.1, -.45), (2.9, -.9), (3.1, -1.1), (4.9, -1.75), (5.1, -2.15), (6.9, -2.6), (7.1, -2.95), (8.9, -3.45), (9.1, -3.95), (10.2, -4.7), (10.9, -4.75), (11.1, -4.85), (13, -4.85))
# (beat of needle.py, degrees): the arm creeps inwards while they stand on the label, with a jerk every half turn of the record. The needle goes from 7 to 5 cm from the middle, there the last groove holds it, right outside the label
CONE = .121                                                 # radius at which the loudspeaker's cloth is held fast, as room.py bends it
MIST = 27                                                   # beat of the mirror dance on which her breath shows
MOUTH = np.array([0, -.014, .131])                          # her mouth from the joint of her head, metres on a person, in the head's own axes
SPINNER = (.300, -.205)                                     # beside the two, on the doorstep, clear of the finished rangoli's ring
SPINS = 3.0                                                 # turns a second while it burns
HINGES = ((-1.397, .230), (-.443, .218))                    # x, y in the room of the hinges of the showcase's left and right door, at their outer edges
DOOR = .486                                                 # how wide each of them is
AJAR = (1., 3.5)                                            # degrees: a finger's width, the right one (the front one, so that they don't cross) ahead
WIDE_OPEN = (88., 95.)
LITTLE = 8                                                  # little lamps in the showcase, one lights on every beat from beat LIGHTING of the cabinet dance
LIGHTING = 28
OPEN_UNTIL = song.picture_of(30)                            # they left through the doors: these stand open behind them until the push on the record player is over
MORNING = song.picture_of(101, 3)                         # the light changes hard here: the last morning
TITLE = song.picture_of(11, 4), song.picture_of(12, 4)      # the record's label in the light of one flame (shot k09)
# the two women's way on the doorstep, metres: from the petal wheel between the two words, past the upper one, between the bowls, over the threshold into the house
ROUTE = ((.066, .012), (.108, .030), (.124, .095), (.108, .172), (.058, .232), (.012, .292), (0, .355), (0, .435), (0, .500), (-.008, .560), (-.030, .625), (-.050, .690))
SHELF = ((-.805, .228), (-.822, .250), (-.848, .272), (-.866, .296))          # and the last of it in the showcase: from the shelf's front edge towards their stand
HOPS = (6, 11)                                              # at which of her prints each of the two hops
NEEDLE_IN = song.picture_of(push.BAR, 1 + push.IN)          # the needle is in the groove
RUNUP = 6                                                   # pictures the record then takes to reach its speed


def needle(picture):
    """degrees the arm is turned from playing (towards parked is more; arm.TURN is playing)"""
    if song.picture_of(37) <= picture < song.picture_of(40, 2): return float(np.interp(song.beat_at(picture, 37), *zip(*GROOVE)))
    return float(np.interp(song.beat_at(picture, push.BAR), *zip(*push.ARM)))


def lift(picture, x, y):
    """metres the drum cloth stands above rest at x, y from the middle of floor 'speaker'"""
    return drum.push(picture) / 1000 * max(0., 1 - (x * x + y * y) / CONE ** 2)


def raised(pictures, soles):
    """soles (F, N, 3): points of her soles in each picture, metres on the doll: x, y from the middle of the floor, height above the cloth at rest.
    -> (F,) how much higher she must stand so that none sinks into the cloth, never less than 0"""
    s = np.asarray(soles, float); high = np.array([drum.push(n) / 1000 for n in pictures]); give = np.clip(1 - (s[..., 0] ** 2 + s[..., 1] ** 2) / CONE ** 2, 0, 1)
    return np.maximum((high[:, None] * give - s[..., 2]).max(1), 0)


def soles(b, R, P, home):
    """the skin under her feet (F, N, 3) as raised() wants it. R, P: her bones from the motion file; home: where her places are counted from"""
    feet = [i for i, n in enumerate(b.names) if 'Foot' in n or 'Toe' in n]; k = np.nonzero(((b.weights * np.isin(b.joints, feet)).sum(1) > .9) & (b.points[:, 1] < .04))[0]
    p = bodies.skin(b, R, P, k).astype(float) * arm.SMALL; return np.stack([p[..., 0] + home[0], home[1] - p[..., 2], p[..., 1]], -1)


def ease(t): t = min(max(t, 0.), 1.); return t * t * (3 - 2 * t)


def breath(picture):
    """0..1, the misted spot on the mirror: comes in .4 s, fades over 2 s"""
    t = (picture - song.picture_of(mirror.BAR, 1 + MIST)) / song.FPS; return 0. if t < 0 else ease(t / .4) * (1 - ease((t - .4) / 2))


def mouth(who='aboli'):
    """x, y of the mist, metres from the middle of the mirror: straight under her mouth as the dance has her then"""
    p = [p for b, p in mirror.WHO[who] if b <= MIST][-1]; R, P = pose.solve(p); v = P[pose.I['Head']] + R[pose.I['Head']] @ MOUTH
    beat, x, y, facing = np.array([q[:4] for q in mirror.PATH[who]], float).T; a = math.radians(np.interp(MIST, beat, facing))          # no scipy in Blender; she all but rests here, so straight lines do
    return float(np.interp(MIST, beat, x) + (v[0] * math.cos(a) + v[2] * math.sin(a)) * arm.SMALL), float(np.interp(MIST, beat, y) + (v[0] * math.sin(a) - v[2] * math.cos(a)) * arm.SMALL)


def burning(picture):
    beat = song.beat_at(picture, fugdi.BAR); return ease(beat - 9) * (1 - ease((beat - 51.5) / 2.3))          # lit in g03, dies in g16


def spinner(picture):
    """-> x, y from the middle of the doorstep, radians it has turned, brightness 0..1"""
    turned = 2 * math.pi * SPINS / song.FPS * sum(burning(n) for n in range(song.picture_of(fugdi.BAR, 10), picture + 1)); return (*SPINNER, turned, burning(picture))


# ---- the showcase. Its dance (cabinet.py) begins with bar 1, so its beats are song.beat_at(picture); it is over before bar 27 ----
def inside(picture): return picture < song.picture_of(27, 3)          # her path goes on to beat 105


def doors(picture):
    """degrees the left and the right door of the showcase stand open: by themselves a finger's width from beat 47, thrown open before she leaps (beat 103)"""
    if picture >= OPEN_UNTIL: return 0., 0.
    b = song.beat_at(picture); a, w = ease((b - 47.1) / 1.5), ease((b - 101.5) / 1.4); return tuple(a * s + w * (f - s) for s, f in zip(AJAR, WIDE_OPEN))


def panel(side, degrees):
    """a door as seen from above -> its hinge, its free edge, and the way its outer face looks. side: 0 left, 1 right"""
    a = math.radians(degrees); h = np.array(HINGES[side]); way = np.array(((1, -1)[side] * math.cos(a), -math.sin(a))); out = np.array(((-1, 1)[side] * math.sin(a), -math.cos(a))); return h, h + DOOR * way, out


TRIES = ((69.75, 70.95, .6), (71.75, 74.4, 1.))             # Aboli pushes against the pane: from beat, to beat, how hard


def rattle(picture):
    """degrees the left pane gives while she pushes: it bends out a hair, shivers and comes back. .1 is .7 mm under her palms"""
    b = song.beat_at(picture); out = 0.
    for a, z, hard in TRIES:
        t = (b - a) * song.BEAT; held = ease((b - a) / .35) * (1 - ease((b - z) / .5)); out += hard * (.07 * held + (.11 * math.exp(-4 * t) * math.sin(2 * math.pi * 4 * t) if t > 0 else 0.))
    return out


ON_IT = dict(Left=((68.6, 89.6),), Right=((68.6, 84.9), (93.6, 96.6)))          # from when to when each palm lies on the pane (cabinet.GRIPS)


def print_of(side, picture):
    """her palm on the pane -> how hard the skin is pressed pale (0..1), and how strong the print is: it grows under the warm hand and stays for a moment when the hand has gone"""
    b = song.beat_at(picture); skin = mark = 0.
    for a, z in ON_IT[side]: skin = max(skin, ease((b - a) / .4) * (1 - ease((b - z) / .3))); mark = max(mark, ease((b - a) / 2) * (1 - ease((b - z) / 6)))
    return skin, mark


def mist(picture):
    """0..1, her breath on the pane: it comes with each push and fades in two seconds"""
    b = song.beat_at(picture); return max((hard * ease((b - a) / .7) * (1 - ease((b - z) / 4)) for a, z, hard in TRIES), default=0.)


FIELD = .072, .048                                          # metres of the pane that the prints cover, around the middle between her hands


def blurred(m, wide):
    """a picture (H, W) made soft: wide = how many of its points, by way of its waves (no scipy in Blender)"""
    y, x = np.fft.fftfreq(m.shape[0])[:, None], np.fft.rfftfreq(m.shape[1])[None]; return np.fft.irfft2(np.fft.rfft2(m) * np.exp(-2 * (np.pi * wide) ** 2 * (x * x + y * y)), m.shape)


def pressed(x, z, off, size=(1152, 768)):
    """skin points at x, z metres from the middle of FIELD, `off` metres from the glass -> (H, W, 2): the print itself, and the wet edge around it, 0..1"""
    k = off < .0011; n = size[0] / FIELD[0]; m = np.histogram2d(z[k], x[k], bins=(size[1], size[0]), range=((-FIELD[1] / 2, FIELD[1] / 2), (-FIELD[0] / 2, FIELD[0] / 2)))[0]
    near = blurred(m, .00042 * n); near = np.clip(near / max(np.percentile(near[near > near.max() * .05], 50), 1e-12), 0, 1) if k.any() else m; core = blurred(np.clip((near - .15) / .35, 0, 1), .00012 * n); return np.stack([np.clip(core, 0, 1), np.clip(1.5 * blurred(core, .0013 * n), 0, 1)], -1)


def on_pane(x, up, picture, off=0.):
    """a point `off` metres inside the left pane's inner face, metres on the doll from the middle of the showcase's floor: x to our right, up above the red stand"""
    h, _, out = panel(0, doors(picture)[0] + rattle(picture)); mid = floors.FLOORS['cabinet'].middle; p = h - (.0008 + off) * out; way = np.array((-out[1], out[0])); return x, float(p[1] + way[1] / way[0] * (mid[0] + x - p[0]) - mid[1]), up


def little(i, picture):
    """0..1, how far the i-th little lamp burns"""
    return ease((song.beat_at(picture) - LIGHTING - i) / .35)


def dark(picture):
    """0..1, how far the room has gone dark: after the last little lamp begins to burn only flames are left, until the dance is over"""
    return ease((song.beat_at(picture) - LIGHTING - 3) / 5) if inside(picture) else 0.


def faces(picture):
    """0..1, how much the little lamps lift the two dolls out of the dark: as the last ones are lit in k06, then less, so that the flame on her heart stays the light of k18 and k19"""
    if not inside(picture): return 0.
    return ease((song.beat_at(picture) - LIGHTING - 4) / 3) * (1 if picture < song.picture_of(10) else .3)


def tender(picture):
    """0..1, how far the flame on her heart has grown warm, from its arriving in k19 to the end of that shot"""
    return ease((song.beat_at(picture) - 89.8) / 2.8) if wander(picture)[0] else 0.


def flame(picture):
    """the mirrored flame alive -> its size (it breathes) and how far its tip leans, metres"""
    t = picture / song.FPS; return 1 + .07 * math.sin(3.9 * t) + .03 * math.sin(11.3 * t), .0009 * math.sin(7.7 * t + 1.) + .0005 * math.sin(17.9 * t)


def sheen(picture):
    """1 while her palms are on the glass (k14 to k17, and p03): the pane shows a soft reflection there"""
    return float(song.picture_of(50, 2) <= picture < song.picture_of(51, 2) or song.picture_of(18) <= picture < song.picture_of(22, 2))


def sheen_at(picture):
    """where on the pane that reflection lies, metres in the room: beside the hand"""
    return (-1.010, .272, .596) if picture > song.picture_of(30) else (-.9655, .224, .588)


def record(picture):
    """radians the record on the player has turned while they are beside it: still until the needle is in the groove, then up to speed within RUNUP pictures,
    and from there exactly as it turns under them in the chorus, so no jump at the cut"""
    turned = lambda n: float(arm.turned(song.beat_at(n))); v = turned(1) - turned(0); u = min(max(picture - NEEDLE_IN, 0), RUNUP)
    return turned(max(picture, NEEDLE_IN + RUNUP)) - v * (RUNUP ** 2 - u ** 2) / (2 * RUNUP)


def wander(picture):
    """the mirrored flame on Aboli, beats 85 to 93 -> how brightly it shows (0..1), and how far from her heart it is: metres on the doll to our right and up.
    It comes to rest at beat 90.6 and lives there, flickering"""
    b = song.beat_at(picture)
    if not 85 <= b < 93: return 0., 0., 0.
    free = 1 - ease((b - 87.5) / 3.1); t = b - 85
    bright = ease((b - 85) / .8) * (1 + .10 * math.sin(2.1 * picture) + .07 * math.sin(5.3 * picture))
    return bright, free * (.017 * math.sin(2.0 * t + .4) + .004 * math.sin(5.1 * t)), free * (-.014 + .013 * math.sin(1.3 * t + 2.0))


def heart(P, names, home):
    """the skin over her heart. P (B, 3): her bones in one picture of the motion file; home: where her places are counted from -> x, y from the middle of the floor, height above it, metres on the doll"""
    p = {n: np.asarray(P[i], float) for i, n in enumerate(names)}; fwd = np.cross(p['LeftArm'] - p['RightArm'], p['Neck'] - p['Hips']); fwd /= np.linalg.norm(fwd)
    v = (p['Spine2'] + .25 * (p['Neck'] - p['Spine2']) + .13 * fwd) * arm.SMALL; return np.array((home[0] + v[0], home[1] - v[2], v[1]))


def mirrored(point, side, degrees):
    """where a lamp must stand so that the camera sees its picture in this door's outer face at point (x, y, z in the room), wherever it looks from"""
    h, _, out = panel(side, degrees); p = np.asarray(point, float); d = (p[:2] - h - .0008 * out) @ out; return np.array((*(p[:2] - 2 * d * out), p[2]))


def doorway(picture):
    """the room's door opens while they dance on the label (shot n01): metres, how wide the streak of light from it is. 0: shut"""
    if not song.picture_of(37) <= picture < song.picture_of(40, 2): return 0.
    return .035 + .235 * ease((picture - song.picture_of(37)) / 21)


def morning(picture): return picture >= MORNING
def title(picture): return TITLE[0] <= picture < TITLE[1]


def footsteps(route=ROUTE, hops=HOPS):
    """the prints of two pairs of bare feet side by side along this way -> (x, y, degrees they point away from +y against the clock, who, is it a left foot, how strong 1..)
    Each print is a little paler than the one before. Where one hopped, both her feet are side by side and the next print is further on"""
    p = np.array(route, float); seg = np.diff(p, axis=0); run = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]; long = run[-1]; out = []
    for who in (0, 1):
        s, k = .004 + .013 * who, 0
        while s < long - .004:
            i = min(np.searchsorted(run, s, 'right') - 1, len(seg) - 1); d = seg[i] / np.linalg.norm(seg[i]); left = np.array((-d[1], d[0])); at = p[i] + d * (s - run[i]) + left * (.019 if who == 0 else -.019)
            turn = math.degrees(math.atan2(d[1], d[0])) - 90; fade = 1 - .68 * s / long; hop = k == hops[who]
            for foot in ((True, False) if hop else (k % 2 == 0,)):
                q = at + left * (.0064 if foot else -.0064); out.append((float(q[0]), float(q[1]), turn + (7 if foot else -7), who, foot, float(fade)))
            s += .062 if hop else .034; k += 1
    return out
