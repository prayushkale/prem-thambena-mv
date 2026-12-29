"""The rangoli on the doorstep, as two maps seen from above: how high the powder lies and which colour it is. Everything is drawn here with numpy alone; no font, no picture file.

Who makes what, and when (nothing appears by itself while somebody looks):
- HIS: half of the ring, there from the start: its white lines from HIS_LINES[0] to HIS_LINES[1], colour in the first part of it only. He worked from left to right and was called away.
- THE BAND: the doorstep dance. Feet stamp, drag and kick six colours across the empty middle (picture FEET_FROM on).
- WHILE NOBODY LOOKS, between WRITE_FROM and WRITE_TO (the film is with them at the lantern): they have closed and filled his ring, set the paisleys, walked प्रेम थांबेना
  and pushed what was left of the band together in the middle. Two things are still missing, and we see them done: the sign over बे (Mogra's foot, SIGN) and the dot over थां (Aboli's, DOT).
- THE WHEEL: fugdi. A spot of the middle changes only when the line from the middle through one of the four feet sweeps over it. Every half turn the feet push the colours one step further out:
  the band winds up, and behind the feet lie curved petals. The whirl the other way draws the white lines. When they let go, the wheel is perfect and stays.

at(picture) -> (height, colour), both SIZE x SIZE. Row 0 is the far side (+y, the door), column 0 the left (-x), as seen from above.
height: float32, metres above the floor, 0 where there is nothing. colour: uint8, a number into COLOURS, 0 where there is nothing. powder.py makes skin and picture out of them for room.py."""
import functools, pathlib, sys
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parent / 'dance')]
import numpy as np
import song

SIZE = 2048
SPAN, X0, Y1 = .72, -.36, .22                   # metres: the square of clear floor in front of the bowls
PX = SPAN / SIZE


def _linear(*codes): return tuple(tuple(round(((v / 255 + .055) / 1.055) ** 2.4 if v > 10 else v / 3294.6, 4) for v in bytes.fromhex(q)) for q in codes)


# the powders. 1 to 6 are the ones the feet carry; the others are their lighter and darker shades
COLOURS = (None, *_linear('D0105A', 'FA9200', 'FFFAEE', '00948F', '1F48B4', 'F9553A', '86003F', 'FFC22E', '005E68', '52D0BE', '6C97EE', 'FF9478', 'E6CFA8'))
PINK, MARIGOLD, WHITE, TEAL, BLUE, CORAL, WINE, SUN, DEEP, MINT, SKY, PEACH, SAND = range(1, 14)
SHADE = np.array([0, WINE, SUN, SAND, DEEP, SKY, PEACH, WINE, SUN, DEEP, MINT, SKY, PEACH, SAND], 'u1')          # the second shade sprinkled into each
STRIPES = (PINK, CORAL, MARIGOLD, WHITE, TEAL, BLUE)

WHEEL, RING = .062, (.1645, .2175)              # the flower of the whirl; his ring from inside to outside
FEET_FROM = 2873
WRITE_FROM, WRITE_TO = song.picture_of(78, 3), song.picture_of(88)
SIGN, DOT = (song.picture_of(89, 2), song.picture_of(89, 2.7)), (song.picture_of(89, 4), song.picture_of(89, 4.4))          # Mogra's toe passes over the sign; Aboli's stops beside the dot
LAST_STEP = DOT[1]
WHIRLS = (song.picture_of(92), song.picture_of(96, 4)), (song.picture_of(97, 3), song.picture_of(100))
TURNS = 6, 3                                    # whole turns in the two whirls (dance/fugdi.py ROUND)
HIS_LINES, HIS_COLOUR = (191, 349), (191, 259)          # degrees, against the clock from our right
LINE, FILL, LETTER = .0009, .0005, .0012        # metres high: white lines, filled colour, the writing (at least)
DANCES = ('doorstep', 'flower', 'fugdi')        # the dances on this floor


def places(cols, rows):
    """-> x and y in metres of these pixels"""
    return X0 + (np.asarray(cols) + .5) * PX, Y1 - (np.asarray(rows) + .5) * PX


def colour_at(x, y):
    """which colour the feet carry here: loose stripes 6.4 cm wide from left to right, so a dance crosses all six"""
    return STRIPES[int(np.floor((x + .19) / .064 + .25 * np.sin(90 * y))) % 6]


# ---- how a shape is drawn: a field d of metres from its edge (negative inside), then colour or line where d says so ----
class Paint:
    """height and colour of one drawing, and in it a window of pixels"""
    def __init__(self): self.h, self.c = np.zeros((SIZE, SIZE), 'f4'), np.zeros((SIZE, SIZE), 'u1')

    def fill(self, at, on, a, b=None, t=None, high=FILL):
        """colour a where on; b sprinkled over it, thicker where t (0..1) is higher, grain by grain as fingers do it"""
        c, h = self.c[at], self.h[at]; hue = a if b is None else np.where(grit()[at] < t, b, a); c[on] = (hue if np.ndim(hue) == 0 else hue[on]); h[on] = high

    def line(self, at, d, wide=.0008, colour=WHITE, high=LINE):
        on = np.abs(d) < wide; c, h = self.c[at], self.h[at]; c[on] = colour; h[on] = high


@functools.cache
def grit(): return np.random.default_rng(23).random((SIZE, SIZE), 'f4')


def box(x0, x1, y0, y1):
    """-> the slices of this window, and x and y of its pixels"""
    c0, c1 = (int(np.clip((v - X0) / PX, 0, SIZE)) for v in (x0, x1)); r0, r1 = (int(np.clip((Y1 - v) / PX, 0, SIZE)) for v in (y1, y0)); x, y = places(np.arange(c0, c1)[None], np.arange(r0, r1)[:, None])
    return (slice(r0, r1), slice(c0, c1)), x.astype('f4'), y.astype('f4')


def curve(points, step=.0007):
    """a smooth line through these points (x, y, and what else they carry), one row every step metres"""
    p = np.asarray(points, float); q = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]]); out = []
    for a, b, c, d in zip(q, q[1:], q[2:], q[3:]):
        n = max(int(np.hypot(*(c - b)[:2]) / step), 2); t = np.arange(n)[:, None] / n; out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.concatenate([*out, p[-1:]])


def swell(points, mirror=False):
    """a line as thick as its third column says: a paisley, a leaf, a brush stroke -> window, d. mirror: once more on our left"""
    p = curve(points); r = np.maximum(p[:, 2], 0); m = r.max() + .004; at, x, y = box(p[:, 0].min() - m, p[:, 0].max() + m, p[:, 1].min() - m, p[:, 1].max() + m); d = np.full((y.shape[0], x.shape[1]), 9, 'f4')
    for a, b, w in np.c_[p[:, :2], r].astype('f4'): np.minimum(d, np.hypot(x - a, y - b) - w, out=d)
    return (other(at) if mirror else at), (d[:, ::-1] if mirror else d)


def other(at): return at[0], slice(SIZE - at[1].stop, SIZE - at[1].start)


def both(points): return swell(points), swell(points, True)


def dot(p, x, y, r, colour=WHITE, high=LINE):
    at, u, v = box(x - r - PX, x + r + 2 * PX, y - r - 2 * PX, y + r + PX); on = np.hypot(u - x, v - y) < r; p.c[at][on] = colour; p.h[at][on] = high


def petal(r, side, base, tip, wide, full=.42):
    """a lotus petal that points outwards. r: metres from the middle, side: metres to the side of its own line -> d, and 0..1 from base to tip"""
    s = np.clip((r - base) / (tip - base), 1e-4, 1); k = np.log(.5) / np.log(full); w = wide * np.sin(np.pi * s ** k) ** .72 * (1 - .22 * s ** 3); d = (np.abs(side) - w) * .82; return np.where((r < base) | (r > tip), .01, d).astype('f4'), s


# ---- the ring ----
@functools.cache
def ring():
    """his ring, finished: beads, a band of scallops, thirty-two lotus petals in two colours over a second row, dots between the tips -> Paint"""
    p = Paint(); at, x, y = box(-.219, .219, -.219, .219); r = np.hypot(x, y); a = np.arctan2(y, x) % (2 * np.pi); n = 32; u = 2 * np.pi / n
    def fold(k, turn=0.): q = a * k / (2 * np.pi) + turn; i = np.floor(q + .5); return (q - i) * 2 * np.pi / k * r, i.astype(int) % k
    # the inner band: deep teal, scallops of marigold on it
    band = (r > .1690) & (r < .1800); p.fill(at, band, TEAL, DEEP, np.clip((.1800 - r) / .011, 0, 1) * .75)
    v, _ = fold(64); scallop = np.hypot(v, (r - .1700) * 1.0) - .0066; p.fill(at, (scallop < 0) & band, SUN, MARIGOLD, np.clip((r - .1690) / .0066, 0, 1)); p.line(at, np.where(band, scallop, 9), .0006)
    v, _ = fold(64); p.fill(at, np.hypot(v, r - .1722) < .0013, PINK, high=LINE)
    # behind: blue petals; in front: coral and pink ones in turn, each with a small one inside and a vein
    v, _ = fold(n, .5); d, s = petal(r, v, .1800, .2125, .0135, .55); p.fill(at, d < 0, BLUE, SKY, np.clip(1.25 * s - .35, 0, .9)); p.line(at, d)
    v, i = fold(n); d, s = petal(r, v, .1800, .2140, .0158); even = i % 2 == 0
    p.fill(at, (d < 0) & even, PINK, WINE, np.clip(1 - 1.7 * s, 0, .9)); p.fill(at, (d < 0) & ~even, CORAL, PEACH, np.clip(1.5 * s - .45, 0, .95)); p.line(at, d)
    d, s = petal(r, v, .1808, .2020, .0074); p.fill(at, (d < 0) & even, PEACH, CORAL, np.clip(1 - 1.8 * s, 0, .9)); p.fill(at, (d < 0) & ~even, SUN, MARIGOLD, np.clip(1 - 1.6 * s, 0, .9)); p.line(at, d, .0005)
    # white rounds and beads
    for q, w in ((.1690, .0008), (.1800, .0010)): p.line(at, r - q, w)
    v, _ = fold(96); p.fill(at, np.hypot(v, r - .1655) < .0012, WHITE, high=LINE)
    v, _ = fold(n, .5); p.fill(at, np.hypot(v, r - .2153) < .0020, MARIGOLD, high=LINE)
    return p


@functools.cache
def his():
    """what of the ring he has drawn: all its lines on the near side, colour only where he began"""
    p, q = Paint(), ring(); at, x, y = box(-.219, .219, -.219, .219); a = np.degrees(np.arctan2(y, x)) % 360; c, h = q.c[at], q.h[at]
    drawn = (a > HIS_LINES[0]) & (a < HIS_LINES[1]) & ((h == LINE) | (a + 3 * np.sin(110 * np.hypot(x, y) + 40 * x) < HIS_COLOUR[1])); p.c[at], p.h[at] = c * drawn, h * drawn; return p


# ---- paisleys, sprigs and small flowers: the same on both sides ----
def koyri(p, spine, body, inner, core, beads=True):
    """a paisley round this spine: outline, a rim of body, a second line, inner with a flower in it"""
    big = max(q[2] for q in spine); x, y = max(spine, key=lambda q: q[2])[:2]
    for m, (at, d) in enumerate(both(spine)):
        deep = np.clip(-d / big, 0, 1); p.fill(at, d < 0, *body, np.clip(1 - 3.2 * deep, 0, .9)); p.fill(at, d < -.30 * big, *inner, np.clip(2.2 * (deep - .30), 0, .9)); p.line(at, d + .30 * big, .0006); p.line(at, d, .0010)
        s = 1 - 2 * m
        for k in range(8): b = k * np.pi / 4 + .39; dot(p, s * (x + .29 * big * np.cos(b)), y + .29 * big * np.sin(b), .125 * big, core[0])
        dot(p, s * x, y, .15 * big, core[1])
    if beads:          # white dots all along the rim
        q = curve(spine, .0004); t = np.gradient(q[:, :2], axis=0); t /= np.hypot(*t.T)[:, None] + 1e-9; e = np.array([-t[:, 1], t[:, 0]]).T
        for g in (1, -1):
            w = q[:, :2] + g * e * (q[:, 2:] + .0042); far = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(w, axis=0).T))])
            for z in np.arange(.002, far[-1] * .93, .0068):
                a, b = (np.interp(z, far, w[:, j]) for j in (0, 1))
                if (np.hypot(q[:, 0] - a, q[:, 1] - b) - q[:, 2]).min() > .0032: dot(p, a, b, .0011); dot(p, -a, b, .0011)


def sprig(p, stem, leaves, size, tones=((TEAL, MINT), (CORAL, PEACH)), end=MARIGOLD):
    """a bent stem with leaves on both its sides, smaller towards the end, and a bud"""
    q = curve([(*s, .0006) for s in stem]); t = np.gradient(q[:, :2], axis=0); t /= np.hypot(*t.T)[:, None]
    for k in range(leaves):
        i = int(len(q) * (k + .6) / (leaves + .4)); g = 1 if k % 2 else -1; o, f = q[i, :2], t[i]; e = np.array([-f[1], f[0]]) * g; w = f * .72 + e * .7; z = size * (1 - .45 * k / leaves); m = [(*(o + w * z * s + f * z * .22 * s * s), z * .27 * r) for s, r in ((.06, .12), (.38, 1), (.70, .72), (1, .04))]
        for at, d in both(m): p.fill(at, d < 0, *tones[k % 2], np.clip(-d / (z * .27), 0, 1) * .9); p.line(at, d, .0005)
    for at, d in both(q[::6].tolist() + [q[-1].tolist()]): p.fill(at, d < 0, WHITE, high=LINE)
    for s in (1, -1): dot(p, s * q[-1, 0], q[-1, 1], size * .20, end)


def rosette(p, x, y, r, tones=((PINK, CORAL), (SUN, MARIGOLD))):
    for s in (1, -1):
        at, u, v = box(s * x - r - .003, s * x + r + .003, y - r - .003, y + r + .003); a = np.arctan2(v - y, (u - s * x) * s) * 8 / (2 * np.pi); q = np.hypot(u - s * x, v - y); side = (a - np.round(a)) * 2 * np.pi / 8 * q
        d, t = petal(q, side, r * .12, r, r * .33, .6); p.fill(at, d < 0, *tones[0], np.clip(1.4 * t - .4, 0, .9)); p.line(at, d, .0006); d = q - r * .30; p.fill(at, d < 0, *tones[1], .5); p.line(at, d, .0006)


@functools.cache
def side():
    """what stands beside the words and beside the ring"""
    p = Paint()
    koyri(p, [(.1385, -.010, .0165), (.1420, .008, .0125), (.1395, .025, .0078), (.1310, .035, .0040), (.1230, .034, .0014)], (PINK, WINE), (MARIGOLD, SUN), (WHITE, CORAL))
    sprig(p, [(.1410, .048), (.1315, .068), (.1145, .089), (.0920, .108)], 6, .0165); sprig(p, [(.1435, -.036), (.1405, -.053), (.1270, -.072)], 3, .0150)
    koyri(p, [(.2790, -.030, .0330), (.2880, .004, .0255), (.2860, .038, .0165), (.2710, .062, .0085), (.2530, .064, .0036), (.2470, .056, .0012)], (TEAL, DEEP), (CORAL, PEACH), (WHITE, MARIGOLD))
    sprig(p, [(.2960, .074), (.2800, .100), (.2520, .120), (.2200, .132)], 7, .0260, ((PINK, PEACH), (TEAL, MINT))); sprig(p, [(.2660, -.076), (.2500, -.104), (.2280, -.128), (.1920, -.152)], 7, .0250, ((TEAL, MINT), (PINK, PEACH)))
    rosette(p, .3060, -.1120, .0230); rosette(p, .2330, 0, .0100, ((SUN, MARIGOLD), (PINK, WINE)))
    for x, y, r, c in ((.3250, .012, .0022, SUN), (.3330, .024, .0017, CORAL), (.3380, .036, .0012, WHITE), (.2830, -.142, .0024, SUN), (.2700, -.155, .0019, CORAL), (.2550, -.166, .0014, WHITE), (.3340, -.092, .0024, SUN), (.3420, -.077, .0018, CORAL), (.3460, -.062, .0013, WHITE), (.2330, .017, .0017, CORAL), (.2330, -.017, .0017, CORAL), (.2345, .026, .0012, WHITE), (.2345, -.026, .0012, WHITE), (.1860, -.165, .0020, SUN), (.2100, .1370, .0020, SUN)):
        dot(p, x, y, r, c); dot(p, -x, y, r, c)
    return p


# ---- प्रेम थांबेना: strokes of a broad brush, thick and thin by their direction. Units: 1 = from the headline down to the foot of a letter; y up from the headline ----
E_SIGN = [(-.44, .30), (-.33, .385), (-.17, .33), (-.055, .15), (0, -.05)]                                  # the sign े over the stem at 0
def stem(x, foot=-1.0): return [(x, -.09), (x + .008, -.45), (x - .004, foot + .05), (x - .03, foot)]
KNOT = [(0, .03), (-.10, -.12), (-.20, -.06), (-.13, .035), (.02, .02), (.25, .005), (.53, .01)]          # म and न: the small loop and its arm
def knot(x, y): return [(x + a, y + b) for a, b in KNOT]
WORDS = (dict(unit=.0620, middle=.945, y=.1300, strokes=[[(-.03, -.075), (.45, -.045), (1.4, -.055), (1.93, -.02)],
              [(.19, -.09), (.185, -.34), (.225, -.54), (.39, -.65), (.56, -.60), (.70, -.47)], stem(.70), [(.66, -.69), (.42, -.84), (.08, -1.03)],
              [(.70 + x, y) for x, y in E_SIGN], [(1.20, -.09), (1.205, -.35), (1.19, -.55)], knot(1.19, -.58), stem(1.67)]),
         dict(unit=.0508, middle=1.875, y=-.0880, strokes=[[(.62, -.07), (1.4, -.045), (2.7, -.055), (3.74, -.02)],
              [(.31, -.30), (.17, -.27), (.125, -.14), (.25, -.03), (.42, -.08), (.465, -.25), (.35, -.43), (.19, -.49)], [(.19, -.49), (.26, -.66), (.44, -.745), (.64, -.70), (.82, -.56)], stem(.82), stem(1.24),
              [(2.03, -.315), (1.86, -.295), (1.67, -.36), (1.585, -.53), (1.67, -.695), (1.85, -.765), (2.01, -.71), (2.14, -.59)], [(1.70, -.385), (1.84, -.53), (1.99, -.70)], stem(2.14),
              knot(2.62, -.50), stem(3.05), stem(3.45, -.93)]))
SIGN_AT, DOT_AT = (2.14, WORDS[1]), (1.235, .285, .115)          # the last two strokes, both of the second word
BRUSH, SLANT = (.027, .071), np.radians(-38)                      # half as thick as a stroke is at its thinnest, and how much more across the brush, which is held at this angle


def stroke(word, line, thick=1.):
    """-> the same line on the floor, as thick as the brush makes it: full across the brush, thin along it, and drawn out a little where it ends"""
    q = curve(line, .02); t = np.gradient(q, axis=0); a = np.arctan2(t[:, 1], t[:, 0]); far = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))]); w = BRUSH[0] + BRUSH[1] * np.abs(np.sin(a - SLANT)) ** 1.3
    w = np.convolve(np.pad(w, 3, 'edge'), np.ones(7) / 7, 'valid') * thick * (1 - .42 * np.exp(-(far[-1] - far) / .07)) * (1 - .22 * np.exp(-far / .05)); k = word['unit']
    return np.c_[(q[:, 0] - word['middle']) * k, word['y'] + q[:, 1] * k, w * k]


def ink(p, at, d):
    """white powder heaped along the middle of a stroke, a little sand in it towards its edge"""
    on = d < 0; p.fill(at, on, WHITE, SAND, np.clip(.30 + d / .0014 * .30, 0, .30), LETTER); h = p.h[at]; h[on] += .5 * np.minimum(-d[on], .0016)


@functools.cache
def words():
    """-> the drawing of both words without the last two strokes, the points of the sign over बे in the order her foot draws them, and x, y, r of the dot"""
    p = Paint()
    for w in WORDS:
        at, x, y = box(-.125, .125, w['y'] - 1.25 * w['unit'], w['y'] + .62 * w['unit']); far = np.full(p.c[at].shape, 9, 'f4'); r0, c0 = at[0].start, at[1].start
        for s in w['strokes']: (r, c), d = swell(stroke(w, s)[::2]); q = far[r.start - r0:r.stop - r0, c.start - c0:c.stop - c0]; np.minimum(q, d, out=q)
        ink(p, at, far)
    w = WORDS[1]; x, y, r = DOT_AT; return p, stroke(w, [(SIGN_AT[0] + a, b) for a, b in E_SIGN]), ((x - w['middle']) * w['unit'], w['y'] + y * w['unit'], r * w['unit'])


def write(part=1., dotted=1.):
    """the shape of the two words -> SIZE x SIZE, True inside. part: how much of the sign over बे is there; dotted: how much of the dot"""
    p, sign, (x, y, r) = words(); on = p.c > 0; n = int(np.ceil(part * len(sign)))
    if n > 1: at, d = swell(sign[:n]); on[at] |= d < 0
    if dotted > 0: at, u, v = box(x - .01, x + .01, y - .01, y + .01); on[at] |= np.hypot(u - x, v - y) < r * dotted ** .5
    return on


# ---- the wheel ----
@functools.cache
def middle():
    """the pixels the wheel lies on -> window, metres from the middle, radians"""
    at, x, y = box(-WHEEL - .006, WHEEL + .006, -WHEEL - .006, WHEEL + .006); return at, np.hypot(x, y), np.arctan2(y, x)


def bent(r): return 1.15 * (r / WHEEL) ** .9          # radians the petals are bent back


@functools.cache
def wheel():
    """the finished flower -> the colours alone, and with its white lines: (height, colour) of the window in middle()"""
    at, r, a = middle(); out = []
    for lines in (False, True):
        p = Paint(); line = p.line if lines else lambda *k, **m: None
        def row(k, turn, base, tip, wide, tone, t, full=.5, vein=0.):
            q = (a - bent(r)) * k / (2 * np.pi) + turn; v = (q - np.round(q)) * 2 * np.pi / k * r; d, s = petal(r, v, base, tip, wide, full); p.fill(at, d < 0, *tone, np.clip(t(s), 0, .92)); line(at, d, .0008)
            if vein: line(at, np.where((s > .12) & (s < .62), v, 9), vein)
            if lines and base > .015: p.fill(at, np.hypot(v, r - base - .80 * (tip - base)) < .0009, WHITE, high=LINE)
        row(12, .5, .020, .0600, .0125, (BLUE, SKY), lambda s: 1.9 * s - 1.0, .66)
        row(12, 0, .020, .0615, .0118, (PINK, PEACH), lambda s: 2.1 * s - 1.05, .60, .0005)
        row(12, .5, .012, .0440, .0088, (MARIGOLD, SUN), lambda s: 1.8 * s - .7, .60, .0004)
        row(8, 0, .006, .0290, .0078, (TEAL, MINT), lambda s: 1.8 * s - .8, .58)
        row(8, .5, .003, .0165, .0042, (CORAL, PEACH), lambda s: 1.6 * s - .7, .55)
        p.fill(at, r < .0058, WINE, PINK, .5); line(at, r - .0058, .0007)
        if lines:
            p.fill(at, r < .0018, SUN, high=LINE)
            for k in range(8): p.fill(at, np.hypot(r * np.cos(a) - .0039 * np.cos(k * np.pi / 4), r * np.sin(a) - .0039 * np.sin(k * np.pi / 4)) < .0007, WHITE, high=LINE)
        out.append((p.h[at], p.c[at]))
    return out


@functools.cache
def heap():
    """what they pushed together in the middle: the band's stripes in the shape of a leaf, its edge torn by feet"""
    at, r, a = middle(); x, y = r * np.cos(a), r * np.sin(a); c = np.array(STRIPES, 'u1')[np.floor((x + .128) / .0215 + .5 * np.sin(70 * y) + .16 * np.sin(260 * y + 90 * x)).astype(int) % 6]
    edge = .036 * np.clip(1 - (x / .0640) ** 2, 0, 1) ** .62 + .0016 * np.sin(330 * x + 1) + .0011 * np.sin(810 * x); on = (np.abs(y) < edge) & (r < WHEEL); rough = .35 + .25 * np.sin(420 * x + 160 * y)
    c = np.where(grit()[at] < .35 * rough, SHADE[c], c) * on; return (on * (FILL + .0003 * rough)).astype('f4'), c.astype('u1')


def swept(first, feet, picture):
    """from the dancers' own feet: how far (half turns) the two have gone round the middle, and where the line through them points now -> for each whirl half turns, direction, radians"""
    out = []; m = feet[..., :2].mean(2); v = m[:, 2:].mean(1) - m[:, :2].mean(1); a = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
    for (p, q), n, way in zip(WHIRLS, TURNS, (1, -1)):
        i, k = np.clip(p - first, 0, len(a) - 1), np.clip(min(picture, q) - first, 0, len(a) - 1); go = way * (a[i:k + 1] - a[i]); most = max(float(go.max()), 0) if picture >= p and len(go) else 0.
        out.append((min(most / np.pi, 2. * n), way, float(a[i]) + way * most))
    return out


def turned(first, feet, picture):
    """the middle of the picture while they whirl -> height, colour. Each spot is as the feet left it when they last went by"""
    at, r, a = middle(); (one, _, a1), (two, _, a2) = swept(first, feet, picture); bare, done = wheel(); h, c = heap()
    if picture > WHIRLS[1][1]: return done
    p1 = one - ((a1 - a) % np.pi) / np.pi if one > 0 else np.zeros_like(a); p1 = np.clip(p1, 0, None); most = 2 * TURNS[0]
    reach = np.where(p1 > 0, .008 + (WHEEL - .006) * np.clip(p1 / (most - 1.6), 0, 1) ** .85, 0)          # behind the feet: petals so far out
    # beyond that the band winds up, the more the nearer it lies to the feet, and is pushed outwards
    wind = p1 * 1.15 * np.exp(-np.maximum(r - reach, 0) / .021); b = a - wind; q = np.clip(r - .30 * reach * np.exp(-np.maximum(r - reach, 0) / .012), 0, None); x, y = q * np.cos(b), q * np.sin(b)
    n = h.shape; i = np.clip(((n[0] / 2) - y / PX).astype(int), 0, n[0] - 1); j = np.clip((n[1] / 2 + x / PX).astype(int), 0, n[1] - 1); rough = .0016 * np.sin(9 * a + 5 * p1) + .0010 * np.sin(23 * a)
    inside = r < reach + rough; ridge = np.exp(-((r - reach) / .003) ** 2) * (p1 > 0); lie = (h[i, j] + .0006 * ridge * (h[i, j] > 0)).astype('f4'); loose = (h[i, j] > 0) & (r < WHEEL) & (reach < .93 * WHEEL)
    H, C = np.where(inside, bare[0], lie * loose), np.where(inside, bare[1], c[i, j] * loose)
    if two > 0:          # the other way round: the white lines, from the middle outwards
        p2 = np.clip(two - ((a - a2) % np.pi) / np.pi, 0, None); lined = (p2 > 0) & (r < .006 + (WHEEL + .001) * np.clip(p2 / (2 * TURNS[1] - 1.8), 0, 1)); H, C = np.where(lined, done[0], H), np.where(lined, done[1], C)
    return H, C


# ---- the band: what feet do to loose powder ----
def window(a, b, r):
    """the pixels around the line a-b, widened by r -> their slices and how far each is from the line. None off the map"""
    lo, hi = np.minimum(a, b) - r, np.maximum(a, b) + r
    c0, c1 = max(int((lo[0] - X0) / PX), 0), min(int((hi[0] - X0) / PX) + 2, SIZE); r0, r1 = max(int((Y1 - hi[1]) / PX), 0), min(int((Y1 - lo[1]) / PX) + 2, SIZE)
    if c0 >= c1 or r0 >= r1: return None
    x, y = places(np.arange(c0, c1)[None], np.arange(r0, r1)[:, None]); e = np.subtract(b, a); t = np.clip(((x - a[0]) * e[0] + (y - a[1]) * e[1]) / (e @ e + 1e-12), 0, 1)
    return (slice(r0, r1), slice(c0, c1)), np.hypot(x - a[0] - t * e[0], y - a[1] - t * e[1])


def lay(h, c, a, b, r, high, colour):
    """powder along a-b, r wide to each side, highest in the middle, a second shade sprinkled in"""
    w = window(a, b, r)
    if not w: return
    at, d = w; on = d < r; new = (high * (1 - .5 * (d / r) ** 2)).astype('f4'); h[at] = np.where(on, np.maximum(h[at], new), h[at]); c[at] = np.where(on, np.where(grit()[at] < .28, SHADE[colour], colour), c[at])


def stamp_feet(h, c, first, feet, down, k, carried):
    """what these feet do to the powder in row k of their motion. carried: the colour under each foot that is down, handed on from row to row"""
    for i in np.nonzero(down[k])[0]:
        heel, toe = feet[k, i, :, :2]; mid = (heel + toe) / 2
        if i not in carried or not down[k - 1, i]:
            carried[i] = colour_at(*mid); rng = np.random.default_rng((first, k, int(i)))          # lands and kicks: specks all round
            for a, d, r in zip(rng.uniform(0, 2 * np.pi, 40), rng.uniform(.006, .019, 40), rng.uniform(.0004, .0011, 40)): p = mid + d * np.array([np.cos(a), np.sin(a)]); lay(h, c, p, p, r, .0003, carried[i])
        elif np.abs(feet[k, i, :, :2] - feet[k - 1, i, :, :2]).max() < PX: continue          # stands: nothing new
        else: lay(h, c, feet[k - 1, i, :, :2].mean(0), mid, .0050, .0004, carried[i])          # dragged
        lay(h, c, heel, toe, .0036, .0006, carried[i])


class Band:
    """his half ring and all that feet did to the floor. It remembers the last picture asked for and only adds the newest steps; an earlier picture starts afresh, so the answer never depends on the order of the questions"""
    def __init__(self, tracks): self.tracks = [(first, feet, feet[..., 2].min(2) < .0015) for first, feet in tracks]; self.fresh()
    def fresh(self): p = his(); self.h, self.c, self.done, self.carried = p.h.copy(), p.c.copy(), FEET_FROM - 1, [{} for _ in self.tracks]

    def at(self, picture):
        if picture < self.done: self.fresh()
        for n in range(self.done + 1, picture + 1):
            for (first, feet, down), carried in zip(self.tracks, self.carried):
                if first <= n < first + len(feet): stamp_feet(self.h, self.c, first, feet, down, n - first, carried)
        self.done = max(picture, self.done); return self.h.copy(), self.c.copy()


_last = []          # the feet asked for last, and their Band
def band(tracks, picture):
    if not (_last and len(_last[0]) == len(tracks) and all(a == b and p is q for (a, p), (b, q) in zip(_last[0], tracks))): _last[:] = [tracks, Band(tracks)]
    return _last[1].at(picture)


@functools.cache
def danced():
    """the motions of the dances on this floor that have been made"""
    import grains
    return tuple(grains.load(d) for d in DANCES if all((grains.MEDIA / f'motion/{d}_{w}.npz').exists() for w in grains.WOMEN))


@functools.cache
def around():
    """everything but the middle and the last two strokes: ring, paisleys, words"""
    p = Paint()
    for q in (ring(), side(), words()[0]): on = q.c > 0; p.c[on], p.h[on] = q.c[on], q.h[on]
    return p


def share(picture, span): return float(np.clip((picture - span[0] + 1) / (span[1] - span[0] + 1), 0, 1))


def at(picture, tracks=None):
    """-> height and colour of the powder on this film picture. tracks: [(first picture, feet as grains.load gives them)], by default every motion there is"""
    tracks = list(danced() if tracks is None else tracks)
    if picture < WRITE_FROM: return band([t for t in tracks if t[0] < WRITE_FROM], picture)
    p = around(); h, c = p.h.copy(), p.c.copy(); whirl = next((t for t in tracks if t[0] > WRITE_FROM), None); w = middle()[0]
    H, C = turned(*whirl, picture) if whirl else wheel()[1] if picture > WHIRLS[1][1] else heap(); on = C > 0; h[w][on], c[w][on] = H[on], C[on]
    _, sign, (x, y, r) = words(); n = int(np.ceil(share(picture, SIGN) * len(sign)))
    if n > 1: ink(_on(h, c), *swell(sign[:n]))
    if (k := share(picture, DOT)) > 0: dot(_on(h, c), x, y, r * k ** .5, WHITE, LETTER + .0004)
    return h, c


def _on(h, c): p = Paint.__new__(Paint); p.h, p.c = h, c; return p
