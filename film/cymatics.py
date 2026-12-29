"""The coloured powder on the loudspeaker's cloth (floor 'speaker'). A beating membrane sorts powder: the coarse grains gather in white lines where it stands still, the fine
ones in heaps where it swings most. So every pattern here is a sum of true membrane waves (Bessel functions), and every throw of drum.py lifts all of it and lays the next one.
numpy only, no Blender: room.py shows it. Same picture = same powder: everything that looks like chance has a fixed seed.

    cymatics.py OUT.png                     -> all patterns side by side, seen from above
    cymatics.py OUT.png 2654,2660           -> the powder on these film pictures, from above and from the front

Metres on the doll, counted from the middle of the cloth at rest, z up. Maps: row 0 is the near side (-y), as Blender wants its pictures."""
import functools, pathlib, sys
FILM = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import numpy as np
import drum, floors, grains, powder, rangoli, song
from rangoli import CORAL, MARIGOLD, PINK, SKY, SUN, TEAL, WHITE

SIZE, SPAN = 1024, .24                          # pixels and metres of the square map
PX = SPAN / SIZE
STEP = 4                                        # the heights are worked out on every fourth pixel: .9 mm
ROUND, HELD = .1075, .121                       # the powder's edge, inside the gold hem; where the cloth is held fast (room.CONE)
SKIN = .0005                                    # the layer lies on the threads, which stand .4 mm over the cloth
MOST = 60000
GRAVITY = .9                                    # as in grains.c: things fall as slowly as the dolls do
SHARES = {WHITE: .36, PINK: .17, SUN: .10, TEAL: .17, SKY: .09, CORAL: .07, MARIGOLD: .04}          # how many of the grains have which colour, all through the scene
COARSE = .13                                    # these are thicker crumbs, and fly highest: they make the crown
STRAY = .035                                    # these find no place in the pattern
PER = 1 / song.FPS

# (the beat whose throw lays it, its waves: how strong, how many arms, how many rings). It gets richer; the last is the richest
PATTERNS = ((0, ((1, 0, 4),)),
            (2.3, ((1, 0, 5), (.22, 6, 3))),
            (4.3, ((1, 0, 5), (.5, 6, 3))),
            (6.3, ((1, 6, 3), (.8, 0, 4))),
            (10.3, ((1, 8, 3), (.8, 0, 5))),
            (12.3, ((1, 8, 3), (.9, 0, 6), (.7, 16, 1))),
            (14.3, ((1, 12, 2), (1, 0, 5))),
            (16.3, ((1, 12, 3), (1, 0, 6), (.5, 6, 4))),
            (22.4, ((1, 6, 5), (.8, 12, 3), (.8, 0, 6))),
            (24.3, ((1, 12, 3), (1.1, 0, 7), (.6, 6, 5))),
            (26.3, ((1.2, 0, 7), (1, 12, 3), (.7, 24, 1))),
            (29.9, ((1, 0, 8), (1, 12, 3), (1, 24, 2))))


def picture_of(beat): return song.picture_of(drum.speaker.BAR, 1 + beat)


THROWS = tuple(picture_of(b) for b, _ in PATTERNS)


# ---- the patterns ----
@functools.cache
def bessel(n):
    """J_n on 0..60: Bessel's own integral, because Blender's Python has no scipy"""
    x = np.linspace(0, 60, 6001); t = (np.arange(256) + .5) * np.pi / 256
    return x, np.cos(n * t[None] - x[:, None] * np.sin(t)[None]).mean(1)


def still(n, m):
    """the m-th place where J_n is zero"""
    x, j = bessel(n); i = np.nonzero((j[1:-1] * j[2:] < 0) & (x[1:-1] > .5))[0][m - 1] + 1; return x[i] - j[i] * (x[i + 1] - x[i]) / (j[i + 1] - j[i])


@functools.cache
def ground():
    a = (np.arange(SIZE) + .5) * PX - SPAN / 2; x, y = np.meshgrid(a, a); return x, y, np.hypot(x, y), np.arctan2(y, x)


def wave(waves):
    """how far each spot swings"""
    _, _, r, t = ground(); u = np.zeros((SIZE, SIZE))
    for strong, n, m in waves: x, j = bessel(n); u += strong / np.abs(j).max() * np.interp(r / ROUND * still(n, m), x, j) * np.cos(n * (t - np.pi / 2))
    return u


@functools.cache
def pattern(i):
    """-> (height in metres, colour) of pattern i, SIZE x SIZE; i = -1: the heap it all begins with"""
    x, y, r, _ = ground(); rough = powder.noise(SIZE, 5, 71) * .0004
    if i < 0:                                               # the first pattern, still pushed together in the middle
        c = pattern(0)[1]; m = np.rint((np.arange(SIZE) + .5 - SIZE / 2) / HEAP + SIZE / 2 - .5).astype(int); on = (m >= 0) & (m < SIZE); m = np.clip(m, 0, SIZE - 1); c = np.where(on[:, None] & on[None], c[m][:, m], 0)
        return np.where(c > 0, .0008 + .006 * np.clip(1 - r / (ROUND * HEAP), 0, 1), 0).astype('f4'), c.astype('u1')
    c = np.zeros((SIZE, SIZE), 'u1')
    waves = PATTERNS[i][1]; u = wave(waves); slope = np.hypot(*np.gradient(u, PX)); k = max(still(n, m) for _, n, m in waves) / ROUND
    q = np.abs(u) / np.sqrt(u * u + (slope / k) ** 2 + 1e-12) + rough * 60; d = np.abs(u) / (slope + 1e-9) + rough * .5; up = u > 0; out = r > .066          # q: 1 on the hills; d: metres to the still line
    for on, hue in ((q > .80, np.where(up, np.where(out, CORAL, PINK), TEAL)), (q > .925, np.where(up, np.where(out, PINK, SUN), SKY)), (q > .985, np.where(up, np.where(out, SUN, MARIGOLD), WHITE))): c = np.where(on, hue, c)
    line = d < .00085; c[line] = WHITE; c[np.abs(r - ROUND + .0012) < .0011] = WHITE; c[r > ROUND] = 0
    high = np.where(c == 0, 0, np.where(line, .0010, .0004 + .0011 * np.clip((q - .8) / .2, 0, 1))); return high.astype('f4'), c.astype('u1')


@functools.cache
def crumbs():
    """fixed for the scene: two numbers 0..1 for every crumb of the layer (about .5 mm), and how light it is"""
    n = SIZE // 2; one = lambda seed: np.random.default_rng(seed).random((n, n), 'f4').repeat(2, 0).repeat(2, 1)
    return one(81), one(82), (1 + .10 * powder.noise(SIZE, 2, 83) + .06 * powder.noise(SIZE, 14, 84) + np.random.default_rng(85).normal(0, .06, (SIZE, SIZE))).astype('f4')


def give(r): return np.clip(1 - (np.asarray(r) / HELD) ** 2, 0, 1)
def flight(high): return np.sqrt(8 * high / GRAVITY)          # seconds in the air


def strength(picture):
    """metres the highest grains fly when this kick throws them"""
    if picture == picture_of(drum.LAST_THROW): return .20
    return max([.095 * h / .055 for w in drum.speaker.THROWS.values() for a, _, h in w if picture_of(a) == picture], default=.012)


def from_foot(foot, x, y):
    """metres from the sole's line heel-toe, and the way out from it"""
    a, e = foot[0, :2], foot[1, :2] - foot[0, :2]; t = np.clip(((x - a[0]) * e[0] + (y - a[1]) * e[1]) / (e @ e + 1e-12), 0, 1); ox, oy = x - a[0] - t * e[0], y - a[1] - t * e[1]; d = np.hypot(ox, oy)
    return d, ox / (d + 1e-9), oy / (d + 1e-9)


HEAP = .37                                      # how small the heap is that it all begins with
SOLE, SPLASH = .0046, .020                      # as far as a foot wipes the cloth bare; as far as its splash throws


class Powder:
    """first, feet: as grains.load('speaker') gives them (F, 4 feet, heel and toe, x y z)"""
    def __init__(self, first, feet):
        low = feet[..., 2].min(2); hit = (low[1:] < grains.DOWN) & (low[:-1] >= grains.DOWN)
        self.steps = [(first + 1 + int(k), feet[k + 1, i], min(float(low[k, i] - low[k + 1, i]) * song.FPS / .15, 1)) for k, i in np.argwhere(hit)]          # when a foot comes down, where, how hard
        rng = np.random.default_rng(91); many = {c: int(MOST * s) for c, s in SHARES.items()}; many[WHITE] += MOST - sum(many.values())
        self.colour = np.repeat(np.array(list(many), 'u1'), list(many.values())); self.coarse = rng.random(MOST) < COARSE; self.size = (.00027 * np.exp(rng.normal(0, .22, MOST)) * np.where(self.coarse, 1.75, 1)).astype('f4')
        self.lies = [self.places(i, many) for i in range(len(PATTERNS))]; self.near(many); self.lies.insert(0, self.lies[0] * np.float32(HEAP)); self.hops = self.throw()

    @staticmethod
    def places(i, many):
        """where every grain lies in pattern i. Within a colour they are sorted along one winding line, so a grain never has far to go to the next pattern"""
        _, c = pattern(i); rng = np.random.default_rng((92, i)); out = []
        for hue, n in many.items():
            rows, cols = np.nonzero(c == hue)
            if not len(rows): rows, cols = np.nonzero(c)
            pick = rng.permutation(len(rows)); pick = np.resize(pick, n); p = np.stack([cols[pick], rows[pick]], 1) + rng.random((n, 2)); p = p * PX - SPAN / 2
            cell = ((p + SPAN / 2) / SPAN * 64).astype(int); key = sum(((cell[:, 0] >> b & 1) << 2 * b) + ((cell[:, 1] >> b & 1) << 2 * b + 1) for b in range(6)); p = p[np.argsort(key, kind='stable')]
            own = np.random.default_rng((94, hue)); lost = own.random(n) < STRAY; a, r = own.uniform(0, 2 * np.pi, n), .97 * ROUND * np.sqrt(own.random(n)); p[lost] = (np.stack([r * np.cos(a), r * np.sin(a)], 1) + rng.normal(0, .002, (n, 2)))[lost]; out.append(p)          # a stray stays about where it is
        return np.concatenate(out).astype('f4')

    def near(self, many, rounds=160):
        """nobody flies across the cloth: two grains of a colour whose ways cross swap their places in the next pattern, again and again"""
        a = 0
        for hue, n in many.items():
            free = a + np.nonzero(np.random.default_rng((94, hue)).random(n) >= STRAY)[0]; a += n; rng = np.random.default_rng((95, hue)); m = len(free) // 2
            for old, new in zip(self.lies, self.lies[1:]):
                p, q = old[free], new[free]
                for _ in range(rounds):
                    o = rng.permutation(len(free)); i, j = o[:m], o[m:2 * m]; cross = ((p[i] - p[j]) * (q[i] - q[j])).sum(1) < 0; i, j = i[cross], j[cross]; q[i], q[j] = q[j], q[i]
                new[free] = q

    def throw(self):
        """every hop of the scene: (picture, which grains, from, to, how high, seconds)"""
        at, free = self.lies[0].copy(), np.zeros(MOST); hops = []          # where they lie or will land; the picture from which they lie
        events = sorted([(p, 0, None, 0) for p in drum.KICKS] + [(p, 1, f, hard) for p, f, hard in self.steps], key=lambda e: e[:2])
        for n, (p, kind, foot, hard) in enumerate(events):
            rng = np.random.default_rng((93, n)); u = rng.random(MOST); here = free <= p; r = np.hypot(at[:, 0], at[:, 1])
            if kind == 0:
                high = strength(p); new = p in THROWS; u = np.where(self.coarse & new, .5 + .5 * u, u); h = (.0025 + high * u ** 3 * rng.uniform(.7, 1.15, MOST)) * give(r) ** 1.2 if new else high * u ** 2 * give(r) ** 1.2
                which = np.nonzero(here if new else here & (rng.random(MOST) < .4))[0]; h = h[which]; to = at[which].copy()
                slow = rng.uniform(.17, .36, len(which)); after = min([k for k in drum.KICKS if k > p], default=p + 24)
                if not new: h = np.minimum(h, GRAVITY * ((after - p) * PER) ** 2 / 8)          # a landing's little hop is over before the next kick
                for _ in range(3 if new else 0):
                    down = np.searchsorted(THROWS, p + flight(h) / PER, 'right'); to = np.stack(self.lies)[down, which]          # the pattern that lies there when it comes down
                    h = np.maximum(h, np.minimum(GRAVITY * (np.linalg.norm(to - at[which], axis=1) / slow) ** 2 / 8, .13))          # who has far to go flies high; none shoots across the cloth, and no two together
                T = flight(h)
            else:
                d, ox, oy = from_foot(foot, at[:, 0], at[:, 1]); near = here & ((d < SOLE) | (rng.random(MOST) < hard * np.clip(1 - d / SPLASH, 0, 1))); which = np.nonzero(near)[0]; d = d[which]
                h = .0008 + (.4 + .6 * hard) * .016 * u[which] ** 2.2 * np.clip(1.15 - d / SPLASH, .1, 1); T = flight(h); go = np.where(d < SOLE, SOLE - d + .0005, 0) + .055 * hard * T * rng.random(len(which))
                to = at[which] + np.stack([ox[which], oy[which]], 1) * go[:, None]; far = np.hypot(*to.T); to *= np.minimum(1, ROUND / np.maximum(far, 1e-9))[:, None]
            hops.append((p, which, at[which].copy(), to.astype('f4'), h.astype('f4'), T.astype('f4'))); at[which] = to; free[which] = p + T / PER
        return hops

    def grains(self, picture):
        """-> places (z over the cloth at rest), colour, size, and which of them are in the air"""
        a, b = self.lies[0].copy(), self.lies[0].copy(); h, T, since = (np.zeros(MOST, 'f4') for _ in range(3)); T += 1e-6; since -= 1e6
        for p, which, frm, to, high, long in self.hops:
            if p > picture: break
            a[which], b[which], h[which], T[which], since[which] = frm, to, high, long, p
        t = np.clip((picture - since) * PER / T, 0, 1).astype('f4'); return np.c_[a + (b - a) * t[:, None], 4 * h * t * (1 - t)].astype('f4'), self.colour, self.size, t < 1

    def layer(self, picture):
        """-> (height, colour) of the fine layer under the grains: it leaves crumb by crumb and comes down so"""
        i = int(np.searchsorted(THROWS, picture, 'right')) - 1; x, y, r, _ = ground(); u, w, _ = crumbs(); h, c = pattern(i)
        if i >= 0:
            t = (picture - THROWS[i]) * PER; new = t > .12 + (.62 if i == 0 else .40) * u + .16 * w * give(r)
            if t < .10: old = pattern(i - 1); gone = u < .35 + t / .10; h, c = np.where(gone, 0, old[0]), np.where(gone, 0, old[1])
            else: h, c = np.where(new, h, 0), np.where(new, c, 0)
        start = THROWS[i] if i >= 0 else 0
        for k in drum.KICKS:                                # a landing lifts only a part of it, for a moment
            if start < k <= picture and picture - k < 4: up = (w < .35) & ((picture - k) * PER < .06 + .1 * u); h, c = np.where(up, 0, h), np.where(up, 0, c)
        for p, foot, hard in self.steps:
            if start <= p <= picture:
                lo = foot[:, :2].min(0) - SPLASH; hi = foot[:, :2].max(0) + SPLASH; j0, i0 = np.clip(((lo + SPAN / 2) / PX).astype(int), 0, SIZE); j1, i1 = np.clip(((hi + SPAN / 2) / PX).astype(int), 0, SIZE); s = np.s_[i0:i1, j0:j1]; d = from_foot(foot, x[s], y[s])[0]
                bare = d < SOLE * (.75 + .4 * w[s])
                if (picture - p) * PER < .22: bare |= (w[s] < 1.1 * hard * (1 - d / SPLASH)) & ((picture - p) * PER < .07 + .15 * u[s])
                h, c = h.copy(), c.copy(); h[s][bare] = 0; c[s][bare] = 0
        return h.astype('f4'), c.astype('u1')

    @functools.lru_cache(2)
    def at(self, picture):
        """-> skin heights (every STEP-th pixel), rgba, grains' places, colour, size, which fly"""
        h, c = self.layer(picture); skin = SKIN + powder.blur(powder.blur(h, 2), 2)[STEP // 2::STEP, STEP // 2::STEP]
        rgba = np.empty((SIZE, SIZE, 4), 'f4'); rgba[..., :3] = np.clip(np.array([(.3, .1, .07), *rangoli.COLOURS[1:]], 'f4')[c] * crumbs()[2][..., None], 0, 1); rgba[..., 3] = c > 0
        x, colour, size, fly = self.grains(picture); x[:, 2] += height(skin, x[:, 0], x[:, 1]); return skin, rgba, x, colour, size, fly


def height(skin, x, y):
    """the layer's height at these places, between its pixels"""
    n = len(skin); u = np.clip((np.asarray(x) + SPAN / 2) / (PX * STEP) - .5, 0, n - 1.001); v = np.clip((np.asarray(y) + SPAN / 2) / (PX * STEP) - .5, 0, n - 1.001); i, j = u.astype(int), v.astype(int); a, b = u - i, v - j
    return (skin[j, i] * (1 - a) + skin[j, i + 1] * a) * (1 - b) + (skin[j + 1, i] * (1 - a) + skin[j + 1, i + 1] * a) * b


def rides(places):
    """how much of the cloth's height each grain takes with it: all where it lies, less the higher it flies. So none is ever below the cloth, and none jumps when it lands"""
    return (give(np.hypot(places[:, 0], places[:, 1])) * np.exp(-np.maximum(places[:, 2] - SKIN, 0) / (drum.HIGHEST / 1000))).astype('f4')


@functools.cache
def film():
    """the powder of the film's own dance"""
    return Powder(*grains.load('speaker'))


# ---- in Blender: room.py hands over its own way of showing powder (Strewn) and the list of what the drum lifts (CLOTH) ----
def on_cloth(Strewn, CLOTH, middle):
    """what room.POWDER holds on this floor: Sculta's middle skin and its grain, moved and painted. The cloth's height is added by room.flicker, as for the cloth itself"""
    import bpy

    class Laid(Strewn):
        def __init__(self):
            c = bpy.data.collections['powder'] if 'powder' in bpy.data.collections else sys.modules['room'].load('powder'); S = bpy.context.scene.collection; self.pictures = 0; look = self.ground_look(); room = sys.modules['room']
            uv = next(n for n in look.node_tree.nodes if n.type == 'MAPPING'); uv.inputs['Location'].default_value = (middle[0] - SPAN / 2, middle[1] - SPAN / 2, 0); uv.inputs['Scale'].default_value = (SPAN, SPAN, 1)
            o = next(o for o in c.objects if o.name.startswith('ground_11')).copy(); me = o.data = o.data.copy(); room.smooth(me); me.materials[0] = look; S.objects.link(o)
            co = np.empty(len(me.vertices) * 3, 'f4'); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3); co[:, :2] -= (co[:, :2].min(0) + co[:, :2].max(0)) / 2; o.matrix_world = room.Matrix.Translation(middle)
            r = np.hypot(co[:, 0], co[:, 1]); self.flat = co; self.skin_rest = co.copy(); CLOTH.append((me, self.skin_rest, give(r), np.array((0, 0, 1))))
            self.grain, self.shape = self.heap(next(o for o in c.objects if o.name.startswith('grain'))); self.grain.matrix_world = room.Matrix.Translation(middle); S.objects.link(self.grain); k = len(self.shape)
            self.rest, self.up = np.zeros((MOST * k, 3), 'f4'), np.zeros(MOST * k, 'f4'); self.rest[:, 2] = -.05; self.grain.data.vertices.foreach_set('co', self.rest.ravel()); self.grain.data.update(); CLOTH.append((self.grain.data, self.rest, self.up, np.array((0, 0, 1))))
            hue = np.ones((MOST, k, 4), 'f4'); hue[..., :3] = np.array([(0, 0, 0), *rangoli.COLOURS[1:]], 'f4')[film().colour][:, None]; self.grain.data.attributes['colour'].data.foreach_set('color', hue.ravel()); self.shown = None

        def paint(self, rgba):
            old = self.texture.image; self.pictures += 1; i = bpy.data.images.new(f'cymatics_{self.pictures}', SIZE, SIZE, alpha=True); i.colorspace_settings.name = 'Non-Color'; i.alpha_mode = 'CHANNEL_PACKED'
            i.pixels.foreach_set(rgba.ravel()); i.update(); self.texture.image = i
            if old: bpy.data.images.remove(old)

        def lie(self, pose, dance=None):
            if pose == self.shown: return
            self.shown = pose; skin, rgba, x, _, size, _ = film().at(pose); self.paint(rgba); x0, y0 = self.flat[:, 0], self.flat[:, 1]
            self.skin_rest[:] = self.flat; self.skin_rest[:, 2] += np.where(np.hypot(x0, y0) < ROUND + .001, height(skin, x0, y0), -.004)
            self.rest[:] = (x[:, None] + size[:, None, None] * self.shape).reshape(-1, 3); self.up[:] = np.repeat(rides(x), len(self.shape))
    return Laid()


# ---- flat pictures, to look at without Blender ----
def flat(rgba, places=None, colour=None):
    cloth = np.array((.055, .016, .012), 'f4'); im = np.where(rgba[..., 3:] > 0, rgba[..., :3], cloth); im[ground()[2] > .114] = .01
    if places is not None: j, i = np.clip(((places[:, :2] + SPAN / 2) / PX).astype(int), 0, SIZE - 2).T; hue = np.array([(0, 0, 0), *rangoli.COLOURS[1:]], 'f4')[colour]; [im.__setitem__((i + a, j + b), hue) for a in (0, 1) for b in (0, 1)]
    return np.uint8(255 * np.clip(im, 0, 1) ** (1 / 2.2))[::-1]


def front(places, colour):
    im = np.full((SIZE, SIZE, 3), .02, 'f4'); o = np.argsort(-places[:, 1]); j = np.clip(((places[o, 0] + SPAN / 2) / PX).astype(int), 0, SIZE - 2); i = np.clip((places[o, 2] / PX).astype(int) + 20, 0, SIZE - 2)
    hue = np.array([(0, 0, 0), *rangoli.COLOURS[1:]], 'f4')[colour[o]]; [im.__setitem__((i + a, j + b), hue) for a in (0, 1) for b in (0, 1)]; return np.uint8(255 * im ** (1 / 2.2))[::-1]


if __name__ == '__main__':
    from PIL import Image
    if len(sys.argv) > 2: got = [film().at(int(p)) for p in sys.argv[2].split(',')]; tiles = [t for g in got for t in (flat(g[1], g[2], g[3]), front(g[2], g[3]))]; wide = 4
    else: tiles = [flat(np.dstack([np.array([(0, 0, 0), *rangoli.COLOURS[1:]], 'f4')[c] * crumbs()[2][..., None], c > 0])) for _, c in (pattern(i) for i in range(len(PATTERNS)))]; wide = 4
    S = 480; out = Image.new('RGB', (S * wide, S * -(-len(tiles) // wide))); [out.paste(Image.fromarray(t).resize((S, S), Image.LANCZOS), (n % wide * S, n // wide * S)) for n, t in enumerate(tiles)]; out.save(sys.argv[1]); print(sys.argv[1])
