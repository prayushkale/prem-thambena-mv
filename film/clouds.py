"""Clouds of colour in the air over the doorstep, shots d01 to d17: the pink one they run through, dust under every stamp, the five colours at the end. Like the throwing at Holi, in slow light.
numpy only, but for the last part, which hands it to Blender: room.py puts an Air beside its Strewn. Where a cloud is on a picture is worked out from the picture alone, never from the one before.
A cloud is many tracers without a size. A throw carries them out quickly, the air stops them, they roll up in whirls and sink. Counted into a grid they are the haze; the coarser grains in it are Sculta's.

    clouds.py OUT.png 3080,3120,3445        -> the haze on these film pictures, from the front, without Blender

Metres on the doll, from the middle of the floor, z up."""
import functools, pathlib, sys, tempfile
from dataclasses import dataclass, replace
FILM = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import numpy as np
import arm, floors, grains, rangoli, shots, song
from rangoli import BLUE, CORAL, MARIGOLD, PINK, TEAL, WHITE

DANCE, BAR = 'doorstep', 60
FROM, TO = song.picture_of(60), song.picture_of(72, 3)          # the first picture of d01, the first after d17: then the air is clear
FIVE = (PINK, MARIGOLD, WHITE, TEAL, BLUE)                      # the colours of the five bowls behind them
VOXELS = 7e5                                                    # at most so many in the grid of one picture
FINEST = .0011
LIFTED = .012                                                   # a foot that was higher than this shortly before stamps, a lower one only shuffles


def picture_of(beat): return song.picture_of(BAR, 1 + beat)
def ease(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


@dataclass(frozen=True)
class Burst:
    """one throw. from_: where it starts, one or more places; wide, high: how far its haze gets; thick: how much of the light it takes at its thickest, about (optical depth)"""
    picture: int
    kind: str                                                   # puff: from a foot, all round and up; ring: runs outwards over the floor; plume: from a hand, up into a crown
    from_: tuple
    colours: tuple
    wide: float
    high: float
    thick: float
    life: float                                                 # seconds until nothing is left
    push: tuple = (0, 0, 0)                                     # carried this far as it opens
    many: int = 4000                                            # tracers
    grains: int = 0
    quick: float = .16                                          # seconds in which the air stops it
    sink: float = .035                                          # metres a second, in the end
    seed: int = 0


# ---- what is thrown when ----
@functools.cache
def bodies():
    """{who: (first picture, head (F, 3), left hand, right hand)} on the floor"""
    out = {}
    for w in grains.WOMEN:
        m = np.load(grains.MEDIA / f'motion/{DANCE}_{w}.npz'); n = [str(x).split(':')[-1] for x in m['names']]; home = floors.FLOORS[DANCE].home[w]
        out[w] = (int(m['first']), *(np.stack([q[:, 0] * arm.SMALL + home[0], -q[:, 2] * arm.SMALL + home[1], q[:, 1] * arm.SMALL], 1) for q in (m['P'][:, n.index(j)] for j in ('Head', 'LeftHand', 'RightHand'))))
    return out


def steps(first, feet):
    """every time a foot comes down hard: (picture, which of the four, where, how high it was just before)"""
    low = feet[..., 2].min(2); down = low < grains.DOWN; out = []
    for k in range(1, len(feet)):
        for i in np.nonzero(down[k] & ~down[k - 1])[0]:
            high = float(low[max(0, k - 12):k, i].max())
            if high > LIFTED: out.append((first + k, int(i), feet[k, i, :, :2].mean(0), high))
    return out


def small(first, feet):
    """a puff for every stamp and landing, in the colour that lies there"""
    out = []
    for n, (p, i, at, high) in enumerate(steps(first, feet)):
        if not FROM - 12 <= p < TO: continue
        hard = float(np.clip(high / .05, .35, 1)); out.append(Burst(p, 'puff', ((*at, .001),), (rangoli.colour_at(*at),), .011 + .012 * hard, .007 + .012 * hard, .30 + .35 * hard, .55 + .45 * hard, many=2500 + int(3500 * hard), seed=1000 + n))
    return out


def ring_pictures(first, feet):
    """the landing d10 opens with, and the two stamps after it, which d11 sees from above"""
    hits = steps(first, feet); near = lambda beat, i: min((h for h in hits if h[1] == i), key=lambda h: abs(h[0] - picture_of(beat)), default=None); return [(near(28, i), near(28, i + 1)) for i in (0, 2)] + [(near(30, 0),), (near(30, 2),)]


def big(first, feet):
    """the three clouds the story speaks of, and the rings of dust"""
    out, B = [], bodies(); foot = lambda beat, i: tuple(float(v) for v in feet[picture_of(beat) - first, i].mean(0)[:2]) + (.002,)
    for n, i in enumerate((0, 2)):                              # d06: they come down in the powder and run on through it, towards our right
        out.append(Burst(picture_of(15.75), 'puff', (foot(16.3, i), foot(16.3, i + 1)), (PINK, PINK, CORAL), .062, .105, 1.0, 2.3, (.030, .012, .014), 60000, 3600, .22, .030, 10 + n))
        out.append(Burst(picture_of(17.55), 'puff', (foot(17.5, i), foot(17.5, i + 1)), (PINK,), .045, .070, .8, 1.8, (.012, .020, .012), 40000, 2400, .20, .032, 20 + n))          # they leap out of it
        out.append(Burst(picture_of(18.5), 'puff', (foot(18.7, i), foot(18.7, i + 1)), (PINK, PINK, CORAL), .066, .122, 1.45, 2.6, (.002, .044, .028), 80000, 4400, .24, .030, 30 + n))          # and land: it stands behind them as Mogra comes out of it
    for n, hit in enumerate(ring_pictures(first, feet)):
        hit = [h for h in hit if h]
        if hit: at = np.mean([h[2] for h in hit], 0); out.append(Burst(hit[0][0], 'ring', ((*at, .002),), tuple(dict.fromkeys(rangoli.colour_at(at[0] + d, at[1]) for d in (-.02, .02))), .066, .015, .42, 1.4, many=70000, grains=3600, quick=.24, sink=.006, seed=40 + n))
    first_throw, second = ((MARIGOLD, CORAL), (PINK,), (TEAL,), (BLUE, PINK)), ((PINK, PINK, MARIGOLD), (MARIGOLD, CORAL), (BLUE, BLUE, TEAL), (TEAL,))
    for beat, high, thick, many, sink, hues in ((45.2, .085, .62, 30000, .075, first_throw), (46.8, .088, 1.25, 60000, .105, second)):          # d16 ends with their arms up: the first handful. In d17 they leap and throw all they have
        p = picture_of(beat)
        for n, (w, side) in enumerate((w, h) for w in grains.WOMEN for h in (2, 1)): q = B[w][side][p - first]; out.append(Burst(p, 'plume', (tuple(map(float, q)),), hues[n], .098, high, thick, 2.35, ((n - 1.5) * .034, .040, 0), many, 5200, .21, sink, 50 + n + (10 if beat > 46 else 0)))
    for n, (x, hue) in enumerate(zip((-.15, -.045, .035, .115, .225), (BLUE, PINK, WHITE, MARIGOLD, TEAL))): out.append(Burst(picture_of(46.9), 'puff', tuple((x + .075 * u, -.035 + .055 * v, .003) for u, v in np.random.default_rng(700 + n).uniform(-1, 1, (40, 2))), (hue,), .062, .115, .62, 2.3, (0, .040, .03), 30000, 1500, .26, .060, 70 + n))
    return out


@functools.cache
def bursts():
    import powder
    first, feet = powder.tracks()[DANCE]; return tuple(small(first, feet) + big(first, feet))


# ---- how it moves ----
@functools.cache
def whirls(n=64, cell=8):
    """a field of whirls that repeats after n: it never squeezes the haze together, it only turns it (the curl of smooth lumps). (n^3, 3), about -1..1"""
    rng = np.random.default_rng(7); g = rng.uniform(-1, 1, (n // cell,) * 3 + (3,)).astype('f4'); q = np.arange(n) / cell; i = q.astype(int); t = (q - i).astype('f4'); t = t * t * t * (t * (6 * t - 15) + 10)
    for a in range(3): s = [1] * 4; s[a] = n; u = t.reshape(s); g = np.take(g, i, a) * (1 - u) + np.take(g, (i + 1) % (n // cell), a) * u
    d = lambda k, a: np.roll(g[..., k], -1, a) - np.roll(g[..., k], 1, a); c = np.stack([d(2, 1) - d(1, 2), d(0, 2) - d(2, 0), d(1, 0) - d(0, 1)], -1); return (c / np.abs(c).max() * 1.6).astype('f4').reshape(-1, 3)


def whirl(x, long, shift):
    """the field at places x, one lump `long` metres; between its corners"""
    f = whirls(); n = 64; q = x * np.float32(8 / long) + np.asarray(shift, 'f4'); i = np.floor(q).astype('i4'); t = (q - i).astype('f4'); i &= n - 1; j = (i + 1) & (n - 1); out = np.zeros_like(x)
    X, Y, Z = ((i[:, 0] * n * n, j[:, 0] * n * n), (i[:, 1] * n, j[:, 1] * n), (i[:, 2], j[:, 2])); W = [(1 - t[:, a], t[:, a]) for a in range(3)]
    for a in (0, 1):
        for b in (0, 1):
            w = W[0][a] * W[1][b]; k = X[a] + Y[b]
            for c in (0, 1): out += f[k + Z[c]] * (w * W[2][c])[:, None]
    return out


def _tilted():
    """every size of whirl looks another way, else the grid they come from shows as a plaid"""
    rng = np.random.default_rng(5); return [(lambda q: q * np.sign(np.linalg.det(q)))(np.linalg.qr(rng.normal(size=(3, 3)))[0]).astype('f4') for _ in range(4)]


TILTED = _tilted()


@functools.lru_cache(200)
def sheets(b, n):
    """how much haze each tracer stands for: most of it lies in thin folded sheets, a little everywhere"""
    _, d, s, *_ = tracers(b, n); q = d * s[:, None]; out = sum(np.exp(-(whirl(q @ Q + np.float32(b.seed % 13), long, (0, 0, 0))[:, 0] / .11) ** 2) * much for Q, long, much in zip(TILTED, (1.1, .5), (1.6, .9))) + .22; return (out / out.mean()).astype('f4')


@functools.lru_cache(200)
def tracers(b, n, salt=0):
    """fixed for a throw: which start, which way, how far out (0..1), an angle, a chance number, which colour"""
    rng = np.random.default_rng((b.seed, b.picture, salt)); d = rng.normal(size=(n, 3)).astype('f4'); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    start = np.array(b.from_, 'f4')[rng.integers(len(b.from_), size=n)]; a = np.arctan2(d[:, 1], d[:, 0]); lump = whirl(d * .5 + np.float32(b.seed % 17), .7, (0, 0, 0))[:, 0]
    hue = np.array(b.colours, 'u1')[np.clip(((a / np.pi + 1) / 2 + .16 * lump + rng.normal(0, .05, n)) * len(b.colours), 0, len(b.colours) - 1e-3).astype(int)]
    return start, d, (rng.random(n) ** .45).astype('f4'), a.astype('f4'), rng.random(n).astype('f4'), hue


def opened(b, t): return 1 - np.exp(-t / b.quick)               # 0..1, how far the air has let it get
def left(b, t): return float(ease(t / .07) * (1 - ease((t / b.life - .30) / .70)))          # how much still hangs there


def places(b, t, n, salt=0, fall=0.):
    """where n of a throw's tracers are t seconds after it. fall: metres a second more, for grains"""
    start, d, s, a, u, _ = tracers(b, n, salt); g = opened(b, t); slow = .22 * t; size = np.float32(max(b.wide, b.high)); up = np.abs(d[:, 2])
    if b.kind == 'ring':
        ray = whirl(np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], 1) * 2.2, 1., (b.seed * 3.1, 0, 0))[:, 0] + .5 * whirl(np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], 1) * 4.1, 1., (0, b.seed * 2.3, 0))[:, 1]          # it runs further in some directions than in others
        r = .012 + (b.wide - .012) * g * (.30 + .70 * s ** .7) * (1 + .34 * ray) * (1 + .13 * d[:, 2]) + .012 * slow; high = b.high * u ** 1.6 * (.25 + .75 * s ** 2) * (.5 + .5 * g + slow) * (1 + .5 * ray)          # thin behind, a little billow at the front
        x = start + np.stack([np.cos(a) * r, np.sin(a) * r, np.maximum(high, 0)], 1)
    elif b.kind == 'plume':                                     # it leaves the hand as a whole, a tail behind and most of it in the crown, which goes on opening
        q = .38 + .62 * s; crown = ease((q - .38) / .5); w = b.wide * (.34 + .66 * crown) * s * (g + 1.6 * slow); x = start + np.stack([d[:, 0] * w * 1.15, d[:, 1] * w * .7, b.high * q * g + d[:, 2] * w * .8 * crown], 1) + np.array(b.push, 'f4') * (q * g)[:, None]
    else:
        x = start + np.stack([d[:, 0] * b.wide * s, d[:, 1] * b.wide * .8 * s, up * b.high * s], 1) * (g + slow) + np.array(b.push, 'f4') * (g * (.35 + .65 * s))[:, None]
    big = np.float32(max(g + slow, .12)); k = np.array([b.seed * 5.3 % 64, b.seed * 9.1 % 64, b.seed * 3.7 % 64]); y = ((x - start) / big).astype('f4'); own = start * np.float32(2.7)          # the whirls grow with the cloud, so it is torn from the first moment on and never a ball
    for (long, strong, drift), Q in zip(((.95, .34, 1.4), (.42, .22, 2.4), (.19, .095, 4.), (.085, .036, 6.)), TILTED): y += whirl((y + own) @ Q, size * long, k + (0, 0, -drift * t)) @ Q.T * np.float32(size * strong * (.42 if b.kind == 'ring' else 1))          # large ones first; the small ones ride on them
    x = start + y * big
    x[:, 2] -= (b.sink + fall * (.5 + u)) * t * t / (t + .45); flat = .0035; x[:, 2] = flat * np.logaddexp(0, x[:, 2] / flat) + .0002; return x


# ---- what one picture shows ----
CLEAR = dict(d06=.55, d07=.93, d08=.93, d13=.95, d16=.85, d17=.72)          # how much of the haze between the lens and a face is left out, else we lose it


def before_faces(x, picture):
    """0..1 for every place: how much of the haze there is shown. Thinner on the way from the lens to their faces"""
    s = next((s for s in shots.read() if s['first'] <= picture <= s['last'] and s['dance'] == DANCE), None); keep = np.ones(len(x), 'f4')
    if not s or s['id'] not in CLEAR: return keep
    eye = shots.lens(s, picture)
    for w in s['cast']:
        first, head, *_ = bodies()[w]; face = head[np.clip(picture - first, 0, len(head) - 1)] + (0, -.004, .008); way = face - eye; far = np.linalg.norm(way); way = way / far; q = x - eye.astype('f4'); along = q @ way.astype('f4')
        off = np.linalg.norm(q - along[:, None] * way.astype('f4'), axis=1); keep *= 1 - CLEAR[s['id']] * np.exp(-(off / (.017 * np.clip(along / far, .3, 1))) ** 4) * (1 - ease((along - far - .002) / .012))
    return keep


def blur(a):
    """the mean with both neighbours, twice, along the first three axes"""
    for axis in range(3):
        a = np.moveaxis(a, axis, 0)
        for _ in range(2): b = a.copy(); b[1:] += a[:-1]; b[:-1] += a[1:]; a = b / 3
        a = np.moveaxis(a, 0, axis)
    return a


TABLE = np.array([(0, 0, 0), *rangoli.COLOURS[1:]], 'f4')
IN_AIR = np.array([(0, 0, 0), *(np.array(c) * .86 + .09 for c in rangoli.COLOURS[1:])], 'f4')          # fine dust is paler than the heap it comes from
AGLOW = .17


def alive(picture): return [b for b in bursts() if b.picture <= picture < b.picture + b.life * song.FPS] if FROM <= picture < TO else []


@functools.lru_cache(2)
def haze(picture):
    """-> None where the air is clear, else (corner of the grid, size of a voxel, how thick (X, Y, Z), its colour (X, Y, Z, 3))"""
    X, W, C = [], [], []
    for b in alive(picture):
        t = (picture - b.picture + .5) / song.FPS; much = left(b, t)
        if much <= .002: continue
        x = places(b, t, b.many); r = b.wide * (.6 if b.kind == 'ring' else .55 if b.kind == 'plume' else .7); X.append(x); W.append(sheets(b, b.many) * np.float32(b.thick * much * np.pi * r * (b.high if b.kind != 'ring' else b.wide) / b.many)); C.append(tracers(b, b.many)[5])
    if not X: return None
    x, w, c = np.concatenate(X), np.concatenate(W), np.concatenate(C); w = w * before_faces(x, picture); lo, hi = np.percentile(x, .05, 0), np.percentile(x, 99.95, 0); h = max(FINEST, float(np.prod(hi - lo + .01) / VOXELS) ** (1 / 3)); lo = lo - 4 * h; n = np.ceil((hi - lo) / h).astype(int) + 4
    i = ((x - lo) / h).astype(int); on = ((i >= 2) & (i < n - 2)).all(1); k = i[on] @ (n[1] * n[2], n[2], 1); w = w[on] / h ** 3; hue = IN_AIR[c[on]]; size = int(n.prod())
    thick = blur(np.bincount(k, w, size).astype('f4').reshape(n)); rgb = np.stack([blur(np.bincount(k, w * hue[:, a], size).astype('f4').reshape(n)) for a in range(3)], -1); return lo, h, thick, rgb / np.maximum(thick, 1e-9)[..., None]


def crumbs(picture):
    """the coarser grains in the clouds -> places, colour, size (radius in metres). They fall faster than the haze and are gone soon after they have landed"""
    out = [(np.empty((0, 3), 'f4'), np.empty(0, 'u1'), np.empty(0, 'f4'))]
    for b in alive(picture):
        if not b.grains: continue
        t = (picture - b.picture + .5) / song.FPS; x = places(b, t, b.grains, 1, .05); start, d, s, a, u, hue = tracers(b, b.grains, 1); size = .00027 * np.exp(.9 * (u - .5)) * (1 - ease((t / b.life - .45 - .3 * s) / .25)) * ease((x[:, 2] - .0010) / .002) * np.sqrt(before_faces(x, picture)); on = size > .00003; out.append((x[on], hue[on], size[on].astype('f4')))
    return tuple(np.concatenate(q) for q in zip(*out))


# ---- a touch of it on their faces ----
TOUCH = dict(aboli=((-.040, -.010, -.040), .021, PINK, song.picture_of(65, 1), song.picture_of(69)), mogra=((0, .001, -.002), .0115, TEAL, song.picture_of(69), song.picture_of(71)))          # from the tip of her nose, metres on a person: her left, up, forward; how wide; from and to which picture


def touched(who, picture): _, _, _, a, b = TOUCH[who]; return dict(aboli=.85, mogra=.62)[who] * float(a <= picture < b)          # on and off at cuts


# ---- in Blender ----
class Air:
    """shows the haze as a volume and its grains as copies of Sculta's grain. room.py calls lie() for it as for the powder on the floor"""
    def __init__(self, strewn):
        """strewn: room.Strewn, whose mesh of grains is copied"""
        import bpy
        self.box = tempfile.TemporaryDirectory(); self.shown = None; self.file = 0; self.faces = []; S = bpy.context.scene.collection; self.shape = strewn.shape
        self.grain = strewn.grain.copy(); self.grain.data = strewn.grain.data.copy(); self.grain.name = 'air_grains'; S.objects.link(self.grain); self.grain.hide_render = True; self.room_for = len(self.grain.data.vertices) // len(self.shape)
        m = self.look = bpy.data.materials.new('powder_air'); m.use_nodes = True; n, l = m.node_tree.nodes, m.node_tree.links; n.clear(); v = n.new('ShaderNodeVolumePrincipled'); o = n.new('ShaderNodeOutputMaterial'); v.inputs['Color'].default_value = (1, 1, 1, 1); v.inputs['Color Attribute'].default_value = 'colour'; v.inputs['Density'].default_value = 1; v.inputs['Density Attribute'].default_value = 'density'; v.inputs['Anisotropy'].default_value = .30
        much, hue, strong, glow, both = (n.new('ShaderNode' + t) for t in ('Attribute', 'Attribute', 'Math', 'Emission', 'AddShader')); much.attribute_name, hue.attribute_name = 'density', 'colour'; strong.operation = 'MULTIPLY'; strong.inputs[1].default_value = AGLOW          # light that goes from grain to grain inside the cloud: Cycles would need many bounces for it, and minutes
        l.new(much.outputs['Fac'], strong.inputs[0]); l.new(strong.outputs[0], glow.inputs['Strength']); l.new(hue.outputs['Color'], glow.inputs['Color']); l.new(v.outputs[0], both.inputs[0]); l.new(glow.outputs[0], both.inputs[1]); l.new(both.outputs[0], o.inputs['Volume'])
        self.cloud = bpy.data.objects.new('air', bpy.data.volumes.new('air')); S.objects.link(self.cloud); self.cloud.hide_render = True

    def lie(self, pose, dance=None):
        """the air when the dolls show the pose of this picture"""
        if (pose, dance) == self.shown: return
        self.shown = pose, dance; self.brush(pose, dance); here = dance == DANCE; got = haze(pose) if here else None; self.cloud.hide_render = got is None
        if got: self.fill(*got)
        x, colour, size = crumbs(pose) if here else ((), (), ()); n, k = min(len(size), self.room_for), len(self.shape); self.grain.hide_render = not n
        if not n: return
        co = np.zeros((self.room_for, k, 3), 'f4'); co[..., 2] = -.05; co[:n] = x[:n, None] + size[:n, None, None] * self.shape; hue = np.ones((self.room_for, k, 4), 'f4'); hue[:n, :, :3] = TABLE[colour[:n]][:, None]
        me = self.grain.data; me.vertices.foreach_set('co', co.ravel()); me.attributes['colour'].data.foreach_set('color', hue.ravel()); me.update()

    def fill(self, corner, h, thick, colour):
        """a new file and a new block every time: Cycles keeps what it once loaded"""
        import bpy, openvdb
        move = openvdb.createLinearTransform([[h, 0, 0, 0], [0, h, 0, 0], [0, 0, h, 0], [*(float(q) + h / 2 for q in corner), 1]]); a, b = openvdb.FloatGrid(), openvdb.Vec3SGrid(); a.name, b.name = 'density', 'colour'; a.gridClass = openvdb.GridClass.FOG_VOLUME
        a.copyFromArray(np.ascontiguousarray(np.where(thick > .15, thick, 0), 'f4')); b.copyFromArray(np.ascontiguousarray(np.where(thick[..., None] > .15, colour, 0), 'f4')); a.transform = b.transform = move; self.file += 1; f = pathlib.Path(self.box.name) / f'{self.file}.vdb'; openvdb.write(str(f), grids=[a, b])
        old = self.cloud.data; v = bpy.data.volumes.new('air'); v.filepath = str(f); v.materials.append(self.look); self.cloud.data = v; bpy.data.volumes.remove(old); (f.parent / f'{self.file - 1}.vdb').unlink(missing_ok=True)

    def powder_faces(self, women):
        """stage.py tells whose faces there are: each gets a soft spot of powder, mixed into her skin's colour, invisible until TOUCH says so"""
        for w in women:
            at, wide, colour, *_ = TOUCH[w.who]; q = w.b.points; high = q[:, 1] > q[:, 1].max() - .28; tip = q[np.argmax(np.where(high & (abs(q[:, 0]) < .03), q[:, 2], -9))]
            for o in w.parts:
                m = o.data.materials[0]; key = m.name.split('.')[0]
                if key not in ('face', 'skin'): continue
                p = np.empty(len(o.data.vertices) * 3, 'f4'); o.data.vertices.foreach_get('co', p); p = p.reshape(-1, 3); p = np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1) @ w.b.turn.T * w.b.scale + w.b.shift; spot = np.exp(-(np.linalg.norm(p - tip - at, axis=1) / wide) ** 2).astype('f4')
                if spot.max() < .05: continue
                o.data.attributes.new('dab', 'FLOAT', 'POINT').data.foreach_set('value', spot); n, l = m.node_tree.nodes, m.node_tree.links; b = next(x for x in n if x.type == 'BSDF_PRINCIPLED'); skin = b.inputs['Base Color'].links[0].from_socket
                a, c, z, r, x, mix = (n.new('ShaderNode' + t) for t in ('Attribute', 'TexCoord', 'TexNoise', 'MapRange', 'Math', 'Mix')); a.attribute_name = 'dab'; z.inputs['Scale'].default_value = 260 / wide * .021 / max(np.ptp(p[:, 1]), .1) * .25; z.inputs['Detail'].default_value = 5
                add = n.new('ShaderNodeMath'); add.operation = 'MULTIPLY_ADD'; add.inputs[1].default_value = .9; l.new(c.outputs['Generated'], z.inputs['Vector']); l.new(z.outputs[0], add.inputs[0]); l.new(a.outputs['Fac'], add.inputs[2])          # the grain of the skin holds more of it here, less there
                r.interpolation_type = 'SMOOTHSTEP'; r.inputs['From Min'].default_value = .62; r.inputs['From Max'].default_value = 1.35; l.new(add.outputs[0], r.inputs[0]); x.operation = 'MULTIPLY'; x.inputs[1].default_value = 0; l.new(r.outputs[0], x.inputs[0])
                mix.data_type = 'RGBA'; A, B, out = mix.inputs[6], mix.inputs[7], mix.outputs[2]; B.default_value = (*rangoli.COLOURS[colour], 1); l.new(x.outputs[0], mix.inputs[0]); l.new(skin, A); l.new(out, b.inputs['Base Color']); self.faces.append((w.who, x.inputs[1]))
        self.shown = None

    def brush(self, pose, dance):
        for who, much in self.faces: much.default_value = touched(who, pose) if dance == DANCE else 0


def flat(picture, wide=480):
    """the haze from the front, lit evenly, over dark brown: x -.30 to .36, z 0 to .37"""
    im = np.full((wide * 9 // 16, wide, 3), (.05, .025, .012), 'f4'); got = haze(picture)
    if got:
        lo, h, thick, rgb = got; tau = thick.sum(1) * h; c = (thick[..., None] * rgb).sum(1) * h / np.maximum(tau, 1e-9)[..., None]; px = .66 / wide; X = ((-.30 + px * (np.arange(wide) + .5) - lo[0]) / h).astype(int); Z = ((px * (np.arange(len(im)) + .5) - lo[2]) / h).astype(int); a = ((X >= 0) & (X < len(tau)))[None] & ((Z >= 0) & (Z < tau.shape[1]))[:, None]
        T = np.exp(-tau.T[np.clip(Z, 0, tau.shape[1] - 1)][:, np.clip(X, 0, len(tau) - 1)])[..., None]; q = c.transpose(1, 0, 2)[np.clip(Z, 0, tau.shape[1] - 1)][:, np.clip(X, 0, len(tau) - 1)]; im = np.where(a[..., None], im * T + q * (1 - T), im)
    return np.uint8(255 * np.clip(im, 0, 1) ** (1 / 2.2))[::-1]


if __name__ == '__main__':
    from PIL import Image
    tiles = [flat(int(p)) for p in sys.argv[2].split(',')]; h, w, _ = tiles[0].shape; out = Image.new('RGB', (w * 4, h * -(-len(tiles) // 4))); [out.paste(Image.fromarray(t), (i % 4 * w, i // 4 * h)) for i, t in enumerate(tiles)]; out.save(sys.argv[1]); print(sys.argv[1])
