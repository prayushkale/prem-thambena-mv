"""What room.py needs to show the loose colour of the doorstep: rangoli.py's maps as heights and as a picture, grains.py's grains as one list.
numpy only, so it runs inside Blender and in tests. Everything that looks like chance comes from fixed seeds."""
import functools, pathlib, sys
FILM = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import numpy as np
import floors, grains, rangoli

STEP = 2                                        # the heights are worked out on every second pixel of the maps: .7 mm, finer than the skin's corners
MOST = 60000                                    # grains in one picture
SHARE = .45                                     # of grains.py's grains are shown: the three dances of this floor together throw about 133,000
SKIN, UNDER = .00015, -.002                     # metres: where the skin lies on bare powder, and where it hides below the stone


def writing():
    """the shape of the two words. room.py still asks for it from the time when it came from a font; rangoli.py draws it itself now"""
    return rangoli.write()


def tracks():
    """{dance: (first picture, feet)} of the dances on this floor that have been made, as grains.load gives them. It doesn't import the dances:
    stage.py refuses a script that its fingerprint doesn't know, and only the dance being filmed is in it"""
    home, out = floors.FLOORS['doorstep'].home, {}
    for d in rangoli.DANCES:
        files = [grains.MEDIA / f'motion/{d}_{w}.npz' for w in grains.WOMEN]
        if not all(f.exists() for f in files): continue
        made = [np.load(f) for f in files]; n = min(len(m['P']) for m in made)
        if int(made[0]['first']) != int(made[1]['first']): raise SystemExit(f'The two motions of {d} start on different pictures. Run dance/make.py {d} again.')
        out[d] = int(made[0]['first']), np.concatenate([grains.feet_of(m['names'], m['P'][:n], home[w]) for m, w in zip(made, grains.WOMEN)], 1)
    return out


def noise(size, cell, seed):
    """smooth lumps about `cell` pixels wide, -1..1, size x size"""
    rng = np.random.default_rng(seed); n = size // cell + 2; g = rng.uniform(-1, 1, (n, n)).astype('f4'); q = np.arange(size, dtype='f4') / cell; i = q.astype(int); t = q - i; t = t * t * (3 - 2 * t)
    a = g[i] * (1 - t)[:, None] + g[i + 1] * t[:, None]; return a[:, i] * (1 - t) + a[:, i + 1] * t


@functools.cache
def fields():
    """fixed for the whole film: from which pixel each pixel takes its powder (so that no line has a ruled edge, and none of the fine ones breaks), and how light each crumb is"""
    n = rangoli.SIZE; wobble = lambda s: 1.3 * noise(n, 26, s) + 1.0 * noise(n, 6, s + 1); i = np.arange(n)
    r = np.clip(np.rint(i[:, None] + wobble(3)), 0, n - 1).astype('i4'); c = np.clip(np.rint(i[None] + wobble(5)), 0, n - 1).astype('i4')
    light = 1 + .13 * noise(n, 2, 11) + .07 * noise(n, 5, 12) + .06 * noise(n, 40, 13) + np.random.default_rng(14).normal(0, .07, (n, n)); lumps = .00022 * noise(n // STEP, 3, 17)
    return (r * n + c).ravel(), light.astype('f4'), lumps.astype('f4')


def blur(a, r):
    """the mean of the (2r+1) x (2r+1) square round every pixel; beyond the edge there is nothing"""
    for axis in (0, 1):
        s = np.cumsum(np.pad(a, [(r + 1, r) if k == axis else (0, 0) for k in (0, 1)]), axis=axis, dtype='f8')
        a = ((s[2 * r + 1:] - s[:-2 * r - 1]) if axis == 0 else (s[:, 2 * r + 1:] - s[:, :-2 * r - 1])).astype('f4') / (2 * r + 1)
    return a


def maps(h, c):
    """rangoli.at()'s maps -> (skin, rgba). skin: how high the skin lies over the floor, on every STEPth pixel, UNDER where there is no powder near;
    rgba: (SIZE, SIZE, 4), the bottom row first, as Blender wants its pictures"""
    take, light, lumps = fields(); h, c = (a.ravel()[take].reshape(a.shape) for a in (h, c))
    small = h[::STEP, ::STEP]; soft = blur(blur(small, 2), 2); near = blur((small > 0).astype('f4'), 3) > 1e-4
    skin = np.where(near, np.maximum(SKIN + soft + np.where(soft > 0, lumps * np.minimum(soft / .0003, 1), 0), SKIN), UNDER).astype('f4')
    table = np.array([(.6, .55, .5), *rangoli.COLOURS[1:]], 'f4'); rgba = np.empty((*c.shape, 4), 'f4'); rgba[..., :3] = np.clip(table[c] * light[..., None], 0, 1); rgba[..., 3] = c > 0
    return skin, rgba[::-1]


def height(skin, x, y):
    """the skin at these places (metres on the floor), between its pixels"""
    n = skin.shape[0]; px = rangoli.PX * STEP; u = np.clip((np.asarray(x) - rangoli.X0) / px - .25, 0, n - 1.001); v = np.clip((rangoli.Y1 - np.asarray(y)) / px - .25, 0, n - 1.001)
    i, j = u.astype(int), v.astype(int); a, b = u - i, v - j
    return (skin[j, i] * (1 - a) + skin[j, i + 1] * a) * (1 - b) + (skin[j + 1, i] * (1 - a) + skin[j + 1, i + 1] * a) * b


class Loose:
    """the grains of one picture. A dance's own grains move; those of the dances before it on this floor lie where they were left, until the floor is
    set in order while nobody looks (rangoli.WRITE_FROM). In the whirl a grain has from its first picture on the colour of the petal it will come to lie on, and one
    that would end beside the wheel is never shown: so the words, their dot and the ring stay clean"""
    def __init__(self, tracks):
        """tracks: {dance: (first picture, feet)}, as tracks() gives them"""
        self.tracks = tracks
        self.runs, self.ends, self.fates = {}, {}, {}          # dance -> (the running simulation, what it gave last); its last picture's grains; which of its grains are shown, and their colours

    def state(self, dance, picture):
        first, feet = self.tracks[dance]; picture = min(picture, first + len(feet) - 1); run, got = self.runs.get(dance, (None, None))
        if run is None or got[0] > picture: run = grains.simulate(first, feet); got = next(run)
        while got[0] < picture: got = next(run)
        self.runs[dance] = run, got; places, colour, size = got[1:]
        if first < rangoli.WRITE_FROM: return self.shown(first, places, colour, size)
        on, hue = self.fate(dance); n = len(size); return places[on[:n]], hue[:n][on[:n]], size[on[:n]]

    def fate(self, dance):
        if dance not in self.fates:
            first, feet = self.tracks[dance]
            for _, places, colour, size in grains.simulate(first, feet): pass
            (r, c), x, y = rangoli.middle()[0], places[:, 0], places[:, 1]; hue = rangoli.wheel()[1][1]; j = ((x - rangoli.X0) / rangoli.PX).astype(int) - c.start; i = ((rangoli.Y1 - y) / rangoli.PX).astype(int) - r.start
            on = (i >= 0) & (i < hue.shape[0]) & (j >= 0) & (j < hue.shape[1]); end = np.zeros(len(size), 'u1'); end[on] = hue[i[on], j[on]]
            self.fates[dance] = (end > 0) & (np.random.default_rng((first, 45)).random(len(size)) < SHARE), end
        return self.fates[dance]

    @staticmethod
    def shown(first, places, colour, size):
        """a fixed choice: a grain that is shown once is shown on every later picture"""
        on = np.random.default_rng((first, 45)).random(len(size)) < SHARE; return places[on], colour[on], size[on]

    def at(self, picture, dance=None):
        """-> places, colour, size on this picture. dance: the dance being filmed (the dances of this floor overlap by a few beats); none: go by the picture"""
        names = [d for d in rangoli.DANCES if d in self.tracks]; tidy = picture >= rangoli.WRITE_FROM
        if dance in names: here = names.index(dance)
        else: here = max((i for i, d in enumerate(names) if self.tracks[d][0] <= picture), default=-1)
        out = [(np.empty((0, 3), 'f4'), np.empty(0, 'u1'), np.empty(0, 'f4'))]
        for d in names[:max(here, 0)]:
            if tidy and self.tracks[d][0] < rangoli.WRITE_FROM: continue
            if d not in self.ends: first, feet = self.tracks[d]; self.ends[d] = self.state(d, first + len(feet) - 1)
            out.append(self.ends[d])
        if here >= 0 and picture >= self.tracks[names[here]][0] and not (tidy and self.tracks[names[here]][0] < rangoli.WRITE_FROM): out.append(self.state(names[here], picture))
        return tuple(np.concatenate(q)[:MOST] for q in zip(*out))

