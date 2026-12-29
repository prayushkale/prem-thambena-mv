"""Gives a Tripo body with a painted face real eyes, lids, lashes, a smile and a mouth.
face.py FOLDER MARKS.json OUT.glb [DRAWING]     FOLDER comes from open.py; the marks were read off the pictures of maps.py; with her drawn close-up likeness.py helps. Plain numpy, no Blender.
Face units: every face is first brought to the same place and size, the eyes' middles on the line z = 874 and 43.5 apart, so that the sizes below
fit any face. x points out of the face, y to her left, z up. One unit is about 1.4 mm on a person. Everything is worked out on the resting body."""
import io, json, pathlib, struct, sys
import numpy as np
from PIL import Image
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from mesh import Mesh, curve, fill, raster, sample, signed
LINE = 874.                                                 # the height of the eyes
SUNG = dict(aa=(10, .8, 0, .3, 1.0), oh=(10, 6.6, 0, 3.2, 0), ee=(3.6, -2.4, .9, -.2, 1.1))          # how far the jaw turns (degrees), corners go in, corners go up, lips go forward, the upper lip lifts
NC, HID, BAND = 97, 9, np.array([1.7, 1.3, 1.0, .72, .46, .22, 0])          # a lid: points along it, rows hidden under the fold, and its last stretch before the edge, which never stretches so that the painted line keeps its width
NR = 2 + HID + len(BAND) + 6; NODES = [(b, q) for q in (0, 1) for b in (0, .25, .5, .75, 1)]; LW, LH = 1024, 256
VROW = np.r_[0, .02, np.linspace(.02, .55, HID, endpoint=False), np.interp(BAND, [0, 1.7], [.85, .55]), .88, .91, .94, .96, .98, 1.0]
Y0, PX = -50., .125                                         # the flat pictures of the face: left edge and size of a dot


def S(x): t = np.clip(x, 0, 1); return t * t * (3 - 2 * t)
def unit(v): return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
def mix(a, b, t): return a + (b - a) * t
def bell(x): return np.exp(-x ** 2 / 2)
def flat4(x): return np.exp(-x ** 4)


def blur(a, r):
    k = bell(np.arange(-3 * r, 3 * r + 1) / r); k /= k.sum()
    for ax in (0, 1): a = np.apply_along_axis(lambda v: np.convolve(v, k, 'same'), ax, a)
    return a


def grid(rows, cols, loop=False):
    a = np.arange(rows * cols).reshape(rows, cols); a = np.hstack([a, a[:, :1]]) if loop else a; q = np.stack([a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]], 2).reshape(-1, 4); return np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def normals(p, t):
    n = np.zeros_like(p); f = unit(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]))
    for k in range(3): a, b = unit(p[t[:, (k + 1) % 3]] - p[t[:, k]]), unit(p[t[:, (k + 2) % 3]] - p[t[:, k]]); np.add.at(n, t[:, k], f * np.arccos(np.clip((a * b).sum(1), -1, 1))[:, None])
    return unit(n)


def along(c, q):
    """where points q lie along curve c (0..1), and how far off it they are"""
    a, d = c[:-1], np.diff(c, axis=0); w = q[:, None] - a[None]; t = np.clip((w * d).sum(2) / (d ** 2).sum(1), 0, 1); r = np.linalg.norm(w - t[..., None] * d, axis=2); k = r.argmin(1); i = np.arange(len(q)); return (k + t[i, k]) / len(d), r[i, k]


class Moves:
    """How her skin moves. Every function takes places and gives the shift. deep(y, z) is the untouched face's depth, base(y, z) the same smoothed: skin that slides sideways has to follow it"""
    def __init__(self, K, base):
        self.base = base; self.lip = curve(K['mouth']['line']); self.half = K['mouth']['half']; self.m = self.half / 16.5; self.chin = K['chin']; self.brows = K['brow']; self.cheek, self.corner, self.hinge = K['cheek'], K['corner'], K.get('hinge', [8., LINE - 12])
        self.lid = {s: (np.array(K[s]['lid_up'], float)[[0, -1], 0]) for s in 'RL'}; self.mid = {s: v.mean() for s, v in self.lid.items()}; self.k = np.mean([abs(np.ptp(v)) for v in self.lid.values()]) / 18.4          # how much larger her mouth and eyes are than those of the face this was worked out on
        self.low = min(q[1] for s in 'RL' for q in K[s]['cut_lo'])

    def lipz(self, y): return np.interp(y, self.lip[:, 0], self.lip[:, 1])
    def apart(self, y): return np.maximum(1 - (np.abs(y) / self.half) ** 2, 0) ** .75
    def onface(self, p): return S((p[:, 0] - 12) / 14)[:, None]

    def slide(self, p, dy, dz, dn=0.):
        """sideways and up while staying on the face, plus dn straight out of it"""
        y, z = p[:, 1], p[:, 2]; e = .5; b = self.base; gy, gz = (b(y + e, z) - b(y - e, z)) / (2 * e), (b(y, z + e) - b(y, z - e)) / (2 * e); n = unit(np.stack([np.ones_like(gy), -gy, -gz], 1)); one = np.ones_like(y)
        return np.stack([b(y + dy, z + dz) - b(y, z), dy * one, dz * one], 1) + n * (dn * one)[:, None]

    def smile(self, p):
        y, z = p[:, 1], p[:, 2]; dy = dz = dn = 0.; m = self.m; CY, CZ = self.corner; QY, QZ = self.cheek
        for s in (-1, 1):
            a, b = (y - s * CY) * s / m, (z - CZ) / m; c = np.exp(-(np.where(a < 0, a / 9.5, a / 8)) ** 2 / 2 - (np.where(b > 0, b / 8, b / 6.5)) ** 2 / 2); q = np.exp(-((y - s * QY) / 9) ** 2 / 2 - ((z - QZ) / 8.5) ** 2 / 2)
            dy = dy + s * (3.4 * m * c + .6 * q); dz = dz + 3.6 * m * c + 2.3 * q; dn = dn + 2.1 * q - .3 * c
        keep = S((self.low - 1.35 - z) / 7); return self.slide(p, dy * keep, dz * keep, dn * keep) * self.onface(p)

    def squint(self, p, s): y, z = p[:, 1], p[:, 2] - LINE; k = self.k; w = flat4((y - self.mid[s]) / (10 * k)) * S((1 - z) / (4.5 * k)) * S((z + 21 * k) / (14 * k)); return self.slide(p, 0 * y, 1.25 * k * w, .55 * k * w) * self.onface(p)

    def blink(self, p, s):
        y, z = p[:, 1], p[:, 2] - LINE; k = self.k; a = flat4((y - self.mid[s]) / (13 * k)); up = a * S((z + 1) / (5 * k)) * bell(np.maximum(z - 7 * k, 0) / (4 * k)); lo = a * S((-.5 - z) / (4 * k)) * S((z + 16 * k) / (10 * k))
        return self.slide(p, 0 * y, (.3 * lo - .75 * up) * k, .15 * k * lo) * self.onface(p)

    def brow(self, p, s): y, z = p[:, 1], p[:, 2]; k = self.k; w = flat4((y - 1.05 * self.mid[s]) / (13 * k)) * S((z - LINE - 5 * k) / (8 * k)) * S((self.brows + 22 - z) / 16); return self.slide(p, 0 * y, 3.0 * w, .3 * w) * self.onface(p)

    def jaw(self, p, deg): a = np.radians(deg); x, z = p[..., 0] - self.hinge[0], p[..., 2] - self.hinge[1]; return np.stack([x * np.cos(a) + z * np.sin(a) - x, 0 * x, -x * np.sin(a) + z * np.cos(a) - z], -1)

    def sing(self, p, side, name):
        """one sung shape. side: +1 for skin above the lip line, -1 below it"""
        deg, inward, up, forward, lift = SUNG[name]; m = self.m; y, z = p[:, 1], p[:, 2]; edge = 21 * m; d = (z - self.lipz(np.clip(y, -edge, edge))) / m; CY = self.corner[0]; near = bell(d / 7); c = bell((np.abs(y) - CY) / (7 * m)) * near
        a = self.slide(p, -np.sign(y) * inward * m * near * np.minimum(np.abs(y) / CY, 1) * bell(np.maximum(np.abs(y) - CY, 0) / (7 * m)), m * (up * c + np.where(side > 0, lift * self.apart(y) * bell(d / 5), 0))); a[:, 0] += forward * m * bell(y / (13 * m)) * bell(d / 6)
        w = np.where(side < 0, mix(self.apart(y), 1, S(-d / 15)), 0) * S((p[:, 0] - 10) / 16) * S((z - self.chin + 32) / 40); return a * self.onface(p) + self.jaw(p, deg) * w[:, None]


class Face:
    def __init__(self, D, K, pictures, log=print, plane=None):
        self.K, self.log, self.plane = K, log, plane; self.names = [str(n) for n in D['names']]; f = K['frame']; self.F, self.scale, self.shift = np.array(f['turn'], float), float(f['scale']), np.array(f['shift'], float); self.pictures = pictures; self.parts = []
        P, N = D['P'].astype(float) @ self.F.T * self.scale + self.shift, D['N'] @ self.F.T
        w = np.unique(np.round(P, 3), axis=0, return_inverse=True)[1].reshape(-1); s = np.zeros((w.max() + 1, 3)); np.add.at(s, w, N); N = unit(s[w]); B = np.zeros((len(P), len(self.names)))
        for k in range(4): np.add.at(B, (np.arange(len(P)), D['J'][:, k]), D['W'][:, k])
        chin = K['chin']; part = (S((P[:, 2] - chin + 9) / 25) * S((P[:, 0] - 5) / 20))[:, None]; B = mix(B / B.sum(1, keepdims=True), np.eye(len(self.names))[self.names.index('mixamorig:Head')][None], part)          # the face turns with the head as one piece, so skin, lids and mouth never drift apart
        self.mesh = M = Mesh(np.hstack([P, N, D['V'], B]), D['T'].astype(int)); self.old = O = Mesh(M.A.copy(), M.T.copy())
        # a flat depth picture of the untouched face, seen from the front, and a smoothed one
        self.Z0 = chin - 14; c = O.P[O.T]; front = (c[:, :, 0].max(1) > 5) & (c[:, :, 2].max(1) > self.Z0) & (c[:, :, 2].min(1) < self.Z0 + 160); self.FT = O.T[front]; tri = O.P[self.FT]; self.FI, self.FB = raster(np.stack(self.px(tri[:, :, 1], tri[:, :, 2]), 2), 800, 1280, tri[:, :, 0])
        self.X = np.where(self.FI >= 0, (tri[self.FI][..., 0] * self.FB).sum(2), 0.); ok = blur((self.X > 5).astype(float), 20); smooth = blur(np.where(self.X > 5, self.X, 0), 20) / np.maximum(ok, 1e-3)
        self.moves = V = Moves(K, lambda y, z: sample(smooth, *self.px(y, z))); k, m, mz = V.k, V.m, V.lipz(0); self.BALL, self.LID = 11. * k, 1. * k; self.R0 = self.BALL + self.LID; self.IRIS, self.PUPIL = K.get('iris', 4.9 * k), K.get('pupil', 2.2 * k); self.band = BAND * k
        # finer triangles on the face
        def box(y0, y1, z0, z1, x=30): c = M.P[M.T].mean(1); return (c[:, 0] > x) & (c[:, 1] > y0) & (c[:, 1] < y1) & (c[:, 2] > z0) & (c[:, 2] < z1)
        M.split(box(-46, 46, chin - 8, LINE + 61, 15)); M.split(np.any([box(V.mid[s] - 14.3 * k, V.mid[s] + 14.3 * k, LINE - 10 * k, LINE + 11 * k) for s in 'RL'] + [box(-30 * m, 30 * m, mz - 15 * m, mz + 15 * m)], 0))

    def px(self, y, z): return (y - Y0) / PX, (z - self.Z0) / PX
    def deep(self, y, z): return sample(self.X, *self.px(y, z))
    def to_file(self, p): return ((p - self.shift) / self.scale) @ self.F
    def part(self, name, mat, p, t, uv, bone='mixamorig:Head', shapes=None, flip=False, n=None): self.parts.append(dict(n=n, name=name, mat=mat, p=p, t=t[:, ::-1] if flip else t, uv=uv, bone=bone, shapes=shapes or {}))

    # ---- the eyeballs' places, and the cuts ----
    def snap(self, c, mid):
        """moves a hand-marked fold line onto the real one: where the surface suddenly drops back, plus a hair"""
        t = unit(np.gradient(c, axis=0)); n = np.stack([-t[:, 1], t[:, 0]], 1); n *= np.sign(((c - [mid, LINE]) * n).sum(1))[:, None]; o = np.arange(-1.0, 1.81, .05); z = np.stack([self.deep(*(c + n * v).T) for v in o], 1); drop = z[:, :-6] - z[:, 6:]; k = drop.argmax(1); off = np.where(drop.max(1) > .7, o[k] + .32, 0.)
        off = np.array([off[max(i - 6, 0):i + 7].max() for i in range(len(c))]); kern = bell(np.arange(-24, 25) / 8); off = np.convolve(np.pad(off, 24, 'edge'), kern / kern.sum(), 'valid') * S(np.minimum(np.arange(len(c)), np.arange(len(c))[::-1]) / 16); return c + n * off[:, None], off

    def cut(self):
        K, M, V, k = self.K, self.mesh, self.moves, self.moves.k; self.eyes = {}
        for s in 'RL':
            e = {q: curve(K[s][q]) for q in ('cut_up', 'cut_lo', 'lid_up', 'lid_lo')}; e['cut_up'], off = self.snap(e['cut_up'], V.mid[s]); e['ring'] = np.vstack([e['cut_up'], e['cut_lo'][::-1][1:-1]]); mid = (e['lid_up'][0] + e['lid_up'][-1]) / 2; q = np.vstack([e['cut_up'][20:-20:8], e['cut_lo'][20:-20:8]]); q3 = np.c_[self.deep(*q.T), q]
            C = np.array([48 - self.R0, mid[0] * .945, (e['lid_up'][120, 1] + e['lid_lo'][120, 1]) / 2 + .2])
            for _ in range(50): C[0] += np.clip((np.linalg.norm(q3 - C, axis=1) - self.R0 - .3 * k).mean() * 1.2, -1, 1)          # deep enough for the fold to hang over the lid; height and side stay in the middle of the opening
            n = np.linalg.norm(q3 - C, axis=1) - self.R0; self.log(s, 'fold line moved by', off.min().round(2), 'to', off.max().round(2), '; ball at', C.round(2), 'skin over the lid by', n.min().round(2), 'to', n.max().round(2)); e.update(mid=mid[0], C=C, toe=np.arcsin(np.clip((mid[0] - C[1]) / self.BALL, -.5, .5))); self.eyes[s] = e
        for s, e in self.eyes.items(): c = M.P[M.T]; m = (c[:, :, 0].min(1) > 30) & (np.abs(c[:, :, 1] - e['mid']) < 19 * k).all(1) & (np.abs(c[:, :, 2] - LINE - .5) < 13 * k).all(1); e['edge'] = M.cut(lambda A: signed(e['ring'], A[:, 1:3]), m)
        c = M.P[M.T]; m = (c[:, :, 0].min(1) > 30) & (np.abs(c[:, :, 1]).max(1) < V.half + 1.5) & (np.abs(c[:, :, 2] - V.lipz(0)) < 10 * V.m).all(1); up, lo = M.cut(lambda A: A[:, 2] - V.lipz(A[:, 1]), m, both=True)
        mark = np.zeros(len(M.A)); mark[up] = 1; mark[lo] = -1; u = np.unique(M.T); new = np.full(len(M.A), -1); new[u] = np.arange(len(u)); M.A, M.T, mark = M.A[u], new[M.T], mark[u]; self.lip_up, self.lip_lo = new[up], new[lo]
        for e in self.eyes.values(): e['edge'] = new[e['edge']][new[e['edge']] >= 0]
        self.smooth_edges(); self.clear_ball(); self.side = np.where(mark != 0, mark, np.where(M.P[:, 2] >= V.lipz(np.clip(M.P[:, 1], -21 * V.m, 21 * V.m)), 1, -1))

    def smooth_edges(self):
        """the cut through the painted eye runs over bumpy triangles: its depth is smoothed along the lid"""
        M, k = self.mesh, self.moves.k; c = M.P[M.T]; mt = M.T[(c[:, :, 0].min(1) > 28) & (np.abs(c[:, :, 2] - LINE).max(1) < 18)]; c = M.P[mt]; ci, cb = raster(np.stack([(c[:, :, 1] + 40) / .05, (c[:, :, 2] - LINE + 18) / .05], 2), 1600, 720, c[:, :, 0]); XC = np.where(ci >= 0, (c[ci][..., 0] * cb).sum(2), 0)
        for _ in range(3): grown = np.max([np.roll(XC, (i, j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)], 0); XC = np.where(XC < 1, grown, XC)
        for s, e in self.eyes.items():
            ed = M.P[e['edge']].copy(); off = {u: along(e['cut_' + u], ed[:, 1:3])[1] for u in ('up', 'lo')}
            for up, other in (('up', 'lo'), ('lo', 'up')):
                c = e['cut_' + up]; t, r = along(c, ed[:, 1:3]); at = np.stack([np.interp(t, np.linspace(0, 1, len(c)), c[:, q]) for q in (0, 1)], 1); out = unit(at - [e['mid'], LINE + .2]); want = sample(XC, *((at + .12 * out + [40, 18 - LINE]) / .05).T); good = (r < .3) & (r <= off[other]) & (want > 30) & (np.abs(ed[:, 0] - want) < 1.6)
                o = np.argsort(t[good]); ids, t = e['edge'][good][o], t[good][o]; x = np.array([np.median(M.P[ids[np.argsort(np.abs(t - v))[:5]], 0]) for v in np.linspace(0, 1, NC)]); e['x_' + up] = np.convolve(np.pad(x, 2, 'edge'), [.1, .22, .36, .22, .1], 'valid'); e['all_' + up] = (ids, t); one = np.r_[True, np.diff(t) > 1e-7]; e['ids_' + up], e['par_' + up] = ids[one], t[one]
                self.log(s, up, 'edge points', one.sum(), 'largest hole along it', np.diff(np.r_[0, t[one], 1]).max().round(4))
            for i in (0, -1): e['x_up'][i] = e['x_lo'][i] = (e['x_up'][i] + e['x_lo'][i]) / 2
            for up in ('up', 'lo'): ids, t = e['all_' + up]; M.A[ids, 0] = np.interp(t, np.linspace(0, 1, NC), e['x_' + up]); e['pre_' + up] = np.stack([np.interp(np.linspace(0, 1, NC), e['par_' + up], M.P[e['ids_' + up], q]) for q in range(3)], 1)

    def clear_ball(self):
        """skin that would lie inside the eyeball is pushed out, skin that stands like a cliff over the lid is let down to a slope, and the surface there gets new normals"""
        M, k = self.mesh, self.moves.k; soft = .45 * k
        for s, e in self.eyes.items(): d = M.A[:, :3] - e['C']; r = np.linalg.norm(d, axis=1); h = (M.A[:, 0] > 30) & (r < self.R0 + 6 * k) & (d[:, 0] > 0); x = r[h] - self.R0; new = soft * np.log1p(np.exp(np.clip(x / soft, -40, 40))); self.log(s, 'skin pushed out by at most', (new - x).max().round(2)); M.A[h, :3] = e['C'] + d[h] * ((self.R0 + new) / r[h])[:, None]; d = M.A[:, :3] - e['C']; r = np.linalg.norm(d, axis=1); h = np.nonzero((M.A[:, 0] > 30) & (d[:, 0] > 0) & (np.abs(M.A[:, 1] - e['mid']) < 22 * k) & (np.abs(d[:, 2]) < 16 * k))[0]; far = np.maximum(signed(e['ring'], M.A[h, 1:3]), 0); ends = np.min([np.linalg.norm(M.A[h, 1:3] - e['ring'][i], axis=1) for i in (0, len(e['cut_up']) - 1)], 0); x = r[h] - self.R0 - (.3 + 1.2 * S(ends / (5 * k))) * k - 1.1 * far; down = .12 * k * np.log1p(np.exp(np.clip(x / (.12 * k), -40, 40))) * S((5 * k - far) / (4 * k)); self.log(s, 'skin let down by at most', down.max().round(2)); M.A[h, 0] += np.sqrt(np.maximum((r[h] - down) ** 2 - (d[h, 1:] ** 2).sum(1), 1)) - d[h, 0]
        w = M.weld(); f = np.cross(M.P[M.T[:, 1]] - M.P[M.T[:, 0]], M.P[M.T[:, 2]] - M.P[M.T[:, 0]]); n = np.zeros((w.max() + 1, 3))
        for q in range(3): np.add.at(n, w[M.T[:, q]], f)
        near = np.max([1 - S((np.linalg.norm(M.P - e['C'], axis=1) - self.R0 - 4 * k) / (4 * k)) for e in self.eyes.values()], 0)[:, None]; M.A[:, 3:6] = unit(M.A[:, 3:6] * (1 - near) + unit(n)[w] * near); v = unit(n)[w[M.T]].sum(1) * (np.linalg.norm(f, axis=1) + 1e-4)[:, None]; n = np.zeros_like(n)
        for q in range(3): np.add.at(n, w[M.T[:, q]], v)
        wrong = (M.A[:, 3:6] * unit(n)[w]).sum(1) < .5; M.A[wrong & (M.A[:, 0] > 5)] = np.hstack([M.A[:, :3], unit(n)[w], M.A[:, 6:]])[wrong & (M.A[:, 0] > 5)]          # a point that only slivers share takes the direction of its neighbours
        f = np.cross(M.P[M.T[:, 1]] - M.P[M.T[:, 0]], M.P[M.T[:, 2]] - M.P[M.T[:, 0]]); size = np.linalg.norm(f, axis=1); over = ((f * M.A[M.T][..., 3:6].mean(1)).sum(1) < 0) & (size < 1.2) & (M.P[M.T][..., 0].min(1) > 5); M.T[over] = M.T[over][:, [0, 2, 1]]          # slivers that were tipped over would show their black back

    # ---- colours ----
    def wipe(self):
        """leftovers of the painted eye go off the skin. Keeps a flat colour picture of the clean face for the lids"""
        O, k = self.old, self.moves.k; self.col, self.orm, self.nor = (np.array(self.pictures[n].convert('RGB') if hasattr(self.pictures[n], 'convert') else self.pictures[n]).astype(float) for n in ('color', 'orm', 'normalgl')); col, orm, nor = self.col, self.orm, self.nor
        fuv = O.A[self.FT][:, :, 6:8]; flat = sample(col, *self.dots((fuv[self.FI] * self.FB[..., None]).sum(2), col)); GY, GZ = np.meshgrid(Y0 + (np.arange(800) + .5) * PX, self.Z0 + (np.arange(1280) + .5) * PX); flat = flat if self.plane is None else sample(self.plane['color'], *self.on_plane(GY, GZ)); q = np.stack([GY.ravel(), GZ.ravel()], 1); bad = np.zeros(len(q), bool)
        for s, e in self.eyes.items(): near = (np.abs(q[:, 0] - e['mid']) < 24 * k) & (np.abs(q[:, 1] - LINE) < 16 * k); bad[near] |= (signed(e['ring'], q[near]) < .9) | (signed(np.array(self.K[s]['wipe'], float), q[near]) < 0)
        bad = bad.reshape(GY.shape); flat = fill(flat, bad); grain = np.random.default_rng(3).normal(0, 1.1, bad.shape); flat[bad] += blur(grain, 1)[bad][:, None] * 2.2; self.flat = flat; close = []
        if self.plane is not None: c = self.plane['color']; y, x = np.nonzero(sample(bad.astype(float), *self.px(self.plane['y0'] + (np.arange(c.shape[1]) + .5)[None] / self.plane['q'], self.plane['z0'] + (np.arange(c.shape[0]) + .5)[:, None] / self.plane['q'])) > .3); c[y, x] = sample(flat, *self.px(self.plane['y0'] + (x + .5) / self.plane['q'], self.plane['z0'] + (y + .5) / self.plane['q']))
        for i, t in enumerate(self.FT):
            b = np.stack(self.px(O.P[t][:, 1], O.P[t][:, 2]), 1); a, z = np.maximum(b.min(0).astype(int) - 1, 0), np.maximum(b.max(0).astype(int) + 2, 0)
            if bad[a[1]:z[1], a[0]:z[0]].any(): close.append(i)
        for a, clean in ((col, None), (orm, [255, 150, 0]), (nor, [128, 128, 255])):          # each picture may have its own size
            tu = np.stack(self.dots(fuv[close], a), 2); lo, hi = np.floor(tu.reshape(-1, 2).min(0)).astype(int) - 4, np.ceil(tu.reshape(-1, 2).max(0)).astype(int) + 4; ti, tb = raster(tu - lo, *(hi - lo), grow=1.5); yy, xx = np.where(ti >= 0); p = (O.P[self.FT[np.array(close)[ti[yy, xx]]]] * tb[yy, xx][..., None]).sum(1); bx, by = self.px(p[:, 1], p[:, 2])
            hit = (sample(bad.astype(float), bx, by) > .3) & (np.abs(sample(self.X, bx, by) - p[:, 0]) < 3); yy, xx = yy[hit] + lo[1], xx[hit] + lo[0]; ok = (yy >= 0) & (yy < a.shape[0]) & (xx >= 0) & (xx < a.shape[1]); a[yy[ok], xx[ok]] = sample(flat, bx[hit][ok], by[hit][ok]) if clean is None else clean
        self.log('wiped', len(yy), 'dots of old paint')

    def on_plane(self, y, z): return (y - self.plane['y0']) * self.plane['q'], (z - self.plane['z0']) * self.plane['q']
    def painted(self):
        """which triangles wear the flat picture from likeness.py: those that are seen from the front"""
        A = self.mesh.A; p = A[:, :3]; w, h = self.plane['color'].shape[1::-1]; x, y = self.on_plane(p[:, 1], p[:, 2]); good = (np.abs(p[:, 0] - self.deep(p[:, 1], p[:, 2])) < np.where(p[:, 2] > LINE - 16, 6.5, 3)) & (p[:, 0] > 5) & (x > 2) & (x < w - 2) & (y > 2) & (y < h - 2) & (p[:, 2] > self.K['chin'] - 6) & (np.abs(p[:, 1]) < 49.5); t = p[self.mesh.T]; f = unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])); return good[self.mesh.T].all(1) & (self.plane['hair'][np.clip(y, 0, h - 1).astype(int), np.clip(x, 0, w - 1).astype(int)][self.mesh.T].max(1) < .97) & ((A[self.mesh.T][..., 3].min(1) > .22) & (f[:, 0] > .15) | (np.abs(p[self.mesh.T][..., 1]).max(1) < 36) & (p[self.mesh.T][..., 2].min(1) > self.K['chin'] + 4))

    def dots(self, uv, a): return uv[..., 0] * a.shape[1], (1 - uv[..., 1]) * a.shape[0]

    # ---- the parts she gets ----
    def eyeballs(self):
        """white, a sunken iris disc and pupil, and over it a clear glass shell that bulges in front of the iris"""
        BALL, IRIS, PUPIL, K = self.BALL, self.IRIS, self.PUPIL, self.K; ai = np.arcsin(IRIS / BALL); far = np.radians(115); n = 72; f = np.arange(n) / n * 2 * np.pi
        def ball(al, rho): return np.stack([np.repeat((rho * np.cos(al))[:, None], n, 1), (rho * np.sin(al))[:, None] * np.cos(f), (rho * np.sin(al))[:, None] * np.sin(f)], 2)
        al_i = np.linspace(1e-4, ai, 16); x = BALL * np.cos(ai) * .985 - .032 * BALL * (1 - np.sin(al_i) / np.sin(ai)); r = np.sin(al_i) * BALL * .985; al_s = np.linspace(ai, far, 34); iris = np.stack([np.repeat(x[:, None], n, 1), r[:, None] * np.cos(f), r[:, None] * np.sin(f)], 2); inner = np.vstack([iris, ball(al_s, np.full(34, BALL * .985))[1:]]); al = np.r_[al_i, al_s[1:]]
        al_g = np.linspace(1e-4, far, 60); glass = ball(al_g, BALL + np.where(al_g < 1.35 * ai, .5 + .5 * np.cos(np.pi * al_g / (1.35 * ai)), 0) * .07 * BALL); uv = lambda a: np.stack([.5 + .5 * (a / far)[:, None] * np.cos(f), .5 + .5 * (a / far)[:, None] * np.sin(f)], 2).reshape(-1, 2)
        for s, e in self.eyes.items():
            t = e['toe'] * .85; R = np.array([[np.cos(t), np.sin(t), 0], [-np.sin(t), np.cos(t), 0], [0, 0, 1]]); self.log(s, 'eye rests turned', np.degrees(t).round(1), 'degrees')
            self.part(f'eye_{s}', 'eyeball', inner.reshape(-1, 3) @ R + e['C'], grid(len(al), n, True), uv(al), f'eye{s}', flip=True); self.part(f'glass_{s}', 'glass', glass.reshape(-1, 3) @ R + e['C'], grid(60, n, True), uv(al_g), f'eye{s}', flip=True)
        G = 1024; yy, xx = np.mgrid[0:G, 0:G]; ux, uy = (xx + .5) / G * 2 - 1, 1 - (yy + .5) / G * 2; r = np.hypot(ux, uy) * far; a = np.arctan2(uy, ux); rr = np.sin(r) * BALL; g = np.random.default_rng(11)                      # rr: distance from the middle of the eye, as seen from the front
        def threads(count, power): k = g.integers(20, 170, count); ph = g.uniform(0, 6.3, count); am = g.uniform(.3, 1, count) / k ** power; x = np.arange(2048) / 2048 * 2 * np.pi; return sum(am[i] * np.sin(k[i] * x + ph[i]) for i in range(count))
        def ring(v): v = (v - v.min()) / (v.max() - v.min()); return np.interp((a + np.pi) / (2 * np.pi) * 2048, np.arange(2048), v, period=2048)
        q = np.clip((rr - PUPIL) / (IRIS - PUPIL), 0, 1); f1, f2 = ring(threads(40, .35)), ring(threads(30, .2)); fib = np.clip(mix(f1, f2, q) * 1.25 - .1, 0, 1); dark, mid, light = (np.array(K.get(n, v), float) for n, v in (('eye_dark', [38, 20, 12]), ('eye_mid', [104, 58, 26]), ('eye_light', [176, 112, 48])))
        glow = np.exp(-((q - .30) / .24) ** 2) * .9 + .15; I = mix(dark, mid, (.35 + .65 * fib)[..., None]); I = mix(I, light, (glow * fib ** 1.6)[..., None]); I *= (1 - .82 * S((q - .74) / .26))[..., None]; I *= mix(.35, 1, S(q / .10))[..., None]; k = self.moves.k
        W = np.array([236, 229, 219.]) * (1 - .10 * S((rr - 8 * k) / (4 * k)))[..., None] + np.array([2, -9, -10.]) * S((rr - 7 * k) / (4 * k))[..., None]; I = mix(I, W, S((rr - IRIS + .28 * k) / (.5 * k))[..., None]); I[(rr < PUPIL) & (r < 1.5)] = 5; self.eyetex = np.where(((rr < IRIS + k) & (r > 1.6))[..., None], W, I)

    def axes(self, e):
        a, b = (np.r_[0, e['lid_up'][i]] for i in (0, -1))
        for v in (a, b): d = v[1:] - e['C'][1:]; v[0] = e['C'][0] + np.sqrt(max(self.R0 ** 2 - (d ** 2).sum(), 1.))
        a, b = unit(a - e['C']), unit(b - e['C']); A = unit(b - a); F = a + b; F = unit(F - A * (F @ A)); U = np.cross(F, A); return A, F, U * np.sign(U[2])
    def on_ball(self, e, p): A, F, U = e['axes']; d = p - e['C']; r = np.linalg.norm(d, axis=-1); d = d / r[..., None]; return np.arcsin(np.clip(d @ A, -1, 1)), np.arctan2(d @ U, d @ F), r
    def off_ball(self, e, la, th, r): A, F, U = e['axes']; return e['C'] + r[..., None] * (np.sin(la)[..., None] * A + np.cos(la)[..., None] * (np.cos(th)[..., None] * F + np.sin(th)[..., None] * U))

    def lid(self, s, b, sq):
        """both lids of one eye for blink b (0 open .. 1 shut) and squint sq: a strip that starts at the fold and rolls over the ball"""
        e, k, R0 = self.eyes[s], self.moves.k, self.R0; out = {}; (lu, tu), (ll, tl) = e['Mup'], e['Mlo']; gap = tu - tl; tl2 = tl + .24 * sq * gap; low = tl2 + .06 * b * (tu - tl2); shut = tl2 + .06 * (tu - tl2); top = tu - .10 * sq * gap
        for up, th, la, sg in (('up', mix(top, shut, b), mix(lu, ll, b), 1), ('lo', low, ll, -1)):
            p = e['K' + up]; p = p + sq * self.moves.squint(p, s) + b * self.moves.blink(p, s); lk, tk, rk = self.on_ball(e, p); L = np.maximum(R0 * np.sqrt((la - lk) ** 2 + (np.cos(la) * (tk - th)) ** 2), 1e-3); band = np.minimum(self.band[None], L[:, None] * .75 * BAND[None] / BAND[0]) / L[:, None]
            q = np.hstack([(1 - band[:, :1]) * np.linspace(0, 1, HID + 1)[:-1][None], 1 - band]); tt = tk[:, None] + (th - tk)[:, None] * q; out['q_' + up] = np.hstack([np.zeros((NC, 2)), q, np.ones((NC, 6))])
            lam = lk[:, None] + (la - lk)[:, None] * q; cor = 1 - S(np.minimum(np.arange(NC), np.arange(NC)[::-1]) / 10); soft = mix(mix(.16, .5, b) if up == 'up' else .7, .7, cor)[:, None]; r = R0 + (rk[:, None] - R0) * (1 - S(q / soft))
            if up == 'up': r = r - .55 * k * (1 - b) * np.exp(-((q - .10) / .07) ** 2) * (S(L / (1.5 * k)) * (1 - cor))[:, None] + .12 * k * b * S(q / .5)
            rows = [self.off_ball(e, lam, tt, r)]; far = np.maximum(L, .4 * k); tuck = self.off_ball(e, lk + (lk - la) / far * .45 * k, tk + (tk - th) / far * .45 * k, rk - .5 * k)[:, None]
            for dt, dr in ((-.10, -.12), (-.19, -.35), (-.22, -.62), (-.14, -.90), (.06, -.97), (.35, -.99)): rows.append(self.off_ball(e, la[:, None], th[:, None] + sg * dt * self.LID / R0 * 1.6, np.full((NC, 1), R0 + dr * self.LID)))
            out[up] = np.concatenate([tuck, rows[0][:, :1]] + rows, 1); out['edge_' + up] = (la, th)
        return out

    def lashes(self, s, st, up, count, length, seed):
        """thin curved hairs, rooted in the lid's front edge, turning with it"""
        g = np.random.default_rng(seed); e, k, R0 = self.eyes[s], self.moves.k, self.R0; la, th = st['edge_' + up]; sg = 1 if up == 'up' else -1; tau = np.linspace(.07, .97, count) + g.uniform(-.3, .3, count) / count; x = np.linspace(0, 1, NC); l0, t0 = np.interp(tau, x, la), np.interp(tau, x, th); eps = 1e-3; R = np.full(count, R0)
        root = self.off_ball(e, l0, t0, R - .08 * k); n = unit(root - e['C']); upv = unit(self.off_ball(e, l0, t0 + eps, R) - self.off_ball(e, l0, t0 - eps, R)) * sg; out = unit(self.off_ball(e, l0 + eps, t0, R) - self.off_ball(e, l0 - eps, t0, R))
        size = length * (.55 + .45 * np.sin(np.pi * np.clip(tau * .85 + .12, 0, 1)) + .15 * tau) * g.uniform(.82, 1.1, count); lean = (tau - .42) * 1.05 + g.uniform(-.12, .12, count); p1 = root + size[:, None] * (.50 * n - .13 * upv + .22 * lean[:, None] * out); p2 = root + size[:, None] * (.86 * n + .50 * upv + .62 * lean[:, None] * out)
        u = np.linspace(0, 1, 7)[None, :, None]; c = (1 - u) ** 2 * root[:, None] + 2 * u * (1 - u) * p1[:, None] + u ** 2 * p2[:, None]; tan = unit(np.gradient(c, axis=1)); s1 = unit(np.cross(tan, n[:, None])); s2 = np.cross(tan, s1); rad = .085 * k * (1 - .9 * np.linspace(0, 1, 7) ** 1.3)[None, :, None]
        return np.stack([c + rad * (np.cos(q) * s1 + np.sin(q) * s2) for q in np.arange(4) * np.pi / 2], 2).reshape(-1, 3)

    def lids(self):
        K, V, k = self.K, self.moves, self.moves.k; strip = grid(NC, NR); strip = strip[~((strip % NR == 1).any(1) & (strip % NR == 2).any(1))]          # rows 1 and 2 lie on each other
        tube = np.vstack([np.stack([np.stack([i * 4 + q, i * 4 + (q + 1) % 4, (i + 1) * 4 + (q + 1) % 4], 1) for q in range(4)] + [np.stack([i * 4 + q, (i + 1) * 4 + (q + 1) % 4, (i + 1) * 4 + q], 1) for q in range(4)]).reshape(-1, 3) for i in [np.arange(6)]]); self.lidtex = np.zeros((4 * LH, LW, 3)); length = K.get('lash', [2.9 * k, 1.5 * k])
        for s, e in self.eyes.items():
            e['axes'] = self.axes(e); x = np.linspace(0, 239, NC); i = x.astype(int).clip(0, 238); fr = (x - i)[:, None]
            for up in ('up', 'lo'): q = np.stack([np.interp(np.linspace(0, 1, NC), e['par_' + up], self.mesh.A[e['ids_' + up], j]) for j in range(6)], 1); e['K' + up], e['Kn' + up] = q[:, :3], unit(q[:, 3:]); m = e['lid_' + up][i] * (1 - fr) + e['lid_' + up][i + 1] * fr; e['M' + up] = self.on_ball(e, np.c_[e['C'][0] + np.sqrt(np.maximum(self.R0 ** 2 - ((m - e['C'][1:]) ** 2).sum(1), 4)), m])[:2]
            for i in (0, -1):
                for j in ('K', 'Kn', 'pre_'): e[j + 'up'][i] = e[j + 'lo'][i] = (e[j + 'up'][i] + e[j + 'lo'][i]) / 2
        for q, (s, up) in enumerate((s, up) for s in 'RL' for up in ('up', 'lo')):
            st = {n: self.lid(s, *n) for n in NODES}; rest, e = st[(0, 0)], self.eyes[s]; uv = np.stack([np.repeat(np.linspace(.002, .998, NC)[:, None], NR, 1), 1 - (q + .02 + .96 * np.repeat(VROW[None], NC, 0)) / 4], 2); flip = (up == 'up') == (s == 'R'); step = lambda b, sq: f'{s}_b{int(b * 100)}_s{sq}'
            own = normals(rest[up].reshape(-1, 3), strip[:, ::-1] if flip else strip).reshape(NC, NR, 3); fade = np.r_[1, 1, (1, .75, .4, .15) if up == 'lo' else (0, 0, 0, 0), np.zeros(NR - 6)][None, :, None]; own = unit(own * (1 - fade) + e['Kn' + up][:, None] * fade); hang = (1 - rest['q_' + up])[..., None]
            self.part(f'lid_{s}_{up}', 'lid', rest[up].reshape(-1, 3), strip, uv.reshape(-1, 2), n=own.reshape(-1, 3), shapes={**{step(*n): (st[n][up] - rest[up]).reshape(-1, 3) for n in NODES[1:]}, 'smile': (V.smile(e['K' + up])[:, None] * hang).reshape(-1, 3), f'{s}_brow': (V.brow(e['K' + up], s)[:, None] * hang).reshape(-1, 3)}, flip=flip)
            count = 46 if up == 'up' else 24; hair = {n: self.lashes(s, st[n], up, count, length[0 if up == 'up' else 1], 20 + q) for n in NODES}; self.part(f'lash_{s}_{up}', 'lash', hair[(0, 0)], (tube[None] + np.arange(count)[:, None, None] * 28).reshape(-1, 3), np.zeros((len(hair[(0, 0)]), 2)), shapes={step(*n): hair[n] - hair[(0, 0)] for n in NODES[1:]})
            # the lid's own colours: skin from the clean face at the place where the shut lid lies, a soft shadow in the fold, a dark line at the lashes, a wet rim
            pos = self.lid(s, 1 if up == 'up' else 0, 0)[up]; yv, xv = np.mgrid[0:LH, 0:LW]; vv = np.clip(((yv + .5) / LH - .02) / .96, 0, 1); cx = (xv + .5) / LW * (NC - 1); ri = np.interp(vv, VROW, np.arange(NR)); away = 1 - S(vv / .5); py, pz = (sample(pos[..., j].T, cx + .5, ri + .5) + away * np.interp(cx, np.arange(NC), e['pre_' + up][:, j] - e['K' + up][:, j]) for j in (1, 2)); C = sample(self.flat, *self.px(py, pz))
            tau = (xv + .5) / LW; dist = np.interp(vv, VROW[2 + HID:2 + HID + 7], BAND); C = C * (1 - (.30 if up == 'up' else 0) * np.exp(-(vv / .07) ** 2))[..., None]
            if up == 'up': C = mix(C, C * [1.05, .93, .86], (.7 * np.exp(-((vv - .4) / .25) ** 2))[..., None])
            line = K.get('line', [.80, .30])[0 if up == 'up' else 1] * S(tau / .22) * S((1.02 - tau) / .10) * (.75 + .45 * tau) + 1e-6; ink = np.where(vv > .55, 1 - S((dist - line * .75) / (line * .5)), 0); ink = np.where(vv > .85, 1. if up == 'up' else (1 - S((vv - .885) / .02)) * .85, ink) * (.93 if up == 'up' else .62)
            C = np.where((vv > .87)[..., None], np.array([196, 128, 112.]) if up == 'lo' else np.array([60, 34, 28.]), C); self.lidtex[q * LH:(q + 1) * LH] = mix(C, np.array([24, 15, 13.]), ink[..., None])
        for s, e in self.eyes.items(): la, th = e['Mup'][0][0], (e['Mup'][1][0] + e['Mlo'][1][0]) / 2; c = self.off_ball(e, np.array([la + .045]), np.array([th - .02]), np.array([self.BALL - .15 * k]))[0]; self.part(f'corner_{s}', 'wet', self.lump(12, 16, [.55 * k, 1.0 * k, .62 * k]) + c, grid(12, 16, True), np.zeros((192, 2)), flip=True)          # the little pink corner by the nose

    def lump(self, rows, cols, size): x = np.linspace(0, np.pi, rows); y = np.arange(cols) / cols * 2 * np.pi; return (np.stack([np.sin(x)[:, None] * np.cos(y), np.sin(x)[:, None] * np.sin(y), np.cos(x)[:, None] * np.ones(cols)], 2) * size).reshape(-1, 3)

    def mouth(self):
        """rolled-in lips, a dark hollow, teeth, a tongue"""
        M, V, m = self.mesh, self.moves, self.moves.m; half = V.half; p = M.P[self.lip_up]; p = p[np.argsort(p[:, 1])]; p = p[np.r_[True, np.diff(p[:, 1]) > 1e-4]]; yy = np.linspace(-half, half, 81); lipx = np.interp(yy, p[:, 1], p[:, 0]); E = np.stack([lipx, yy, V.lipz(yy)], 1); inset = np.maximum(1 - (yy / half) ** 2, 0)[:, None] ** .5
        for up, sg in (('up', 1), ('lo', -1)):
            h = np.stack([E + inset * np.array([-dx, 0, sg * dz]) * m for dx, dz in ((0, 0), (.5, .10), (1.2, .55), (2.2, 1.3), (3.6, 2.6), (7, 5.0), (12, 6.2), (17, 5.0), (20, 1.0), (20.5, 0))], 1); h[:, 5:, 1] *= np.linspace(.97, .75, 5); side = np.full(81, sg); keep = S(np.array([0, .02, .06, .15, .3, .6, .9, 1, 1, 1]))[None, :, None]; shapes = {}
            for name in ('smile', *SUNG): d = V.smile(E) if name == 'smile' else V.sing(E, side, name); back = V.jaw(h, SUNG[name][0]) * inset[:, None] if sg < 0 and name != 'smile' else np.zeros_like(h); shapes[name] = (d[:, None] * (1 - keep) + back * keep).reshape(-1, 3)
            self.part(f'mouth_{up}', 'mouth', h.reshape(-1, 3), grid(81, 10), np.stack([np.repeat(np.linspace(0, 1, 81)[:, None], 10, 1), np.repeat(1 - np.linspace(.02, .98, 10)[None], 81, 0)], 2).reshape(-1, 2), shapes=shapes, flip=sg < 0)
        front = float(np.interp(0, yy, lipx)); a = (np.abs(yy) > 6 * m) & (np.abs(yy) < 14 * m); arch = float(np.max((front - lipx)[a] / yy[a] ** 2)) * 1.12; front -= 3.6 * m; zl = float(V.lipz(0)); P, T, side = [], [], []
        g = np.linspace(0, 26 * m, 400); far = np.r_[0, np.cumsum(np.hypot(np.diff(g), arch * np.diff(g ** 2)))]          # along the arch from its middle
        def stand(o, cy, depth, z): t = np.arctan(2 * cy * arch); R = np.array([[np.cos(t), np.sin(t), 0], [-np.sin(t), np.cos(t), 0], [0, 0, 1]]); return o @ R.T + [front - depth - arch * cy ** 2, cy, z]
        def tooth(wide, high):
            x = np.linspace(-np.pi / 2, np.pi / 2, 10); y = np.arange(16) / 16 * 2 * np.pi; pw = lambda v, e: np.sign(v) * np.abs(v) ** e; return (np.stack([pw(np.cos(x), .35)[:, None] * pw(np.cos(y), .55), pw(np.cos(x), .35)[:, None] * pw(np.sin(y), .55), pw(np.sin(x), .5)[:, None] * np.ones(16)], 2) * [1.3 * m, wide / 2, high / 2]).reshape(-1, 3)
        for sg, sizes, z, depth in ((1, [4.1, 3.3, 3.5, 3.2, 3.2, 3.4], zl - 1.7 * m, 0), (-1, [2.8, 3.0, 3.3, 3.1, 3.2, 3.3], zl - 1.3 * m, 1.1 * m)):
            c, high = 0, (6.4 if sg > 0 else 5.6) * m
            for w in sizes:
                for d in (-1, 1): P.append(stand(tooth(w * m * 1.07, high), d * np.interp(c + w * m / 2, far, g), depth, z + (.35 * m if w == 3.3 and sg > 0 else 0) + sg * high / 2)); T.append(grid(10, 16, True) + sum(map(len, P[:-1]))); side.append(np.full(160, sg))
                c += w * m
            y = np.linspace(-np.interp(c - m, far, g), np.interp(c - m, far, g), 41); back = np.stack([front - depth - .35 * m - arch * y ** 2, y], 1); P.append(np.stack([np.c_[back, np.full(41, z + sg * v * high)] for v in (.16, 1)], 1).reshape(-1, 3)); T.append(grid(41, 2) + sum(map(len, P[:-1]))); side.append(np.full(82, sg))          # what one sees between two teeth is tooth, not the dark of the mouth
        P, side = np.vstack(P), np.concatenate(side); self.part('teeth', 'teeth', P, np.vstack(T), np.zeros((len(P), 2)), shapes={n: V.jaw(P, v[0]) * (side < 0)[:, None] for n, v in SUNG.items()})
        x = np.linspace(-np.pi / 2, np.pi / 2, 16); y = np.arange(28) / 28 * 2 * np.pi; o = (np.stack([np.cos(x)[:, None] * np.cos(y), np.cos(x)[:, None] * np.sin(y), np.sin(x)[:, None] * np.ones(28)], 2) * np.array([8, 8.6, 2.6]) * m).reshape(-1, 3); o[:, 2] -= .8 * m * np.exp(-(o[:, 1] / (1.8 * m)) ** 2) * (o[:, 2] > 0); t = o + [front - 10.5 * m, 0, zl - 5.6 * m]
        self.part('tongue', 'wet', t, grid(16, 28, True), np.zeros((len(t), 2)), shapes={n: V.jaw(t, v[0] * .9) for n, v in SUNG.items()}); v = np.linspace(0, 1, 64)[:, None]; lip = np.median(sample(self.col, *self.dots(M.A[self.lip_lo][:, 6:8], self.col)), 0); self.mouthtex = np.repeat(mix(mix(lip, np.array([96, 30, 28.]), S(v / .3)), np.array([16, 4, 5.]), S((v - .2) / .4))[:, None], 8, 1)

    def shapes(self):
        """the shapes of her own skin"""
        p, V = self.mesh.P, self.moves; near = (p[:, 0] > 5) & (p[:, 2] > V.chin - 39); q, side = p[near], self.side[near]; do = {'smile': lambda: V.smile(q), **{n: lambda n=n: V.sing(q, side, n) for n in SUNG}, **{f'{s}_{n}': lambda s=s, f=f: f(q, s) for s in 'RL' for n, f in (('squint', V.squint), ('blink', V.blink), ('brow', V.brow))}}; out = {}
        for n, f in do.items(): out[n] = np.zeros((len(p), 3)); out[n][near] = f()
        return out

    def build(self): self.cut(); self.wipe(); self.eyeballs(); self.lids(); self.mouth(); self.skin = self.shapes(); return self


MATS = ('skin', 'eyeball', 'glass', 'lid', 'lash', 'wet', 'mouth', 'teeth', 'face'); FLAT = {'glass': [1, 1, 1, .15], 'lash': [.012, .008, .007, 1], 'wet': [.55, .16, .13, 1], 'teeth': [.90, .86, .79, 1]}; ROUGH = {'eyeball': .35, 'glass': .02, 'lid': .588, 'lash': .5, 'wet': .15, 'mouth': .35, 'teeth': .12}


def write(face, original, out):
    """the GLB: her old skeleton plus two eye bones, her skin, and the new parts"""
    raw = pathlib.Path(original).read_bytes(); g0 = json.loads(raw[20:20 + struct.unpack('<I', raw[12:16])[0]]); nodes = [{k: v for k, v in n.items() if k in ('name', 'children', 'translation', 'rotation', 'scale', 'matrix')} for n in g0['nodes']]; skinned = [i for i, n in enumerate(g0['nodes']) if 'mesh' in n]; idx = {n.get('name'): i for i, n in enumerate(nodes)}; names = list(face.names); glob = {}
    def local(n):
        if 'matrix' in n: return np.array(n['matrix'], float).reshape(4, 4).T
        m = np.eye(4); x, y, z, w = n.get('rotation', [0, 0, 0, 1]); m[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.array(n.get('scale', [1, 1, 1])); m[:3, 3] = n.get('translation', [0, 0, 0]); return m
    def walk(i, m): glob[i] = m @ local(nodes[i]); [walk(k, glob[i]) for k in nodes[i].get('children', [])]
    for i in g0['scenes'][0]['nodes']: walk(i, np.eye(4))
    gl = lambda a: np.stack([a[..., 0], a[..., 2], -a[..., 1]], -1); place = lambda p: gl(face.to_file(p)).astype('f4'); way = lambda d: gl(d @ face.F); joints = [idx[n] for n in names]; head = idx['mixamorig:Head']
    for s, e in face.eyes.items():          # an eye bone's x points out of the face, y up, z to her right
        m = np.eye(4); m[:3, :3] = np.stack([way(np.array(v, float)) for v in ((1, 0, 0), (0, 0, 1), (0, -1, 0))], 1); m[:3, 3] = gl(face.to_file(e['C'])); m = np.linalg.inv(glob[head]) @ m; size = np.linalg.norm(m[:3, :3], axis=0); r = m[:3, :3] / size; w = np.sqrt(np.maximum([1 + r[0, 0] + r[1, 1] + r[2, 2], 1 + r[0, 0] - r[1, 1] - r[2, 2], 1 - r[0, 0] + r[1, 1] - r[2, 2], 1 - r[0, 0] - r[1, 1] + r[2, 2]], 0)) / 2
        q = [w[1] * np.sign(r[2, 1] - r[1, 2] or 1), w[2] * np.sign(r[0, 2] - r[2, 0] or 1), w[3] * np.sign(r[1, 0] - r[0, 1] or 1), w[0]]; nodes.append({'name': f'eye{s}', 'translation': m[:3, 3].tolist(), 'rotation': [float(x) for x in q], 'scale': size.tolist()}); nodes[head].setdefault('children', []).append(len(nodes) - 1); joints.append(len(nodes) - 1); names.append(f'eye{s}'); walk(len(nodes) - 1, glob[head])
    blob, views, acc, meshes, scene, images = bytearray(), [], [], [], [i for i in g0['scenes'][0]['nodes'] if i not in skinned], []
    def put(a, kind, ct, target=None, mm=False):
        while len(blob) % 4: blob.append(0)
        views.append({'buffer': 0, 'byteOffset': len(blob), 'byteLength': a.nbytes, **({'target': target} if target else {})}); blob.extend(a.tobytes()); acc.append({'bufferView': len(views) - 1, 'componentType': ct, 'count': len(a), 'type': kind, **({'min': a.min(0).tolist(), 'max': a.max(0).tolist()} if mm else {})}); return len(acc) - 1
    def mesh(name, mat, p, t, uv, n, jw, shapes):
        top = np.argsort(-jw, 1)[:, :4]; w = np.take_along_axis(jw, top, 1); w /= w.sum(1, keepdims=True); keys = list(shapes)
        pr = {'attributes': {'POSITION': put(place(p), 'VEC3', 5126, 34962, True), 'NORMAL': put(way(n).astype('f4'), 'VEC3', 5126, 34962), 'TEXCOORD_0': put(np.stack([uv[:, 0], 1 - uv[:, 1]], 1).astype('f4'), 'VEC2', 5126, 34962), 'JOINTS_0': put(top.astype('u1'), 'VEC4', 5121, 34962), 'WEIGHTS_0': put(w.astype('f4'), 'VEC4', 5126, 34962)}, 'indices': put(t.astype('u4').reshape(-1), 'SCALAR', 5125, 34963), 'material': MATS.index(mat)}
        if keys: pr['targets'] = [{'POSITION': put((way(shapes[k]) / face.scale).astype('f4'), 'VEC3', 5126, 34962, True)} for k in keys]
        meshes.append({'name': name, 'primitives': [pr], **({'weights': [0] * len(keys), 'extras': {'targetNames': keys}} if keys else {})}); nodes.append({'name': name, 'mesh': len(meshes) - 1, 'skin': 0}); scene.append(len(nodes) - 1)
    A = face.mesh.A; jw = np.zeros((len(A), len(names))); jw[:, :A.shape[1] - 8] = A[:, 8:]; joined = {}
    if face.plane is None: mesh('skin', 'skin', A[:, :3], face.mesh.T, A[:, 6:8], A[:, 3:6], jw, face.skin)
    else:
        front, pl = face.painted(), face.plane; h, w = pl['color'].shape[:2]; flat = np.stack(face.on_plane(A[:, 1], A[:, 2]), 1) / [w, h]
        for name, on, uv in (('skin', ~front, A[:, 6:8]), ('face', front, flat)): u, t = np.unique(face.mesh.T[on], return_inverse=True); mesh(name, name, A[u, :3], t.reshape(-1, 3), uv[u], A[u, 3:6], jw[u], {k: v[u] for k, v in face.skin.items()})
    for q in face.parts: joined.setdefault((q['mat'], q['bone'], bool(q['shapes'])), []).append(q)
    for (mat, bone, _), group in joined.items():
        o = np.cumsum([0] + [len(q['p']) for q in group]); p = np.vstack([q['p'] for q in group]); jw = np.zeros((len(p), len(names))); jw[:, names.index(bone)] = 1; keys = sorted({k for q in group for k in q['shapes']})
        mesh(mat + ('_' + bone if bone.startswith('eye') else ''), mat, p, np.vstack([q['t'] + o[i] for i, q in enumerate(group)]), np.vstack([q['uv'] for q in group]), np.vstack([q['n'] if q['n'] is not None else normals(q['p'], q['t']) for q in group]), jw, {k: np.vstack([q['shapes'].get(k, np.zeros((len(q['p']), 3))) for q in group]) for k in keys})
    def pic(a, name, q=95): b = io.BytesIO(); Image.fromarray(np.clip(a, 0, 255).round().astype('u1')).save(b, 'JPEG' if q else 'PNG', **({'quality': q, 'subsampling': 0} if q else {})); put(np.frombuffer(b.getvalue(), 'u1'), 'SCALAR', 5121); acc.pop(); images.append({'name': name, 'bufferView': len(views) - 1, 'mimeType': 'image/jpeg' if q else 'image/png'}); return len(images) - 1
    tex = {'skin': pic(face.col, 'skin_colour'), 'orm': pic(face.orm, 'skin_rough'), 'nor': pic(face.nor, 'skin_bumps', 0), 'eyeball': pic(face.eyetex, 'eye_colour', 0), 'lid': pic(face.lidtex, 'lid_colour', 0), 'mouth': pic(face.mouthtex, 'mouth_colour', 0)}; mats = []
    if face.plane is not None: tex.update(face=pic(face.plane['color'][::-1], 'face_colour', 97), face_rough=pic(np.stack([np.full_like(face.plane['rough'], 255), face.plane['rough'], np.zeros_like(face.plane['rough'])], 2)[::-1], 'face_rough'))
    for m in MATS if face.plane is not None else MATS[:-1]:
        look = {'metallicFactor': 0, 'roughnessFactor': ROUGH.get(m, 1), **({'baseColorTexture': {'index': tex[m]}} if m in tex else {'baseColorFactor': FLAT[m]})}; mats.append({'name': m, 'doubleSided': True, 'pbrMetallicRoughness': look, **({'alphaMode': 'BLEND'} if m == 'glass' else {})})
        if m == 'face': look.update(metallicRoughnessTexture={'index': tex['face_rough']})
        if m == 'skin': look.update(metallicRoughnessTexture={'index': tex['orm']}, metallicFactor=1); mats[-1]['normalTexture'] = {'index': tex['nor']}
    ibm = put(np.stack([np.linalg.inv(glob[j]).T for j in joints]).astype('f4').reshape(-1, 16), 'MAT4', 5126)
    while len(blob) % 4: blob.append(0)
    g = {'asset': {'version': '2.0', 'generator': 'face.py'}, 'scene': 0, 'scenes': [{'nodes': scene}], 'nodes': nodes, 'meshes': meshes, 'skins': [{'joints': joints, 'inverseBindMatrices': ibm}], 'materials': mats, 'textures': [{'source': i, 'sampler': 0} for i in range(len(images))], 'samplers': [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497}], 'images': images, 'accessors': acc, 'bufferViews': views, 'buffers': [{'byteLength': len(blob)}]}
    js = json.dumps(g).encode(); js += b' ' * (-len(js) % 4); pathlib.Path(out).write_bytes(struct.pack('<4sII', b'glTF', 2, 28 + len(js) + len(blob)) + struct.pack('<I4s', len(js), b'JSON') + js + struct.pack('<I4s', len(blob), b'BIN\0') + bytes(blob))


def main(folder, marks, out, drawing=None):
    d = pathlib.Path(folder); given = np.load(d / 'body.npz'), json.loads(pathlib.Path(marks).read_text()), {n: Image.open(d / f'{n}.pic') for n in ('color', 'orm', 'normalgl')}; plane = None
    if drawing: import likeness; *given, plane = likeness.apply(*given, Image.open(drawing))
    face = Face(*given, plane=plane).build(); write(face, (d / 'original.txt').read_text(), out); print('wrote', out, round(pathlib.Path(out).stat().st_size / 1e6, 1), 'MB;', len(face.mesh.A), 'skin points')


if __name__ == '__main__': main(*sys.argv[1:])
