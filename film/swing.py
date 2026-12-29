"""What swings: the braid (a chain) and the loose end of the saree (a strip of cloth). Both lie on her own skin, not on a stand-in shape.
swing.py MODULE WHO BODY   -> adds `braid` (F, 15, 3) and `saree_end` (F, 28, 25, 3) to media/motion/MODULE_WHO.npz, which wear.py wrote
Worked out from the dance alone: two runs give the same numbers. Metres at human size; real gravity would be 11.6 times stronger there than on
the 15 cm doll, which would make hair and silk look like lead. GRAVITY is what looks right."""
import importlib, pathlib, sys
import numpy as np
from scipy.spatial import cKDTree
import body as bodies, hang, song
from wear import MEDIA, TRUNK, Worn, fit, normals, share, smooth, times
FPS, SUB, GRAVITY, DRAG, SETTLE = 24, 10, 60., 3.0, 30                              # steps per picture; pictures to come to rest before the first one
REACH = .09                                                                         # farther than this from all skin nothing is inside her: there the nearest skin is the edge of a hole, a hand's width off
HOLDS = 12.                                                                         # how hard a saree end that lies on her back is drawn towards her hips, m/s2
SILK, AIR = 60., 3.6                                                                # the same for the saree end: her hops are quick, so it has to be heavy or it ends up around her head; the air slows it more


def wound(points, faces, q, cell=.04, near=3.):
    """how often the surface goes round each point q (N, 3): about 1 inside it, 0 outside. Far bunches of triangles count as one, which makes it some thirty times faster"""
    t = points[faces]; mid = t.mean(1); _, g = np.unique(np.floor(mid / cell).astype(int), axis=0, return_inverse=True); order = np.argsort(g.ravel(), kind='stable'); t, mid, size = t[order], mid[order], np.bincount(g.ravel()); start = np.r_[0, np.cumsum(size)]
    vec = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) / 2; area = np.linalg.norm(vec, axis=1) + 1e-12; at = np.add.reduceat(mid * area[:, None], start[:-1]) / np.add.reduceat(area, start[:-1])[:, None]; vec = np.add.reduceat(vec, start[:-1]); r = np.maximum.reduceat(np.linalg.norm(t - np.repeat(at, size, 0)[:, None], axis=2).max(1), start[:-1]); out = np.zeros(len(q))
    for n, p in enumerate(q):
        v = at - p; d = np.linalg.norm(v, axis=1); close = d < near * r; k = np.concatenate([np.arange(start[i], start[i + 1]) for i in np.nonzero(close)[0]] or [np.arange(0)]); a, b, c = (t[k, j] - p for j in range(3)); la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
        out[n] = ((vec * v).sum(1)[~close] / d[~close] ** 3).sum() + 2 * np.arctan2((a * np.cross(b, c)).sum(1), la * lb * lc + (a * b).sum(1) * lc + (b * c).sum(1) * la + (c * a).sum(1) * lb).sum()
    return out / (4 * np.pi)


def shows(points, faces, looks, which, out=.004):
    """which of her points are on the outside: not under a fold of cloth or inside another part. Such a layer looks the other way and pushes things further in"""
    return which[wound(points, faces, points[which] + looks[which] * out) < .5]


class Skin:
    """her skin in every picture: points (F, N, 3) and the directions they look"""
    def __init__(s, points, looks): s.p, s.n, s.trees, s.last = np.asarray(points, float), np.asarray(looks, float), {}, None
    @classmethod
    def of(cls, w, most=9000):                              # without the arms: cloth would get caught on them
        b = w.body; k = np.nonzero(share(b, [*TRUNK, 'LeftShoulder', 'RightShoulder', 'LeftUpLeg', 'RightUpLeg']) > .7)[0]; k = shows(b.points, b.faces, normals(b), bodies.thin(b, k, most))
        main = b.joints[k, b.weights[k].argmax(1)]; D = w.R @ b.rest_R.transpose(0, 2, 1); return cls(bodies.skin(b, w.R, w.P, k), times(D[:, main], normals(b)[k]))
    def nearest(s, f, q):
        if f not in s.trees: s.trees[f] = cKDTree(s.p[f])
        return s.trees[f].query(q)
    @staticmethod
    def above(v, n, d): g = (v * n).sum(1); return np.where((g < 0) & (-g < .6 * d) & (d > .02), 9., g)                         # the arms are left out, so the skin has holes: a point beside an edge isn't inside
    def gap(s, f, q): d, j = s.nearest(f, q); return np.where(d > REACH, 9., s.above(q - s.p[f][j], s.n[f][j], d))                           # below 0 = inside
    def push(s, g, h, u, q, thick):
        """points q, u of the way from picture g to h: out to `thick` above the skin"""
        if s.last is None or s.last[0] != (g, h, u): p = s.p[g] * (1 - u) + s.p[h] * u; s.last = (g, h, u), p, cKDTree(p, balanced_tree=False, compact_nodes=False)          # her skin at this very moment: looked up in the picture before, a quick bow kicks the cloth away
        _, p, tree = s.last; d, j = tree.query(q); n = s.n[g][j] * (1 - u) + s.n[h][j] * u; v = q - p[j]; return q + n * (np.maximum(thick - s.above(v, n, np.linalg.norm(v, axis=1)), 0) * (d < thick + .08))[:, None]


def moments(F):
    """every small step of the film: (picture before, picture after, how far between them, True when a picture is reached)"""
    for f in range(-SETTLE, F - 1):
        for s in range(SUB): yield (max(f, 0), max(f, 0) + (f >= 0), (s + 1) / SUB if f >= 0 else 0., f, s == SUB - 1)


def fall(x, old, gravity=GRAVITY, drag=DRAG, pull=0.):
    dt = 1 / FPS / SUB; return x + (x - old) * (1 - drag * dt) + (np.array([0, -gravity, 0]) + pull) * dt * dt


def stop(x, walls, g, h, u):
    """walls: [(places (F, 3), directions (F, 3))]. Nothing gets beyond such a place in that direction"""
    for o, way in walls: v = way[g] * (1 - u) + way[h] * u; v = v / np.sqrt(v @ v); x = x - v * np.maximum((x - o[g] * (1 - u) - o[h] * u) @ v, 0)[:, None]
    return x


def chain(top, way, skin, links, step, thick=.02, stiff=.06, walls=(), most=65):
    """top (F, 3): where it hangs; way (F, 3): the direction it leaves in -> (F, links, 3). most: no link stands out farther than this from hanging down, in degrees,
    however fast she drops; hair that floats up looks like a mistake"""
    low, wide = np.cos(np.radians(most)), np.sin(np.radians(most)); way = way / np.linalg.norm(way, axis=1, keepdims=True); x = top[0] + way[0] * step * np.arange(links)[:, None]; old = x.copy(); out = []
    for g, h, u, f, end in moments(len(top)):
        head, out_ = top[g] * (1 - u) + top[h] * u, way[g] * (1 - u) + way[h] * u; x, old = fall(x, old), x
        for _ in range(6):
            x[0] = head; x[1] = head + out_ * step; q = x[1:] - x[:-1]; l = np.linalg.norm(q, axis=1, keepdims=True); c = q * (1 - step / l) * .5; x[:-1] += c; x[1:] -= c; x[1:-1] += ((x[:-2] + x[2:]) / 2 - x[1:-1]) * stiff
        x[3:] = stop(x[3:], walls, g, h, u); free = x.copy()
        if skin is not None: x[2:] = skin.push(g, h, u, x[2:], thick); old = old + (x - free) * .92          # her body moves it aside but doesn't throw it: a deep landing once kicked the plait over her shoulder
        x[0] = head; x[1] = head + out_ * step
        for i in range(2, links):                           # from the head down every link gets its true length back
            q = x[i] - x[i - 1]; q = q / np.sqrt(q @ q)
            if i > 2 and -q[1] < low: h2 = np.hypot(q[0], q[2]); q = np.array([q[0] / h2 * wide, -low, q[2] / h2 * wide]) if h2 > 1e-6 else np.array([0, -1., 0]); old[i] += x[i - 1] + q * step - x[i]
            x[i] = x[i - 1] + q * step
        for _ in range(3 if end and skin is not None else 0): x[3:] = skin.push(g, h, u, x[3:], thick * .7)          # out of one layer can be into the next
        if end and f == -1: old = x.copy()
        if end and f >= -1: out.append(x.copy())
    return np.array(out)


def cloth(held, skin, wide, long, rows, thick=.010, rounds=6, walls=(), pull=None):
    """held (F, H, across, 3): its first H rows, pinned, in every picture -> (F, rows, across, 3). wide, long: the strip laid flat. pull (F, 3): what tugs at it besides its weight, m/s2"""
    H, n = held.shape[1:3]; held = held.reshape(len(held), -1, 3); m = H * n; a, d = wide / (n - 1), long / (rows - 1); i = np.arange(rows * n).reshape(rows, n); groups = []
    def pairs(p, q, rest, how, *cut):
        for c in cut: groups.append((p[c].ravel(), q[c].ravel(), rest, how))
    r2, c2 = [np.s_[k::2, :] for k in (0, 1)], [np.s_[:, k::2] for k in (0, 1)]
    pairs(i[:-1], i[1:], d, 1., *r2); pairs(i[:, :-1], i[:, 1:], a, .8, *c2); pairs(i[:-1, :-1], i[1:, 1:], np.hypot(a, d), .12, *c2); pairs(i[:-1, 1:], i[1:, :-1], np.hypot(a, d), .12, *c2); pairs(i[:-2], i[2:], 2 * d, .10, np.s_[0::4], np.s_[1::4], np.s_[2::4], np.s_[3::4])
    opens = np.linspace(0, 1, rows)[1:, None] ** .7 * np.ones(n - 2) * .16; fan = [(i[1:, k:-2:4].ravel(), i[1:, k + 2::4].ravel(), 2 * a, opens[:, k::4].ravel()) for k in range(4)]          # pleats want to open, more so towards the bottom
    apart = .062 + .125 * np.linspace(0, 1, rows)[1:, None] ** .9; fan += [(i[1:, k:-8:16].ravel(), i[1:, k + 8::16].ravel(), np.repeat(apart * 8 / (n - 1), len(range(k, n - 8, 16)), 1).ravel(), .22) for k in range(0, 16) if k + 8 < n]          # and the whole end opens like a fan, to about 19 cm
    x = np.concatenate([held[0], (held[0][-n:][None] + np.array([0, -.35, -.94 if H > 1 else 0.]) * d * np.arange(1, rows - H + 1)[:, None, None]).reshape(-1, 3)]); old = x.copy(); out = []
    for g, h, u, f, end in moments(len(held)):
        edge = held[g] * (1 - u) + held[h] * u; x, old = fall(x, old, SILK, AIR, 0. if pull is None else pull[g] * (1 - u) + pull[h] * u), x
        for _ in range(rounds):
            x[:m] = edge
            for p, q, rest, how in groups: v = x[q] - x[p]; v *= (.5 * how * (1 - rest / np.sqrt((v * v).sum(1) + 1e-12)))[:, None]; x[p] += v; x[q] -= v
            for p, q, rest, how in fan: v = x[q] - x[p]; v *= (.5 * how * np.minimum(1 - rest / np.sqrt((v * v).sum(1) + 1e-12), 0))[:, None]; x[p] += v; x[q] -= v
        x[:m] = edge
        for r in range(H, rows): p, q = np.s_[(r - 1) * n:r * n], np.s_[r * n:(r + 1) * n]; v = x[q] - x[p]; l = np.sqrt((v * v).sum(1, keepdims=True)); x[q] = x[p] + v * (np.clip(l, .97 * d, 1.03 * d) / np.maximum(l, 1e-9))          # silk doesn't stretch
        x[m:] = stop(x[m:], walls, g, h, u)
        for _ in range(3 if end else 1):                    # between arm and back a point can be pushed from one into the other
            if skin is not None: x[m:] = skin.push(g, h, u, x[m:], thick)
        if end and f == -1: old = x.copy()
        if end and f >= -1: out.append(x.reshape(rows, n, 3).copy())
    return np.array(out)


def carried(w, bone, p):
    """a point of the resting body, carried by a bone through every picture"""
    k = w.i[bone]; return w.P[:, k][:, None] + np.einsum('fij,nj->fni', w.R[:, k] @ w.body.rest_R[k].T, np.atleast_2d(p) - w.body.rest_P[k])


def ahead(w, axis=2):
    """the direction her chest looks in every picture (axis 0: to her left)"""
    k = w.i['Spine2']; return (w.R[:, k] @ w.body.rest_R[k].T)[:, :, axis]


def braid(w, skin, links=15, step=.042):
    """hangs from the back of her head, down to the hips"""
    b = w.body; k = w.i['Head']; top = hang.nape(b, .03)[0]
    front, left, at = ahead(w), ahead(w, 0), w.at('Neck') - ahead(w) * .03; return chain(carried(w, 'Head', top)[:, 0], times(w.R[:, k] @ b.rest_R[k].T, np.array([0, -.90, -.44])), skin, links, step, thick=.027, walls=[*((at, front * .94 + left * v) for v in (.34, -.34)), *((at + left * v, left * v) for v in (.13, -.13))])          # it stays behind her; the farther to the side, the farther back, so that it never gets into an arm, and never sticks out beside her


def lying(C, who, beat, ease=.5):
    """0..1 in every picture: how much the saree end lies on her back because her dance says so. LIES = [(from beat, to beat, who)]"""
    return np.max([smooth((beat - a) / ease + 1) * smooth((z - beat) / ease + 1) for a, z, w in getattr(C, 'LIES', ()) if w == who] or [np.zeros(len(beat))], 0)


def saree_end(w, skin, across=25, rows=28, wide=.30, long=.52, pinned=.066, lies=None):
    """pinned in folds on her left shoulder, where it comes out of the folds in front; the first rows lie over the shoulder, so that it always falls down her back.
    lies (F,), 0..1: she is bent so low that it would slide over her neck. Then it feels no pull towards her head, a small one towards her hips, and never gets above her shoulder"""
    b = w.body; x0 = .60 * b.rest_P[w.i['LeftArm']][0]; x = np.linspace(-pinned / 2, pinned / 2, across) + x0; q = b.points[share(b, ['Spine1', 'Spine2', 'Neck', 'LeftShoulder', 'LeftArm']) > .7]; d = long / (rows - 1); fold = np.sqrt((wide / (across - 1)) ** 2 - (pinned / (across - 1)) ** 2) * np.sin(np.arange(across) * np.pi / 2)
    top = q[(abs(q[:, 0] - x0) < .015)]; ridge = top[top[:, 1] > top[:, 1].max() - .05]; z = np.linspace(ridge[:, 2].min(), ridge[:, 2].max(), 30); y = np.array([ridge[abs(ridge[:, 2] - v) < .012][:, 1].max(initial=-1) for v in z]); z, y = z[y > 0], y[y > 0]; crest = z[y.argmax()]; at = [crest]
    while len(at) < 4: v = np.linspace(at[-1] - d, at[-1], 40); h = np.interp(v, z, y); at.append(v[np.argmin(abs(np.hypot(v - at[-1], h - np.interp(at[-1], z, y)) - d))])
    held = np.stack([carried(w, 'LeftShoulder', np.stack([x, np.interp(v, z, y) + up + fold * wave, np.full(across, v)], 1)) for v, up, wave in zip(at, (-.016, -.007, .000, .005), (0, .08, .16, .30))], 1); mid = held[:, -1].mean(1)
    walls, pull = [(mid, ahead(w)), (mid + ahead(w, 0) * .13, ahead(w, 0))], None
    if lies is not None and np.any(lies): up = ahead(w, 1); walls.append((mid + up * (1 - lies)[:, None], up)); pull = up * (lies * (SILK * np.minimum(up[:, 1], 0) - HOLDS))[:, None]
    return cloth(held, skin, wide, long, rows, walls=walls, pull=pull)          # it stays behind her, also when she leans forward, as if pinned; and it doesn't slip off to the side


def spot(gaps, first, bar):
    """gaps (F,): the nearest she comes to what swings in every picture, metres -> the worst, where it is (dance beat) and how often it is deeper than a centimetre"""
    f = int(np.argmin(gaps)); return f'{gaps[f] * 1000:.0f} mm (picture {first + f}, beat {song.beat_at(first + f, bar):.1f}; {int((np.asarray(gaps) < -.010).sum())} under -10)'


def add_to(path, b, C=None, who=None):
    d = dict(np.load(path)); lies = None if C is None else lying(C, who, np.array([song.beat_at(int(d['first']) + f, C.BAR) for f in range(len(d['R']))])); w = Worn(b, d['R'], d['P'], fit(b)[1]); skin = Skin.of(w); d['braid'], d['saree_end'] = braid(w, skin), saree_end(w, skin, lies=lies); np.savez(path, **d); return d, skin


if __name__ == '__main__':
    module, who, path = sys.argv[1:]; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / 'dance')); C = importlib.import_module(module); bar = C.BAR; d, skin = add_to(MEDIA / f'motion/{module}_{who}.npz', bodies.load(path), C, who)
    near = [spot(np.array([skin.gap(f, d[k][f][n:].reshape(-1, 3)).min() for f in range(len(d['R']))]), int(d['first']), bar) for k, n in (('braid', 3), ('saree_end', 4))]
    print(f'{module} {who} gap to skin, below 0 = inside: braid {near[0]}, saree end {near[1]}')
