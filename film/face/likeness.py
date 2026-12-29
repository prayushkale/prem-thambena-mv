"""Brings a Tripo face back to its drawing. Tripo keeps the shape well but paints coarsely, so the drawn close-up is laid over the front of her face as a
sharp picture of its own. Colours and soft shadows come half from each, everything fine (brows, lips, bindi, hair) from the drawing. Lids and bindi that Tripo
modelled as lumps are smoothed away, and her eyes grow a little. Plain numpy and scipy, face units as in face.py.
The marks file holds, under likeness: zoom (how much larger the eyes get), middle and unit (where the drawing has the point between her eyes, and dots per unit),
bindi [sideways, up, size], spots (more lumps to smooth, the same way), skin (its colour), and pairs {name: [on her: sideways, up, in the drawing: sideways, up]}."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from mesh import curve, raster, sample, signed
LINE, EYE = 874., 21.75
N, Q = 2048, 13.                                            # the flat picture: its size, and dots per unit
SOFT = 5.                                                   # units: what is coarser than this counts as shadow and blush, what is finer as detail


def S(x): t = np.clip(x, 0, 1); return t * t * (3 - 2 * t)


def zoom(q, much):
    """(n, 2) sideways and up -> the same with both eyes grown. Full growth up to 12 units from an eye's middle, none beyond 24"""
    q = np.asarray(q, float); out = q.copy()
    for s in (-1, 1): d = q - [s * EYE, LINE]; r = np.linalg.norm(d, axis=-1, keepdims=True); out += d * (much - 1) * S((24 - r) / 12)
    return out


def back(q, much):
    p = np.asarray(q, float).copy()
    for _ in range(40): p += (q - zoom(p, much)) * .8
    return p


def bridge(a, bad, stiff=False):
    """the marked dots of a picture (rows, cols, channels) get what lies round them: stretched over like a skin, or stiff, like a bent sheet that also keeps the slope at the rim. Marked dots must stay 3 dots from the border"""
    h, w = bad.shape; no = np.full(h * w, -1); u = np.flatnonzero(bad); no[u] = np.arange(len(u)); grown = bad.copy()
    if stiff:
        for ax in (0, 1): grown |= np.roll(bad, 1, ax) | np.roll(bad, -1, ax)
    c = np.flatnonzero(grown); r = np.tile(np.arange(len(c)), 5); at = np.concatenate([c, c - 1, c + 1, c - w, c + w]); v = np.repeat([4., -1, -1, -1, -1], len(c)); free = no[at] >= 0; L = coo_matrix((v[free], (r[free], no[at[free]])), (len(c), len(u))).tocsc(); known = a.reshape(h * w, -1).astype(float); rhs = np.stack([-np.bincount(r[~free], v[~free] * known[at[~free], k], len(c)) for k in range(known.shape[1])], 1); out = known.copy(); out[u] = splu((L.T @ L).tocsc() if stiff else L).solve(L.T @ rhs if stiff else rhs); return out.reshape(a.shape)


def smooth_lumps(P, V, T, K, log):
    """thick lid edges and a modelled bindi go: the surface there is stretched over from around. -> places, normals"""
    L = K['likeness']; z0 = K['chin'] - 14; px = lambda y, z: ((y + 50) * 8, (z - z0) * 8); tri = P[T]; front = (tri[..., 0].max(1) > 5) & (tri[..., 2].max(1) > z0) & (tri[..., 2].min(1) < z0 + 160); tri = tri[front]
    ids, w = raster(np.stack(px(tri[..., 1], tri[..., 2]), 2), 800, 1280, tri[..., 0]); X = np.where(ids >= 0, (tri[ids][..., 0] * w).sum(2), 0.); GY, GZ = np.meshgrid((np.arange(800) + .5) / 8 - 50, (np.arange(1280) + .5) / 8 + z0); q = np.stack([GY.ravel(), GZ.ravel()], 1); P, V = P.copy(), V.copy()
    rings = [np.vstack([curve(K[s]['cut_up']), curve(K[s]['cut_lo'])[::-1][1:-1]]) for s in 'RL']; far = [(lambda p, r=r: signed(r[::4], p), r.mean(0), 5., 1.8) for r in rings]
    for c in [L[k] for k in ('bindi',) if k in L] + L.get('spots', []): far.append((lambda p, c=c: np.linalg.norm(p - c[:2], axis=1) - c[2], c[:2], 2.4, 1.6))
    for how, mid, wide, fade in far:
        near = np.abs(q - mid).max(1) < 20; d = np.full(len(q), 99.); d[near] = how(q[near]); bad = (d < wide).reshape(X.shape); rows, cols = (np.nonzero(bad.any(a))[0] for a in (1, 0)); a, b, c, e = rows[0] - 24, rows[-1] + 25, cols[0] - 24, cols[-1] + 25; new = X.copy(); new[a:b, c:e] = bridge(X[a:b, c:e], bad[a:b, c:e], True); even = gaussian_filter(new, 3); gz, gy = np.gradient(even, 1 / 8)
        i = np.nonzero((P[:, 0] > 20) & (P[:, 0] > sample(X, *px(P[:, 1], P[:, 2])) - 8))[0]; t = S((wide - how(P[i, 1:])) / fade); i, t = i[t > 0], t[t > 0][:, None]; at = px(P[i, 1], P[i, 2]); x = sample(new, *at); log('smoothed', len(i), 'points by at most', np.abs(x - P[i, 0]).max().round(2)); P[i, 0] += (x - P[i, 0]) * t[:, 0]
        n = np.stack([np.ones(len(i)), -sample(gy, *at), -sample(gz, *at)], 1); n = V[i] * (1 - t) + n / np.linalg.norm(n, axis=1, keepdims=True) * t; V[i] = n / np.linalg.norm(n, axis=1, keepdims=True); X = new
    return P, V


def tone(col, want):
    """her skin in the colour of the drawing. Only what looks like her skin changes. -> picture, where that is"""
    s = want[1]; c = col / (np.linalg.norm(col, axis=2, keepdims=True) + 1); d = np.linalg.norm(c - s / np.linalg.norm(s), axis=2); light = col.sum(2) / s.sum(); m = np.exp(-(d / .085) ** 4) * S((light - .25) / .2) * S((1.75 - light) / .25); return np.clip(col * (1 + (want[0] / s - 1) * m[..., None]), 0, 255), m


def follow(col, m, face, neck):
    """neck, ears, arms and feet in the tone of the finished face. Only broad patches of skin (m, from tone) change: the gold threads in a hem have nearly the same colour. -> picture"""
    broad = gaussian_filter(maximum_filter(minimum_filter((m > .5).astype(np.float32), 29), 33), 2); return col + (tone(col, (face, neck))[0] - col) * broad[..., None]


def apply(D, K, pictures, drawing, log=print):
    """-> (her body, the marks, her pictures, the flat picture for the front of her face), all brought to the drawing"""
    L, f = K['likeness'], K['frame']; F, scale, shift = np.array(f['turn'], float), float(f['scale']), np.array(f['shift'], float); P, V, T = D['P'].astype(float) @ F.T * scale + shift, D['N'].astype(float) @ F.T, D['T'].astype(int); much = L.get('zoom', 1.); P, V = smooth_lumps(P, V, T, K, log); K = dict(K, **{s: {k: zoom(v, much).tolist() for k, v in K[s].items()} for s in 'RL'})
    t = S((P[:, 0] - 8) / 10)[:, None]; P[:, 1:] += (zoom(P[:, 1:], much) - P[:, 1:]) * t; y0, z0 = -N / Q / 2, K['chin'] - 14.
    # Tripo's paint, seen from the front
    tri = P[T]; front = (tri[..., 0].max(1) > 5) & (tri[..., 2].max(1) > z0) & (tri[..., 2].min(1) < z0 + N / Q) & (V[T][..., 0].max(1) > 0); FT = T[front]; tri = tri[front]; ids, w = raster(np.stack([(tri[..., 1] - y0) * Q, (tri[..., 2] - z0) * Q], 2), N, N, tri[..., 0]); on = ids >= 0; mixed = lambda a: (a[FT][ids] * w[..., None]).sum(2)
    uv, nx = mixed(D['V'].astype(float)), np.where(on, mixed(V)[..., 0], 0); col = np.asarray(pictures['color'].convert('RGB') if hasattr(pictures['color'], 'convert') else pictures['color'], np.float32); GY, GZ = np.meshgrid(y0 + (np.arange(N) + .5) / Q, z0 + (np.arange(N) + .5) / Q); look = lambda c: sample(c, uv[..., 0] * c.shape[1], (1 - uv[..., 1]) * c.shape[0])
    B = look(col); cheek = on & (nx > .6) & (np.abs(np.abs(GY) - 24) < 6) & (np.abs(GZ - K['chin'] - 43) < 8) | on & (np.abs(GY) < 16) & (np.abs(GZ - LINE - 32) < 6); skin = np.median(B[cheek], 0)
    if 'skin' in L: log('skin', skin.round(), '->', L['skin']); col, m = tone(col, (np.array(L['skin'], float), skin)); orm = np.asarray(pictures['orm'].convert('RGB').resize(col.shape[1::-1]), np.float32); black = (1 - S((col.sum(2) - 90) / 60)) * S((40 - np.ptp(col, 2)) / 20); part = np.maximum(m, black)[..., None]; orm = orm * (1 - part) + part * np.stack([np.full_like(m, 255), 128 - 18 * black, np.zeros_like(m)], 2); pictures = dict(pictures, orm=orm); B = look(col)          # skin and hair have no metal in them; skin = np.median(B[cheek], 0)
    # the drawing, pulled so that every mark lies where it is on her
    pairs = np.array(list(L['pairs'].values()), float); g = np.linspace(0, N, 65); gy, gz = np.meshgrid(y0 + g / Q, z0 + g / Q); q = back(np.stack([gy, gz], 2).reshape(-1, 2), much); where = q + RBFInterpolator(pairs[:, :2], pairs[:, 2:] - pairs[:, :2], kernel='thin_plate_spline', smoothing=2.)(q); fine = sample(where.reshape(65, 65, 2), (np.arange(N) + .5)[None] / N * 64 + .5, (np.arange(N) + .5)[:, None] / N * 64 + .5)
    d = np.asarray(drawing.convert('RGB'), np.float32); x, y = L['middle'][0] + fine[..., 0] * L['unit'], L['middle'][1] - (fine[..., 1] - LINE) * L['unit']; A = sample(d, x, y); inside = on & (x > 1) & (x < d.shape[1] - 1) & (y > 1) & (y < d.shape[0] - 1)
    def soft(a, m): k = 4; s = lambda v: v.reshape(N // k, k, N // k, k, -1).mean((1, 3)); r = SOFT * Q / k; num, den = gaussian_filter(s(a * m[..., None]), (r, r, 0)), gaussian_filter(s(m.astype(float)), (r, r, 0)); return sample(num / np.maximum(den, 1e-4), (np.arange(N) + .5)[None] / k, (np.arange(N) + .5)[:, None] / k)
    grey = gaussian_filter(((np.ptp(A, 2) < 24) & (A.min(2) > 150)).astype(np.float32), .8 * Q); light = gaussian_filter(np.where(on, B.sum(2) / 3, skin.mean()), 2.2 * Q); hair = 1 - S((light - .28 * skin.mean()) / (.38 * skin.mean()))          # what is wall in the drawing, and what is hair on her
    use = inside & (nx > .25) & (grey < .05); Al, Bl = soft(A, use) + 4, soft(B, use) + 4; even = (Al + Al[:, ::-1]) / 2; even = even * (skin / np.median(even[cheek], 0)); fine = np.clip((A + 4) / Al, .06, 2.4); nose = S((16 - np.abs(GY)) / 4) * S((LINE - 12 - GZ) / 6) * S((GZ - K['chin'] - 34) / 3); share = (.35 * (1 - hair))[..., None]; C = np.exp(np.log(Bl) * (1 - share) + np.log(even) * share + np.log(fine) * (1 - .65 * nose[..., None])) - 4          # on the nose Tripo's own soft paint fits its shape better
    keep = S((nx - .35) / .25) * S((GZ - K['chin']) / 7) * S((47 - np.abs(GY)) / 5) * inside * S((.12 - grey) / .1) * S((.95 - hair) / .4); throat = (np.abs(P[:, 1]) < 15) & (np.abs(P[:, 2] - K['chin'] + 16.5) < 8.5)
    if 'skin' in L and throat.any(): neck, want = np.median(sample(col, D['V'][throat, 0] * col.shape[1], (1 - D['V'][throat, 1]) * col.shape[0]), 0), np.median(C[cheek], 0); log('neck', neck.round(), '->', want.round()); col = follow(col, m, want, neck); B = look(col)
    C = B + (C - B) * keep[..., None]
    for s in 'RL':                                          # the lashes in the drawing lie flat on the skin: away with them, she gets real ones. A soft shade stays round the eye
        ring = np.vstack([curve(K[s]['cut_up']), curve(K[s]['cut_lo'])[::-1][1:-1]]); lo, hi = ((ring.min(0) - 9 - [y0, z0]) * Q).astype(int), ((ring.max(0) + 9 - [y0, z0]) * Q).astype(int); box = (slice(lo[1], hi[1]), slice(lo[0], hi[0])); far = signed(ring[::3], np.stack([GY[box].ravel(), GZ[box].ravel()], 1)).reshape(GY[box].shape); C[box] = bridge(C[box], far < 3.6); up = S((GZ[box] - LINE + 2) / 5); C[box] *= 1 - (np.array([.20, .27, .28]) * (.35 + .65 * up)[..., None] * np.exp(-(np.maximum(far, 0) / 2.6) ** 2)[..., None])
    lips = np.array([L['pairs'][k][:2] for k in ('lipR', 'lipT', 'lipL', 'lipB')]) if 'lipR' in L['pairs'] else None; dark = 1 - S((C.sum(2) - 110) / 110); rough = 128 - 38 * dark * (GZ > LINE + 22)
    if lips is not None: mid = lips.mean(0); e = np.hypot((GY - mid[0]) / (np.ptp(lips[:, 0]) / 2), (GZ - mid[1]) / (np.ptp(lips[:, 1]) / 2)); rough -= 34 * S((1.05 - e) / .3)
    # Tripo's own small bumps end softly where the flat picture begins
    nor = np.asarray(pictures['normalgl'].convert('RGB'), np.float32); h, wide = nor.shape[:2]; m = Image.new('L', (wide, h), 0); d = ImageDraw.Draw(m); c, n = P[FT], V[FT][..., 0].min(1); much = 255 * S((n - .02) / .25) * S((c[..., 2].min(1) - K['chin'] + 12) / 8) * S((58 - np.abs(c[..., 1]).max(1)) / 8); g = np.clip(((c[..., 1] - y0) * Q).astype(int), 0, N - 1), np.clip(((c[..., 2] - z0) * Q).astype(int), 0, N - 1); much = much * S((.99 - hair[g[1], g[0]].max(1)) / .2)
    for t, v in zip(D['V'][FT] * [wide, -h] + [0, h], much.astype(int)):
        if v > 2: d.polygon([tuple(q) for q in t], fill=int(v), outline=int(v))
    m = np.asarray(m.filter(ImageFilter.GaussianBlur(3)), np.float32)[..., None] / 255; nor = nor * (1 - m) + np.array([128, 128, 255], np.float32) * m
    return dict({k: D[k] for k in D}, P=((P - shift) / scale) @ F, N=V @ F), K, dict(pictures, color=col, normalgl=nor), dict(hair=hair, color=np.clip(C, 0, 255), rough=np.clip(rough, 0, 255), y0=y0, z0=z0, q=Q)
