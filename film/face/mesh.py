"""Small mesh tools in plain numpy: smooth curves, looking up the surface from the front, splitting and cutting triangles, painting back into the texture."""
import numpy as np

def curve(points, n=240):
    """Smooth curve through hand marks (centripetal Catmull-Rom), n points, evenly spaced along its length."""
    p = np.asarray(points, float); e = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); out = []
    for i in range(1, len(e) - 2):
        a, b, c, d = e[i - 1:i + 3]; t = [0.]
        for u, v in ((a, b), (b, c), (c, d)): t.append(t[-1] + max(np.linalg.norm(v - u), 1e-9) ** .5)
        s = np.linspace(t[1], t[2], 40, endpoint=i == len(e) - 3)[:, None]
        A1 = (t[1] - s) / (t[1] - t[0]) * a + (s - t[0]) / (t[1] - t[0]) * b; A2 = (t[2] - s) / (t[2] - t[1]) * b + (s - t[1]) / (t[2] - t[1]) * c; A3 = (t[3] - s) / (t[3] - t[2]) * c + (s - t[2]) / (t[3] - t[2]) * d
        B1 = (t[2] - s) / (t[2] - t[0]) * A1 + (s - t[0]) / (t[2] - t[0]) * A2; B2 = (t[3] - s) / (t[3] - t[1]) * A2 + (s - t[1]) / (t[3] - t[1]) * A3
        out.append((t[2] - s) / (t[2] - t[1]) * B1 + (s - t[1]) / (t[2] - t[1]) * B2)
    q = np.vstack(out); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; x = np.linspace(0, s[-1], n)
    return np.stack([np.interp(x, s, q[:, k]) for k in range(p.shape[1])], 1)

def signed(poly, q):
    """Distance from points q to a closed outline, negative inside."""
    a, b = poly, np.roll(poly, -1, 0); d = b - a; L = (d ** 2).sum(1) + 1e-30; out = np.empty(len(q))
    for i in range(0, len(q), 20000):
        w = q[i:i + 20000, None] - a[None]; t = np.clip((w * d).sum(2) / L, 0, 1); r = np.sqrt((((w - t[..., None] * d) ** 2).sum(2)).min(1))
        y = q[i:i + 20000, 1][:, None]; x = q[i:i + 20000, 0][:, None]; c = (a[:, 1] > y) != (b[:, 1] > y); xi = a[:, 0] + (y - a[:, 1]) * d[:, 0] / np.where(np.abs(d[:, 1]) < 1e-15, 1e-15, d[:, 1])
        out[i:i + 20000] = np.where((c & (x < xi)).sum(1) % 2 == 1, -r, r)
    return out

def raster(tri, w, h, depth=None, grow=0.):
    """Which triangle covers each pixel. tri: (n,3,2) in pixels. Returns id (-1 = none) and the three weights."""
    ids = np.full((h, w), -1, int); bar = np.zeros((h, w, 3)); z = np.full((h, w), -1e9)
    for k, (a, b, c) in enumerate(tri):
        x0, y0 = np.floor(np.minimum(np.minimum(a, b), c) - grow).astype(int); x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c) + grow).astype(int) + 1
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if x0 >= x1 or y0 >= y1: continue
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-12: continue
        X, Y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
        u = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / den; v = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / den; t = 1 - u - v
        e = 1e-9 + grow * max(np.linalg.norm(b - c), np.linalg.norm(a - c), np.linalg.norm(a - b)) / abs(den); hit = (u >= -e) & (v >= -e) & (t >= -e)
        zz = u * depth[k, 0] + v * depth[k, 1] + t * depth[k, 2] if depth is not None else -np.maximum(np.maximum(-u, -v), np.maximum(-t, 0))
        hit &= zz > z[y0:y1, x0:x1]; ids[y0:y1, x0:x1][hit] = k; z[y0:y1, x0:x1][hit] = zz[hit]; bar[y0:y1, x0:x1][hit] = np.stack([u, v, t], 2)[hit]
    return ids, bar

def sample(img, x, y):
    """Smooth lookup in a picture at pixel positions."""
    h, w = img.shape[:2]; x = np.clip(x - .5, 0, w - 1.001); y = np.clip(y - .5, 0, h - 1.001); i, j = x.astype(int), y.astype(int); f, g = (x - i)[..., None], (y - j)[..., None]
    if img.ndim == 2: f, g = f[..., 0], g[..., 0]
    return (img[j, i] * (1 - f) + img[j, i + 1] * f) * (1 - g) + (img[j + 1, i] * (1 - f) + img[j + 1, i + 1] * f) * g

def fill(img, bad, rounds=300):
    """Replace the marked pixels by a smooth blend of what surrounds them."""
    pyr = [(np.where(bad[..., None], 0, img).astype(float), (~bad).astype(float))]
    while min(pyr[-1][1].shape) > 4:
        c, w = pyr[-1]; h2, w2 = c.shape[0] // 2 * 2, c.shape[1] // 2 * 2; add = lambda a: a[:h2:2, :w2:2] + a[1:h2:2, :w2:2] + a[:h2:2, 1:w2:2] + a[1:h2:2, 1:w2:2]
        ww = add(w); cc = add(c * w[..., None]) / np.maximum(ww, 1e-9)[..., None]; pyr.append((cc, np.minimum(ww, 1)))
    cur = pyr[-1][0]
    for c, w in reversed(pyr[:-1]):
        Y, X = np.mgrid[0:c.shape[0], 0:c.shape[1]]; up = sample(cur, (X + .5) * cur.shape[1] / c.shape[1], (Y + .5) * cur.shape[0] / c.shape[0]); cur = c * w[..., None] + up * (1 - w[..., None])
    out = img.astype(float).copy(); out[bad] = cur[bad]; ys, xs = np.where(bad); keep = (ys > 0) & (ys < img.shape[0] - 1) & (xs > 0) & (xs < img.shape[1] - 1); ys, xs = ys[keep], xs[keep]
    for _ in range(rounds): out[ys, xs] = (out[ys - 1, xs] + out[ys + 1, xs] + out[ys, xs - 1] + out[ys, xs + 1]) / 4
    return out

class Mesh:
    """Triangles with one row of numbers per corner point: 0-2 place, 3-5 normal, 6-7 texture, 8+ bone weights."""
    def __init__(s, A, T, keys=None): s.A, s.T = A, T
    P = property(lambda s: s.A[:, :3])
    def weld(s): return np.unique(np.round(s.A[:, :3], 6), axis=0, return_inverse=True)[1].reshape(-1)
    def split(s, mask, bend=.6):
        """Split the marked triangles in four, and their neighbours so that nothing tears. New points follow the curvature."""
        W = s.weld(); n = W.max() + 1; e = np.stack([s.T, np.roll(s.T, -1, 1)], 2)                       # edges 01, 12, 20
        we = np.sort(W[e], 2); key = we[..., 0].astype(np.int64) * n + we[..., 1]; on = np.isin(key, np.unique(key[mask]))
        ve = np.sort(e, 2); vk = ve[..., 0].astype(np.int64) * len(s.A) + ve[..., 1]; uniq, inv = np.unique(vk[on], return_inverse=True); a, b = uniq // len(s.A), uniq % len(s.A)
        M = (s.A[a] + s.A[b]) / 2; na, nb = s.A[a, 3:6], s.A[b, 3:6]; h = (s.A[a, :3] - s.A[b, :3]) / 2
        M[:, :3] += bend * ((h * na).sum(1)[:, None] * na - (h * nb).sum(1)[:, None] * nb) / 2; M[:, 3:6] /= np.linalg.norm(M[:, 3:6], axis=1, keepdims=True) + 1e-12
        mid = np.full(on.shape, -1); mid[on] = len(s.A) + inv.reshape(-1); T, c = s.T, on.sum(1); out = [T[c == 0]]
        t, m = T[c == 3], mid[c == 3]; out += [np.stack([t[:, 0], m[:, 0], m[:, 2]], 1), np.stack([m[:, 0], t[:, 1], m[:, 1]], 1), np.stack([m[:, 2], m[:, 1], t[:, 2]], 1), m]
        for k in range(3):
            i = (c == 1) & on[:, k]; t, m = np.roll(T[i], -k, 1), mid[i, k]; out += [np.stack([t[:, 0], m, t[:, 2]], 1), np.stack([m, t[:, 1], t[:, 2]], 1)]
            i = (c == 2) & ~on[:, k]; t = np.roll(T[i], -k, 1); m1, m2 = mid[i, (k + 1) % 3], mid[i, (k + 2) % 3]; out += [np.stack([t[:, 0], t[:, 1], m1], 1), np.stack([t[:, 0], m1, m2], 1), np.stack([m1, t[:, 2], m2], 1)]
        s.A = np.vstack([s.A, M]); s.T = np.vstack(out).astype(int); return s
    def cut(s, f, mask, both=False):
        """Cut the marked triangles exactly along f = 0 (f takes places). Drops the part below 0, or keeps both parts apart. Returns the new edge points."""
        v = np.full(len(s.A), 1.); used = np.unique(s.T[mask]); v[used] = f(s.A[used]); v[np.abs(v) < 1e-9] = 1e-9
        neg = v[s.T] < 0; c = neg.sum(1); mixed = mask & (c > 0) & (c < 3); T = s.T[mixed]; ng = neg[mixed]; one = c[mixed]
        lone = np.where((one == 1)[:, None], ng, ~ng).argmax(1); R = np.stack([np.take_along_axis(T, ((lone + k) % 3)[:, None], 1)[:, 0] for k in range(3)], 1)   # the corner that is alone comes first
        E = np.vstack([R[:, [0, 1]], R[:, [0, 2]]]); S = np.sort(E, 1); uniq, inv = np.unique(S[:, 0] * len(s.A) + S[:, 1], return_inverse=True); a, b = uniq // len(s.A), uniq % len(s.A); lo, hi = np.zeros(len(a)), np.ones(len(a)); sa = v[a] < 0
        for _ in range(26): t = (lo + hi) / 2; m = f(s.A[a] * (1 - t)[:, None] + s.A[b] * t[:, None]) < 0; lo, hi = np.where(m == sa, t, lo), np.where(m == sa, hi, t)
        N = s.A[a] * (1 - t)[:, None] + s.A[b] * t[:, None]; N[:, 3:6] /= np.linalg.norm(N[:, 3:6], axis=1, keepdims=True) + 1e-12
        k = len(R); inv = inv.reshape(-1); i1, i2 = inv[:k], inv[k:]; base = len(s.A); part = {}
        for side in (0, 1):                                                                             # 0: above the cut, 1: below it
            o = base + side * len(N) * both; tip = (one == 1) == (side == 1); q, w = R[tip], R[~tip]
            part[side] = np.vstack([np.stack([q[:, 0], o + i1[tip], o + i2[tip]], 1), np.stack([o + i1[~tip], w[:, 1], w[:, 2]], 1), np.stack([o + i1[~tip], w[:, 2], o + i2[~tip]], 1)])
        keep = ~mixed if both else ~(mixed | (mask & (c == 3))); s.T = np.vstack([s.T[keep], part[0]] + ([part[1]] if both else [])).astype(int); s.A = np.vstack([s.A, N] + ([N] if both else []))
        return (base + np.arange(len(N)), base + len(N) + np.arange(len(N))) if both else base + np.arange(len(N))
    def tidy(s, *lists):
        """Drop points nobody uses."""
        u = np.unique(s.T); m = np.full(len(s.A), -1); m[u] = np.arange(len(u)); s.A = s.A[u]; s.T = m[s.T]; return [m[l][m[l] >= 0] for l in lists]
