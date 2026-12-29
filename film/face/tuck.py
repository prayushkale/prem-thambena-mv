"""Tucks away the strip of cloth that hangs down behind her legs, so that no web tears when she dances.   tuck.py FOLDER [SIDE,FROM,TO,LOW,HIGH ...] (changes body.npz, keeps the first one as body_plain.npz)
At every height the legs are cut through. A small closed outline that lies apart behind a leg is the strip. Its points move into the middle of that leg and follow it:
the skin stays closed, and nothing is left to see. Places as in body.npz: x out of the face, y her left, z up, she is about 0.98 tall."""
import pathlib, sys
import numpy as np

LOW, HIGH, STEP, SIDE, LONG = .10, .47, .002, .13, .08            # where to look: heights, how fine, how far to the sides; the shortest strip


def outlines(P, T, z):
    """the closed outlines of one cut at height z: a list of triangle numbers for each"""
    up = P[T][..., 2] > z; k = np.nonzero(up.any(1) & ~up.all(1))[0]
    if not len(k): return []
    e = np.sort(np.stack([T[k][:, [0, 1]], T[k][:, [1, 2]], T[k][:, [2, 0]]], 1), 2); cut = np.stack([up[k][:, 0] != up[k][:, 1], up[k][:, 1] != up[k][:, 2], up[k][:, 2] != up[k][:, 0]], 1); at, side = np.nonzero(cut); edge = np.unique(e[at, side], axis=0, return_inverse=True)[1].reshape(-1)
    group = np.arange(len(k))
    while True:                                         # neighbours share a cut edge: hand the smallest number around until nothing changes
        low = np.full(edge.max() + 1, len(k)); np.minimum.at(low, edge, group[at]); new = group.copy(); np.minimum.at(new, at, low[edge]); new = new[new]
        if (new == group).all(): break
        group = new
    return [k[group == g] for g in np.unique(group)]


def weld(P, T): return np.unique(np.round(P, 6), axis=0, return_inverse=True)[1].reshape(-1)[T]


def cuts(P, T):
    """height -> (outlines of legs or body, outlines of strips), both as triangle numbers"""
    w = weld(P, T); first = np.zeros(w.max() + 1, int); first[w.reshape(-1)] = T.reshape(-1); Q = P[first]; out = {}; c = P[T].mean(1); near = np.nonzero((np.abs(c[:, 1]) < SIDE + .04) & (c[:, 2] > LOW - .03) & (c[:, 2] < HIGH + .03))[0]
    for z in np.arange(LOW, HIGH, STEP):
        big, small = [], []
        for o in outlines(Q, w[near], z):
            p = P[T[near[o]]].reshape(-1, 3); size = np.ptp(p, axis=0); (big if size[0] > .055 and size[1] > .05 else small).append(near[o])
        if big: out[z] = big, small
    return out


def middle(P, T, o): p = P[T[o]].reshape(-1, 3); return (p.min(0) + p.max(0)) / 2


def strip(P, T, c=None):
    """which points belong to the strip"""
    c = c or cuts(P, T); found = np.zeros(len(P), bool)
    for big, small in c.values():
        back = min(P[T[o]].reshape(-1, 3)[:, 0].min() for o in big)
        for o in small:
            m = middle(P, T, o)
            if m[0] < back + .02 and abs(m[1]) < SIDE: found[T[o].reshape(-1)] = True
    w = np.unique(np.round(P, 6), axis=0, return_inverse=True)[1].reshape(-1); t = w[T[found[T].all(1)]]; group = np.arange(w.max() + 1)          # only a long connected piece is a strip, a bump on the leg stays
    while True:
        new = group.copy(); low = new[t].min(1); [np.minimum.at(new, t[:, k], low) for k in range(3)]; new = new[new]
        if (new == group).all(): break
        group = new
    g = group[w]; lo, hi = np.full(len(group), np.inf), np.full(len(group), -np.inf); np.minimum.at(lo, g[found], P[found, 2]); np.maximum.at(hi, g[found], P[found, 2]); return found & (hi[g] - lo[g] > LONG)


def tuck(P, T, J, W, which, c=None):
    """-> points, bones and weights with the strip inside the leg it hangs behind"""
    c = c or cuts(P, T); P, J, W = P.copy(), J.copy(), W.copy()
    if not which.any(): return P, J, W
    side = np.sign(np.median(P[which, 1])) or 1.; legs = []                              # the leg it hangs behind: its middle at every height where the legs are two
    for z, (big, _) in c.items():
        two = [(middle(P, T, o), o) for o in big]; two = [(m, o) for m, o in two if m[1] * side > .02 and abs(m[1]) < .12]
        if len(two) == 1 and len(big) == 2: legs.append((z, *two[0]))
    Z = np.array([l[0] for l in legs]); M = np.array([l[1][:2] for l in legs]); z = P[which, 2]; own = np.stack([np.interp(z, Z, M[:, k]) for k in (0, 1)], 1); level = np.round(z / .01).astype(int); mid = np.zeros((len(z), 2))
    for v in np.unique(level): k = level == v; mid[k] = P[which][k, :2].mean(0)
    n = max(int(J.max()) + 1, 4); full = np.zeros((len(P), n))
    for k in range(4): np.add.at(full, (np.arange(len(P)), J[:, k]), W[:, k])
    mean = np.array([full[np.setdiff1d(T[o].reshape(-1), np.nonzero(which)[0])].mean(0) for _, _, o in legs]); near = np.abs(z[:, None] - Z[None]).argmin(1); f = mean[near]; top = np.argsort(-f, 1)[:, :4]; w = np.take_along_axis(f, top, 1)
    P[which, :2] = own + .3 * (P[which, :2] - mid); J[which] = top; W[which] = w / w.sum(1, keepdims=True); return P, J, W


def scrap(P, T, where, c=None):
    """a thin fold that sticks out from a leg goes inside it: -> points, which ones moved, where the surface looks there. where = (side, from, to, low, high): 1 her left leg or -1 her right; between which angles, degrees from straight
    behind towards the other leg; between which heights. The leg is taken to go on as smoothly as it runs 35 degrees to both sides: what stands beyond that is laid just below it"""
    c = c or cuts(P, T); side, a0, a1, low, high = where; P = P.copy(); legs = []; polar = lambda q, m: (np.degrees(np.arctan2(-side * (q[:, 1] - m[1]), -(q[:, 0] - m[0]))), np.hypot(q[:, 0] - m[0], q[:, 1] - m[1]))
    for z, (big, _) in c.items():
        two = [o for o in big if middle(P, T, o)[1] * side > .02]
        if not low - .01 < z < high + .01 or len(two) != 1: continue
        p = P[T[two[0]]].reshape(-1, 3); p = p[abs(p[:, 2] - z) < .004]; m = (p.min(0) + p.max(0)) / 2; a, r = polar(p, m); u = (a - a0) / (a1 - a0); b = 35 / (a1 - a0); q = (u > -b) & (u < 1 + b) & ((u < 0) | (u > 1)); legs.append((z, m[0], m[1], *(np.polyval(np.polyfit(u[q], r[q], 3), np.linspace(0, 1, 7)) if q.sum() > 8 else [np.nan] * 7)))
    L = np.array(legs); L = L[np.isfinite(L).all(1)]; own = np.nonzero((P[:, 2] > low) & (P[:, 2] < high) & (P[:, 1] * side > -.02) & (abs(P[:, 1]) < SIDE))[0]; k = np.ones(9) / 9; at = [np.interp(P[own, 2], L[:, 0], np.convolve(np.pad(L[:, i], 4, 'edge'), k, 'valid')) for i in range(1, 10)]; a, r = polar(P[own], np.stack(at[:2], 1).T); u = (a - a0) / (a1 - a0); v = np.clip(u, 0, 1) * 6; i = np.minimum(v.astype(int), 5); R = np.stack(at[2:]); n = np.arange(len(own)); edge = R[i, n] * (1 - v + i) + R[i + 1, n] * (v - i); q = (u > 0) & (u < 1) & (r > edge) & (r < edge * 1.8)
    new = edge - .0015 - .12 * (r - edge); m = np.stack(at[:2], 1)[q]; way = (P[own[q], :2] - m) / r[q, None]; P[own[q], :2] = m + way * new[q, None]; return P, own[q], np.c_[way, 0 * r[q]]


def main(folder, scraps=()):
    d = pathlib.Path(folder); first = d / 'body_plain.npz'
    if not first.exists(): first.write_bytes((d / 'body.npz').read_bytes())
    D = dict(np.load(first)); T = D['T'].astype(int); P = D['P'].astype(float); c = cuts(P, T); s = strip(P, T, c); D['P'], D['J'], D['W'] = (a.astype(D[k].dtype) for a, k in zip(tuck(P, T, D['J'], D['W'], s, c), 'PJW'))
    for w in scraps: q, k, n = scrap(D['P'].astype(float), T, w, c); D['P'], D['N'][k] = q.astype(D['P'].dtype), n; print(d.name, len(k), 'points of a fold laid flat')
    np.savez(d / 'body.npz', **D); z = P[s, 2]
    print(d.name, int(s.sum()), 'points tucked away' + (f', heights {z.min():.3f} to {z.max():.3f}' if s.any() else ''))


if __name__ == '__main__': main(sys.argv[1], [[float(v) for v in a.split(',')] for a in sys.argv[2:]])
