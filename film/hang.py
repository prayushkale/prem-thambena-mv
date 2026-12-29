"""What hangs on her, made by Sculta at a person's size. Pure numbers, no Blender.
In their files these things are straight and stand as if she faced +z with y up: x to her left, their outer face away from her (-z).
The plait hangs down from the origin and is bent along the chain that swing.py worked out. Every link carries a stiff piece; a point belongs to
the four links nearest to it, so that the plait bends evenly instead of at the links. The bun sits on the back of her head and goes with it."""
import numpy as np


def weights(points, links, step):
    """points (N, 3) of the hanging plait -> (N, links): how much each link carries each of them"""
    u = np.clip(-points[:, 1] / step, 0, links - 1); i = np.minimum(u.astype(int), links - 2); t = u - i; w = np.zeros((len(points), links)); n = np.arange(len(points))
    for k, v in enumerate(((1 - t) ** 3, 3 * t ** 3 - 6 * t ** 2 + 4, -3 * t ** 3 + 3 * t ** 2 + 3 * t + 1, t ** 3)): np.add.at(w, (n, np.clip(i + k - 1, 0, links - 1)), v / 6)
    return w


def places(chain, out):
    """chain (F, links, 3); out (F, 3): where the outer face looks at the top -> (F, links, 4, 4): where each link carries its piece. The plait bends but doesn't twist"""
    chain = np.asarray(chain, float); F, L = chain.shape[:2]; step = np.linalg.norm(chain[0, 1] - chain[0, 0]); along = np.empty_like(chain); along[:, 1:-1] = chain[:, 2:] - chain[:, :-2]; along[:, 0] = chain[:, 1] - chain[:, 0]; along[:, -1] = chain[:, -1] - chain[:, -2]; along /= np.linalg.norm(along, axis=2, keepdims=True)
    M = np.zeros((F, L, 4, 4)); M[..., 3, 3] = 1; o = np.asarray(out, float)
    for i in range(L):
        t = along[:, i]; o = o - (o * t).sum(1, keepdims=True) * t; o = o / np.linalg.norm(o, axis=1, keepdims=True); R = np.stack([np.cross(t, o), -t, -o], 2); M[:, i, :3, :3] = R; M[:, i, :3, 3] = chain[:, i] + R[:, :, 1] * step * i
    return M


def bend(points, M, w):
    """the same as Blender does with these places and weights, for the tests: (F, N, 3)"""
    return np.einsum('nl,flij,nj->fni', w, M[:, :, :3], np.c_[points, np.ones(len(points))])


def nape(b, high):
    """where the plait leaves her head (3 cm above its joint) and the middle of the bun is (5 cm): on the back of her head -> (place, Q): Q's columns are left, up along her head, and into it"""
    k = b.names.index('Head'); own = b.points[(b.weights * (b.joints == k)).sum(1) > .6]; h = own[:, 1] - b.rest_P[k][1]; q = own[(abs(own[:, 0]) < .012) & (abs(h - high) < .008)]; at = q[q[:, 2].argmin()] * [0, 1, 1] + [b.rest_P[k][0], 0, 0]
    near = own[(np.linalg.norm(own - at, axis=1) < .05) & (own[:, 2] < at[2] + .035)]; into = np.linalg.svd(near - near.mean(0))[2][2] if len(near) > 8 else np.array([0, 0, 1.]); into = into * np.sign(into[2]); into[0] = 0; into = into / np.linalg.norm(into)
    left = np.array([1., 0, 0]); return at, np.stack([left, np.cross(into, left), into], 1)


def limb(b, bone, end, u):
    """a ring round her arm or leg, u of the way from one bone to the next -> (the middle of the limb there, Q: its second column runs up the limb, the limb's half width)"""
    k, e = b.names.index(bone), b.names.index(end); up = b.rest_P[k] - b.rest_P[e]; up = up / np.linalg.norm(up); at = b.rest_P[k] + (b.rest_P[e] - b.rest_P[k]) * u; x = np.cross(up, [0, 0, 1.]); x /= np.linalg.norm(x); z = np.cross(x, up)
    d = b.points[(b.weights * np.isin(b.joints, [k, e])).sum(1) > .5] - at; d = d[(abs(d @ up) < .010) & (np.linalg.norm(d, axis=1) < .09)]; p = np.stack([d @ x, d @ z], 1); mid = (p.min(0) + p.max(0)) / 2; return at + x * mid[0] + z * mid[1], np.stack([x, up, z], 1), np.linalg.norm(p - mid, axis=1).max()


def on_bone(b, R, P, bone, at, Q):
    """(F, 1, 4, 4): where a stiff thing goes that sits at `at` on her resting body, turned by Q, when her bones are turned R (F, B, 3, 3) and placed P (F, B, 3)"""
    k = b.names.index(bone); D = R[:, k] @ b.rest_R[k].T; M = np.zeros((len(R), 1, 4, 4)); M[..., 3, 3] = 1; M[:, 0, :3, :3] = D @ Q; M[:, 0, :3, 3] = P[:, k] + D @ (at - b.rest_P[k]); return M


def away(b, R):
    """(F, 3): the direction the back of her head looks"""
    k = b.names.index('Head'); return -(R[:, k] @ b.rest_R[k].T)[:, :, 2]


def over(points, cloth, wide, long):
    """points (N, 3) of the saree's loose end laid flat: across from -wide/2 to wide/2, down from 0, its outer face towards -z; cloth (F, rows, across, 3) from swing.py
    -> (F, N, 3), smoothly through the cloth's own points. What reaches beyond the last row, like a fringe, goes on straight"""
    F, rows, across = cloth.shape[:3]; points = np.asarray(points, float); C = np.pad(np.asarray(cloth, float), ((0, 0), (1, 1), (1, 1), (0, 0))); out = np.empty((F, len(points), 3), np.float32)
    C[:, 0], C[:, -1] = 2 * C[:, 1] - C[:, 2], 2 * C[:, -2] - C[:, -3]; C[:, :, 0], C[:, :, -1] = 2 * C[:, :, 1] - C[:, :, 2], 2 * C[:, :, -2] - C[:, :, -3]
    def along(x, n):                                        # which four rows, how much of each, and how that changes from here on
        i = np.clip(np.floor(x).astype(int), 0, n - 2); t = np.clip(x - i, 0, 1); w = np.stack([-t + 2 * t ** 2 - t ** 3, 2 - 5 * t ** 2 + 3 * t ** 3, t + 4 * t ** 2 - 3 * t ** 3, -t ** 2 + t ** 3], 1) / 2; d = np.stack([-1 + 4 * t - 3 * t ** 2, -10 * t + 9 * t ** 2, 1 + 8 * t - 9 * t ** 2, -2 * t + 3 * t ** 2], 1) / 2; return i[:, None] + np.arange(4), w + d * (x - i - t)[:, None], d
    (i, u, du), (j, v, dv) = along((points[:, 0] / wide + .5) * (across - 1), across), along(-points[:, 1] / long * (rows - 1), rows); at = (j[:, :, None] * (across + 2) + i[:, None, :]).reshape(-1, 16); W, U, V = ((a[:, :, None] * b[:, None, :]).reshape(-1, 16, 1) for a, b in ((v, u), (v, du), (dv, u)))
    flat = C.reshape(F, -1, 3).transpose(1, 0, 2).reshape(-1, F * 3).astype(np.float32)
    for a in range(0, len(points), 500):                     # all pictures at once, a few points at a time; no matrix product, because Blender's numpy is very slow at those
        k = np.s_[a:a + 500]; q = flat[at[k].T]; p, u_, v_ = (sum(q[c] * w[k][:, c].astype(np.float32) for c in range(16)).reshape(-1, F, 3) for w in (W, U, V)); m = np.cross(u_, v_); out[:, k] = (p - m / np.maximum(np.linalg.norm(m, axis=2, keepdims=True), 1e-12) * points[k, None, 2:]).transpose(1, 0, 2)
    return out


def face(b):
    """the middle between her eyes, and how long a face unit (face.py's measure) is on her, metres"""
    l, r = (b.rest_P[b.names.index(n)] for n in ('eyeL', 'eyeR')); return (l + r) / 2, (l[0] - r[0]) / 41.2


def lobe(b, side):
    """where the hole for an earring is: 2 units above the lowest point of the ear, on its outer side. side: 1 her left, -1 her right"""
    e, u = face(b); k = b.names.index('Head'); own = b.points[(b.weights * (b.joints == k)).sum(1) > .6]; x, up = (own[:, 0] - e[0]) * side / u, (own[:, 1] - e[1]) / u; ear = own[(x > 40.5) & (up > -31) & (up < -16) & (own[:, 2] < e[2] - 34 * u) & (own[:, 2] > e[2] - 50 * u)]; low = ear[ear[:, 1].argmin()]; near = ear[np.linalg.norm(ear - low, axis=1) < 5 * u]; return np.array([(near[:, 0] * side).max() * side, low[1] + 2 * u, near[:, 2].mean()])


def nostril(b, side=1, out=20):
    """where the nose ring sits: on the wing of the nose, turned a little to the side it is on -> (place, Q)"""
    e, u = face(b); k = b.names.index('Head'); own = b.points[(b.weights * (b.joints == k)).sum(1) > .6]; d = np.hypot((own[:, 0] - e[0]) * side / u - 10.6, (own[:, 1] - e[1]) / u + 23.6); near = own[(d < 2.6) & (own[:, 2] > e[2])]; a = np.radians(out) * side; return near[near[:, 2].argmax()] * [0, 1, 1] + [e[0] + 10.6 * u * side, 0, 0], np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def dangle(top, inward, long=.030, pull=9.8, drag=5., most=.35, fps=24, sub=10):
    """an earring that hangs from top (F, 3) and swings: (F, 1, 4, 4). inward (F, 3): towards her head; it never swings farther than `most` that way, there is her neck"""
    down = np.tile([0, -1., 0], (len(top), 1)); dt = 1 / fps / sub; x = top[0] + down[0] * long; old = x.copy(); out = []
    for f in range(len(top)):
        for s in range(sub if f else 1):
            u = (s + 1) / sub if f else 1; p = top[max(f - 1, 0)] * (1 - u) + top[f] * u; x, old = x + (x - old) * (1 - drag * dt) + np.array([0, -pull, 0]) * dt * dt, x; d = x - p; i = inward[f]; d = d - i * max(d @ i - most * long, 0); x = p + d * (long / np.linalg.norm(d))
        out.append((x - top[f]) / long)
    y = -np.array(out); z = np.cross(np.tile([1., 0, 0], (len(top), 1)), y); z /= np.linalg.norm(z, axis=1, keepdims=True); M = np.tile(np.eye(4), (len(top), 1, 1, 1)); M[:, 0, :3, :3] = np.stack([np.cross(y, z), y, z], 2); M[:, 0, :3, 3] = top; return M
