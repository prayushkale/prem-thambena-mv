"""A cleaned dance -> painted test figures, ready to be filmed: loose trouser folds, hair, a bun and a braid that swings.
sample.py MODULE FIRST LAST   (film pictures) -> media/dance/film/MODULE/{aboli.pc2, mogra.pc2, figures.npz}"""
import importlib, pathlib, struct, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
import arm, song
from clean import on_film
from figure import BIND, BONE, FACES, J, NAMES, SK, WEIGHT, skin, to77
MEDIA = HERE.parents[1] / 'media'; AXES = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])          # Y up -> Z up


def small(p): return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1) * arm.SMALL


def dressed():
    """-> the figure's points with trousers and hair, and per point: how much arm, how much head, metres from the shoulder along the arm"""
    v = SK['bind_vertices'].astype(float).copy(); names = np.array(NAMES); share = lambda f: (WEIGHT * np.vectorize(f)(names[BONE])).sum(1); B = BIND
    arm_, head, leg = share(lambda k: 'Arm' in k or 'Hand' in k), share(lambda k: k in ('Neck1', 'Neck2', 'Head', 'HeadEnd', 'Jaw', 'LeftEye', 'RightEye')), share(lambda k: 'Leg' in k or 'Shin' in k or 'Foot' in k); far = np.zeros(len(v))
    for s in ('Left', 'Right'):
        a, e, h = (B[J[s + k]] for k in ('Arm', 'ForeArm', 'Hand')); m = (v[:, 0] > 0) == (a[0] > 0); u, f = e - a, h - e; l1, l2 = np.linalg.norm(u), np.linalg.norm(f); t1, t2 = (v - a) @ u / l1, (v - e) @ f / l2; far[m] = np.where(t2 > 0, l1 + t2, np.minimum(t1, l1))[m]
    paint = np.c_[arm_, head, far]
    for sg, s in ((1, 'Left'), (-1, 'Right')):               # a nine-yard saree sits like loose trousers: room around the legs, folds, gathered at the ankle
        ys = [B[J[s + k]][1] for k in ('Foot', 'Shin', 'Leg')]; axis = np.array([np.interp(v[:, 1], ys, [B[J[s + k]][i] for k in ('Foot', 'Shin', 'Leg')]) for i in (0, 2)]).T; m = (v[:, 0] * sg > 0) & (leg > .3) & (v[:, 1] > .11) & (v[:, 1] < .99)
        r = v[:, [0, 2]] - axis; d = np.linalg.norm(r, axis=1); ph = np.arctan2(r[:, 1], r[:, 0] * sg); y = v[:, 1]; a = np.interp(y, [.11, .14, .2, .3, .45, .7, .9, .99], [0, .006, .026, .036, .036, .028, .012, 0])
        a = a + np.interp(y, [.2, .4, .75, .95], [0, .007, .007, 0]) * np.sin(9 * ph + 7 * y) + np.interp(y, [.13, .18, .30, .36], [0, .005, .004, 0]) * np.sin(y * 2 * np.pi / .036 + 2 * np.sin(ph))
        a = a * np.where((r[:, 0] * sg < 0) & (y > .6), np.interp(y, [.6, .8], [1, .25]), 1); v[m] += np.c_[r[:, 0] / d * a, 0 * a, r[:, 1] / d * a][m]
    edge = (-.012 + .93 * (v[:, 1] - 1.60)) - v[:, 2]; ear = (abs(v[:, 0]) > .064) & (v[:, 1] < 1.672) & (v[:, 2] > -.050); m = (head > .5) & (edge > 0) & (v[:, 1] > 1.545) & ~ear          # hair a finger's width above the skull
    q = v[m] - np.array([0, 1.640, -.010]); q /= np.linalg.norm(q, axis=1, keepdims=True); v[m] += q * (.006 + .013 * np.clip(edge[m] / .05, 0, 1) ** .6)[:, None] * np.clip((v[m][:, 1] - 1.545) / .03, 0, 1)[:, None]
    return v, paint


BALLS = [('Neck1', (0, .03, .02), .085), ('Chest', (0, .13, .0), .150), ('Chest', (.09, .16, -.01), .115), ('Chest', (-.09, .16, -.01), .115), ('Spine2', (0, .02, .01), .140), ('Spine1', (0, 0, .005), .140), ('Hips', (0, -.05, -.01), .165), ('Hips', (.06, -.10, -.02), .15), ('Hips', (-.06, -.10, -.02), .15)]
def braid(R, P, links=15, step=.042, sub=10):
    """a chain that hangs from the back of her head, swings, and rests on her back"""
    top = R[:, J['Head']] @ (np.array([0, 1.605, -.098]) - BIND[J['Head']]) + P[:, J['Head']]; way = R[:, J['Head']] @ np.array([0, -.55, -.83]); dt = 1 / song.FPS / sub; x = top[0] + np.array([0, -1, -.25]) * step * np.arange(links)[:, None]; old = x.copy(); out = []; last = len(R) - 1
    for f in range(-20, last):                               # twenty pictures to come to rest first
        g, h = max(f, 0), min(max(f, 0) + 1, last)
        for s in range(sub):
            u = (s + 1) / sub if f >= 0 else 0; head = top[g] * (1 - u) + top[h] * u; dr = way[g] * (1 - u) + way[h] * u; speed = (x - old) * (1 - 2.6 * dt); old = x.copy(); x = x + speed + np.array([0, -46., 0]) * dt * dt
            for _ in range(8):
                x[0] = head; x[1] = head + dr * step; q = x[1:] - x[:-1]; l = np.linalg.norm(q, axis=1, keepdims=True); c = q * (1 - step / l) * .5; x[:-1] += c; x[1:] -= c
                for i in range(1, links - 1): x[i] += ((x[i - 1] + x[i + 1]) / 2 - x[i]) * .06          # hair is a little stiff
                for k, o, r in BALLS: c = P[g, J[k]] * (1 - u) + P[h, J[k]] * u + R[g, J[k]] @ np.array(o); q = x[2:] - c; l = np.linalg.norm(q, axis=1, keepdims=True); x[2:] += np.where(l < r + .02, q / l * (r + .02 - l), 0)
            x[0] = head
        if f == -1: old = x.copy()
        if f >= -1: out.append(x.copy())
    return np.array(out)


def plaits(R, P, n=29):
    """places and turns of the braid's lobes: x sideways, y outwards, z up the braid"""
    x = braid(R, P); k = np.linspace(0, x.shape[1] - 1, n); i = np.minimum(k.astype(int), x.shape[1] - 2); w = (k - i)[None, :, None]; at = x[:, i] * (1 - w) + x[:, i + 1] * w; t = np.gradient(at, axis=1); t /= np.linalg.norm(t, axis=2, keepdims=True)
    back = R[:, J['Chest']] @ np.array([0, 0, -1.]); y = back[:, None] - t * (t * back[:, None]).sum(2, keepdims=True); y /= np.linalg.norm(y, axis=2, keepdims=True); return small(at), np.stack([np.cross(y, -t) @ AXES.T, y @ AXES.T, -t @ AXES.T], -1)


if __name__ == '__main__':
    C = importlib.import_module(sys.argv[1]); first, last = int(sys.argv[2]), int(sys.argv[3]); out = MEDIA / f'dance/film/{C.NAME}'; out.mkdir(parents=True, exist_ok=True); body, paint = dressed(); save = dict(faces=FACES, rest=SK['bind_vertices'], paint=paint, first=first, bar=C.BAR); H = J['Head']
    for who in C.WHO:
        R, P = to77(*on_film(C, who, range(first, last + 1))); V = small(skin(R, P, body)).astype('<f4'); save[who + '_first'] = V[0]
        with open(out / f'{who}.pc2', 'wb') as o: o.write(struct.pack('<12siiffi', b'POINTCACHE2\0', 1, V.shape[1], float(first), 1.0, len(V))); o.write(V.tobytes())
        if who == 'aboli': save.update(bun=small(P[:, H] + R[:, H] @ (np.array((0, 1.612, -.125)) - BIND[H])), bunR=AXES @ R[:, H] @ AXES.T)
        else: save['braid'], save['braidR'] = plaits(R, P)
    np.savez(out / 'figures.npz', **save); print(C.NAME, last - first + 1, 'pictures')
