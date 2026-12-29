"""Where the needle arm is, and how far a dancer's feet are above it. Metres, Z up in the room, Y up in a dancer's own frame."""
import json, math, pathlib, struct
import numpy as np
PARTS = ('arm_yoke', 'arm_pins', 'arm_hub', 'arm_tube', 'arm_tail', 'weight', 'weight_ring', 'headshell', 'collar', 'cartridge', 'needle', 'tip', 'lift', 'shell_screws')
PIVOT = np.array([.158, .098])
TURN = -10.7                        # degrees the arm is turned: the needle then sits 7 cm from the middle
CROSSING = -14.5                    # degrees, seen from above: where the arm crosses the dancers' path
LIFT = .0012                        # the record player stands this high, on its lace
MIDDLE = np.array([-.048, 0, .10514 + LIFT])          # the middle of the record in the room, as high as its grooves: that is where feet stand (label and rim are a little higher)
SPOT = .120                         # the dancers' distance from the middle of the record
TALL = 1.735                        # a dancer in her own frame; on the record she is 0.150 m
SMALL = .150 / TALL
FACING = 14                         # both turn a little towards each other
CELL = .0008
FREE = 9.0                          # "no arm here"


def meshes(glb):
    """name -> triangles (T, 3, 3) of every part, Z up"""
    b = pathlib.Path(glb).read_bytes(); n = struct.unpack('<I', b[12:16])[0]; g = json.loads(b[20:20 + n]); data = b[20 + n + 8:]
    def read(i):
        a = g['accessors'][i]; v = g['bufferViews'][a['bufferView']]; w = {'SCALAR': 1, 'VEC3': 3}[a['type']]
        return np.frombuffer(data, {5126: '<f4', 5125: '<u4', 5123: '<u2'}[a['componentType']], a['count'] * w, v.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, w)
    out = {}
    for node in g['nodes']:
        if 'mesh' in node:
            tri = [read(p['attributes']['POSITION'])[read(p['indices']).ravel()] for p in g['meshes'][node['mesh']]['primitives']]
            t = np.concatenate(tri).astype(float) + np.array(node.get('translation', (0, 0, 0))); out[node['name']] = np.stack([t[:, 0], -t[:, 2], t[:, 1]], 1).reshape(-1, 3, 3)
    return out


def grooves(rec, mid):
    """how high the record is where they dance; rec: its points"""
    return rec[np.abs(np.hypot(*(rec[:, :2] - mid).T) - SPOT) < .02, 2].max()


def points(glb, turn=TURN, step=.0006):
    """the arm's surface as points around the middle of the record; height counts from its grooves"""
    M = meshes(glb); rec = M['record'].reshape(-1, 3); mid = (rec[:, :2].min(0) + rec[:, :2].max(0)) / 2; a = math.radians(turn); R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]); out = []
    T = np.concatenate([M[k] for k in PARTS if k in M]); n = np.clip(np.ceil(np.linalg.norm(T - np.roll(T, 1, 1), axis=2).max(1) / step), 1, 200).astype(int)
    for q in np.unique(n):
        i, j = np.meshgrid(np.arange(q + 1), np.arange(q + 1)); s = i + j <= q; u, v = (i[s] / q)[None, :, None], (j[s] / q)[None, :, None]; t = T[n == q]
        out.append((t[:, :1] + u * (t[:, 1:2] - t[:, :1]) + v * (t[:, 2:] - t[:, :1])).reshape(-1, 3))
    P = np.concatenate(out); P[:, :2] = (P[:, :2] - PIVOT) @ R.T + PIVOT - mid; P[:, 2] -= grooves(rec, mid); return P


def polar(P):
    """distance from the middle, angle in degrees, height"""
    return np.hypot(P[:, 0], P[:, 1]), np.degrees(np.arctan2(P[:, 1], P[:, 0])), P[:, 2]


def height_map(glb, turn=TURN):
    from scipy.ndimage import maximum_filter            # Blender's own Python has no scipy, and doesn't need this part
    P = points(glb, turn); c = np.floor(P[:, :2] / CELL).astype(int); low = c.min(0) - 3; H = np.full(c.max(0) - low + 4, -FREE); np.maximum.at(H, tuple((c - low).T), P[:, 2]); return maximum_filter(H, 3), low


def spot(who): return -SPOT if who == 'aboli' else SPOT


def turned(beat):
    """radians the record has turned, `beat` beats after beat 1 of a bar. On beat 1 the arm is under Aboli, on beat 3 under Mogra"""
    return np.radians(CROSSING - 90 * np.asarray(beat, float) - 180)


def gap(p, beat, who, M, facing=FACING):
    """p (F, N, 3) in the dancer's own frame, beat (F,) -> metres above the arm at a person's size, FREE where there is no arm.
    facing=0 when p is already turned towards the other dancer, as clean.on_film() gives it"""
    H, low = M; a = math.radians(facing if who == 'aboli' else -facing); x = (p[..., 0] * math.cos(a) + p[..., 2] * math.sin(a)) * SMALL + spot(who); y = (p[..., 0] * math.sin(a) - p[..., 2] * math.cos(a)) * SMALL
    t = turned(beat)[:, None]; i = np.floor((np.cos(t) * x - np.sin(t) * y) / CELL).astype(int) - low[0]; j = np.floor((np.sin(t) * x + np.cos(t) * y) / CELL).astype(int) - low[1]
    ok = (i >= 0) & (j >= 0) & (i < H.shape[0]) & (j < H.shape[1]); h = np.where(ok, H[np.clip(i, 0, H.shape[0] - 1), np.clip(j, 0, H.shape[1] - 1)], -FREE)
    return np.where(h > -1, p[..., 1] - h / SMALL, FREE)
