"""Reads a Tripo body: skeleton, skin and faces, turned so that she faces +Z with Y up, a dancer's size, soles at 0.
Refuses a body it can't dance with, and says in one sentence what is wrong."""
import hashlib, json, pathlib, struct, subprocess, tempfile
from dataclasses import dataclass
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; CACHE = HERE.parent / 'media/models/unpacked'
FINGERS = ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky')
NEED = ['Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'Head'] + [s + n for s in ('Left', 'Right') for n in ('Shoulder', 'Arm', 'ForeArm', 'Hand', 'UpLeg', 'Leg', 'Foot', 'ToeBase', *(f'Hand{f}{k}' for f in FINGERS for k in (1, 2, 3, 4)))]


class BadBody(ValueError):
    """what is wrong with it, in a plain sentence"""


@dataclass
class Body:
    names: list                     # without 'mixamorig:', parents before their children
    parents: list
    rest_R: np.ndarray              # (B, 3, 3) and (B, 3): where the bones are when she stands at rest
    rest_P: np.ndarray
    points: np.ndarray              # (V, 3)
    faces: np.ndarray
    joints: np.ndarray              # (V, 4) and (V, 4)
    weights: np.ndarray
    turn: np.ndarray                # file -> here: point @ turn.T * scale + shift
    scale: float
    shift: np.ndarray


def load(path, height=1.735):
    d = read(path); names = [n.split(':')[-1] for n in d['names']]; missing = [n for n in NEED if n not in names]; where = pathlib.Path(path).name
    if missing: raise BadBody(f'{where} has no bone {missing[0]}' + (f' and {len(missing) - 1} more are missing' if len(missing) > 1 else ''))
    W = d['weights'].astype(float); s = W.sum(1); loose = int((s < .01).sum())
    if loose: raise BadBody(f'{loose} points of the skin in {where} hang on no bone')
    W /= s[:, None]; parents, order = list(d['parents']), []
    while len(order) < len(names): order += [i for i in range(len(names)) if i not in order and (parents[i] < 0 or parents[i] in order)]          # parents first
    new = {o: k for k, o in enumerate(order)}; names = [names[o] for o in order]; parents = [new[parents[o]] if parents[o] >= 0 else -1 for o in order]; M = d['rest'][order]; J = np.array([new.get(i, 0) for i in range(len(order))])[d['joints']]
    at = dict(zip(names, M[:, :3, 3])); left, up = at['LeftUpLeg'] - at['RightUpLeg'], at['Head'] - at['Hips']; toes = at['LeftToeBase'] - at['LeftFoot'] + at['RightToeBase'] - at['RightFoot']
    rows = np.array([left / np.linalg.norm(left), up / np.linalg.norm(up), np.cross(left, up) / np.linalg.norm(np.cross(left, up))]); T = np.zeros((3, 3))
    for r, k in zip(range(3), np.abs(rows).argmax(1)): T[r, k] = np.sign(rows[r, k])
    if abs(np.linalg.det(T) - 1) > 1e-6 or np.min(np.sum(T * rows, 1)) < np.cos(np.radians(15)): raise BadBody(f'{where} stands crooked: her hips, spine and feet don\'t line up with the axes')
    if (T @ toes)[2] < 0: raise BadBody(f'the feet in {where} point backwards, or left and right are swapped')
    P = d['points'] @ T.T; size = height / np.ptp(P[:, 1]); c = M[:, :3, 3] @ T.T; shift = -np.array([(c[names.index('LeftUpLeg'), 0] + c[names.index('RightUpLeg'), 0]) / 2, P[:, 1].min(), c[names.index('Hips'), 2]]) * size
    R = T @ M[:, :3, :3]; R /= np.linalg.norm(R, axis=1, keepdims=True); return Body(names, parents, R, c * size + shift, P * size + shift, d['faces'], J, W, T, size, shift)


def fits(body, names, P):
    """was a dance with these bones at P (F, B, 3) made for this body? Then all of them are as long as hers"""
    if [str(n) for n in names] != body.names: return False
    k = np.array([i for i, p in enumerate(body.parents) if p >= 0]); q = np.array(body.parents)[k]; return bool(abs(np.linalg.norm(P[0, k] - P[0, q], axis=1) - np.linalg.norm(body.rest_P[k] - body.rest_P[q], axis=1)).max() < .002)


def read(path):
    """-> names, parents, rest (B, 4, 4), points, faces, joints, weights, as they stand in the file. All skinned parts together"""
    path = pathlib.Path(path); b = path.read_bytes()
    if b[:4] != b'glTF': raise BadBody(f'{path.name} is no GLB file')
    n = struct.unpack('<I', b[12:16])[0]; g = json.loads(b[20:20 + n]); data = b[20 + n + 8:]
    if set(g.get('extensionsRequired', [])) & {'EXT_meshopt_compression', 'KHR_draco_mesh_compression', 'KHR_mesh_quantization'}: return unpack(path, hashlib.sha256(b).hexdigest()[:16])
    if not g.get('skins'): raise BadBody(f'{path.name} has no skeleton')
    def get(i):
        a = g['accessors'][i]; v = g['bufferViews'][a['bufferView']]; t = np.dtype({5126: '<f4', 5125: '<u4', 5123: '<u2', 5121: 'u1'}[a['componentType']]); w = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}[a['type']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); step = v.get('byteStride', t.itemsize * w)
        q = np.ndarray((a['count'], w), t, data, o, (step, t.itemsize)); return q / np.iinfo(t).max if a.get('normalized') else q
    nodes = g['nodes']; up = {c: i for i, x in enumerate(nodes) for c in x.get('children', [])}; glob = {}
    def local(x):
        if 'matrix' in x: return np.array(x['matrix'], float).reshape(4, 4).T
        a, b_, c, d = x.get('rotation', (0, 0, 0, 1)); M = np.eye(4); M[:3, :3] = np.array([[1 - 2 * (b_ * b_ + c * c), 2 * (a * b_ - c * d), 2 * (a * c + b_ * d)], [2 * (a * b_ + c * d), 1 - 2 * (a * a + c * c), 2 * (b_ * c - a * d)], [2 * (a * c - b_ * d), 2 * (b_ * c + a * d), 1 - 2 * (a * a + b_ * b_)]]) * np.array(x.get('scale', (1, 1, 1))); M[:3, 3] = x.get('translation', (0, 0, 0)); return M
    def world(i):
        if i not in glob: glob[i] = (world(up[i]) if i in up else np.eye(4)) @ local(nodes[i])
        return glob[i]
    joints = g['skins'][0]['joints']; names = [nodes[j]['name'] for j in joints]; rest = np.array([world(j) for j in joints]); parents = []
    for j in joints:
        p = up.get(j)
        while p is not None and p not in joints: p = up.get(p)
        parents.append(-1 if p is None else joints.index(p))
    P, F, J, W, n0 = [], [], [], [], 0
    for x in nodes:
        if 'mesh' not in x or 'skin' not in x: continue
        s = g['skins'][x['skin']]; ibm = get(s['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1); to = np.array([joints.index(j) for j in s['joints']]); D = rest[to] @ ibm
        for q in g['meshes'][x['mesh']]['primitives']:
            a = q['attributes']; p = np.c_[get(a['POSITION']), np.ones(g['accessors'][a['POSITION']]['count'])]; j, w = get(a['JOINTS_0']).astype(int), get(a['WEIGHTS_0']).astype(float); B = (D[j] * w[..., None, None]).sum(1); B[w.sum(1) < .01] = np.eye(4)
            P.append(np.einsum('vij,vj->vi', B, p)[:, :3] / np.maximum(w.sum(1), .01)[:, None] if len(p) else p[:, :3]); F.append(get(q['indices']).reshape(-1, 3).astype(int) + n0); J.append(to[j]); W.append(w); n0 += len(p)
    if not P: raise BadBody(f'{path.name} has no skin on its skeleton')
    return dict(names=names, parents=parents, rest=rest, points=np.concatenate(P), faces=np.concatenate(F), joints=np.concatenate(J), weights=np.concatenate(W))


def unpack(path, key):
    """Tripo's download is packed small. Blender can read that; plain numbers are kept for the next time"""
    out = CACHE / f'{key}.npz'
    if not out.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as d:
            t = pathlib.Path(d) / 'body.npz'; r = subprocess.run(['blender', '-b', '--factory-startup', '-P', str(HERE / 'unpack.py'), '--', str(path), str(t)], capture_output=True, text=True, timeout=300)
            if not t.exists(): raise BadBody(f'{path.name} can\'t be unpacked: {r.stdout[-300:]} {r.stderr[-300:]}')
            out.write_bytes(t.read_bytes())
    d = np.load(out); return {k: d[k].tolist() if k in ('names', 'parents') else d[k] for k in d}


def thin(body, which, most):
    """at most this many of the points, spread evenly over her: one per little cube, however dense the file is in some places"""
    p, size = body.points[which], .002
    while len(which) > most: size *= 1.12; k = np.unique(np.floor(p / size).astype(int), axis=0, return_index=True)[1]; which = which if len(k) > most else np.sort(which[k])
    return which


def skin(body, R, P, which=None):
    """the skin's points (F, V, 3) for bones turned R (F, B, 3, 3) and placed P (F, B, 3). which: only these points"""
    v, J, W = (body.points, body.joints, body.weights) if which is None else (body.points[which], body.joints[which], body.weights[which]); out = np.empty((len(R), len(v), 3), np.float32); D = R @ body.rest_R.transpose(0, 2, 1); T = P - np.einsum('fbij,bj->fbi', D, body.rest_P)
    M = np.concatenate([D, T[..., None]], -1).astype(np.float32); W = W.astype(np.float32); h = np.c_[v, np.ones(len(v))].astype(np.float32)
    for f in range(len(R)): out[f] = np.einsum('vij,vj->vi', np.einsum('vk,vkij->vij', W, M[f][J]), h)
    return out
