"""A small made-up Tripo body for the tests: the right 65 bone names, a small block of skin around every bone."""
import json, pathlib, struct
import numpy as np

FINGERS = {'Thumb': (.030, .020), 'Index': (.028, .085), 'Middle': (.008, .090), 'Ring': (-.012, .086), 'Pinky': (-.030, .078)}     # beside and along the hand


def bones(leg=1., arm=1., drop=40., tall=1.):
    """name -> (parent, place). Y up, facing +Z, +X is her left. drop: degrees the arms hang below level. leg, arm: longer or shorter"""
    up = {'Hips': (None, (0, .94, 0)), 'Spine': ('Hips', (0, 1.03, .005)), 'Spine1': ('Spine', (0, 1.12, .010)), 'Spine2': ('Spine1', (0, 1.22, .005)), 'Neck': ('Spine2', (0, 1.43, -.01)), 'Head': ('Neck', (0, 1.52, .01)), 'HeadTop_End': ('Head', (0, 1.735, .01))}
    for s, g in (('Left', 1), ('Right', -1)):
        a = np.radians(drop); along = np.array([g * np.cos(a), -np.sin(a), 0]); beside = np.array([0, 0, 1.]); w = lambda p: tuple(float(x) for x in p)
        sh = np.array([g * .17, 1.39, 0]); el = sh + along * .27 * arm; wr = el + along * .25 * arm; up[s + 'Shoulder'] = ('Spine2', (g * .03, 1.38, .02)); up[s + 'Arm'] = (s + 'Shoulder', w(sh)); up[s + 'ForeArm'] = (s + 'Arm', w(el)); up[s + 'Hand'] = (s + 'ForeArm', w(wr))
        for f, (side, far) in FINGERS.items():
            p = wr + along * far + beside * side; d = along * .9 + beside * .5 if f == 'Thumb' else along; d = d / np.linalg.norm(d); before = s + 'Hand'
            for k in range(1, 5): up[f'{s}Hand{f}{k}'] = (before, w(p + d * .026 * (k - 1))); before = f'{s}Hand{f}{k}'
        hip = .90; up[s + 'UpLeg'] = ('Hips', (g * .09, hip, 0)); up[s + 'Leg'] = (s + 'UpLeg', (g * .10, hip - .42 * leg, .01)); up[s + 'Foot'] = (s + 'Leg', (g * .11, hip - .82 * leg, -.02)); up[s + 'ToeBase'] = (s + 'Foot', (g * .12, hip - .82 * leg - .055, .10)); up[s + 'Toe_End'] = (s + 'ToeBase', (g * .125, hip - .82 * leg - .06, .16))
    low = up['LeftToeBase'][1][1] - .025; return {n: (p, tuple(np.array([x, y - low, z]) * tall)) for n, (p, (x, y, z)) in up.items()}


def like_the_tool():
    """the dance tool's own proportions, under Tripo's bone names, arms level"""
    import pose
    to = dict(Hips='Hips', Spine='Spine1', Spine1='Spine2', Spine2='Chest', Neck='Neck1', Head='Head'); up = bones(drop=0); low = pose.REST[pose.I['LeftToeBase'], 1] - .024
    for s in ('Left', 'Right'): to.update({s + 'Shoulder': s + 'Shoulder', s + 'Arm': s + 'Arm', s + 'ForeArm': s + 'ForeArm', s + 'Hand': s + 'Hand', s + 'HandMiddle4': s + 'HandMiddleEnd', s + 'UpLeg': s + 'Leg', s + 'Leg': s + 'Shin', s + 'Foot': s + 'Foot', s + 'ToeBase': s + 'ToeBase'})
    at = {n: pose.REST[pose.I[q]] - [0, low, 0] for n, q in to.items()}
    for s, g in (('Left', 1), ('Right', -1)):
        wr = at[s + 'Hand']; at[s + 'Toe_End'] = at[s + 'ToeBase'] + [0, 0, .06]
        for f, (side, far) in FINGERS.items():
            for k in range(1, 5): at.setdefault(f'{s}Hand{f}{k}', wr + np.array([g * (far + .026 * (k - 1)), 0, side]))
    at['HeadTop_End'] = at['Head'] + [0, .12, 0]; return {n: (p, tuple(at[n])) for n, (p, _) in up.items()}


def body(turn=0., size=1., leave_out=(), loose=0, frame=None, **k):
    """names, parents, places, turns of the bones, points, faces, joints, weights. turn: degrees around Y; size: everything smaller or larger; loose: points without a bone; frame: other places for the bones"""
    B = {n: v for n, v in (frame or bones(**k)).items() if n not in leave_out}; names = list(B); parents = [names.index(p) if p in names else -1 for p, _ in B.values()]; at = np.array([v for _, v in B.values()]); a = np.radians(turn); Y = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    box = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]); quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]; P, T, J = [], [], []
    for i, n in enumerate(names):
        r = .008 if 'Hand' in n and n[-1].isdigit() else .025; p = at[i] + box * r
        if 'Foot' in n or 'Toe' in n: p[:, 1] = np.maximum(p[:, 1], 0); p[box[:, 1] < 0, 1] = 0                # flat soles
        T += [(8 * i + q[a_], 8 * i + q[b_], 8 * i + q[c_]) for q in quads for a_, b_, c_ in ((0, 1, 2), (0, 2, 3))]; P.append(p); J += [i] * 8
    P = np.concatenate(P); W = np.zeros((len(P), 4)); W[:, 0] = 1; W[:loose, 0] = 0; J4 = np.zeros((len(P), 4), int); J4[:, 0] = J
    roll = np.stack([np.linalg.qr(np.random.default_rng(i).normal(size=(3, 3)))[0] for i in range(len(names))]); roll *= np.sign(np.linalg.det(roll))[:, None, None]      # Tripo's bones are rolled any way they like
    return names, parents, at @ Y.T * size, Y @ roll, P @ Y.T * size, np.array(T), J4, W


def glb(path, parts, prefix='mixamorig:'):
    """writes the made-up body as a plain GLB"""
    names, parents, at, R, P, T, J, W = parts; n = len(names); M = np.tile(np.eye(4), (n, 1, 1)); M[:, :3, :3] = R; M[:, :3, 3] = at; blob, views, acc = b'', [], []
    def put(a, kind, ct):
        nonlocal blob
        b = a.tobytes(); views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(b))); acc.append(dict(bufferView=len(views) - 1, componentType=ct, count=len(a), type=kind)); blob += b + b'\0' * (-len(b) % 4); return len(acc) - 1
    nodes = []
    for i, name in enumerate(names):
        L = M[i] if parents[i] < 0 else np.linalg.inv(M[parents[i]]) @ M[i]; nodes.append(dict(name=prefix + name, matrix=L.T.ravel().tolist(), children=[k for k in range(n) if parents[k] == i]))
        if not nodes[-1]['children']: del nodes[-1]['children']
    nodes.append(dict(name='skin', mesh=0, skin=0)); ibm = np.linalg.inv(M).transpose(0, 2, 1).reshape(n, 16).astype('<f4')
    g = dict(asset=dict(version='2.0'), scene=0, scenes=[dict(nodes=[parents.index(-1), n])], nodes=nodes, skins=[dict(joints=list(range(n)), inverseBindMatrices=put(ibm, 'MAT4', 5126))],
             meshes=[dict(primitives=[dict(attributes=dict(POSITION=put(P.astype('<f4'), 'VEC3', 5126), JOINTS_0=put(J.astype('<u2'), 'VEC4', 5123), WEIGHTS_0=put(W.astype('<f4'), 'VEC4', 5126)), indices=put(T.astype('<u4').ravel(), 'SCALAR', 5125))])])
    g.update(accessors=acc, bufferViews=views, buffers=[dict(byteLength=len(blob))]); j = json.dumps(g).encode(); j += b' ' * (-len(j) % 4)
    pathlib.Path(path).write_bytes(struct.pack('<4sII', b'glTF', 2, 28 + len(j) + len(blob)) + struct.pack('<I4s', len(j), b'JSON') + j + struct.pack('<I4s', len(blob), b'BIN\0') + blob); return path


def head(turn=0, size=.001, at=(0, 0, 0)):
    """a smooth made-up head with painted eyes, the way face/open.py hands over a real one, and marks for it. turn: degrees around the upright axis"""
    from PIL import Image
    b = bones(); names = ['mixamorig:' + n for n in b]; la, lo = np.meshgrid(np.linspace(-np.pi / 2, np.pi / 2, 140), np.linspace(-np.pi, np.pi, 221), indexing='ij'); n = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1).reshape(-1, 3); r = np.array([60, 50, 78.]); P = n * r + [-14, 0, 862]; N = n / r; N /= np.linalg.norm(N, axis=1, keepdims=True)
    q = np.arange(140 * 221).reshape(140, 221); q = np.stack([q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]], 2).reshape(-1, 4); T = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); V = np.stack([(lo.ravel() + np.pi) / (2 * np.pi), (la.ravel() + np.pi / 2) / np.pi], 1); G = 512; yy, xx = np.mgrid[0:G, 0:G]; a, c = (1 - (yy + .5) / G) * np.pi - np.pi / 2, (xx + .5) / G * 2 * np.pi - np.pi; y, z = 50 * np.cos(a) * np.sin(c), 862 + 78 * np.sin(a)
    col = np.full((G, G, 3), (190, 130, 100), 'u1'); front = np.cos(c) > 0; col[front & ((np.abs(y) - 21.75) ** 2 / 90 + (z - 874) ** 2 / 22 < 1)] = 250; col[front & ((np.abs(y) - 21.75) ** 2 + (z - 874) ** 2 < 14)] = 20
    J = np.zeros((len(P), 4), 'u1'); J[:, 0] = names.index('mixamorig:Head'); W = np.zeros((len(P), 4), 'f4'); W[:, 0] = 1; K = dict(chin=794, brow=890, cheek=[25.5, 852], corner=[18.5, 828.4], mouth=dict(line=[[v, 827 + .003 * v * v] for v in (-21, -15, -8, 0, 8, 15, 21)], half=16.5))
    for s, g in (('R', -1), ('L', 1)):
        arc = lambda wide, high: [[g * (21.75 + wide * u), 874 + high * (1 - u * u) ** .8] for u in np.linspace(-1, 1, 11)]; K[s] = dict(cut_up=arc(10.5, 6.4), cut_lo=arc(10.5, -5.2), lid_up=arc(9.2, 4.3), lid_lo=arc(9.2, -3.6), wipe=[[g * 30, 878], [g * 36, 877], [g * 36, 871], [g * 30, 870]])
    t = np.radians(turn); F = np.array([[np.cos(t), np.sin(t), 0], [-np.sin(t), np.cos(t), 0], [0, 0, 1]]); K['frame'] = dict(turn=F.tolist(), scale=1 / size, shift=(-np.array(at, float) / size @ F.T).tolist())          # the file's places -> face units
    return dict(P=(P * size) @ F + at, N=N @ F, V=V, T=T, J=J, W=W, names=np.array(names)), K, dict(color=Image.fromarray(col), orm=Image.new('RGB', (256, 256), (255, 120, 0)), normalgl=Image.new('RGB', (256, 256), (128, 128, 255)))
