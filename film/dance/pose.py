"""Key poses in plain words: where the hips, hands and feet are. Works out every joint of the dance tool's 30-joint skeleton.
Metres at human size, Y up, she faces +Z, +X is her left. numpy only."""
import json, os, pathlib, struct, zipfile
import dataclasses, hashlib
from dataclasses import dataclass, field, replace
import numpy as np

NAMES = "Hips Spine1 Spine2 Chest Neck1 Neck2 Head Jaw LeftEye RightEye LeftShoulder LeftArm LeftForeArm LeftHand LeftHandThumbEnd LeftHandMiddleEnd RightShoulder RightArm RightForeArm RightHand RightHandThumbEnd RightHandMiddleEnd LeftLeg LeftShin LeftFoot LeftToeBase RightLeg RightShin RightFoot RightToeBase".split()
UP = dict(Spine1='Hips', Spine2='Spine1', Chest='Spine2', Neck1='Chest', Neck2='Neck1', Head='Neck2', Jaw='Head', LeftEye='Head', RightEye='Head', LeftShoulder='Chest', LeftArm='LeftShoulder', LeftForeArm='LeftArm', LeftHand='LeftForeArm', LeftHandThumbEnd='LeftHand', LeftHandMiddleEnd='LeftHand', RightShoulder='Chest', RightArm='RightShoulder', RightForeArm='RightArm', RightHand='RightForeArm', RightHandThumbEnd='RightHand', RightHandMiddleEnd='RightHand', LeftLeg='Hips', LeftShin='LeftLeg', LeftFoot='LeftShin', LeftToeBase='LeftFoot', RightLeg='Hips', RightShin='RightLeg', RightFoot='RightShin', RightToeBase='RightFoot')
I = {n: i for i, n in enumerate(NAMES)}
PARENT = [I[UP[n]] if n in UP else -1 for n in NAMES]
SRC = pathlib.Path(os.environ.get('KIMODO_DIR', pathlib.Path.home() / '.cache/prem-thambena/tools/kimodo')) / 'src/kimodo/assets/skeletons/somaskel30/joints.p'
# Default neutral rest joint coordinates for SOMASkeleton30 (NVIDIA Kimodo, Apache-2.0), used when KIMODO_DIR is not installed locally.
_DEFAULT_REST = np.array([
    (0, 0, 0),
    (-0.00013727, 0.05003762561, -0.0005372666896),
    (-0.0001372718657, 0.1212906395, -0.0008355152355),
    (-0.0001372776176, 0.1967912701, -0.008995225156),
    (-0.001954042787, 0.4599042226, -0.01452870807),
    (-0.001954071297, 0.536998189, 0.008497146545),
    (-0.001954117272, 0.5982873485, 0.02803423267),
    (-0.001927748482, 0.603043271, 0.05898363883),
    (0.0301096906, 0.6520893997, 0.1039030634),
    (-0.034178519, 0.6519060385, 0.1036165686),
    (0.01607923993, 0.4291629107, 0.0421389072),
    (0.1652776971, 0.4291629327, -0.01288435036),
    (0.452670775, 0.4291629352, -0.01291022914),
    (0.723610587, 0.4291629281, -0.01288413941),
    (0.8462968538, 0.3969611708, 0.03544654816),
    (0.9137301824, 0.4260341442, -0.01322370978),
    (-0.01393846002, 0.4285943556, 0.04314635342),
    (-0.1643104221, 0.428594473, -0.01230969028),
    (-0.4516768153, 0.4285944917, -0.01233566122),
    (-0.7230130129, 0.4285944906, -0.01230953428),
    (-0.8456554961, 0.3964799458, 0.03573085615),
    (-0.9130189577, 0.4255283351, -0.01262526858),
    (0.10043214, -0.08434526713, 0.0259565473),
    (0.10043213, -0.5165628043, 0.01792741926),
    (0.10043214, -0.9381137634, -0.0168878105),
    (0.10043214, -0.9887084839, 0.1154274833),
    (-0.10047278, -0.08295259955, 0.0262031695),
    (-0.10047277, -0.5165746585, 0.01814761122),
    (-0.10047275, -0.9377486018, -0.01663636725),
    (-0.1004727534, -0.988544695, 0.1162055883)
], dtype=np.float64)
if SRC.is_file():
    with zipfile.ZipFile(SRC) as z: REST = np.frombuffer(z.read('joints/data/0'), '<f8').reshape(-1, 3).copy()
else:
    REST = _DEFAULT_REST.copy()
OFF = np.array([REST[i] - (REST[p] if p >= 0 else 0) for i, p in enumerate(PARENT)])
SOLE = .989 + .024        # hips above the ground when she stands straight, sole thickness included

def rx(d): a = np.radians(d); c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def ry(d): a = np.radians(d); c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def rz(d): a = np.radians(d); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def unit(v): v = np.asarray(v, float); return v / max(np.linalg.norm(v), 1e-9)
def frame(x, y):          # rotation whose x axis is x and whose y axis is as near to y as possible
    x = unit(x); y = np.asarray(y, float); y = unit(y - x * (x @ y)); return np.stack([x, y, np.cross(x, y)], 1)
def bend(forward=0, side=0, twist=0): return ry(twist) @ rz(-side) @ rx(forward)   # side > 0 leans to her left

@dataclass(frozen=True)
class Hand:               # at: wrist, from the middle of the chest, in the chest's own directions
    at: tuple; palm: tuple = (0, -1, 0); tips: tuple = (0, 0, 1); elbow: tuple = (0, -1, -.35)
    fingers: str = 'soft'                 # soft, flat, cup, point, closed or flower (wear.py bends them)
    on: str = ''                          # what the palm lies on: chest, hip or ear. Her own body decides how far that is
    lift: float = 0                       # metres above it, when the other hand is underneath
@dataclass(frozen=True)
class Foot:               # at: ankle joint on the ground plane (x, height of the sole, z); toe: degrees turned out; heel: degrees the heel is lifted
    at: tuple; toe: float = 12; heel: float = 0; knee: tuple = None
@dataclass(frozen=True)
class Pose:
    hips: tuple = (0, -.04, 0)            # x, height difference to standing straight, z
    turn: float = 0                       # where the body faces, degrees to her left
    tilt: tuple = (0, 0)                  # hips: forward, side
    chest: tuple = (0, 0, 0)              # forward, side, twist against the hips
    head: tuple = (0, 0, 0)               # nod, side, turn against the chest
    lh: Hand = Hand((.30, -.36, .06), (-1, 0, .1), (0, -1, .1), (.4, 0, -1))
    rh: Hand = Hand((-.30, -.36, .06), (1, 0, .1), (0, -1, .1), (-.4, 0, -1))
    lf: Foot = Foot((.11, 0, 0)); rf: Foot = Foot((-.11, 0, 0))
    but = replace

def flip(p):              # the same pose, left and right swapped
    m = lambda v: None if v is None else (-v[0], v[1], v[2])
    h = lambda q: replace(q, at=m(q.at), palm=m(q.palm), tips=m(q.tips), elbow=m(q.elbow)); f = lambda q: Foot(m(q.at), q.toe, q.heel, m(q.knee))
    return Pose(m(p.hips), -p.turn, (p.tilt[0], -p.tilt[1]), (p.chest[0], -p.chest[1], -p.chest[2]), (p.head[0], -p.head[1], -p.head[2]), h(p.rh), h(p.lh), f(p.rf), f(p.lf))

def two_bones(a, target, l1, l2, pole):   # shoulder/hip a, reach the target, middle joint towards the pole
    d = target - a; n = np.linalg.norm(d); reach = min(n, (l1 + l2) * .9985); u = d / max(n, 1e-9)
    c = np.clip((l1 ** 2 + reach ** 2 - l2 ** 2) / (2 * l1 * reach), -1, 1); q = unit(pole - u * (u @ pole))
    mid = a + u * l1 * c + q * l1 * np.sqrt(1 - c * c); return mid, a + u * reach

def solve(p: Pose, at=(0, 0)):
    """-> global rotations (30,3,3), global positions (30,3)"""
    R = np.tile(np.eye(3), (30, 1, 1)); P = np.zeros((30, 3))
    B = ry(p.turn); R[0] = B @ bend(p.tilt[0], p.tilt[1]); P[0] = np.array([at[0], 0, at[1]]) + B @ np.array([p.hips[0], 0, p.hips[2]]) + [0, SOLE + p.hips[1], 0]
    third = [c / 3 for c in p.chest]; Q = R[0]
    for n in ('Spine1', 'Spine2', 'Chest'): Q = Q @ bend(*third); R[I[n]] = Q
    half = [c / 3 for c in p.head]
    for n in ('Neck1', 'Neck2', 'Head'): Q = Q @ bend(*half); R[I[n]] = Q
    for n in ('Jaw', 'LeftEye', 'RightEye'): R[I[n]] = Q
    def place(n): j = I[n]; P[j] = P[PARENT[j]] + R[PARENT[j]] @ OFF[j]
    for n in NAMES[1:11] + ['RightShoulder']: place(n)
    C = R[I['Chest']]; mid = P[I['Chest']] + C @ np.array([0, .20, .02])
    for s, sg, h in (('Left', 1, p.lh), ('Right', -1, p.rh)):
        goal = mid + C @ np.array(h.at); sh = I[s + 'Shoulder']
        up = (np.linalg.inv(C) @ (goal - P[sh])); lift = np.clip(np.degrees(np.arctan2(up[1], np.hypot(up[0], up[2]) + .15)), -10, 70) * .33; fwd = np.clip(up[2], -.2, .5) * 26
        R[sh] = C @ rz(sg * lift) @ ry(-sg * fwd); place(s + 'Arm'); a = P[I[s + 'Arm']]
        l1, l2 = abs(OFF[I[s + 'ForeArm']][0]), abs(OFF[I[s + 'Hand']][0]); el, wr = two_bones(a, goal, l1, l2, C @ unit(h.elbow))
        u, f = unit(el - a), unit(wr - el); fold = f - u * (u @ f)
        if np.linalg.norm(fold) < .03: fold = np.cross(u * sg, C @ [0, 1, 0])       # straight arm: any sensible hinge
        z = unit(fold); R[I[s + 'Arm']] = np.stack([sg * u, np.cross(z, sg * u), z], 1)
        t = C @ unit(h.tips); n = C @ unit(h.palm); H = frame(sg * t, -n)
        z2 = unit(z - f * (f @ z)) if abs(f @ z) < .98 else unit(-u + f * (u @ f)); F0 = np.stack([sg * f, np.cross(z2, sg * f), z2], 1); y = H[:, 1] - f * (f @ H[:, 1])
        R[I[s + 'ForeArm']] = frame(sg * f, unit(F0[:, 1] + unit(y))) if np.linalg.norm(y) > .1 and np.linalg.norm(F0[:, 1] + unit(y)) > .2 else F0
        for n_ in ('Hand', 'HandThumbEnd', 'HandMiddleEnd'): R[I[s + n_]] = H
        for n_ in ('ForeArm', 'Hand', 'HandThumbEnd', 'HandMiddleEnd'): place(s + n_)
    for s, sg, q in (('Left', 1, p.lf), ('Right', -1, p.rf)):
        F = B @ ry(sg * q.toe) @ rx(q.heel); toe = OFF[I[s + 'ToeBase']]; place(s + 'Leg'); a = P[I[s + 'Leg']]
        flat = np.array([at[0], 0, at[1]]) + B @ np.array([q.at[0], 0, q.at[2]]) + [0, q.at[1] + .024, 0]       # under the ankle
        ball = flat + B @ ry(sg * q.toe) @ np.array([0, 0, toe[2]]); ankle = ball - F @ toe                       # the heel lifts around the ball of the foot
        pole = B @ unit(q.knee if q.knee else ry(sg * q.toe * .8) @ np.array([0, 0, 1])); l1, l2 = np.linalg.norm(OFF[I[s + 'Shin']]), np.linalg.norm(OFF[I[s + 'Foot']])
        kn, an = two_bones(a, ankle, l1, l2, pole); t, h = unit(kn - a), unit(an - kn)
        line = unit(ankle - a); side = unit(np.cross(line, pole - line * (line @ pole)))                            # the knee's hinge: thigh and shin turn around it, also when the knee is above the hip
        def leg(d, rest): y0 = unit(rest); x = unit(side - d * (d @ side)); W = np.stack([x, d, np.cross(x, d)], 1); z0 = unit(np.array([0, 0, 1]) - y0 * y0[2]); W0 = np.stack([np.cross(y0, z0), y0, z0], 1); return W @ W0.T
        R[I[s + 'Leg']] = leg(t, OFF[I[s + 'Shin']]); R[I[s + 'Shin']] = leg(h, OFF[I[s + 'Foot']]); R[I[s + 'Foot']] = F; R[I[s + 'ToeBase']] = B @ ry(sg * q.toe) @ rx(min(q.heel, 0) if q.at[1] < .02 else q.heel)
        for n_ in ('Shin', 'Foot', 'ToeBase'): place(s + n_)
    return R, P

def mark(b):
    """of plain bytes (her steps): changes with any of them. Of her body's file: changes with her shape, bones or weights, so that a dance made for another body is noticed. Her colours don't count: no dance hangs on them"""
    if b[:4] != b'glTF': return hashlib.sha256(b).hexdigest()[:12]
    n = struct.unpack('<I', b[12:16])[0]; g = json.loads(b[20:20 + n]); h = hashlib.sha256(json.dumps([g['nodes'], g['skins']], sort_keys=True).encode())
    def add(i): a = g['accessors'][i]; v = g['bufferViews'][a['bufferView']]; o = 28 + n + v.get('byteOffset', 0); h.update(json.dumps([a, v['byteLength'], v.get('byteStride')], sort_keys=True).encode()); h.update(b[o:o + v['byteLength']])
    for s in g['skins']: add(s['inverseBindMatrices'])
    for q in (q for m in g['meshes'] for q in m['primitives']): [add(i) for i in (*(q['attributes'][k] for k in ('POSITION', 'JOINTS_0', 'WEIGHTS_0') if k in q['attributes']), q['indices'], *(t['POSITION'] for t in q.get('targets', [])))]
    return h.hexdigest()[:12]


def rounded(v):
    """the same thing with every number to 5 digits: Blender's Python and ours differ in the last ones"""
    if isinstance(v, (bool, str, bytes, type(None))): return v
    if isinstance(v, (float, np.floating)): return round(float(v), 5) + 0.
    if isinstance(v, (int, np.integer)): return int(v)
    if isinstance(v, np.ndarray): return rounded(v.tolist())
    if isinstance(v, dict): return {k: rounded(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)): return type(v)(*map(rounded, v)) if hasattr(v, '_fields') else type(v)(map(rounded, v))
    if dataclasses.is_dataclass(v): return (type(v).__name__, *((f.name, rounded(getattr(v, f.name))) for f in dataclasses.fields(v)))
    return v


def steps(C, who):
    """a mark for everything a choreography says about how she moves. Every file made from it carries the mark, so that an old one is noticed"""
    return mark(repr(rounded((C.WHO[who], C.PASSES[who], C.PIECES, C.LEAD, C.LAST, C.FPS, C.BEAT, getattr(C, 'GROOVE', 0), getattr(C, 'SNAP', 0)))).encode())


def local(R): return np.array([R[i] if p < 0 else R[p].T @ R[i] for i, p in enumerate(PARENT)])
def axis_angle(R):
    out = []
    for m in R:
        a = np.arccos(np.clip((np.trace(m) - 1) / 2, -1, 1)); v = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
        if a < 1e-6: out.append(np.zeros(3)); continue
        if np.pi - a < 1e-3: w, e = np.linalg.eigh((m + m.T) / 2); v = e[:, 2]; out.append(v * a); continue
        out.append(v / (2 * np.sin(a)) * a)
    return np.array(out)
def keys(poses):          # [(picture, Pose, (x, z))] -> the dance tool's file
    fr, rot, root = [], [], []
    for f, p, at in poses: R, P = solve(p, at); fr.append(int(f)); rot.append(axis_angle(local(R)).tolist()); root.append(P[0].tolist())
    return [dict(type='fullbody', frame_indices=fr, local_joints_rot=rot, root_positions=root, smooth_root_2d=[[r[0], r[2]] for r in root])]
