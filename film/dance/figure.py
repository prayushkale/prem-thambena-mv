"""The plain test figure that comes with the dance tool (18,056 points, 77 joints), put onto a dance."""
import os, pathlib, re, sys, zipfile
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pose import NAMES as N30
A = pathlib.Path(os.environ.get('KIMODO_DIR', pathlib.Path.home() / '.cache/prem-thambena/tools/kimodo')) / 'src/kimodo/assets/skeletons/somaskel77'
SK = np.load(A / 'skin_standard.npz'); NAMES = [str(n) for n in SK['rig_joint_names']]; J = {n: i for i, n in enumerate(NAMES)}; FACES = SK['faces']; WEIGHT, BONE = SK['lbs_weights'].astype(float), SK['lbs_indices']
_src = (A.parents[2] / 'skeleton/definitions.py').read_text(); _src = _src[_src.index('class SOMASkeleton77'):_src.index('class SOMASkeleton30')]
_up = {a: b for a, b in re.findall(r'\("(\w+)",\s*(?:"(\w+)"|None)\)', _src[_src.index('bone_order_names_with_parents'):])}
PARENT = [J[_up[n]] if _up.get(n) else -1 for n in NAMES]
with zipfile.ZipFile(A / 'joints.p') as z: AT = np.frombuffer(z.read('joints/data/0'), '<f8').reshape(-1, 3)
HAND = np.load(A / 'relaxed_hands_rest_pose.npy').reshape(77, 3, 3); INV = np.linalg.inv(SK['bind_rig_transform'].astype(float)); BIND = SK['bind_rig_transform'][:, :3, 3].astype(float)


def to77(local30, root):
    """local turns (F, 30, 3, 3) and the hips' place -> global turns and places of the 77 joints"""
    F = len(local30); L = np.tile(HAND, (F, 1, 1, 1))
    for i, n in enumerate(N30): L[:, J[n]] = local30[:, i]
    R = np.zeros_like(L); P = np.zeros((F, 77, 3))
    for j, p in enumerate(PARENT):
        if p < 0: R[:, j] = L[:, j]; P[:, j] = root
        else: R[:, j] = R[:, p] @ L[:, j]; P[:, j] = P[:, p] + (R[:, p] @ (AT[j] - AT[p]))
    return R, P


def skin(R, P, points=None):
    """the figure's points (F, V, 3) for every picture"""
    T = np.zeros((*R.shape[:2], 4, 4)); T[..., :3, :3] = R; T[..., :3, 3] = P; T[..., 3, 3] = 1; M = (T @ INV)[..., :3, :]
    v = SK['bind_vertices'] if points is None else points; v = np.c_[v, np.ones(len(v))]; out = np.zeros((len(R), len(v), 3), np.float32)
    for f in range(len(R)): out[f] = np.einsum('vij,vj->vi', (M[f][BONE] * WEIGHT[..., None, None]).sum(1), v)
    return out
