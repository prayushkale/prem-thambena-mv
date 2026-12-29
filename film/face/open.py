"""Opens her packed Tripo file and writes it down for face.py.   blender -b --factory-startup -P open.py -- WHO.glb FOLDER
-> body.npz (points, triangles, texture places, normals, weights, bone names, and 'turn': the file's directions -> out of the face, her left, up),
color.pic, orm.pic, normalgl.pic (her pictures, byte for byte as they are in the file) and original.txt (where the file is)."""
import pathlib, sys
import bpy
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import body
source, folder = (pathlib.Path(a).resolve() for a in sys.argv[sys.argv.index('--') + 1:]); folder.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=str(source))
skins = [o for o in bpy.data.objects if o.type == 'MESH' and o.find_armature()]
if len(skins) != 1 or len(skins[0].data.materials) != 1: print('T her skin must be one piece with one material, this file has', [(o.name, len(o.data.materials)) for o in skins]); sys.exit(2)
o = skins[0]; me = o.data; n = len(me.vertices); M = np.array(o.matrix_world); P = np.empty(n * 3, 'f4'); me.vertices.foreach_get('co', P); P = (P.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]).astype('f4')
me.calc_loop_triangles(); k = len(me.loop_triangles); T, L = np.empty(k * 3, 'i4'), np.empty(k * 3, 'i4'); me.loop_triangles.foreach_get('vertices', T); me.loop_triangles.foreach_get('loops', L)
uv = np.empty(len(me.loops) * 2, 'f4'); me.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2); V = np.zeros((n, 2), 'f4'); V[T] = uv[L]                      # one place in the picture per point: the file is already split at the seams
if np.abs(V[T] - uv[L]).max() > 1e-4: print('T a point of her skin has two places in the picture'); sys.exit(2)
N = np.empty(len(me.loops) * 3, 'f4'); me.corner_normals.foreach_get('vector', N); N = N.reshape(-1, 3); VN = np.zeros((n, 3), 'f4'); VN[T] = N[L]; VN = VN @ np.linalg.inv(M[:3, :3]); VN /= np.linalg.norm(VN, axis=1, keepdims=True) + 1e-12
J, W = np.zeros((n, 4), 'u1'), np.zeros((n, 4), 'f4')
for i, v in enumerate(me.vertices):
    for q, g in enumerate(sorted(v.groups, key=lambda g: -g.weight)[:4]): J[i, q] = g.group; W[i, q] = g.weight
turn = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]]) @ body.load(source).turn @ np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.]])
rig = o.find_armature(); at = {b.name.split(':')[-1]: np.array(rig.matrix_world @ b.head_local) for b in rig.data.bones}
np.savez(folder / 'body.npz', P=P, T=T.reshape(-1, 3), V=V, N=VN, J=J, W=W, names=np.array([g.name for g in o.vertex_groups]), turn=turn, head=np.array([at['Head'], at['HeadTop_End']]) if 'HeadTop_End' in at else np.array([at['Head']] * 2))
b = next(x for x in me.materials[0].node_tree.nodes if x.type == 'BSDF_PRINCIPLED')
def picture(socket):
    todo = [l.from_node for l in b.inputs[socket].links]
    while todo:
        x = todo.pop()
        if x.type == 'TEX_IMAGE': return x.image
        todo += [l.from_node for i in x.inputs for l in i.links]
for name, socket in (('color', 'Base Color'), ('orm', 'Roughness'), ('normalgl', 'Normal')):
    i = picture(socket)
    if not i: print(f'T her material has no picture for {socket}'); sys.exit(2)
    (folder / f'{name}.pic').write_bytes(i.packed_file.data); print('T', name, tuple(i.size))
(folder / 'original.txt').write_text(str(source)); print('T done', n, 'points')
