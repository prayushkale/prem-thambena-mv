"""Opens a packed Tripo body with Blender and writes it down as plain numbers.  blender -b --factory-startup -P unpack.py -- IN.glb OUT.npz"""
import sys
import bpy
import numpy as np
source, out = sys.argv[sys.argv.index('--') + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=source)
rig = next(o for o in bpy.data.objects if o.type == 'ARMATURE'); bones = list(rig.data.bones); names = [b.name for b in bones]; Y = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1.]])      # Blender's Z up -> Y up
P, F, J, W, n0 = [], [], [], [], 0
for o in bpy.data.objects:
    if o.type != 'MESH' or o.find_armature() is not rig: continue
    me = o.data; n = len(me.vertices); p = np.empty(n * 3, 'f4'); me.vertices.foreach_get('co', p); M = Y @ np.array(o.matrix_world); P.append(p.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])
    me.calc_loop_triangles(); t = np.empty(len(me.loop_triangles) * 3, 'i4'); me.loop_triangles.foreach_get('vertices', t); F.append(t.reshape(-1, 3) + n0); n0 += n; group = [names.index(g.name) for g in o.vertex_groups]; j, w = np.zeros((n, 4), int), np.zeros((n, 4))
    for i, v in enumerate(me.vertices):
        for k, g in enumerate(sorted(v.groups, key=lambda g: -g.weight)[:4]): j[i, k] = group[g.group]; w[i, k] = g.weight
    J.append(j); W.append(w)
np.savez(out, names=np.array(names), parents=np.array([names.index(b.parent.name) if b.parent else -1 for b in bones]), rest=np.array([Y @ np.array(rig.matrix_world @ b.matrix_local) for b in bones]), points=np.concatenate(P), faces=np.concatenate(F), joints=np.concatenate(J), weights=np.concatenate(W))
