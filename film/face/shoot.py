"""The camera for maps.py: flat pictures of a face from the front, colours only and shape only.   blender -b --factory-startup -P shoot.py -- JOB.json"""
import json, pathlib, sys
import bpy
import numpy as np
from mathutils import Matrix, Vector
job = json.loads(pathlib.Path(sys.argv[sys.argv.index('--') + 1]).read_text()); F, scale, shift = np.array(job['frame']['turn']), job['frame']['scale'], np.array(job['frame']['shift'])
bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; bpy.ops.import_scene.gltf(filepath=job['source']); o = next(o for o in bpy.data.objects if o.type == 'MESH' and o.find_armature()); m = o.data.materials[0]; n, l = m.node_tree.nodes, m.node_tree.links
out = next(x for x in n if x.type == 'OUTPUT_MATERIAL'); base = next(x for x in n if x.type == 'BSDF_PRINCIPLED').inputs['Base Color'].links[0].from_socket; paint = n.new('ShaderNodeEmission'); l.new(base, paint.inputs[0]); clay = n.new('ShaderNodeBsdfDiffuse'); clay.inputs[0].default_value = (.7, .7, .7, 1)
at = lambda p: Vector(((np.array(p) - shift) / scale) @ F)          # face units -> the file's places
def aim(o, frm, to): z = (frm - to).normalized(); up = Vector(F[2]); x = up.cross(z).normalized(); o.matrix_world = Matrix.Translation(frm) @ Matrix((x, z.cross(x), z)).transposed().to_4x4()
c = bpy.data.objects.new('c', bpy.data.cameras.new('c')); S.collection.objects.link(c); S.camera = c; c.data.type = 'ORTHO'; c.data.clip_start = .001; c.data.clip_end = 100
for p, e in (((300, 250, 1150), 1.1), ((400, -200, 950), .35)): d = bpy.data.lights.new('l', 'AREA'); d.energy = e * (1000 / scale) ** 2; d.size = 120 / scale; q = bpy.data.objects.new('l', d); S.collection.objects.link(q); aim(q, at(p), at((50, 0, 870)))
p = bpy.context.preferences.addons['cycles'].preferences; p.compute_device_type = 'OPTIX'; p.get_devices()
for d in p.devices: d.use = d.type == 'OPTIX'
S.render.engine = 'CYCLES'; S.cycles.device = 'GPU'; S.cycles.samples = 32; S.cycles.use_denoising = False; S.render.resolution_x = S.render.resolution_y = 1000; S.view_settings.view_transform = 'Standard'
for name, (y, z, w, _) in job['windows'].items():
    aim(c, at((500, y, z)), at((0, y, z))); c.data.ortho_scale = w / scale
    for kind, sh in (('paint', paint), ('clay', clay)): l.new(sh.outputs[0], out.inputs['Surface']); S.render.filepath = str(pathlib.Path(job['out']) / f'{name}_{kind}.png'); bpy.ops.render.render(write_still=True)
print('T done')
