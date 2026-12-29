"""Quick grey pictures of the test figure, for checking poses. Not part of the film.
blender -b --factory-startup -P grey.py -- VERTS.npz OUT_PREFIX WIDTH HEIGHT   writes OUT_PREFIX_0_0000.jpg (front) and _1_ (side)"""
import bpy, sys
import numpy as np
from mathutils import Vector
src, out, width, height = sys.argv[sys.argv.index('--') + 1:]; D = np.load(src); V = D['verts']; V = np.stack([V[..., 0], -V[..., 2], V[..., 1]], -1).astype(np.float32); faces = D['faces']
bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene
def shape(name, points, polys, colour): m = bpy.data.meshes.new(name); m.from_pydata(points, [], polys); o = bpy.data.objects.new(name, m); o.color = colour; S.collection.objects.link(o); return m
me = shape('figure', V[0].tolist(), faces.tolist(), (.92, .72, .55, 1)); me.polygons.foreach_set('use_smooth', [True] * len(faces)); g = 1.2; shape('floor', [(-g, -g, 0), (g, -g, 0), (g, g, 0), (-g, g, 0)], [(0, 1, 2, 3)], (.32, .34, .38, 1))
r = S.render; r.engine = 'BLENDER_WORKBENCH'; r.resolution_x, r.resolution_y = int(width), int(height); r.image_settings.file_format = 'JPEG'; r.image_settings.quality = 90; x = S.display.shading; x.color_type = 'OBJECT'; x.light = 'STUDIO'; x.show_cavity = True; x.show_shadows = True; S.display.render_aa = '5'
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); S.collection.objects.link(cam); S.camera = cam; cam.data.lens = 48
for s, at in enumerate(((0, -3.7, 1.15), (3.6, -.9, 1.15))):
    cam.location = at; cam.rotation_euler = (Vector((0, 0, .98)) - Vector(at)).to_track_quat('-Z', 'Y').to_euler()
    for f in range(len(V)): me.attributes['position'].data.foreach_set('vector', V[f].ravel()); me.update(); r.filepath = f'{out}_{s}_{f:04d}.jpg'; bpy.ops.render.render(write_still=True)
