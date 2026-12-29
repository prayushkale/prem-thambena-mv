"""Films a dance on painted test figures in the real room, so that it can be judged before the two women exist.
blender -b --factory-startup -P sample_film.py -- MODULE WIDTH SAMPLES FIRST LAST [PART PARTS | n1,n2,...]
Writes media/dance/film/MODULE/FINGERPRINT/00001.jpg ... (film numbers), skips what is already there. The test figures are the only thing Blender puts together itself."""
import math, pathlib, sys, time
import bpy
import numpy as np
from mathutils import Matrix, Vector
HERE = pathlib.Path(__file__).resolve().parent; FILM = HERE.parent; sys.path[:0] = [str(FILM)]
import camera, room, shots
name, width, samples, first, last, *part = sys.argv[sys.argv.index('--') + 1:]; first, last = int(first), int(last); t0 = time.time()
SRC = FILM.parent / 'media/dance/film' / name; D = np.load(SRC / 'figures.npz'); start = int(D['first'])
files = [SRC / 'figures.npz', SRC / 'aboli.pc2', SRC / 'mogra.pc2', FILM / 'room.py', FILM / 'camera.py', FILM / 'film.json', FILM / 'arm.py', FILM / 'song.py', HERE / 'sample_film.py', room.MODELS / 'label.png', *room.MODELS.glob('*.glb')]
OUT = SRC / shots.fingerprint(files, width, samples); OUT.mkdir(exist_ok=True)
if part and ',' in part[0]: todo = [int(n) for n in part[0].split(',') if n]
else: todo = list(range(first, last + 1))[int(part[0])::int(part[1])] if part else list(range(first, last + 1))
todo = [n for n in todo if not (OUT / f'{n:05d}.jpg').exists()]
if not todo: print('T nothing to film', OUT); sys.exit()
try: hub = room.open_room(int(width), int(width) * 9 // 16, int(samples))
except room.NoCard as e: print('T', e); sys.exit(3)
S = bpy.context.scene


# ---- paint: where a colour goes is worked out from the place on the resting body ----
def paint(name, saree, border, blouse, lip=(.42, .035, .03)):
    m = bpy.data.materials.new(name); m.use_nodes = True; n, l = m.node_tree.nodes, m.node_tree.links; p = next(x for x in n if x.type == 'BSDF_PRINCIPLED')
    def attr(k): x = n.new('ShaderNodeAttribute'); x.attribute_name = k; s = n.new('ShaderNodeSeparateXYZ'); l.new(x.outputs['Vector'], s.inputs[0]); return s.outputs
    def mth(op, a, b=0, c=0):
        x = n.new('ShaderNodeMath'); x.operation = op
        for i, q in enumerate((a, b, c)):
            if isinstance(q, (int, float)): x.inputs[i].default_value = q
            else: l.new(q, x.inputs[i])
        return x.outputs[0]
    gt = lambda a, b: mth('GREATER_THAN', a, b); lt = lambda a, b: mth('LESS_THAN', a, b); both = lambda *q: q[0] if len(q) == 1 else mth('MULTIPLY', q[0], both(*q[1:])); inside = lambda a, lo, hi: both(gt(a, lo), lt(a, hi)); inv = lambda a: mth('SUBTRACT', 1, a)
    R, A = attr('rest'), attr('paint'); x, y, z = R[0], R[1], R[2]; ax = mth('ABSOLUTE', x); arm, head, far = A[0], A[1], A[2]; isarm, ishead = gt(arm, .5), gt(head, .5); body_ = both(inv(isarm), inv(ishead))
    skin, gold, hair = (.42, .205, .115), (.90, .60, .17), (.030, .017, .012); col = None; steps = []
    def lay(mask, c, rough=.5, metal=0.): steps.append((mask, c, rough, metal))
    lay(None, skin, .42); lay(both(body_, inside(y, .125, 1.06)), saree, .55); lay(both(body_, gt(y, 1.06)), blouse, .5)
    d = mth('ADD', mth('MULTIPLY', x, .80), mth('MULTIPLY', mth('SUBTRACT', y, 1.22), -.60)); s_ = mth('ABSOLUTE', mth('ADD', d, .012))                    # the loose end runs from her right hip over her left shoulder
    lay(both(body_, gt(y, 1.04), lt(s_, .092)), saree, .55); lay(both(body_, gt(y, 1.04), inside(s_, .070, .092)), border, .5); lay(both(body_, gt(y, 1.04), inside(s_, .066, .071)), gold, .28, 1.)
    lay(both(body_, inside(y, 1.035, 1.062)), gold, .28, 1.); lay(both(body_, inside(y, .125, .185)), border, .5); lay(both(body_, inside(y, .176, .186)), gold, .28, 1.); lay(both(body_, inside(y, .125, .131)), gold, .28, 1.); lay(both(body_, inside(y, .095, .110)), gold, .25, 1.)
    lay(both(isarm, lt(far, .185)), blouse, .5); lay(both(isarm, inside(far, .170, .187)), gold, .28, 1.); lay(both(isarm, inside(far, .475, .515)), (.015, .23, .08), .12); lay(both(isarm, inside(far, .488, .496)), gold, .25, 1.)
    notear = inv(both(gt(ax, .066), lt(y, 1.670), gt(z, -.048))); lay(both(ishead, lt(z, mth('ADD', mth('MULTIPLY', mth('SUBTRACT', y, 1.60), .93), -.012)), gt(y, 1.545), notear), hair, .34)
    lay(both(ishead, lt(ax, .0032), gt(y, 1.69), gt(z, -.02), lt(z, mth('ADD', mth('MULTIPLY', mth('SUBTRACT', y, 1.60), .93), -.012))), (.20, .10, .06), .5)
    lay(both(ishead, gt(ax, .078), inside(y, 1.590, 1.606), inside(z, -.040, .020)), gold, .2, 1.)
    front = both(ishead, gt(z, .045)); e = lambda cx, cy, rx, ry: lt(mth('ADD', mth('POWER', mth('DIVIDE', mth('SUBTRACT', ax, cx), rx), 2), mth('POWER', mth('DIVIDE', mth('SUBTRACT', y, cy), ry), 2)), 1)
    lay(both(front, e(.034, 1.650, .0175, .0090)), (.03, .016, .012), .35); lay(both(front, e(.034, 1.6485, .0140, .0062)), (.82, .78, .72), .2); lay(both(front, e(.0335, 1.6485, .0064, .0066)), (.035, .014, .008), .1)
    lay(both(front, e(.036, 1.672, .021, .0032)), hair, .5); lay(both(front, e(0, 1.5915, .0215, .0062)), lip, .35); lay(both(front, e(0, 1.675, .0058, .0058)), (.45, .01, .02), .3)
    for mask, c, rough, metal in steps:
        if mask is None: col, ro, me = c, rough, metal; continue
        k = n.new('ShaderNodeMix'); k.data_type = 'RGBA'; l.new(mask, k.inputs['Factor'])
        if isinstance(col, tuple): k.inputs[6].default_value = (*col, 1)
        else: l.new(col, k.inputs[6])
        k.inputs[7].default_value = (*c, 1); col = k.outputs[2]; ro = mth('ADD', mth('MULTIPLY', ro, inv(mask)), mth('MULTIPLY', mask, rough)); me = mth('ADD', mth('MULTIPLY', me, inv(mask)), mth('MULTIPLY', mask, metal))
    l.new(col, p.inputs['Base Color']); l.new(ro, p.inputs['Roughness']); l.new(me, p.inputs['Metallic']); p.inputs['Subsurface Weight'].default_value = .06; p.inputs['Subsurface Scale'].default_value = .001; cloth = both(body_, gt(y, .11)); co = n.new('ShaderNodeAttribute'); co.attribute_name = 'rest'; nm = None
    for scale, detail, stretch, dist in ((1., 3, (34, 5, 34), .0011), (1., 2, (420, 420, 420), .00012)):              # hanging folds, then the weave
        mp = n.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = stretch; l.new(co.outputs['Vector'], mp.inputs['Vector']); z_ = n.new('ShaderNodeTexNoise'); z_.inputs['Scale'].default_value = scale; z_.inputs['Detail'].default_value = detail; l.new(mp.outputs['Vector'], z_.inputs['Vector'])
        bp = n.new('ShaderNodeBump'); l.new(cloth, bp.inputs['Strength']); bp.inputs['Distance'].default_value = dist; l.new(z_.outputs[0], bp.inputs['Height'])
        if nm: l.new(nm, bp.inputs['Normal'])
        nm = bp.outputs['Normal']
    l.new(nm, p.inputs['Normal']); p.inputs['Sheen Weight'].default_value = .25; return m


def keyed(ob, P, R): ob.rotation_mode = 'QUATERNION'; room.keys(ob, first, dict(location=P, rotation_quaternion=room.quaternions(R)))


mats = dict(aboli=paint('aboli', (.86, .215, .060), (.150, .008, .018), (.150, .008, .018)), mogra=paint('mogra', (.80, .70, .50), (.006, .150, .120), (.006, .150, .120)))
for who in ('aboli', 'mogra'):
    root = bpy.data.objects.new(who + '_root', None); root.parent = hub; root.location = (room.arm.spot(who), 0, 0); S.collection.objects.link(root)
    me = bpy.data.meshes.new(who); me.from_pydata(D[who + '_first'].tolist(), [], D['faces'].tolist()); me.polygons.foreach_set('use_smooth', [True] * len(D['faces'])); o = bpy.data.objects.new(who, me); S.collection.objects.link(o); o.parent = root; me.materials.append(mats[who])
    for k in ('rest', 'paint'): me.attributes.new(k, 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', D[k].astype(np.float32).ravel())
    c = o.modifiers.new('dance', 'MESH_CACHE'); c.cache_format = 'PC2'; c.filepath = str(SRC / f'{who}.pc2'); c.frame_start = start; c.interpolation = 'LINEAR'; small = room.arm.SMALL
    if who == 'aboli':
        e = bpy.data.objects.new('bun', None); e.instance_type = 'COLLECTION'; e.instance_collection = room.model('bun'); e.scale = (small,) * 3; S.collection.objects.link(e); e.parent = root; keyed(e, D['bun'], D['bunR'] @ np.array(Matrix.Rotation(math.radians(-90), 3, 'Z')))
    else:
        parts = room.model('lobe').objects; P, R = D['braid'], D['braidR']
        for i in range(P.shape[1]):
            q = i / (P.shape[1] - 1); kind = 'lobe' if q < .9 else 'ring' if q < .93 else 'tassel'
            if q > .97: break
            source = next(p for p in parts if p.name.split('.')[0] == kind); b = bpy.data.objects.new(f'plait{i}', source.data); S.collection.objects.link(b); b.parent = root; k = small * (1.42 - .45 * q); b.scale = (k,) * 3
            v = np.array([v.co for v in source.data.vertices]); mid = (v.max(0) + v.min(0)) / 2 + (np.array([0, 0, .034]) if kind == 'tassel' else 0); lean = np.array(Matrix.Rotation(math.radians((34 if i % 2 else -34) if kind == 'lobe' else 0), 3, 'Y')); off = np.array([(.0080 if i % 2 else -.0080) if kind == 'lobe' else 0, 0, 0])
            turn = R[:, i] @ lean; keyed(b, P[:, i] + (R[:, i] @ (off * k)) - (turn @ (mid * k)), turn)
soft = room.lamp('AREA', (-.10, -.335, .235), .62, (1, .80, .60), .12, (0, 0, .080)); soft.parent = hub; soft.visible_glossy = False        # a soft light that travels with the dancers
cams = camera.place(shots.read(), hub); S.render.image_settings.file_format = 'JPEG'; S.render.image_settings.quality = 95; print(f'T ready {time.time() - t0:.1f}s', OUT, flush=True)
for n in todo:
    S.camera = camera.at(cams, n); room.flicker(n); S.frame_set(n); part_ = OUT / f'part_{n:05d}.jpg'; S.render.filepath = str(part_); t = time.time(); bpy.ops.render.render(write_still=True); part_.rename(OUT / f'{n:05d}.jpg'); print(f'T {n} {time.time() - t:.1f}s', flush=True)
