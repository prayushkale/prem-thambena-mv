"""One woman alone before a plain wall, in soft light, for judging her face and what hangs on her. She stands as in her file; every picture has its own face.
blender -b --factory-startup -t 3 -P portrait.py -- WHO OUT_FOLDER SIZE SAMPLES VIEWS FACES [wears=a,b]
VIEWS: front,left34,side,... ; FACES: names below, or all. Writes OUT_FOLDER/WHO_VIEW_FACE.png
VIEWS turn: she turns once round on a record of her own, one picture for each of motion=FILE (from stand.py); part=0/2 films every second one"""
import math, pathlib, sys
import bpy
import numpy as np
from mathutils import Vector
FILM = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import arm, body as bodies, room, woman
FACES = dict(rest={}, smile=dict(smile=1), blink=dict(blinkL=1, blinkR=1), half=dict(blinkL=.5, blinkR=.5), left=dict(yaw=25), right=dict(yaw=-25), up=dict(pitch=13), down=dict(pitch=-19), squint=dict(squintL=1, squintR=1), brows=dict(browL=1, browR=1), aa=dict(aa=1), oh=dict(oh=1), ee=dict(ee=1), sing=dict(aa=.6, smile=.5), laugh=dict(smile=1, aa=.6), wink=dict(blinkL=1, smile=.8, squintR=.3, browR=.4), glance=dict(yaw=24, smile=.3))
VIEWS = dict(front=(0, 2, .24), left34=(38, 2, .24), right34=(-38, 2, .24), side=(90, 0, .24), sideR=(-90, 0, .24), back=(180, 0, .30), eyes=(0, 0, .11), mouth=(0, -4, .10), mouth34=(35, -4, .10), low=(0, -22, .24), body=(0, 3, 1.15), body34=(35, 3, 1.15), bodyback=(180, 3, 1.15), bodyside=(90, 3, 1.15), legs=(0, 3, .42, .16), legs34=(35, 3, .42, .16), legsback=(180, 3, .42, .16), legsin=(-60, 3, .42, .16))          # degrees to her left, degrees up, height of the picture on a person of 1 m
KEYS = ('yaw', 'pitch', 'blinkL', 'blinkR', 'squintL', 'squintR', 'browL', 'browR', 'smile', 'aa', 'oh', 'ee')


def alive(F):
    """a friendly face that blinks twice while she turns"""
    face = {k: np.zeros(F) for k in KEYS}; f = np.arange(F); face['smile'] += .55; face['browL'] += .25; face['browR'] += .25
    for at in (.06, .93): b = np.clip(1.25 - np.abs(f - at * F) / 2.6, 0, 1); face['blinkL'] = np.maximum(face['blinkL'], b); face['blinkR'] = np.maximum(face['blinkR'], b)
    return face


def main(who, out, size, samples, views, faces, *rest):
    opt = dict(a.split('=', 1) for a in rest); views = views.split(','); faces = list(FACES) if faces == 'all' else faces.split(','); size = int(size); bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; S.render.fps = 24; room.quality(size, size, int(samples)); S.view_settings.exposure = 0
    path = pathlib.Path(opt.get('file', room.MODELS / f'{who}.glb')); b = bodies.load(path); F = len(faces); B = len(b.names); m = dict(names=np.array(b.names), first=1, turns=np.tile(np.eye(3), (F, B, 1, 1)), R=np.tile(b.rest_R, (F, 1, 1, 1)), P=np.tile(b.rest_P, (F, 1, 1)), root=np.tile(b.rest_P[b.names.index('Hips')], (F, 1)))
    if 'motion' in opt: m = dict(np.load(opt['motion'])); F = len(m['P']); faces = ['turn'] * F
    hub = bpy.data.objects.new('hub', None); S.collection.objects.link(hub); face = {k: np.array([FACES[f].get(k, 0.) for f in faces]) for k in KEYS} if 'motion' not in opt else alive(F); w = woman.Woman(who, path, b, m, hub, face, 1, [x for x in opt.get('wears', '').split(',') if x], (1, F))
    P = lambda n: woman.UP @ b.rest_P[b.names.index(n)] * arm.SMALL + [arm.spot(who), 0, 0]; eye = (P('eyeL') + P('eyeR')) / 2; tall = 1.735 * arm.SMALL; aim0 = Vector(eye) - Vector((0, 0, .008 * tall)); mid = Vector((arm.spot(who), 0, tall * .5))
    W = bpy.data.worlds.new('w'); S.world = W; W.use_nodes = True; W.node_tree.nodes['Background'].inputs[0].default_value = (.30, .27, .25, 1); W.node_tree.nodes['Background'].inputs[1].default_value = .5; cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); S.collection.objects.link(cam); S.camera = cam; cam.data.clip_start = .001
    lamps = [(room.lamp('AREA', (0, 0, 0), p * tall ** 2, c, s * tall), a, h) for p, c, s, a, h in ((14, (1, .88, .74), .5, -38, .55), (4, (.80, .88, 1), .9, 60, .15), (12, (1, .80, .55), .25, 155, .7))]; out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True); S.render.image_settings.file_format = 'PNG'
    if views == ['turn']:
        room.put('turntable', -Vector(arm.MIDDLE - [0, 0, arm.LIFT]) * .55 + Vector((arm.spot(who), 0, 0)), 0, .55); [setattr(o, 'hide_render', o.name.split('.')[0] not in ('record', 'platter')) for o in bpy.data.collections['turntable'].objects]
        n, l = W.node_tree.nodes, W.node_tree.links; seen = n.new('ShaderNodeBackground'); seen.inputs[0].default_value = (.022, .085, .078, 1); S.view_settings.exposure = .75; n['Background'].inputs[1].default_value = .8; mx = n.new('ShaderNodeMixShader'); lp = n.new('ShaderNodeLightPath'); l.new(lp.outputs['Is Camera Ray'], mx.inputs[0]); l.new(n['Background'].outputs[0], mx.inputs[1]); l.new(seen.outputs[0], mx.inputs[2]); l.new(mx.outputs[0], n['World Output'].inputs['Surface']); i, k = map(int, opt.get('part', '0/1').split('/')); aim = Vector((arm.spot(who), 0, tall * .49)); cam.data.sensor_fit = 'VERTICAL'; D = tall * 3.4; cam.data.angle = 2 * math.atan(1.18 * tall / 2 / D); S.render.resolution_x, S.render.resolution_y = size * 8 // 9, size
        for f in range(int(opt.get('from', 0)), F, int(opt.get('step', 1)))[i::k]:
            g = out / f'{who}_turn_{f:04d}.png'; t = 2 * math.pi * f / F; d = Vector((math.sin(t) * .985, -math.cos(t) * .985, .17))
            if g.exists(): continue
            cam.location = aim + d * D; cam.rotation_euler = (aim - cam.location).to_track_quat('-Z', 'Y').to_euler()
            for o, la, h in lamps: q = t + math.radians(la); o.location = aim + Vector((math.sin(q), -math.cos(q), h + .25)) * tall * 1.5; o.rotation_euler = (aim - o.location).to_track_quat('-Z', 'Y').to_euler()
            S.frame_set(1 + f); S.render.filepath = str(g); bpy.ops.render.render(write_still=True)
        views = []
    for v in views:
        a, up, high, *at = VIEWS[v]; body = high > .4; aim = Vector((arm.spot(who), 0, tall * at[0])) if at else mid if body else aim0; t, u = math.radians(a), math.radians(up); d = Vector((math.sin(t) * math.cos(u), -math.cos(t) * math.cos(u), math.sin(u))); D = tall * (3.2 if body else 1.0); cam.location = aim + d * D; cam.rotation_euler = (aim - cam.location).to_track_quat('-Z', 'Y').to_euler(); cam.data.sensor_fit = 'VERTICAL'; cam.data.angle = 2 * math.atan(high * tall / 2 / D); S.render.resolution_x, S.render.resolution_y = (size * 2 // 3 if body else size), size
        for l, la, h in lamps: q = t * (.5 if not body and abs(a) < 100 else 1) + math.radians(la); l.location = aim + Vector((math.sin(q), -math.cos(q), h)) * tall * 1.1; l.rotation_euler = (aim - l.location).to_track_quat('-Z', 'Y').to_euler()
        for i, f in enumerate(faces): S.frame_set(1 + i); S.render.filepath = str(out / f'{who}_{v}_{f}.png'); bpy.ops.render.render(write_still=True)
    print('T', who, 'off by', round(w.off(1), 4), 'mm')


if __name__ == '__main__': main(*sys.argv[sys.argv.index('--') + 1:])
