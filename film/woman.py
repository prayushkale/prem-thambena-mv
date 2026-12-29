"""One of the two women: her body from Tripo on her spot of the record, moved by her dance, with eyes that look and blink, and what hangs on her. Runs inside Blender."""
import pathlib, struct, sys, tempfile
import bpy
import numpy as np
from mathutils import Matrix
FILM = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(FILM), str(FILM / 'face')]
import arm, body as bodies, express, hang, him, moves, room, shots
UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.]])          # Y up -> Z up
BARE = ('Head', 'Neck', 'ForeArm', 'Hand', 'Foot', 'Toe')   # where her skin shows
WHITES = (1, .56)                                          # the brightest white of the eye, before and after


class WrongDance(ValueError): pass


WIDE, LONG = .30, .52                                       # the saree's loose end laid flat, as in swing.saree_end and pallu.sculta
def ring(b, m, bone, end, u, inner, loose):               # inner: how wide the ring is in its file; loose: how much wider than her arm or leg it should be
    at, Q, r = hang.limb(b, bone, end, u); return hang.on_bone(b, m['R'], m['P'], bone, at, Q), 0., r * loose / inner


def bun(b): at, Q = hang.nape(b, .05); return at + Q[:, 2] * .010, Q          # her head is round and the bun is flat below: a little way in


def timing(dance, plan, first, count, poses):
    """The rows for the poses the camera sees, and for the earrings in the head's own frame."""
    held = shots.held(plan, first, count, poses)
    rows = him.rows(dance, first, count)
    if held is not None and dance in him.SEES:
        # His first glimpse may fall on the second picture of a held pose.
        seen = np.array([him.he_sees(dance, first + i) for i in range(count)])
        held[seen] = np.maximum(held[seen], rows[seen])
    return held, rows


def earring(b, m, s):
    h = hang.on_bone(b, m['R'], m['P'], 'Head', hang.lobe(b, s), np.eye(3))[:, 0]
    bell = hang.dangle(h[:, :3, 3], -s * h[:, :3, 0])
    if (rows := m.get('freeze')) is not None:
        # Keep the angle against her head while the mirror carries and turns her.
        i = np.flatnonzero(rows != np.arange(len(rows)))
        head, turn = h[:, :3, :3], bell[:, 0, :3, :3]
        turn[i] = head[i] @ head[rows[i]].transpose(0, 2, 1) @ turn[rows[i]]
    return bell, 0., 1.35


# how each thing hangs, once per piece: (where every link of it goes in every picture, metres on a person with y up; the length of a link, 0 = stiff; its size)
HANGS = dict(bun=lambda b, m: [(hang.on_bone(b, m['R'], m['P'], 'Head', *bun(b)), 0., 1.35)],
             braid=lambda b, m: [(hang.places(m['braid'], hang.away(b, m['R'])), np.linalg.norm(m['braid'][0, 1] - m['braid'][0, 0]), 1.45)],
             bangles=lambda b, m: [ring(b, m, s + 'ForeArm', s + 'Hand', .84, .030, 1.07) for s in ('Left', 'Right')],
             ghungroo=lambda b, m: [ring(b, m, s + 'Leg', s + 'Foot', .92, .034, 1.04) for s in ('Left', 'Right')],
             nath=lambda b, m: [(hang.on_bone(b, m['R'], m['P'], 'Head', *hang.nostril(b)), 0., 1.5)], jhumka=lambda b, m: [earring(b, m, s) for s in (1, -1)])          # her head is a doll's, larger than a person's, so its jewels are too


def bones(b, armature, turns, root):
    """her turns in the way Blender counts them -> (her body in the file's directions -> on the record, turns (F, B, 3, 3), the hips' way (F, 3))"""
    W = np.array(armature.matrix_world); k = np.cbrt(np.linalg.det(W[:3, :3])); here = b.turn @ UP.T @ W[:3, :3]; place = np.eye(4); place[:3, :3] = UP @ here * b.scale * arm.SMALL; place[:3, 3] = UP @ (b.turn @ UP.T @ W[:3, 3] * b.scale + b.shift) * arm.SMALL
    rest = [np.array(next(x for x in armature.data.bones if x.name.split(':')[-1] == n).matrix_local) for n in b.names]; E = np.array([b.rest_R[i].T @ here / k @ r[:3, :3] for i, r in enumerate(rest)]); T = E.transpose(0, 2, 1)[None] @ turns @ E[None]
    hips = b.names.index('Hips'); at = ((root - b.shift) / b.scale) @ np.linalg.inv(here).T; return place, T, (at - rest[hips][:3, 3]) @ rest[hips][:3, :3]


def jewels(materials):
    """how glass, stones and pearls take the light"""
    for m in materials:
        i = next(x for x in m.node_tree.nodes if x.type == 'BSDF_PRINCIPLED').inputs; key = m.name.split('.')[0]
        if key == 'glass_green': i['Transmission Weight'].default_value = .85; i['IOR'].default_value = 1.5
        if key in ('ruby', 'emerald'): i['Transmission Weight'].default_value = .5; i['Coat Weight'].default_value = 1; i['Coat Roughness'].default_value = .03
        if key == 'pearl': i['Coat Weight'].default_value = .7; i['Coat Roughness'].default_value = .12; i['Sheen Weight'].default_value = .3


class Woman:
    def __init__(s, who, path, b, motion, hub, face=None, held=None, wears=(), pictures=None, home=None, cloth=False):
        """wears: Sculta models that hang on her: names from HANGS, or pallu, the loose end of her saree. pictures: the first and last one to be filmed. face: what express.weights() takes, one number per picture; None for a body whose face doesn't move. held: shots.held(), for fewer poses a second. home: where she stands on her floor, from floors.py. cloth: she stands on the loudspeaker's cloth, which throws her up with it"""
        if not bodies.fits(b, motion['names'], motion['P']): raise WrongDance(f'The dance of {who} was made for another body. Run wear.py and swing.py again.')
        s.who, s.b, s.motion, s.held, s.first = who, b, motion, held, int(motion['first']); before = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=str(path)); new = [o for o in bpy.data.objects if o not in before]; s.rig = next(o for o in new if o.type == 'ARMATURE'); s.parts = []
        for o in new:
            for m in o.modifiers:
                if m.type == 'ARMATURE': s.bend(o, m)
            if o.type == 'MESH' and o.parent is None: bpy.data.objects.remove(o)                 # the little ball Blender draws bones with
            elif o.type == 'MESH': s.parts.append(o)
        root = bpy.data.objects.new(who, None); bpy.context.scene.collection.objects.link(root); root.parent = hub; root.location = (*(home or (arm.spot(who), 0))[:2], 0); turns = motion['turns'].copy()
        if face is not None and 'eyeL' in b.names:
            for n in ('eyeL', 'eyeR'): turns[:, b.names.index(n)] = express.eye(face['yaw'], face['pitch'])
        place, T, hips = bones(b, s.rig, turns, motion['root']); s.rig.parent = root; s.rig.matrix_basis = Matrix(place.tolist()); names = {x.name.split(':')[-1]: x.name for x in s.rig.pose.bones}
        tracks = {f'pose.bones["{names[n]}"].rotation_quaternion': room.quaternions(T[:, i]) for i, n in enumerate(b.names)}; tracks[f'pose.bones["{names["Hips"]}"].location'] = hips
        for x in s.rig.pose.bones: x.rotation_mode = 'QUATERNION'
        room.keys(s.rig, s.first, tracks, held)
        if cloth: s.ride(root)
        if face is not None: s.express(face)
        s.surfaces(); s.hung = [(s.hang(name, root, M, step, size), M, step) for name in wears if name in HANGS for M, step, size in HANGS[name](b, motion)]; s.cloth = []
        if 'pallu' in wears: s.drape('pallu', root, *(pictures or (s.first, s.first + len(motion['P']) - 1)))

    def ride(s, root):
        """no sole sinks into the drum cloth: she stands as much higher as it is above her lowest one. In every picture, though her pose may be held for two"""
        i = np.arange(len(s.motion['P'])); at = np.array(root.location); up = moves.raised(s.first + i, moves.soles(s.b, s.motion['R'], s.motion['P'], at[:2])[s.row(i)]); room.keys(root, s.first, {'location': at + np.outer(up, (0, 0, 1))})

    def bend(s, o, m):
        """bent elbows and knees keep their thickness. At her shoulders that alone would puff up like a ball when an arm comes forward: there it counts for a third"""
        m.use_deform_preserve_volume = True; k = [s.b.names.index(x + n) for x in ('Left', 'Right') for n in ('Arm', 'Shoulder')]; v = len(o.data.vertices)
        if o.data.materials[0].name.split('.')[0] != 'skin' or v > len(s.b.points): return
        w = np.round((s.b.weights[:v] * np.isin(s.b.joints[:v], k)).sum(1) * .67 * 50) / 50; g = o.vertex_groups.new(name='round'); [g.add(np.nonzero(w == q)[0].tolist(), float(q), 'REPLACE') for q in np.unique(w) if q > 0]
        n = o.modifiers.new('shoulders', 'ARMATURE'); n.object = m.object or s.rig; n.use_deform_preserve_volume = False; n.use_multi_modifier = True; n.vertex_group = 'round'

    def express(s, face):
        w = {k: np.broadcast_to(np.asarray(v, float), len(s.motion['P'])) for k, v in express.weights(**face).items()}
        for o in s.parts:
            K = o.data.shape_keys
            if not K: continue
            for k in K.key_blocks: k.slider_min, k.slider_max = -2, 2
            room.keys(K, s.first, {f'key_blocks["{k}"].value': v[:, None] for k, v in w.items() if k in K.key_blocks and np.any(v != 0)}, s.held)

    def surfaces(s):
        """what face.py's materials look like up close: soft skin where she shows skin, wet eyes under clear glass"""
        deep = lambda i, weight, *mm: (setattr(i['Subsurface Weight'], 'default_value', weight), setattr(i['Subsurface Radius'], 'default_value', [v / 1000 * arm.SMALL for v in mm]), setattr(i['Subsurface Scale'], 'default_value', 1))          # millimetres on a person
        for o in s.parts:
            for m in o.data.materials:
                key = m.name.split('.')[0]; n, l = m.node_tree.nodes, m.node_tree.links; b = next(x for x in n if x.type == 'BSDF_PRINCIPLED'); i = b.inputs
                if key in ('skin', 'lid', 'face'): deep(i, .22, 11, 4.6, 2.3); i['Specular IOR Level'].default_value = .36
                if key == 'skin' and 'bare' not in o.data.attributes:
                    k = [j for j, x in enumerate(s.b.names) if any(q in x for q in BARE)]; v = len(o.data.vertices); bare = np.clip(((s.b.weights[:v] * np.isin(s.b.joints[:v], k)).sum(1) - .4) / .4, 0, 1).astype(np.float32); o.data.attributes.new('bare', 'FLOAT', 'POINT').data.foreach_set('value', bare); a = n.new('ShaderNodeAttribute'); a.attribute_name = 'bare'; x = n.new('ShaderNodeMath'); x.operation = 'MULTIPLY'; x.inputs[1].default_value = .22; l.new(a.outputs['Fac'], x.inputs[0]); l.new(x.outputs[0], i['Subsurface Weight'])
                if key == 'eyeball': i['Roughness'].default_value = .6; i['Specular IOR Level'].default_value = .12; deep(i, .12, 3.5, 1.8, 1.4)
                if key == 'eyeball':                        # the whites a good deal darker than paper, else they glow out of the face; the iris keeps its colour
                    c = n.new('ShaderNodeRGBCurve'); k = c.mapping.curves[3]; k.points[1].location = WHITES; k.points.new(.18, .18); c.mapping.update(); l.new(i['Base Color'].links[0].from_socket, c.inputs['Color']); l.new(c.outputs[0], i['Base Color'])
                if key == 'glass':                          # clear for the eye that looks, but lamps shine through it, else the iris would be black
                    out = next(x for x in n if x.type == 'OUTPUT_MATERIAL'); g = n.new('ShaderNodeBsdfGlass'); g.inputs['IOR'].default_value = 1.42; g.inputs['Roughness'].default_value = 0; t = n.new('ShaderNodeBsdfTransparent'); p = n.new('ShaderNodeLightPath'); mx = n.new('ShaderNodeMath'); mx.operation = 'MAXIMUM'; mi = n.new('ShaderNodeMixShader')
                    for a, z in ((p.outputs['Is Shadow Ray'], mx.inputs[0]), (p.outputs['Is Diffuse Ray'], mx.inputs[1]), (mx.outputs[0], mi.inputs[0]), (g.outputs[0], mi.inputs[1]), (t.outputs[0], mi.inputs[2]), (mi.outputs[0], out.inputs['Surface'])): l.new(a, z)
                if key == 'wet': i['Coat Weight'].default_value = 1; i['Coat Roughness'].default_value = .05; deep(i, .3, 7, 1.8, 1.8)
                if key == 'teeth': i['Coat Weight'].default_value = .6; i['Coat Roughness'].default_value = .06; deep(i, .3, 3.5, 2.6, 1.8)

    def hang(s, name, root, M, step, size):
        """a Sculta model that goes where M (F, links, 4, 4) says: a stiff one as a whole, a bending one on bones of its own, one per link"""
        before = set(bpy.data.objects); room.LOADED.append(room.MODELS / f'{name}.glb'); bpy.ops.import_scene.gltf(filepath=str(room.LOADED[-1])); bpy.context.view_layer.update(); new = [o for o in bpy.data.objects if o not in before]; links = M.shape[1]; jewels({m for o in new if o.type == 'MESH' for m in o.data.materials}); T = np.eye(4); T[:3, :3] = UP
        if not step:
            rig = bpy.data.objects.new(f'{s.who}_{name}', None); bpy.context.scene.collection.objects.link(rig); rig.parent = root; rig.scale = (arm.SMALL * size,) * 3; rig.rotation_mode = 'QUATERNION'; D = T @ M[:, 0] @ T.T; room.keys(rig, s.first, {'rotation_quaternion': room.quaternions(D[:, :3, :3]), 'location': D[:, :3, 3] * arm.SMALL}, s.held)
            for o in new:
                if o.parent is None: o.parent = rig
            return rig
        A = bpy.data.armatures.new(name); rig = bpy.data.objects.new(f'{s.who}_{name}', A); bpy.context.scene.collection.objects.link(rig); rig.parent = root; rig.scale = (arm.SMALL,) * 3; bpy.context.view_layer.objects.active = rig; bpy.ops.object.mode_set(mode='EDIT')
        for i in range(links): e = A.edit_bones.new(f'{name}{i}'); e.head, e.tail = (0, 0, -i * step), (0, .02, -i * step)
        bpy.ops.object.mode_set(mode='OBJECT'); rest = np.array([np.array(A.bones[f'{name}{i}'].matrix_local) for i in range(links)]); basis = np.linalg.inv(rest)[None] @ (T @ M @ T.T) @ rest[None]; tracks = {}
        for i in range(links): path = f'pose.bones["{name}{i}"]'; rig.pose.bones[f'{name}{i}'].rotation_mode = 'QUATERNION'; tracks[path + '.rotation_quaternion'] = room.quaternions(basis[:, i, :3, :3]); tracks[path + '.location'] = basis[:, i, :3, 3]
        room.keys(rig, s.first, tracks, s.held)
        for o in new:
            if o.type != 'MESH': continue
            o.data.transform(Matrix.Scale(size, 4) @ o.matrix_world); o.parent = rig; o.matrix_parent_inverse = Matrix(); o.matrix_basis = Matrix(); p = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get('co', p); w = np.round(hang.weights(p.reshape(-1, 3) @ UP, links, step) * 255).astype(int)
            for i in range(links):
                g = o.vertex_groups.new(name=f'{name}{i}')
                for v in np.unique(w[:, i])[1 if (w[:, i] == 0).any() else 0:]: g.add(np.nonzero(w[:, i] == v)[0].tolist(), v / 255, 'REPLACE')
            o.modifiers.new(name, 'ARMATURE').object = rig
        for o in new:
            if o.type != 'MESH': bpy.data.objects.remove(o)
        return rig

    def drape(s, name, root, first, last):
        """the saree's loose end, laid over the cloth that swing.py worked out. Every point is written down for every picture from one before the first to one after the last, for the blur"""
        before = set(bpy.data.objects); room.LOADED.append(room.MODELS / f'{name}.glb'); bpy.ops.import_scene.gltf(filepath=str(room.LOADED[-1])); bpy.context.view_layer.update(); s.box = tempfile.TemporaryDirectory(); C = s.motion['saree_end']; k = s.row(np.clip(np.arange(first - 1, last + 2) - s.first, 0, len(C) - 1))
        for o in [o for o in bpy.data.objects if o not in before]:
            if o.type != 'MESH': continue
            o.data.transform(o.matrix_world); o.parent = root; o.matrix_parent_inverse = Matrix(); o.matrix_basis = Matrix.Scale(arm.SMALL, 4); p = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get('co', p); s.weave(o, p.reshape(-1, 3)); V = (hang.over(p.reshape(-1, 3) @ UP, C[k], WIDE, LONG) @ UP.T).astype('<f4')
            f = pathlib.Path(s.box.name) / f'{o.name}.pc2'; f.write_bytes(struct.pack('<12siiffi', b'POINTCACHE2\0', 1, V.shape[1], float(first - 1), 1., len(V)) + V.tobytes()); m = o.modifiers.new(name, 'MESH_CACHE'); m.cache_format = 'PC2'; m.filepath = str(f); m.frame_start = first - 1; m.interpolation = 'LINEAR' if s.held is None else 'NONE'; s.cloth.append((o, V, first - 1))

    def weave(s, o, p):
        """the pattern that pattern.py drew, on the silk; hem and tassels take the colour of its edge. p: the points of her cloth laid flat, metres"""
        silk = o.name.startswith('silk'); k = np.empty(len(o.data.loops), np.int32); o.data.loops.foreach_get('vertex_index', k); uv = np.stack([p[k, 0] / WIDE + .5, 1 + p[k, 2] / LONG], 1) if silk else np.full((len(k), 2), (.005, .5)); o.data.uv_layers.new(name='weave').data.foreach_set('uv', uv.astype(np.float32).ravel())
        for m in o.data.materials:
            if m.name.split('.')[0] not in ('silk', 'hem', 'fringe'): continue
            n, l = m.node_tree.nodes, m.node_tree.links; b = next(x for x in n if x.type == 'BSDF_PRINCIPLED').inputs; at = n.new('ShaderNodeUVMap'); at.uv_map = 'weave'; pic = []
            for f in (f'pallu_{s.who}.png', f'pallu_{s.who}_gold.png'): i = n.new('ShaderNodeTexImage'); i.image = bpy.data.images.load(str(room.MODELS / f), check_existing=True); i.extension = 'EXTEND'; l.new(at.outputs[0], i.inputs[0]); pic.append(i)
            pic[1].image.colorspace_settings.name = 'Non-Color'; l.new(pic[0].outputs[0], b['Base Color']); b['Sheen Weight'].default_value = .25
            for name, low, high in (('Metallic', 0, .9), ('Roughness', .46, .30)): r = n.new('ShaderNodeMapRange'); r.inputs['To Min'].default_value, r.inputs['To Max'].default_value = low, high; l.new(pic[1].outputs[0], r.inputs[0]); l.new(r.outputs[0], b[name])
            u = n.new('ShaderNodeBump'); u.inputs['Strength'].default_value = .6; u.inputs['Distance'].default_value = .0004 * arm.SMALL; l.new(pic[1].outputs[0], u.inputs['Height']); l.new(u.outputs[0], b['Normal'])

    def row(s, f): return f if s.held is None else s.held[f]

    def off(s, picture):
        """how far her bones are from where the dance wants them in this picture, mm on the doll"""
        f = s.row(picture - s.first); pose = {x.name.split(':')[-1]: np.array(s.rig.matrix_basis @ x.head) for x in s.rig.pose.bones}; worst = max(np.linalg.norm(pose[n] - UP @ s.motion['P'][f, i] * arm.SMALL) for i, n in enumerate(s.b.names)) * 1000
        for rig, M, step in s.hung: worst = max(worst, np.linalg.norm(np.array(rig.matrix_basis)[:3, 3] - UP @ M[f, 0, :3, 3] * arm.SMALL) * 1000 if not step else max(np.linalg.norm(np.array(rig.matrix_basis @ x.matrix)[:3, 3] - UP @ (M[f, i] @ [0, -i * step, 0, 1])[:3] * arm.SMALL) for i, x in enumerate(rig.pose.bones)) * 1000)
        for o, V, first in s.cloth: q = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data; p = np.empty(len(q.vertices) * 3, np.float32); q.vertices.foreach_get('co', p); worst = max(worst, abs(p.reshape(-1, 3) - V[picture - first]).max() * arm.SMALL * 1000)
        return worst
