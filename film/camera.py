"""One camera per shot. Runs inside Blender."""
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
import room, shots as plan


def place(shots, hub, rigs=None, poses=24):
    """-> [(first picture, camera)]. A camera that rides hangs from the turning record. rigs: {who: her skeleton}, for shots that stay sharp on her eyes.
    A camera that rides with the pair hangs from a point that goes where they go; poses: as in film.json. While a pose is held, that point is held too, else the faces would tremble"""
    S = bpy.context.scene; out = []
    for s in shots:
        q = s['camera']; o = bpy.data.objects.new(s['id'], bpy.data.cameras.new(s['id'])); S.collection.objects.link(o); d = o.data; d.lens = q['lens']; d.clip_start = .01; d.dof.use_dof = True; d.dof.aperture_fstop = q['stop']; o.rotation_mode = 'QUATERNION'
        if q['rides']: o.parent = e = bpy.data.objects.new(s['id'] + '_ride', None); S.collection.objects.link(e)
        if q['rides'] == 'pair':
            at = np.arange(s['first'] - 1, s['last'] + 2); places, turns = zip(*(plan.pair(s, n) for n in at)); room.keys(e, int(at[0]), {'location': np.array(places), 'rotation_euler': np.outer(turns, (0, 0, 1))}, plan.held([s], int(at[0]), len(at), poses))
        elif q['rides']:                                    # it hangs from a point of its own over the record's middle, which turns as fast as the camera should
            e.location = plan.ground(s).middle
            for f in (s['first'], s['last'] + 1): e.rotation_euler.z = float(plan.riding(s, f)); e.keyframe_insert('rotation_euler', index=2, frame=f)
            room.straight(e)
        mid = Vector((0, 0, 0)) if q['rides'] else Vector(plan.ground(s).middle)
        if isinstance(q['focus'], str) and q['focus'] != 'look': d.dof.focus_object = rigs[q['focus']]; d.dof.focus_subtarget = next(b.name for n in ('eyeL', 'Head') for b in rigs[q['focus']].data.bones if b.name.split(':')[-1] == n)
        for f, eye, look in ((s['first'], q['eye'][0], q['look'][0]), (s['last'] + 1, q['eye'][1], q['look'][1])):
            eye, look = Vector(eye), Vector(look); o.location = eye; o.rotation_quaternion = (look - eye).to_track_quat('-Z', 'Y'); o.keyframe_insert('location', frame=f); o.keyframe_insert('rotation_quaternion', frame=f)
            if q['focus'] == 'look' or not isinstance(q['focus'], str): d.dof.focus_distance = (look - eye if q['focus'] == 'look' else Vector((mid.x, mid.y + q['focus'], look.z)) - eye).length; d.dof.keyframe_insert('focus_distance', frame=f)
        room.straight(o); out.append((s['first'], o))
        if d.animation_data: room.straight(d)
    return out


def in_the_way(shots, room_for_lens=.03):
    """-> (shot, picture, model) when something stands closer to the lens than this, else None. Dancers don't count, they move. Nor does loose stuff:
    grains and veils of powder, sparks. Nor what isn't filmed: hidden things, and the fireworks, which wait near the room's zero until they burst far outside"""
    lens = [(s['id'], n, Vector(plan.lens(s, n))) for s in shots for n in range(s['first'], s['last'] + 1)]; P = np.array([p for *_, p in lens]); trees = {}
    for i in bpy.context.evaluated_depsgraph_get().object_instances:
        o = i.object.original
        if o.type != 'MESH' or o.modifiers or o.hide_render or any(c.name.startswith(('firework', 'chakri_sparks')) for c in o.users_collection) or o.data.name.startswith('burst') or any(m and m.name.startswith('powder') for m in o.data.materials): continue
        M = i.matrix_world.copy(); box = np.array([M @ Vector(c) for c in o.bound_box]); near = np.nonzero(((P > box.min(0) - room_for_lens) & (P < box.max(0) + room_for_lens)).all(1))[0]
        if not len(near): continue
        if o.name not in trees: trees[o.name] = BVHTree.FromPolygons([v.co for v in o.data.vertices], [q.vertices for q in o.data.polygons])
        back, size = M.inverted(), M.median_scale
        for k in near:
            if trees[o.name].find_nearest(back @ lens[k][2], room_for_lens / size)[0] is not None: return lens[k][0], lens[k][1], (o.users_collection[0].name if o.users_collection else o.name)


def at(cameras, picture): return ([c for first, c in cameras if first <= picture] or [cameras[0][1]])[-1]
