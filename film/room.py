"""The room at home: loads the Sculta models, places them, dresses their surfaces and lights them. Runs inside Blender.
Blender builds no object here. It loads, places, lights and films. Metres, Z up, the camera looks towards +Y."""
import math, os, pathlib, random, sys
import bpy
import numpy as np
from mathutils import Matrix, Vector
FILM = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(FILM))
import arm, clouds, cymatics, drum, floors, moves, powder, rangoli, song, sparks, tails
MODELS = FILM.parent / 'media/models'; TEXTURES = pathlib.Path(os.environ.get('TEXTURES_DIR', pathlib.Path.home() / '.cache/prem-thambena/textures'))
LOADED = []                                                 # every model file that was opened
CASE = Vector((-1.42, .468, .10))                           # the glass showcase: its back left corner on the table
MID = Vector(arm.MIDDLE)                                    # the middle of the record, on its surface
BOOKS = (.2565, -.028, 0)
TURNS = ('platter', 'dot_a', 'dot_b', 'dot_c', 'slip', 'record', 'label', 'spindle')
FLAMES = []                                                 # (lamp, brightness, number), for the flicker
BURSTS = {}                                                 # sparks.Burst -> (its sparks, its lamp)
CLOTH = []                                                  # (mesh, its corners at rest, how much each gives, up in the mesh's own axes)
TAILS_UP = []                                               # (mesh, its corners from the knot, which tail), floor 'lantern'
ARM = []                                                    # (part of the needle arm, where it is when playing)
MIST = []                                                   # how strong her breath on the mirror is
LIFTS = []                                                  # lamps that light only the two dolls
GLINT = []                                                  # the soft reflection in the pane by her palm, and its shape
PRINTS = []                                                 # her palms and her breath on the left pane: (values that change, where the pane is)
PANES = []                                                  # all but the showcase's doors, for lamps that must not show in them
DOORS = []                                                  # (a door of the showcase or its knob, where it is when shut, 0 left 1 right)
LITTLE = []                                                 # (flame, where it is when burning, its foot, its lamp) of the little lamps in the showcase
DIMS = []                                                   # (lamp or the sky's strength, what it is at full), of what goes out when the room goes dark
SOFT = []                                                   # (stage.py's soft light, what it is at full), floor 'cabinet'
KEYS = []                                                   # warm light from the little flames on their faces
HEART = []                                                  # (the warm spot on her, its picture in the glass, her motion), floor 'cabinet'
BEAM = []                                                   # (the streak of light from the room's door, the room's other lamps), floor 'label'
LANE = []                                                   # the houses around the porch, seen during the low turn of the whirl
CHAKRI = []                                                 # (coil, ring of sparks, second ring, lamp, sparks' materials), floor 'doorstep'
POWDER = []                                                 # what moves of the loose colour, floors 'doorstep' and 'speaker'
MOOD = []                                                   # another light for some pictures only (mood()): the morning, the title
TITLE = []                                                  # what of the title's light lies on the record and turns with it
CONE = .121                                                 # radius at which the loudspeaker's cloth is held fast


class NoCard(Exception): pass


def load(name):
    before = set(bpy.data.objects); LOADED.append(MODELS / f'{name}.glb'); bpy.ops.import_scene.gltf(filepath=str(LOADED[-1])); c = bpy.data.collections.new(name)
    for o in [o for o in bpy.data.objects if o not in before]:
        for u in list(o.users_collection): u.objects.unlink(o)
        c.objects.link(o)
    return c


def model(name): return bpy.data.collections[name] if name in bpy.data.collections else load(name)


def put(name, at=(0, 0, 0), turn=0, size=1, tilt=(0, 0)):
    c = model(name); e = bpy.data.objects.new(name, None); e.instance_type = 'COLLECTION'; e.instance_collection = c
    e.location = at; e.rotation_euler = (math.radians(tilt[0]), math.radians(tilt[1]), math.radians(turn)); e.scale = (size,) * 3; bpy.context.scene.collection.objects.link(e); return e


def lamp(kind, at, power, color, size=.1, to=None, **k):
    d = bpy.data.lights.new('l', kind); d.energy = power; d.color = color
    if kind == 'AREA': d.size = size
    else: d.shadow_soft_size = size
    for a, v in k.items(): setattr(d, a, v)
    o = bpy.data.objects.new('l', d); o.location = at; bpy.context.scene.collection.objects.link(o)
    if to: o.rotation_euler = (Vector(to) - Vector(at)).to_track_quat('-Z', 'Y').to_euler()
    o.visible_camera = False; return o


def walls():
    """the room itself, the showcase with its doll silk, the lane outside and the star lantern in the window"""
    put('room'); put('showcase', CASE); put('silk', CASE); put('street'); put('lantern', (.80, .80, .78), 16)
    door_lane()
    put('front')                                            # the other three walls: seen by the camera and in reflections, but they don't change the light on the table
    for o in bpy.data.collections['front'].objects: o.visible_diffuse = False; o.visible_shadow = False


def door_lane():
    """behind the open house door the lane at night, the window's own street turned about: house fronts with lit windows and roof edges under a dark sky,
    strings of lamps and stalls in the lane between. Its own two lamps face away from the room"""
    put('street', (1.60, -.90, -1.90), 180)
    lamp('AREA', (.3, -3.3, .6), 24, (1, .58, .28), .4, (.1, -5.6, -1.2)); lamp('AREA', (-1.2, -3.6, 1.2), 18, (.36, .48, 1), 1.0, (-.4, -5.8, -.8))          # a street lamp and the evening sky on the house across


def garlands(rnd):
    swags = [((-.33, .455, .86), (.10, .395, .86), .13, 22), ((CASE.x + .01, .196, .125), (CASE.x + .995, .196, .125), .055, 42), ((.10, .385, 1.21), (1.14, .385, 1.21), .16, 44)]
    for a, b, drop, n in swags:
        for i in range(n):
            u = i / (n - 1); put('marigold', (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u - .012, a[2] - drop * (1 - (2 * u - 1) ** 2)), rnd.uniform(0, 360), 1.0, (68 + rnd.uniform(-20, 20), rnd.uniform(-35, 35)))


def swing_arm(picture):
    p = Matrix.Translation((*arm.PIVOT, 0)) @ Matrix.Rotation(math.radians(arm.TURN + moves.needle(picture)), 4, 'Z') @ Matrix.Translation((*-arm.PIVOT, 0))
    for o, rest in ARM: o.matrix_world = p @ rest


def home():
    """everything in its place. -> where the flames are"""
    walls(); put('turntable', (0, 0, arm.LIFT)); put('lace', (0, 0, 0)); put('elephant', (-.36, .03, 0), -28, 1.15); put('samai', (.43, .10, 0), 10); put('steel', (.335, .02, 0)); put('thali', (-.50, -.17, 0), 24)
    put('books', BOOKS)                                     # old books beside the record player, their top level with its deck: in the push the dancers stand on it
    ARM[:] = [(o, o.matrix_world.copy()) for o in bpy.data.collections['turntable'].objects if o.name.split('.')[0] in arm.PARTS]; swing_arm(0)
    flames = []
    for x, y, r in ((.34, -.17, 160), (.45, -.09, 200), (-.30, -.245, 60), (.26, -.27, 120), (-.16, -.30, 95), (.06, -.315, 80)):
        put('diya', (x, y, 0), r); a = math.radians(r); flames.append((x + .039 * math.cos(a), y + .039 * math.sin(a), .042))
    flames += [(.43 + .058 * math.cos(math.radians(10 + 72 * i)), .10 + .058 * math.sin(math.radians(10 + 72 * i)), .268) for i in range(5)]
    rnd = random.Random(7)
    for x, y, z, s in ((-.22, -.275, .012, 1.1), (-.255, -.235, .012, .95), (.16, -.300, .012, 1.05), (.20, -.262, .012, .9), (.37, -.255, .012, 1.1), (.52, -.16, .012, 1.0), (-.075, -.33, .012, .9), (.30, .12, .012, 1.0)):
        put('marigold', (x, y, z), rnd.uniform(0, 360), s, (rnd.uniform(-22, 22), rnd.uniform(-22, 22)))
    garlands(rnd)
    return flames


def mirror():
    """the same table, cleared for the Diwali cleaning: the big wall mirror lies under the window. -> where the flames are"""
    walls(); x, y, _ = floors.FLOORS['mirror'].middle; put('mirror', (x, y, 0)); put('elephant', (-.36, .10, 0), -28, 1.15); flames = []
    for dx, dy, r in ((-.445, .19, 200), (-.45, -.12, 170), (.45, -.02, 10), (.44, .22, 60), (-.30, -.315, 255), (.33, -.318, 290)):
        put('diya', (x + dx, y + dy, 0), r); a = math.radians(r); flames.append((x + dx + .039 * math.cos(a), y + dy + .039 * math.sin(a), .042))
    rnd = random.Random(5)
    for dx, dy, z, k in ((-.435, .06, .012, 1.05), (-.10, -.318, .012, 1.0), (-.045, -.325, .012, .9), (.445, .10, .012, 1.0), (.27, -.02, .024, .95), (-.29, .12, .024, 1.0), (.18, .16, .024, .9)):          # three have fallen on the glass
        put('marigold', (x + dx, y + dy, z), rnd.uniform(0, 360), k, (rnd.uniform(-22, 22), rnd.uniform(-22, 22)))
    garlands(rnd); fireworks(); breath(x, y); return flames


def breath(x, y):
    """her breath on the glass, under her mouth: soft at the edge, broken into droplets; flicker() lets it come and go"""
    mx, my = moves.mouth(); put('mist', (x + mx, y + my, .0123)); m = next(o for o in bpy.data.collections['mist'].objects if o.type == 'MESH').data.materials[0]
    n, l = m.node_tree.nodes, m.node_tree.links; b = next(q for q in n if q.type == 'BSDF_PRINCIPLED'); co, r, s, z, drops, a = n.new('ShaderNodeTexCoord'), n.new('ShaderNodeVectorMath'), n.new('ShaderNodeMapRange'), n.new('ShaderNodeTexNoise'), n.new('ShaderNodeMapRange'), n.new('ShaderNodeMath')
    r.operation = 'LENGTH'; l.new(co.outputs['Object'], r.inputs[0]); l.new(r.outputs['Value'], s.inputs[0]); s.interpolation_type = 'SMOOTHSTEP'; s.inputs['From Min'].default_value, s.inputs['From Max'].default_value = .022, .001
    z.inputs['Scale'].default_value = 900; z.inputs['Detail'].default_value = 3; l.new(co.outputs['Object'], z.inputs['Vector']); l.new(z.outputs[0], drops.inputs[0]); drops.inputs['From Min'].default_value, drops.inputs['From Max'].default_value = .38, .62; drops.inputs['To Min'].default_value = .55
    a.operation = 'MULTIPLY'; l.new(s.outputs[0], a.inputs[0]); l.new(drops.outputs[0], a.inputs[1]); l.new(a.outputs[0], b.inputs['Alpha']); MIST[:] = [s.inputs['To Max']]


def speaker():
    """the old valve radio on its back, opened for the Diwali cleaning; its loudspeaker's cloth is the floor. -> where the flames are"""
    walls(); x, y, _ = floors.FLOORS['speaker'].middle; put('radio_open', (x, y, 0)); flames = []
    for dx, dy, r in ((-.355, -.13, 205), (-.37, .09, 165), (.355, -.12, -25), (.37, .11, 20), (-.22, -.235, 250), (.235, -.232, 295), (-.30, .31, 120), (.29, .31, 60)):          # beside the case, never in it
        put('diya', (x + dx, y + dy, 0), r); a = math.radians(r); flames.append((x + dx + .039 * math.cos(a), y + dy + .039 * math.sin(a), .042))
    rnd = random.Random(13)
    for dx, dy, z, k in ((-.335, -.045, .012, 1.05), (.34, -.02, .012, 1.0), (-.13, -.225, .012, .95), (-.085, -.250, .012, .85), (.125, -.228, .012, 1.05), (.33, .22, .012, .9), (-.34, .21, .012, 1.0)):
        put('marigold', (x + dx, y + dy, z), rnd.uniform(0, 360), k, (rnd.uniform(-22, 22), rnd.uniform(-22, 22)))
    garlands(rnd)
    CLOTH.clear(); bpy.context.view_layer.update()
    for o in [o for o in bpy.data.collections['radio_open'].objects if o.type == 'MESH' and o.name.startswith('spk_cloth')]:
        rest = np.empty(3 * len(o.data.vertices), np.float32); o.data.vertices.foreach_get('co', rest); rest = rest.reshape(-1, 3); m = np.array(o.matrix_world)
        r = np.linalg.norm((rest @ m[:3, :3].T + m[:3, 3])[:, :2], axis=1); CLOTH.append((o.data, rest, np.clip(1 - (r / CONE) ** 2, 0, 1), np.linalg.inv(m[:3, :3]) @ (0, 0, 1)))
    POWDER[:] = [cymatics.on_cloth(Strewn, CLOTH, floors.FLOORS['speaker'].middle)]          # the coloured powder on it
    return flames


def lantern():
    """outside the window, in the air: the star lantern hangs higher, under its eave, with the two long paper tails tied below it, and the window stands
    open (no bars, curtains or rod: the camera looks out from the room). -> where the flames are"""
    flames = home(); fireworks(); star = bpy.data.objects['lantern']; x, y, z = tails.knot('aboli'); star.location = (floors.FLOORS['lantern'].middle[0], y, z + .180); star.rotation_euler = (0, 0, 0)
    for o in bpy.data.collections['room'].objects:
        if o.name.split('.')[0].rstrip('0123456789').rstrip('_') in ('bar', 'cross', 'scroll', 'scroll_low', 'curtain_l', 'curtain_r', 'rod', 'rod_end'): o.hide_render = True
    c = model('paper_tail'); bpy.context.view_layer.update(); TAILS_UP.clear()
    for tail in tails.lantern.TAILS:
        for o in [o for o in c.objects if o.type == 'MESH']:
            me = o.data.copy(); me.transform(o.matrix_world); rest = np.empty(3 * len(me.vertices), np.float32); me.vertices.foreach_get('co', rest)
            t = bpy.data.objects.new('tail', me); t.location = tails.knot(tail); bpy.context.scene.collection.objects.link(t); TAILS_UP.append((me, rest.reshape(-1, 3).astype(float), tail))
    for x, y, r in ((.37, .420, 250), (.52, .405, 280), (1.09, .420, 300)):          # on the window sill, below the dancers
        put('diya', (x, y, .242), r); a = math.radians(r); flames.append((x + .039 * math.cos(a), y + .039 * math.sin(a), .284))
    return flames


def cabinet():
    """the room as ever; the dolls are on their stand in the showcase, with the family's small treasures behind them. -> where the flames are"""
    flames = home(); put('treasures', CASE + Vector((0, 0, .0165))); little_lamps(); return flames


def deck():
    """the room as ever, seen while they stop the record player: the showcase they left stands open, and the record waits for the needle"""
    flames = home(); loose_doors(bpy.data.collections['showcase'])
    disc = bpy.data.objects.new('disc', None); disc.location = MID; bpy.context.scene.collection.objects.link(disc); bpy.context.view_layer.update(); back = disc.matrix_world.inverted()
    for o in list(bpy.data.collections['turntable'].objects):
        if o.name.split('.')[0] in TURNS: o.parent = disc; o.matrix_parent_inverse = back
    first = moves.NEEDLE_IN - 2; keys(disc, first, {'rotation_euler': np.array([(0, 0, moves.record(n)) for n in range(first, moves.NEEDLE_IN + 4 * moves.RUNUP)])})          # keys, not set by hand: it blurs as it turns
    return flames


def loose_doors(case):
    """the showcase's doors and their knobs become objects of their own, so that they can swing. -> the two panes"""
    bpy.context.view_layer.update(); panes = []
    for o in [o for o in case.objects if o.name.startswith(('door', 'pull'))]:
        case.objects.unlink(o); bpy.context.scene.collection.objects.link(o); o.matrix_world = Matrix.Translation(CASE) @ o.matrix_world
        side = int(sum((o.matrix_world @ Vector(c)).x for c in o.bound_box) / 8 > CASE.x + .5); DOORS.append((o, o.matrix_world.copy(), side))
        if o.name.startswith('door'): panes.append(o)
    return panes


def swing_doors(picture, pose=None):
    """pose: the picture whose pose the dolls show, so that the pane gives with the hands that push it"""
    left, right = moves.doors(picture); angles = left + moves.rattle(picture if pose is None else pose), right
    for o, shut, side in DOORS:
        h = Vector((*moves.HINGES[side], 0)); o.matrix_world = Matrix.Translation(h) @ Matrix.Rotation(math.radians((-1, 1)[side] * angles[side]), 4, 'Z') @ Matrix.Translation(-h) @ shut
    return angles


def shaped(light, halo, flame=True):
    """a lamp that is no hard patch: brightest in its middle, its edge soft. flame: a small flame's shape (round below, drawn up to a tip) with a glow around it;
    else a long soft band. -> what aim() sets: where its middle is, which way is across and up (both divided by the half width and height)"""
    d = light.data; d.use_nodes = True; n, l = d.node_tree.nodes, d.node_tree.links; e = next(x for x in n if x.type == 'EMISSION')
    def math_(op, a, b=None):
        q = n.new('ShaderNodeMath'); q.operation = op
        for i, v in enumerate((a,) if b is None else (a, b)):
            if isinstance(v, (int, float)): q.inputs[i].default_value = v
            else: l.new(v, q.inputs[i])
        return q.outputs[0]
    def vec(op, a, b):
        q = n.new('ShaderNodeVectorMath'); q.operation = op
        for i, v in enumerate((a, b)): l.new(v, q.inputs[i])
        return q.outputs['Value' if op == 'DOT_PRODUCT' else 'Vector']
    values = [n.new('ShaderNodeCombineXYZ') for _ in range(3)]; at = n.new('ShaderNodeNewGeometry').outputs['Position']; off = vec('SUBTRACT', at, values[0].outputs[0])
    x, y = vec('DOT_PRODUCT', off, values[1].outputs[0]), vec('DOT_PRODUCT', off, values[2].outputs[0])
    narrow = math_('SUBTRACT', 1, math_('MULTIPLY', math_('MINIMUM', math_('MAXIMUM', y, 0), 1), .7 if flame else 0))
    across = math_('DIVIDE', x, narrow); r2 = math_('ADD', math_('MULTIPLY', across, across), math_('MULTIPLY', y, y))
    core = math_('POWER', math_('MAXIMUM', math_('SUBTRACT', 1, r2), 0), 1.6)
    wide = math_('MULTIPLY', math_('EXPONENT', math_('MULTIPLY', math_('ADD', math_('MULTIPLY', x, x), math_('MULTIPLY', y, y)), -.35)), halo)
    l.new(math_('ADD', core, wide), e.inputs['Strength'])
    mix = n.new('ShaderNodeMix'); mix.data_type = 'RGBA'; mix.inputs[6].default_value = (1, .36, .035, 1); mix.inputs[7].default_value = (1, .68, .24, 1); l.new(core, mix.inputs[0]); l.new(mix.outputs[2], e.inputs['Color']); d.color = (1, 1, 1)
    return values


def aim(values, middle, to, wide, high, lean=0., tilt=0.):
    """the shaped lamp's middle, facing `to`; wide, high: half sizes of the bright part; lean: how far its tip bends over; tilt: degrees the whole shape is turned"""
    turn = (Vector(to) - Vector(middle)).to_track_quat('-Z', 'Y'); right, up = turn @ Vector((1, 0, 0)), turn @ Vector((0, 1, 0)); a = math.radians(tilt)
    right, up = right * math.cos(a) + up * math.sin(a), up * math.cos(a) - right * math.sin(a)
    for q, v in zip(values, (Vector(middle), (right - up * (lean / high)) / wide, up / high)):
        for i in range(3): q.inputs[i].default_value = v[i]
    return turn.to_euler()


def little_lamps():
    """small diyas along the front of their shelf, beside where they walk; flicker() lights their flames one on every beat"""
    c = model('diya'); bpy.context.view_layer.update(); unlit = bpy.data.collections.new('diya_unlit'); flame = None
    for o in c.objects:
        if o.name.split('.')[0] == 'flame': flame = o
        else: unlit.objects.link(o)
    foot = Vector((.039, 0, .0254)); z = floors.FLOORS['cabinet'].middle[2] - .0165
    for x, y, r in ((-1.155, .254, 200), (-.725, .254, 340), (-1.215, .268, 160), (-.665, .266, 20), (-1.275, .253, 190), (-.605, .252, -10), (-1.338, .266, 120), (-.535, .266, 60)):
        at = Matrix.Translation((x, y, z)) @ Matrix.Rotation(math.radians(r), 4, 'Z') @ Matrix.Scale(.5, 4)
        put('diya_unlit', (x, y, z), r, .5); f = flame.copy(); bpy.context.scene.collection.objects.link(f); f.matrix_world = at @ flame.matrix_world
        LITTLE.append((f, at @ Matrix.Translation(foot), Matrix.Translation(-foot) @ flame.matrix_world, lamp('POINT', at @ (foot + Vector((0, 0, .014))), 0, (1, .48, .14), .004)))


def light_cabinet():
    """night behind the glass: one small warm bulb inside the showcase above their stand, the room dim and blue outside; in the panes a few mirrored Diwali lamps, so that one sees the glass"""
    x, y, z = floors.FLOORS['cabinet'].middle
    inside = (lamp('AREA', (x - .09, y - .085, z + .275), .20, (1, .66, .36), .035, (x - .03, y - .03, z + .08)),          # the bulb
              lamp('AREA', (x + .13, y + .045, z + .20), .07, (1, .58, .28), .03, (x - .03, y - .05, z + .09)),            # its rim on hair and shoulders
              lamp('AREA', (x, y + .09, z - .02), .025, (1, .62, .34), .10, (x, y + .11, z + .12)))                        # warmth on the velvet behind them
    for o in inside: o.visible_transmission = False                                                        # else the camera sees the lamp itself through the pane, a pale patch
    blue = [lamp('AREA', (-1.9, -.75, 1.05), 4.5, (.30, .46, 1), .8, (x, y, z)), lamp('AREA', (.2, -.9, 1.2), 3.0, (.34, .46, 1), 1.0, (x, y, z))]
    for o in blue: o.visible_glossy = False
    window = lamp('AREA', (.62, 1.3, .95), 6, (.30, .44, 1), .7, (.2, 0, .1)); lamp('POINT', (.80, .80, .78), .9, (1, .52, .14), .03)          # window and star
    sky((.05, .035, .07, 1), (.006, .010, .040, 1), .8, (.28, (.030, .036, .13, 1)))
    strength = bpy.context.scene.world.node_tree.nodes['Background'].inputs[1]
    DIMS.extend((q, q.energy, keep) for q, keep in ((blue[0].data, .15), (blue[1].data, .15), (window.data, .35), (inside[0].data, .7), (inside[2].data, .45))); DIMS.append((strength, .8, .2))
    for dx in (-.19, .19):                                  # the little flames' warm light on their faces, from low in front, behind the glass
        o = lamp('AREA', (x + dx, y - .100, z + .030), 0, (1, .50, .17), .03, (x, y - .05, z + .11)); o.visible_glossy = False; o.visible_transmission = False; KEYS.append(o)
    doors = [o for o in bpy.data.collections['showcase'].objects if o.name.startswith(('door', 'rail', 'pull'))]
    for o in doors: o.visible_shadow = False                                                                # lamps outside (stage.py's two) still reach the dolls
    only = bpy.data.collections.new('glass'); [only.objects.link(o) for o in bpy.data.collections['showcase'].objects if o.name.startswith('door')]
    def mirrored(at, power, color, to, size, **k):
        """a lamp that only the panes see: it stands where its picture in the glass has to come from"""
        l = lamp('AREA', at, power, color, size, to, **k); l.visible_diffuse = False; l.visible_transmission = False; l.light_linking.receiver_collection = only; return l
    glow = lamp('POINT', (x, y - .1, z + .12), 0, (1, .56, .18), .007); glow.visible_glossy = False; glow.visible_transmission = False          # its light: on hands, chin and the gold border
    image = mirrored((x, y - .2, z + .1), 0, (1, 1, 1), (x, y, z + .1), .036)                               # the flame itself, seen in the door before her
    soft = shaped(image, .065)
    for dx in (-.19, .19):                                  # the lift of the two dolls out of the dark, from the front: it reaches only them
        o = lamp('AREA', (x + dx * .7, y - .17, z + .17), 0, (1, .62, .30), .06, (x, y, z + .10)); o.visible_glossy = False; o.visible_transmission = False; LIFTS.append(o)
    pane = mirrored((x, y - .2, z + .1), 0, (1, .72, .45), (x, y, z + .1), .12); GLINT[:] = [(pane, shaped(pane, .05, False))]
    motion = MODELS.parent / 'motion/cabinet_aboli.npz'
    if motion.exists(): d = np.load(motion); HEART[:] = [(glow, image, soft, d['P'], [str(n) for n in d['names']], int(d['first']))]
    for at, power, size in (((-1.142, .055, .647), .0007, .007), ((-.703, .055, .655), .0008, .008), ((-.683, .055, .537), .0005, .006), ((-.759, .055, .678), .0004, .005)):          # little flames of the room's lamps
        mirrored(at, power, (1, .40, .07), (at[0], at[1] + .1, at[2]), size, shape='DISK')
    for o in bpy.data.collections['front'].objects: o.visible_glossy = False                               # the lit walls behind the camera showed in the panes as white patches
    blind_panes(bpy.data.collections['showcase']); palms_on_glass(motion); mood(moves.morning, morning_cabinet)


def blind_panes(case):
    """stage.py's soft light travels in front of the doors, and clear glass mirrors a lamp even when it is told not to be seen in reflections: a pale square on the lining.
    So the doors become objects of their own, and flicker() takes them away from that lamp (as light_mirror does with the mirror)"""
    panes = bpy.data.collections.new('all but the panes')
    for o in loose_doors(case): panes.objects.link(o)
    for c in panes.collection_objects: c.light_linking.link_state = 'EXCLUDE'
    PANES[:] = [panes]


def palms_on_glass(motion):
    """the left pane's inner face shows what she leaves on it: the skin of both palms pressed pale, a wet edge around them, prints that stay for a moment, the mist of her breath.
    The prints are taken from her real hands as they lie there; touched() sets how strong everything is"""
    PRINTS.clear(); her = MODELS / 'aboli.glb'
    if not (motion.exists() and her.exists()): return
    d = np.load(motion); b = moves.bodies.load(her); n = round(song.time_of(1, 1 + 72.8) * song.FPS); k = n - int(d['first']); f = floors.FLOORS['cabinet']; home = f.home['aboli']
    if not 0 <= k < len(d['P']) or [str(q) for q in d['names']] != b.names: return
    R, P = d['R'][k:k + 1], d['P'][k:k + 1]; hands = {s: np.isin(b.joints, [i for i, q in enumerate(b.names) if q.startswith(s + 'Hand')]) for s in ('Left', 'Right')}; images, places = [], {}
    for s, on in hands.items():
        p = moves.bodies.skin(b, R, P, np.nonzero((b.weights * on).sum(1) > .6)[0])[0].astype(float) * arm.SMALL; places[s] = np.stack([p[:, 0] + home[0], home[1] - p[:, 2], p[:, 1]], 1)
    mid = (places['Left'].mean(0) + places['Right'].mean(0)) / 2
    for s, p in places.items():
        glass = np.array([moves.on_pane(x, 0, n)[1] for x in p[:, 0]]); m = moves.pressed(p[:, 0] - mid[0], p[:, 2] - mid[2], p[:, 1] - glass); h, w = m.shape[:2]
        i = bpy.data.images.new(f'print_{s}', w, h, float_buffer=True, is_data=True); i.pixels.foreach_set(np.concatenate([m, np.zeros((h, w, 1)), np.ones((h, w, 1))], -1).astype(np.float32).ravel()); i.update(); i.pack(); images.append(i)
    head = b.names.index('Head'); mouth = (P[0, head] + R[0, head] @ b.rest_R[head].T @ moves.MOUTH) * arm.SMALL; breath_at = mouth[0] + home[0] - mid[0], mouth[1] - .004 - mid[2]
    pane = next(o for o, _, side in DOORS if side == 0 and o.name.startswith('door')); m = pane.material_slots[0].material.copy(); dressed(pane, m); nt, l = m.node_tree.nodes, m.node_tree.links
    out = next(q for q in nt if q.type == 'OUTPUT_MATERIAL'); clear = out.inputs['Surface'].links[0].from_socket
    def node(kind, *into, **k):
        q = nt.new('ShaderNode' + kind); [setattr(q, a, v) for a, v in k.items()]
        for i, v in enumerate(into):
            if hasattr(v, 'node'): l.new(v, q.inputs[i])
            elif v is not None: q.inputs[i].default_value = v
        return q
    calc = lambda op, *v, **k: node('Math', *v, operation=op, **k).outputs[0]; value = lambda: nt.new('ShaderNodeValue')
    corner, way, outward = (nt.new('ShaderNodeCombineXYZ') for _ in range(3)); off = node('VectorMath', node('NewGeometry').outputs['Position'], corner.outputs[0], operation='SUBTRACT').outputs[0]
    x, y = (node('VectorMath', off, q.outputs[0], operation='DOT_PRODUCT').outputs['Value'] for q in (way, outward)); z = node('SeparateXYZ', off).outputs[2]; inner = calc('LESS_THAN', y, .0004)
    uv = node('CombineXYZ', calc('ADD', calc('DIVIDE', x, moves.FIELD[0]), .5), calc('ADD', calc('DIVIDE', z, moves.FIELD[1]), .5)).outputs[0]; skins, marks, values = [], [], []
    for i in images:
        both = node('SeparateColor', node('TexImage', uv, image=i, extension='CLIP').outputs[0]).outputs; skin, mark = value(), value(); values += [skin, mark]
        skins.append(calc('MULTIPLY', both[0], skin.outputs[0])); marks.append(calc('MULTIPLY', calc('ADD', calc('MULTIPLY', both[0], calc('SUBTRACT', .7, calc('MULTIPLY', skin.outputs[0], .7))), calc('MULTIPLY', both[1], .3)), mark.outputs[0]))
    dx, dz = calc('DIVIDE', calc('SUBTRACT', x, breath_at[0]), .0105), calc('DIVIDE', calc('SUBTRACT', z, breath_at[1]), .0085); far = calc('SQRT', calc('ADD', calc('MULTIPLY', dx, dx), calc('MULTIPLY', dz, dz)))
    soft = node('MapRange', far, 1., .1, 0., 1., interpolation_type='SMOOTHSTEP').outputs[0]; grain = node('MapRange', node('TexNoise', off, None, 1800., 3.).outputs[0], .36, .62, .55, 1.).outputs[0]; blow = value(); values.append(blow)
    fog = calc('MULTIPLY', calc('MULTIPLY', soft, grain), blow.outputs[0]); skin, mark = calc('ADD', *skins), calc('ADD', *marks)
    def laid(under, colour, strength, much):                # a thin layer that shines a little of itself: the lamps in here would leave it black behind her hands
        e = node('Emission', (*colour, 1), strength); return node('MixShader', calc('MULTIPLY', calc('MULTIPLY', much, inner), 1., use_clamp=True), under, e.outputs[0]).outputs[0]
    top = laid(clear, (.80, .84, .92), .12, calc('MULTIPLY', mark, .5)); top = laid(top, (.86, .88, .95), .30, calc('MULTIPLY', fog, .42)); top = laid(top, (1, .60, .42), .28, calc('MULTIPLY', skin, .15)); l.new(top, out.inputs['Surface'])
    PRINTS[:] = [(values, corner, way, outward, mid)]


def touched(picture, degrees):
    """how strong her palms and her breath show on the pane, and where the pane is"""
    for values, corner, way, outward, mid in PRINTS:
        for q, v in zip(values, (*moves.print_of('Left', picture), *moves.print_of('Right', picture), moves.mist(picture))): q.outputs[0].default_value = v
        h, _, out = moves.panel(0, degrees); along = np.array((-out[1], out[0])); f = floors.FLOORS['cabinet'].middle; p = h - .0008 * out; p = p + along * (f[0] + mid[0] - p[0]) / along[0]
        for node, v in ((corner, (*p, f[2] + mid[2])), (way, (*along, 0)), (outward, (*out, 0))):
            for i in range(3): node.inputs[i].default_value = float(v[i])


def showcase_moves(picture, pose):
    """the doors, the little lamps, the room going dark, the flame over her heart"""
    angles = swing_doors(picture, pose); touched(picture, angles[0]); t = picture / song.FPS; total = 0
    for i, (f, at, rest, glow) in enumerate(LITTLE):
        k = moves.little(i, picture); total += k / len(LITTLE); live = 1 + .10 * math.sin(9.1 * t + 1.9 * i) + .07 * math.sin(23.3 * t + 2.3 * i)
        f.hide_render = glow.hide_render = not k; f.matrix_world = at @ Matrix.Diagonal((1.35 * k * (2 - live),) * 2 + (1.5 * k * live, 1)) @ rest; glow.data.energy = .016 * k * live
    dim = moves.dark(picture)
    for q, full, keep in DIMS:
        v = full * (1 - dim * (1 - keep))
        if hasattr(q, 'energy'): q.energy = v
        else: q.default_value = v
    for o, full in SOFT: o.data.energy = full * (1 - .2 * dim)
    for i, o in enumerate(KEYS): o.data.energy = .085 * total * (.35 + .65 * dim) * (1 + .09 * math.sin(8.3 * t + 2.1 * i) + .06 * math.sin(19.7 * t + i))
    for glow, image, soft, P, names, first in HEART:
        bright, right, up = moves.wander(picture); glow.hide_render = image.hide_render = not bright
        if not bright: continue
        f = floors.FLOORS['cabinet']; k = min(max((picture if pose is None else pose) - first, 0), len(P) - 1); warm = moves.tender(picture); size, lean = moves.flame(picture)
        at = Vector(f.middle) + Vector(moves.heart(P[k], names, f.home['aboli'])) + Vector((right, 0, up))
        glow.location = at + Vector((0, -.017, -.006)); glow.data.energy = .0042 * bright * size * (1 + 1.7 * warm)
        image.location = Vector(moves.mirrored(at, 0, angles[0])); image.rotation_euler = aim(soft, image.location, at, .0043 * size, .0088 * size, lean); image.data.energy = .033 * bright * (1 + .55 * warm)
    hub = bpy.data.objects.get('hub'); lift = moves.faces(picture)
    for o in LIFTS:
        if hub and not o.light_linking.receiver_collection:          # stage.py has hung the women on the hub by now
            dolls = bpy.data.collections.new('dolls'); [dolls.objects.link(q) for q in hub.children_recursive if q.type == 'MESH']; o.light_linking.receiver_collection = dolls
        o.hide_render = not lift or not o.light_linking.receiver_collection; o.data.energy = .20 * lift
    for pane, soft in GLINT:
        pane.hide_render = not moves.sheen(picture); at = Vector(moves.sheen_at(picture)); pane.location = Vector(moves.mirrored(at, 0, moves.doors(picture)[0]))          # as if the pane didn't shiver: so the reflection does
        pane.rotation_euler = aim(soft, pane.location, at, .006, .032, tilt=-32); pane.data.energy = .085 * moves.sheen(picture)


def door_beam(picture):
    wide = moves.doorway(picture)
    for beam, others in BEAM:
        beam.hide_render = not wide; beam.data.size = max(wide, .001); beam.data.energy = 11.0 * wide * beam.data.size_y
        for q, full in others: q.energy = full * (1 - .6 * min(wide / .1, 1))


def fireworks():
    """one copy of its model and one lamp outside the window for every burst; flicker() opens them"""
    whole = {}
    for kind in sparks.COLOR:                               # the model's 1170 sparks become one object, so that a burst is one thing to move
        c = model(f'firework_{kind}'); parts = [o for o in c.objects if o.type == 'MESH']; bpy.context.scene.collection.children.link(c); bpy.context.view_layer.update()
        one = parts[0]; one.data = one.data.copy()          # its sparks share one mesh, which join would overwrite under the others
        with bpy.context.temp_override(active_object=one, selected_objects=parts, selected_editable_objects=parts): bpy.ops.object.join()
        bpy.context.view_layer.update(); me = whole[kind] = one.data; me.transform(one.matrix_world); bpy.context.scene.collection.children.unlink(c)
        n, l = me.materials[0].node_tree.nodes, me.materials[0].node_tree.links; b = next(x for x in n if x.type == 'BSDF_PRINCIPLED'); own, k = n.new('ShaderNodeObjectInfo'), n.new('ShaderNodeMath'); k.operation = 'MULTIPLY'; k.inputs[1].default_value = 26; l.new(own.outputs['Alpha'], k.inputs[0]); l.new(k.outputs[0], b.inputs['Emission Strength'])          # each burst has its own brightness
    for i, s in enumerate(sparks.SHOW):
        o = bpy.data.objects.new('burst', whole[s.kind]); o.rotation_euler = (.7 * i, 1.1 * i, 2.3 * i); o.hide_render = True; bpy.context.scene.collection.objects.link(o)
        BURSTS[s] = (o, lamp('AREA', (.62 + .10 * (s.at[0] - 2), 1.45, 1.75), 0, sparks.COLOR[s.kind], .22, (.45, .05, 0)))          # its light on the mirror comes from just outside, past the window bars


def whirl_lane():
    """The house fronts across the lane and down each side. Their windows start several metres beyond the dancers.
    Use the same street as door_lane(), seen from the porch, .76 m below the tabletop."""
    return [put('street', at, turn) for at, turn in (((3.2, .8, -1.14), 180), ((1.1, -5.8, -1.14), 90), ((-1.1, .7, -1.14), -90))]


def show_lane(houses, picture):
    for o in houses: o.hide_render = not (song.picture_of(95) <= picture < song.picture_of(96))


def doorstep():
    """the porch before the house door, at night: the floor he left half done. Its middle is the room's zero. -> where the flames are"""
    put('doorstep'); put('bowls'); put('sandals', (.640, .300, 0), -12); flames = []
    for x, y, r in ((-.455, .130, 200), (-.520, .020, 175), (-.470, .400, 250), (.235, .405, 285), (.560, .175, 340), (.505, -.075, 20), (-.215, .400, 262), (-.560, -.130, 190)):
        put('diya', (x, y, 0), r); a = math.radians(r); flames.append((x + .039 * math.cos(a), y + .039 * math.sin(a), .042))
    rnd = random.Random(11)
    for x, y in ((-.395, .180), (-.245, .330), (.232, .330), (.420, .165), (.385, -.030), (-.440, -.060), (.015, .400)): put('marigold', (x, y, .012), rnd.uniform(0, 360), rnd.uniform(.9, 1.1), (rnd.uniform(-22, 22), rnd.uniform(-22, 22)))
    for x in (-.478, .478):                                 # garlands hang down along both posts, the last flower a little above the floor
        for i in range(52): put('marigold', (x + rnd.uniform(-.003, .003), .408 + rnd.uniform(-.003, .003), .125 + .0265 * i), rnd.uniform(0, 360), rnd.uniform(.92, 1.06), (rnd.uniform(-28, 28), rnd.uniform(-28, 28)))
    LANE[:] = whirl_lane(); chakri(); strew(); return flames


class Strewn:
    """the loose colour: nine fine skins that follow rangoli.py's heights and wear its colours, and on them grains.py's grains.
    All of it is Sculta's: the skins' corners are moved, and its one grain is copied into one mesh of powder.MOST grains"""
    def __init__(self):
        c = model('powder'); S = bpy.context.scene.collection
        rangoli._write = lambda text, mask=[]: mask[0] if mask else mask.append(powder.writing()) or mask[0]          # Blender has no Pillow
        self.pictures = 0; look = self.ground_look(); self.skins = []
        for o in sorted((o for o in c.objects if o.name.startswith('ground_')), key=lambda o: o.name):
            me = o.data = o.data.copy(); smooth(me); me.materials[0] = look; rest = np.empty(len(me.vertices) * 3, 'f4'); me.vertices.foreach_get('co', rest); rest = rest.reshape(-1, 3); S.objects.link(o)
            self.skins.append((me, rest, rest[:, 0] + o.location.x, rest[:, 1] + o.location.y))
        self.grain, self.shape = self.heap(next(o for o in c.objects if o.name.startswith('grain'))); S.objects.link(self.grain)
        self.tracks = powder.tracks(); self.loose = powder.Loose(self.tracks); self.shown = None; self.maps = None

    def ground_look(self):
        m = bpy.data.materials.new('powder_map'); m.use_nodes = True; n, l = m.node_tree.nodes, m.node_tree.links; b = n['Principled BSDF']
        at = n.new('ShaderNodeNewGeometry'); uv = n.new('ShaderNodeMapping'); uv.vector_type = 'TEXTURE'; uv.inputs['Location'].default_value = (rangoli.X0, rangoli.Y1 - rangoli.SPAN, 0); uv.inputs['Scale'].default_value = (rangoli.SPAN, rangoli.SPAN, 1)
        i = self.texture = n.new('ShaderNodeTexImage'); i.extension = 'CLIP'; cut = n.new('ShaderNodeMath'); cut.operation = 'GREATER_THAN'; cut.inputs[1].default_value = .5
        l.new(at.outputs['Position'], uv.inputs['Vector']); l.new(uv.outputs['Vector'], i.inputs['Vector']); l.new(i.outputs['Color'], b.inputs['Base Color']); l.new(i.outputs['Alpha'], cut.inputs[0]); l.new(cut.outputs[0], b.inputs['Alpha'])
        crumbs = n.new('ShaderNodeTexNoise'); crumbs.inputs['Scale'].default_value = 1100; crumbs.inputs['Detail'].default_value = 3; bp = n.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = 1; bp.inputs['Distance'].default_value = .0022
        l.new(at.outputs['Position'], crumbs.inputs['Vector']); l.new(crumbs.outputs[0], bp.inputs['Height']); l.new(bp.outputs['Normal'], b.inputs['Normal'])
        b.inputs['Roughness'].default_value = 1; b.inputs['Specular IOR Level'].default_value = .1; b.inputs['Sheen Weight'].default_value = .1
        return m

    def paint(self, rgba):
        """a new picture every time: Cycles keeps what it once loaded (persistent data) and doesn't see new pixels in an old one"""
        old = self.texture.image; self.pictures += 1; i = bpy.data.images.new(f'powder_{self.pictures}', rangoli.SIZE, rangoli.SIZE, alpha=True); i.colorspace_settings.name = 'Non-Color'; i.alpha_mode = 'CHANNEL_PACKED'
        i.pixels.foreach_set(np.ascontiguousarray(rgba).ravel()); i.update(); self.texture.image = i
        if old: bpy.data.images.remove(old)

    def heap(self, grain):
        """Sculta's grain, powder.MOST times in one mesh -> the object, and the corners of one grain (radius 1)"""
        S = bpy.context.scene.collection; one = grain.copy(); one.data = grain.data.copy(); S.objects.link(one); bpy.context.view_layer.objects.active = one; one.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.mesh.remove_doubles(threshold=1e-4); bpy.ops.object.mode_set(mode='OBJECT')          # glTF cuts it into single faces
        smooth(one.data); shape = np.array([v.co for v in one.data.vertices], 'f4')
        def times(o, n):
            more = [o]
            for _ in range(n - 1): q = o.copy(); q.data = o.data.copy(); S.objects.link(q); more.append(q)
            meshes = [q.data for q in more[1:]]
            with bpy.context.temp_override(active_object=o, selected_editable_objects=more): bpy.ops.object.join()
            for me in meshes: bpy.data.meshes.remove(me)
        times(one, 250); times(one, powder.MOST // 250); S.objects.unlink(one)
        me = one.data; col = me.attributes.new('colour', 'FLOAT_COLOR', 'POINT'); m = bpy.data.materials.new('powder_grains'); m.use_nodes = True; n, l = m.node_tree.nodes, m.node_tree.links; b = n['Principled BSDF']
        a = n.new('ShaderNodeAttribute'); a.attribute_name = col.name; l.new(a.outputs['Color'], b.inputs['Base Color']); b.inputs['Roughness'].default_value = 1; b.inputs['Specular IOR Level'].default_value = .1
        me.materials[0] = m; return one, shape

    def lie(self, pose, dance=None):
        """as it is when the dolls show the pose of this picture"""
        if (pose, dance) == self.shown: return
        self.shown = pose, dance; h, c = rangoli.at(pose, list(self.tracks.values()))
        if self.maps is None or not (np.array_equal(h, self.maps[0]) and np.array_equal(c, self.maps[1])):
            self.maps = h, c; self.skin, rgba = powder.maps(h, c); self.paint(rgba)
            for me, rest, x, y in self.skins:
                co = rest.copy(); co[:, 2] += powder.height(self.skin, x, y); me.vertices.foreach_set('co', co.ravel()); me.update()
        places, colour, size = self.loose.at(pose, dance); n, k = len(size), len(self.shape); places = places.copy(); places[:, 2] += np.maximum(powder.height(self.skin, places[:, 0], places[:, 1]), 0)          # they lie on the powder
        co = np.zeros((powder.MOST, k, 3), 'f4'); co[..., 2] = -.05; co[:n] = places[:, None] + size[:, None, None] * self.shape          # those not thrown yet wait under the floor
        hue = np.ones((powder.MOST, k, 4), 'f4'); table = np.array([(0, 0, 0), *rangoli.COLOURS[1:]], 'f4'); hue[:n, :, :3] = table[colour][:, None]
        me = self.grain.data; me.vertices.foreach_set('co', co.ravel()); me.attributes['colour'].data.foreach_set('color', hue.ravel()); me.update()


def smooth(me):
    """forgets the normals the file brought: they are wrong once a corner has moved"""
    if 'custom_normal' in me.attributes: me.attributes.remove(me.attributes['custom_normal'])
    me.shade_smooth()


def strew(): s = Strewn(); POWDER[:] = [s, clouds.Air(s)]          # what lies on the floor, what hangs in the air


def chakri():
    """the ground spinner beside the whirl: the coil, two rings of its sparks (one turned against the other, so that they flicker) and its light"""
    x, y = moves.SPINNER; coil = put('chakri', (x, y, 0)); rings = [put('chakri_sparks', (x, y, 0)) for _ in range(2)]
    glow = lamp('POINT', (x, y, .022), 0, (1, .60, .22), .02)
    looks = {o.data.materials[0] for o in bpy.data.collections['chakri_sparks'].objects if o.type == 'MESH'}
    CHAKRI[:] = [(coil, *rings, glow, [(e, e.default_value) for e in (next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED').inputs['Emission Strength'] for m in looks)])]


def spin(picture):
    """it lies there from the last chorus on; before that, other dances have their feet at this spot"""
    for coil, ring, other, glow, looks in CHAKRI:
        _, _, turned, bright = moves.spinner(picture); coil.hide_render = picture < song.picture_of(moves.fugdi.BAR); coil.rotation_euler.z = turned
        ring.rotation_euler.z = turned; other.rotation_euler.z = -.6 * turned + 2.4 * (picture % 5); ring.scale = (.45 + .55 * bright,) * 3; other.scale = (.34 + .46 * bright,) * 3
        ring.hide_render = other.hide_render = glow.hide_render = not bright
        for e, full in looks: e.default_value = full * bright
        glow.data.energy = .55 * bright * (1 + .16 * math.sin(2.3 * picture) + .10 * math.sin(5.1 * picture))


# ---- surfaces: scanned wood and cloth, tiny scratches and dust ----
def surface(m, pic=None, size=.5, turn=0, tint=None, rough=None, bump=.25, scratch=0, coat=0, sheen=0, keep=1.0, even=False, shine=None, grain=0):
    n, l = m.node_tree.nodes, m.node_tree.links; b = next(x for x in n if x.type == 'BSDF_PRINCIPLED')
    co = n.new('ShaderNodeTexCoord'); mp = n.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (1 / size,) * 3; mp.inputs['Rotation'].default_value = [math.radians(a) for a in (turn if isinstance(turn, tuple) else (0, 0, turn))]
    l.new(co.outputs['Object'], mp.inputs['Vector'])
    def img(kind, raw):
        i = n.new('ShaderNodeTexImage'); i.image = bpy.data.images.load(str(TEXTURES / f'{pic}_{kind}.jpg'), check_existing=True); i.projection = 'BOX'; i.projection_blend = .25
        if raw: i.image.colorspace_settings.name = 'Non-Color'
        l.new(mp.outputs['Vector'], i.inputs['Vector']); return i
    if pic:
        if keep:
            c = img('Diffuse', False); h = n.new('ShaderNodeMix'); h.data_type = 'RGBA'; h.blend_type = 'MULTIPLY'; h.inputs['Factor'].default_value = 1
            l.new(c.outputs['Color'], h.inputs[6]); h.inputs[7].default_value = (*(tint or (1, 1, 1)), 1); l.new(h.outputs[2], b.inputs['Base Color'])
        nm = n.new('ShaderNodeNormalMap'); nm.inputs['Strength'].default_value = bump; l.new(img('nor_gl', True).outputs['Color'], nm.inputs['Color']); l.new(nm.outputs['Normal'], b.inputs['Normal'])
    r0 = rough if rough is not None else b.inputs['Roughness'].default_value
    z = n.new('ShaderNodeTexNoise'); z.inputs['Scale'].default_value = 38; z.inputs['Detail'].default_value = 9; l.new(co.outputs['Object'], z.inputs['Vector'])
    mr = n.new('ShaderNodeMapRange'); mr.inputs['To Min'].default_value = r0 * (.97 if even else .72); mr.inputs['To Max'].default_value = min(1, r0 * (1.03 if even else 1.45) + .01); mr.inputs['From Min'].default_value = .3; mr.inputs['From Max'].default_value = .72
    l.new(z.outputs['Fac' if 'Fac' in z.outputs else 0], mr.inputs['Value']); l.new(mr.outputs['Result'], b.inputs['Roughness'])
    if scratch:
        w = n.new('ShaderNodeTexNoise'); w.inputs['Scale'].default_value = 900; q = n.new('ShaderNodeMapping'); q.inputs['Scale'].default_value = (1, .03, 1); l.new(co.outputs['Object'], q.inputs['Vector']); l.new(q.outputs['Vector'], w.inputs['Vector'])
        bp = n.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = scratch; bp.inputs['Distance'].default_value = .0002; l.new(w.outputs[0], bp.inputs['Height']); l.new(bp.outputs['Normal'], b.inputs['Normal'])
    if grain:                                               # powder: crumbs, and small lumps between them
        fine, lumps, add, bp = n.new('ShaderNodeTexNoise'), n.new('ShaderNodeTexNoise'), n.new('ShaderNodeMath'), n.new('ShaderNodeBump'); fine.inputs['Scale'].default_value = 1500; lumps.inputs['Scale'].default_value = 170; lumps.inputs['Detail'].default_value = 8
        for q in (fine, lumps): l.new(co.outputs['Object'], q.inputs['Vector'])
        l.new(fine.outputs[0], add.inputs[0]); l.new(lumps.outputs[0], add.inputs[1]); l.new(add.outputs[0], bp.inputs['Height']); bp.inputs['Strength'].default_value = grain; bp.inputs['Distance'].default_value = .0016; l.new(bp.outputs['Normal'], b.inputs['Normal'])
    b.inputs['Coat Weight'].default_value = coat; b.inputs['Coat Roughness'].default_value = .08; b.inputs['Sheen Weight'].default_value = sheen
    if shine is not None: b.inputs['Specular IOR Level'].default_value = shine
    return b


LOOKS = dict(walnut=dict(pic='natural_walnut_veneer', size=.55, turn=(0, 90, 0), tint=(.50, .27, .17), bump=.12, coat=.6, rough=.32), teak=dict(pic='lacquered_cherry_wood', size=.9, turn=90, tint=(2.3, 1.55, 1.1), bump=.2, coat=.35, rough=.36),
    window_wood=dict(pic='black_walnut_veneer_02', size=.6, turn=(0, 90, 0), tint=(.42, .28, .22)), paint_green=dict(pic='painted_plaster_wall', size=1.3, keep=0, bump=.35, rough=.32), paint_cream=dict(pic='painted_plaster_wall', size=1.3, keep=0, bump=.4, rough=.5),
    curtain=dict(pic='rough_linen', size=.10, keep=0, bump=.7, sheen=.5, rough=.72), silk_peacock=dict(pic='crepe_satin', size=.16, keep=0, bump=.22, rough=.50, even=True, shine=.22), silk_rani=dict(pic='crepe_satin', size=.05, keep=0, bump=.3), zari=dict(scratch=.5), radio_red=dict(coat=.8), lacquer_red=dict(coat=1), lacquer_yellow=dict(coat=1), lacquer_green=dict(coat=1), velvet_blue=dict(pic='velour_velvet', size=.2, keep=0, bump=.5, sheen=1, rough=.9), velvet_red=dict(pic='velour_velvet', size=.12, keep=0, bump=.5, sheen=.12, rough=.95, even=True),
    crochet=dict(pic='rough_linen', size=.05, keep=1, tint=(1.0, .92, .78), bump=.6, sheen=.3), speaker_cloth=dict(pic='rough_linen', size=.03, keep=0, bump=1.4), spk_weave=dict(pic='rough_linen', size=.045, keep=0, bump=1.3, sheen=.25, rough=.85), thread_gold=dict(scratch=.3), thread_wine=dict(), thread_dark=dict(), cone_paper=dict(grain=.35), wire_red=dict(grain=.4), wire_yellow=dict(grain=.4), wire_green=dict(grain=.4), wire_blue=dict(grain=.4), solder=dict(scratch=.4), brass=dict(scratch=.18), brass_old=dict(scratch=.4), steel=dict(scratch=.22), chrome=dict(), cast_aluminium=dict(scratch=.3),
    cream_enamel=dict(coat=.7), black_enamel=dict(coat=.5), vinyl=dict(coat=.35, rough=.2), clay=dict(scratch=.5), laddoo=dict(scratch=.6), chakli=dict(scratch=.5), bone_china=dict(coat=1), silver_old=dict(scratch=.3), gold_leaf=dict(scratch=.4),
    **{f'powder_{c}': dict(grain=1, sheen=.1, shine=.1) for c in ('pink', 'yellow', 'white', 'green', 'blue')}, black_stone=dict(pic='painted_plaster_wall', size=.6, keep=0, bump=.12, rough=.27), carved=dict(pic='natural_walnut_veneer', size=.5, turn=(0, 90, 0), tint=(.42, .22, .13), bump=.15, coat=.25, rough=.38), copper=dict(scratch=.3), tile_cream=dict(coat=.3), tile_red=dict(coat=.3), tile_green=dict(coat=.3), leather=dict(scratch=.6), leather_dark=dict(scratch=.7))


POWDERS = dict(pink=rangoli.PINK, yellow=rangoli.MARIGOLD, white=rangoli.WHITE, green=rangoli.TEAL, blue=rangoli.BLUE)


def dress():
    for m in list(bpy.data.materials):
        key = m.name.split('.')[0]; b = next((x for x in m.node_tree.nodes if x.type == 'BSDF_PRINCIPLED'), None) if m.use_nodes else None
        if not b: continue
        if key in LOOKS: surface(m, **LOOKS[key])
        if LANE and key.startswith('bulb_'):          # the low spinning camera streaks the strings behind their faces
            b.inputs['Emission Strength'].default_value = 3.5 if key == 'bulb_warm' else 1.5
        if key.startswith('powder_') and key[7:] in POWDERS: b.inputs['Base Color'].default_value = (*rangoli.COLOURS[POWDERS[key[7:]]], 1)          # bowls and spills in the colours of his drawing
        if key in ('marigold', 'marigold_deep', 'paper_orange', 'paper_yellow', 'paper_pink', 'laddoo'): b.inputs['Subsurface Weight'].default_value = .12; b.inputs['Subsurface Radius'].default_value = (.0016, .0007, .0002); b.inputs['Subsurface Scale'].default_value = 1
        if key == 'label':
            n, l = m.node_tree.nodes, m.node_tree.links; co = n.new('ShaderNodeTexCoord'); i = n.new('ShaderNodeTexImage'); i.image = bpy.data.images.load(str(MODELS / 'label.png')); l.new(co.outputs['Generated'], i.inputs['Vector']); l.new(i.outputs['Color'], b.inputs['Base Color'])
        if key == 'flame':   # blue at the foot, white-gold in the middle, orange at the tip
            n, l = m.node_tree.nodes, m.node_tree.links; co = n.new('ShaderNodeTexCoord'); sp = n.new('ShaderNodeSeparateXYZ'); cr = n.new('ShaderNodeValToRGB'); l.new(co.outputs['Generated'], sp.inputs[0]); l.new(sp.outputs['Z'], cr.inputs[0])
            e = cr.color_ramp.elements; e[0].position = 0; e[0].color = (.10, .16, .9, 1); e[1].position = 1; e[1].color = (1, .22, .02, 1)
            for p, c in ((.12, (.9, .42, .10, 1)), (.38, (1, .72, .30, 1)), (.7, (1, .50, .10, 1))): x = e.new(p); x.color = c
            l.new(cr.outputs[0], b.inputs['Emission Color']); b.inputs['Emission Strength'].default_value = 9


def burn(flames):
    for i, f in enumerate(flames): o = lamp('POINT', (f[0], f[1], f[2] + .004), .24, (1, .50, .16), .006); FLAMES.append((o, .24, i))


def sky(low, high, power, *between):
    """what is all around, from the ground up"""
    w = bpy.context.scene.world = bpy.data.worlds.new('w'); w.use_nodes = True; n, l = w.node_tree.nodes, w.node_tree.links; co = n.new('ShaderNodeTexCoord'); sp = n.new('ShaderNodeSeparateXYZ'); cr = n.new('ShaderNodeValToRGB'); l.new(co.outputs['Generated'], sp.inputs[0]); l.new(sp.outputs['Z'], cr.inputs[0]); l.new(cr.outputs[0], n['Background'].inputs[0]); n['Background'].inputs[1].default_value = power
    e = cr.color_ramp.elements; e[0].position = 0; e[0].color = low; e[1].position = .75; e[1].color = high
    for q, k in between: x = e.new(q); x.color = k


def light_doorstep():
    """warm light falls out of the open door behind them, blue evening from the lane in front, one soft lamp over the porch"""
    lamp('AREA', (0, 1.75, 1.55), 34, (1, .60, .28), .9, (0, 0, .10)); lamp('AREA', (0, 2.2, 2.2), 20, (1, .62, .32), 1.2, (0, 2.0, 0))          # the room behind the door
    lamp('AREA', (-1.0, -1.25, 1.25), 9, (.36, .50, 1), 1.0, (0, .1, .05)); lamp('AREA', (.95, -.85, 1.30), 15, (1, .70, .42), .45, (0, 0, .06)); sky((.10, .05, .08, 1), (.006, .010, .040, 1), .6, (.2, (.030, .036, .13, 1))); mood(moves.morning, morning_doorstep)


def light_home():
    """a lamp in the room, dusk through the window, strips in the showcase"""
    lamp('AREA', (1.05, -1.0, 1.35), 16, (1, .70, .42), .42, (0, 0, .05)); lamp('AREA', (-1.5, -1.3, .9), 3.2, (.50, .62, 1), .9, (0, 0, .1)).visible_glossy = False
    evening()


def light_speaker():
    """the same evening: one soft lamp above the radio, the valves glowing inside it, blue from the window"""
    evening(); x, y, _ = floors.FLOORS['speaker'].middle
    lamp('AREA', (x + .18, y - .22, .95), 6.5, (1, .76, .52), .5, (x, y, .10)); lamp('AREA', (x - .9, y - .5, .55), 3.0, (.42, .56, 1), .7, (x, y, .08)).visible_glossy = False
    lamp('AREA', (x + .40, y + .52, .42), 3.6, (.34, .48, 1), .35, (x, y + .10, .08))          # the window, grazing the glass of the valves from behind
    for i, (dx, dy, z, power) in enumerate(((-.197, .178, .085, .17), (-.075, .178, .080, .14), (.150, .180, .085, .18), (.228, .175, .10, .10), (-.212, .040, .075, .09), (.214, .130, .080, .09), (0, .150, .060, .12), (-.138, -.112, .075, .035), (.138, -.112, .075, .035), (0, -.130, .055, .05), (-.085, -.118, .040, .03), (.085, -.118, .040, .03))):
        FLAMES.append((lamp('POINT', (x + dx, y + dy, z), power, (1, .42, .10), .008), power, 20 + i))


def evening():
    """what every evening in the room has: the window, the lane, the showcase's strips, the walls behind the camera"""
    lamp('AREA', (.62, 1.3, .95), 9, (.30, .44, 1), .7, (.2, 0, .1)); lamp('POINT', (.80, .80, .78), .9, (1, .52, .14), .03)
    for z in (1.135, .800, .450): lamp('AREA', (CASE.x + .50, .245, z), 2.6, (1, .72, .42), .86, (CASE.x + .50, .40, z - .30), shape='RECTANGLE', size_y=.012)
    lamp('AREA', (2.0, 2.6, 4.2), 90, (.34, .46, 1), 2.4, (2.2, 5.4, 1.0)); lamp('POINT', (2.7, 4.0, -.35), 26, (1, .56, .22), .08); lamp('POINT', (-.5, 4.3, -.2), 20, (1, .56, .22), .08)      # the lane: evening sky and two street lamps
    sky((.20, .075, .10, 1), (.006, .010, .040, 1), .8, (.10, (.13, .06, .16, 1)), (.28, (.030, .036, .13, 1)))
    lamp('AREA', (0, -1.5, 1.55), 16, (1, .62, .34), 1.2, (0, -2.4, .3)); lamp('AREA', (-1.2, -1.2, 1.5), 7, (1, .64, .36), .6, (-2, -1.4, .4)); lamp('AREA', (1.2, -1.2, 1.5), 7, (1, .64, .36), .6, (2, -1.2, .4))      # the three walls behind the camera


def light_mirror():
    """the same evening. The gold frame may gleam in the lamps, but the glass must not show them: it would mirror white panels"""
    light_home(); glass = [o for o in bpy.data.collections['mirror'].objects if o.type == 'MESH' and o.data.materials[0].name.split('.')[0] in ('mirror', 'mirror_edge')]; x, y, _ = floors.FLOORS['mirror'].middle
    for o in glass: bpy.data.collections['mirror'].objects.unlink(o); bpy.context.scene.collection.objects.link(o); o.matrix_world = Matrix.Translation((x, y, 0)) @ o.matrix_world
    lit = bpy.data.collections.new('all but the glass'); [lit.objects.link(o) for o in glass]
    for c in lit.collection_objects: c.light_linking.link_state = 'EXCLUDE'
    for o in bpy.context.scene.objects:
        if o.type == 'LIGHT': o.light_linking.receiver_collection = lit


def light_lantern():
    """the same evening. The lantern's glow is the key on their faces, the blue sky rims them from behind, the lane glows far below"""
    evening(); x, y, z = floors.FLOORS['lantern'].middle
    lamp('AREA', (x - .10, y - .26, z + .34), .75, (1, .66, .34), .16, (x, y, z + .10)); lamp('AREA', (x + .24, y - .22, z + .10), .22, (1, .56, .30), .20, (x, y, z + .09))          # the glow above them, and its bounce
    for dx in (-.34, .34): lamp('AREA', (x + dx, y + .22, z + .24), .25, (.45, .55, 1), .06, (x, y, z + .09))          # rim, weak and narrow: it turned black hair grey-blue
    for px, py, pz, power in ((.3, 3.0, -1.9, 45), (2.6, 3.9, -2.2, 55), (-1.4, 4.1, -2.2, 40), (1.4, 2.1, -2.3, 20)): lamp('POINT', (px, py, pz), power, (1, .56, .22), .10)          # stalls and shops
    lamp('AREA', (1.05, -1.0, 1.35), 6, (1, .70, .42), .42, (0, 0, .05))


def light_label():
    """the same evening; the room's door can open: a narrow warm beam from where it is, behind the camera, across the record"""
    light_home(); others = [(o.data, o.data.energy) for o in bpy.context.scene.objects if o.type == 'LIGHT' and o.data.energy > 1]
    beam = lamp('AREA', MID + Vector((-.62, -.86, .42)), 0, (1, .50, .15), .02, MID + Vector((0, 0, .045)), shape='RECTANGLE', size_y=.22, spread=math.radians(4)); beam.visible_glossy = False
    BEAM[:] = [(beam, others)]


# ---- other light for some pictures only: the last morning, and the title on the record ----
def mood(when, light):
    """light() sets up how it looks in the pictures for which when(picture) is true. Then every lamp there was before is out, no flame burns and nothing glows;
    what light() brought is seen only then. flicker() goes between the two, so that each picture depends on nothing but its number"""
    S = bpy.context.scene; bpy.context.view_layer.update(); lamps = [o for o in S.objects if o.type == 'LIGHT']; night = S.world; before = set(S.objects)
    flames = [o for o in bpy.data.objects if o.type == 'MESH' and o.data.materials and o.data.materials[0] and o.data.materials[0].name.split('.')[0] in ('flame', 'night_sky')]
    glows = [(q, q.default_value) for m in bpy.data.materials if m.use_nodes for b in m.node_tree.nodes if b.type == 'BSDF_PRINCIPLED' for q in (b.inputs['Emission Strength'],) if q.default_value and not q.is_linked]
    day = light(); own = [o for o in S.objects if o not in before]; S.world = night
    for o in own: o.hide_render = True
    MOOD[:] = [(when, lamps, own, flames, glows, night, day)]


def mood_off():
    """first thing in every picture: all as it always is; what moves then hides what it hides"""
    for _, lamps, own, flames, glows, night, day in MOOD:
        for o in (*lamps, *flames): o.hide_render = False
        for o in own: o.hide_render = True
        for q, full in glows: q.default_value = full
        bpy.context.scene.world = night


def mood_on(picture):
    """last thing in every picture"""
    for when, lamps, own, flames, glows, night, day in MOOD:
        if not when(picture): continue
        for o in (*lamps, *flames): o.hide_render = True
        for o in own: o.hide_render = False
        for q, full in glows: q.default_value = 0
        bpy.context.scene.world = day


def plain(name, color, alpha=1., rough=1., grain=0):
    """a matt material of our own. grain: the powder stands in single crumbs, more of them bare the less there is"""
    m = bpy.data.materials.new(name); m.use_nodes = True; n, l = m.node_tree.nodes, m.node_tree.links; b = n['Principled BSDF']
    b.inputs['Base Color'].default_value = (*color, 1); b.inputs['Roughness'].default_value = rough; b.inputs['Specular IOR Level'].default_value = .1; b.inputs['Alpha'].default_value = alpha
    if grain:
        at = n.new('ShaderNodeNewGeometry'); z = n.new('ShaderNodeTexNoise'); z.inputs['Scale'].default_value = 1400; z.inputs['Detail'].default_value = 2; r = n.new('ShaderNodeMapRange'); r.inputs['From Min'].default_value, r.inputs['From Max'].default_value = .28, .42
        a = n.new('ShaderNodeMath'); a.operation = 'MULTIPLY'; a.inputs[1].default_value = alpha; l.new(at.outputs['Position'], z.inputs['Vector']); l.new(z.outputs[0], r.inputs['Value']); l.new(r.outputs[0], a.inputs[0]); l.new(a.outputs[0], b.inputs['Alpha'])
    return m


def copy_of(name, part=None):
    """the mesh object of this model (the one whose name begins with part) as a new object that shares its mesh"""
    o = next(o for o in model(name).objects if o.type == 'MESH' and o.name.startswith(part or '')); bpy.context.view_layer.update(); q = o.copy(); bpy.context.scene.collection.objects.link(q); return q


def dressed(o, material): o.material_slots[0].link = 'OBJECT'; o.material_slots[0].material = material


def prints(steps, height):
    """coloured footprints; height(x, y): how high what she trod on is. Aboli's are rani pink, Mogra's marigold"""
    looks = {}
    for x, y, turn, who, left, fade in steps:
        z = height(x, y)
        if z is None: continue
        o = copy_of('footprint'); o.matrix_world = Matrix.Translation((x, y, z)) @ Matrix.Rotation(math.radians(turn), 4, 'Z') @ Matrix.Diagonal((1.12 if left else -1.12, 1.12, 1, 1)); key = who, round(fade, 1)
        if key not in looks: looks[key] = plain('footprint_powder', rangoli.COLOURS[(rangoli.PINK, rangoli.MARIGOLD)[who]][:3], min(1, .35 + key[1] * .7), grain=1)
        dressed(o, looks[key])


def on_the_doorstep(x, y):
    if .440 < y < .455 or .568 < y < .582: return None          # the step's face, and the gap behind it
    if .452 <= y < .575: return (74 - 11 * math.exp(-(x * 1000 / 210) ** 2)) / 1000 + .0001          # the worn threshold
    if y >= .575: return .0309
    return .0021 if math.hypot(x, y) < .068 or .158 < math.hypot(x, y) < .222 else .0002          # on the powder of the wheel and of his ring, else on the stone


def smoke(wicks, size=1.):
    look = plain('smoke_thread', (.80, .82, .90), .30)
    for i, at in enumerate(wicks):
        o = copy_of('smoke'); o.matrix_world = Matrix.Translation(at) @ Matrix.Rotation(2.4 * i, 4, 'Z') @ Matrix.Scale(size * (1 + .12 * math.sin(3 * i)), 4); dressed(o, look); o.visible_shadow = False


def haze(a, b, wide, high, thick):
    """thin air that shows the beam from a to b: thick in its middle, nothing at its sides and ends"""
    a, b = Vector(a), Vector(b); o = copy_of('haze'); o.matrix_world = Matrix.LocRotScale((a + b) / 2, (b - a).to_track_quat('Y', 'Z'), (wide, (b - a).length, high))
    m = bpy.data.materials.new('haze_air'); m.use_nodes = True; n, l = m.node_tree.nodes, m.node_tree.links; n.remove(n['Principled BSDF']); v = n.new('ShaderNodeVolumePrincipled'); l.new(v.outputs[0], n['Material Output'].inputs['Volume'])
    def math_(op, p, q):
        e = n.new('ShaderNodeMath'); e.operation = op
        for i, x in enumerate((p, q)):
            if isinstance(x, (int, float)): e.inputs[i].default_value = x
            else: l.new(x, e.inputs[i])
        return e.outputs[0]
    sp = n.new('ShaderNodeSeparateXYZ'); l.new(n.new('ShaderNodeTexCoord').outputs['Object'], sp.inputs[0]); d = thick
    for q in sp.outputs: d = math_('MULTIPLY', d, math_('MAXIMUM', math_('SUBTRACT', 1, math_('POWER', math_('MULTIPLY', q, 2), 2)), 0))          # the cube goes from -.5 to .5
    l.new(d, v.inputs['Density']); v.inputs['Color'].default_value = (1, .90, .74, 1); v.inputs['Anisotropy'].default_value = .35; dressed(o, m); o.visible_shadow = False


def morning_sky():
    sky((.34, .30, .30, 1), (.16, .28, .62, 1), .9, (.12, (.62, .48, .40, 1)), (.30, (.34, .46, .78, 1))); return bpy.context.scene.world


def morning_doorstep():
    """the sun stands low behind the house and comes through the open door from one side: long soft shadows of the threshold, the bowls and the lamps; pale blue
    sky in the shade; the lamps have burnt out"""
    sun = (-.95, 1.80, .66); lamp('AREA', sun, 190, (1, .56, .18), .07, (.12, -.05, 0), spread=math.radians(55))
    lamp('AREA', (.55, 1.55, 1.65), 9, (1, .84, .62), .8, (0, .9, 0))          # the room behind the door
    lamp('AREA', (-.45, -1.20, 1.55), 11, (.48, .66, 1), 1.3, (0, .1, 0)); lamp('AREA', (1.25, -.35, .80), 5, (1, .80, .60), .9, (0, .15, .05))          # open sky in front, the sunlit lane beside
    a, b = Vector(sun), Vector((.10, -.02, 0)); haze(a.lerp(b, .40), a.lerp(b, .93), .50, .34, 1.1)
    prints(moves.footsteps(), on_the_doorstep)
    smoke([(x + .039 * math.cos(math.radians(r)), y + .039 * math.sin(math.radians(r)), .0285) for x, y, r in ((-.455, .130, 200), (.235, .405, 285), (.505, -.075, 20), (-.215, .400, 262))])
    return morning_sky()


def morning_cabinet():
    """the same morning behind the glass: the sun through the window finds them from one side, the sky fills the shade, the little lamps have burnt out"""
    x, y, z = floors.FLOORS['cabinet'].middle
    near = (lamp('AREA', (x + .42, y - .30, z + .30), 2.1, (1, .63, .30), .09, (x, y, z + .085)),          # the sun
            lamp('AREA', (x + .19, y + .055, z + .19), .16, (1, .66, .32), .035, (x, y - .02, z + .10)),       # its gold on hair and shoulders
            lamp('AREA', (x - .55, y - .42, z + .24), 1.1, (.56, .70, 1), .45, (x, y, z + .08)),               # pale blue shade
            lamp('AREA', (x - .02, y - .13, z - .005), .035, (1, .80, .60), .14, (x, y, z + .11)))             # light back from the shelf, under their chins
    for o in near: o.visible_transmission = False
    far = (lamp('AREA', (.55, 1.05, 1.12), 48, (1, .62, .27), .14, (-1.75, -1.35, .30)),          # the sun across the room, on its far walls
           lamp('AREA', (.62, 1.3, .95), 30, (.66, .80, 1), .7, (.2, 0, .1)), lamp('AREA', (-1.9, -.75, 1.05), 13, (.70, .80, 1), .8, (x, y, z)), lamp('AREA', (0, -1.25, 1.55), 15, (1, .86, .68), 1.2, (-.6, -2.2, .3)))
    for o in PANES:
        for q in (*near, *far): q.light_linking.receiver_collection = o
    haze((.55, 1.0, 1.10), (-.80, -.55, .50), .45, .40, .55)
    top = z - .0165
    prints(moves.footsteps(moves.SHELF, (99, 99)), lambda x, y: top + .0004)
    smoke([tuple(foot.translation + Vector((0, 0, .002))) for _, foot, _, _ in LITTLE[::2]], .7)
    return morning_sky()


def light_record():
    """the evening as ever. In the title's pictures only one little flame on the record, beside the label"""
    light_home(); TITLE.clear()
    def one_flame():
        foot = MID + Vector((-.094, -.004, .0006)); at = Matrix.Translation(foot) @ Matrix.Scale(.55, 4)
        for part in model('diya').objects:
            if part.type != 'MESH': continue
            q = part.copy(); bpy.context.scene.collection.objects.link(q); bpy.context.view_layer.update(); q.matrix_world = at @ part.matrix_world; TITLE.append(q)
            if part.name.split('.')[0] == 'flame':                     # its own: every other flame's glow is put out
                m = part.data.materials[0].copy(); dressed(q, m); next(b for b in m.node_tree.nodes if b.type == 'BSDF_PRINCIPLED').inputs['Emission Strength'].default_value = 3.5
        flame = foot + Vector((.039 * .55, 0, .036))
        TITLE.append(lamp('POINT', flame + Vector((.004, 0, .012)), .050, (1, .58, .24), .006))
        TITLE.append(lamp('AREA', MID + Vector((-.06, .02, .17)), .060, (1, .72, .46), .06, MID))          # its light given back by the room, so that every letter reads
        TITLE.append(lamp('AREA', MID + Vector((.30, .34, .16)), .16, (.34, .46, 1), .10, MID))          # a blue line along the grooves from the window
        sky((.004, .004, .012, 1), (.002, .003, .014, 1), 1.0); return bpy.context.scene.world
    mood(moves.title, one_flame)


def flicker(picture, pose=None, dance=None):
    """everything that changes from picture to picture. pose: the picture whose pose the dolls show (at 12 poses a second it is held); dance: the one being filmed"""
    t = picture / song.FPS; mood_off(); swing_arm(picture); spin(picture); door_beam(picture); show_lane(LANE, picture)
    for p in POWDER: p.lie(picture if pose is None else pose, dance)
    for a in MIST: a.default_value = .45 * moves.breath(picture)
    for o in [o for o in bpy.context.scene.objects if PANES and o.type == 'LIGHT' and o.parent and not o.light_linking.receiver_collection]:
        o.light_linking.receiver_collection = PANES[0]
        if o.data.type == 'AREA' and o.data.size > .1: SOFT.append((o, o.data.energy))          # stage.py's soft one that travels with them
    showcase_moves(picture, pose)
    for o, power, i in FLAMES: o.data.energy = power * (1 + .10 * math.sin(9.3 * t + 1.7 * i) + .07 * math.sin(21.7 * t + 2.9 * i))
    for me, rest, give, up in CLOTH: me.vertices.foreach_set('co', (rest + np.outer(give * drum.push(picture) / 1000, up)).astype(np.float32).ravel()); me.update()
    for me, rest, tail in TAILS_UP: me.vertices.foreach_set('co', tails.swung(rest, tail, song.beat_at(picture, tails.lantern.BAR)).astype(np.float32).ravel()); me.update()
    now = {b[0]: b[1:] for b in sparks.alive(picture)}
    for s, (o, glow) in BURSTS.items():
        size, sunk, bright = now.get(s, (0, 0, 0)); o.hide_render = not bright; o.scale = (max(1e-4, size * s.wide),) * 3; o.location = (s.at[0], s.at[1], s.at[2] - sunk); o.color = (1, 1, 1, bright); glow.data.energy = 26 * bright; glow.hide_render = not bright
    mood_on(picture)


def straight(ob):
    """moves evenly between its key pictures, and on beyond them"""
    act = ob.animation_data.action
    for c in (act.fcurves if hasattr(act, 'fcurves') else act.layers[0].strips[0].channelbags[0].fcurves):
        c.extrapolation = 'LINEAR'
        for k in c.keyframe_points: k.interpolation = 'LINEAR'


def quaternions(R):
    """turns (F, 3, 3) as Blender's quaternions, without sudden changes of sign"""
    q = np.array([Matrix(m.tolist()).to_quaternion() for m in R])
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0: q[i] = -q[i]
    return q


def keys(ob, first, tracks, held=None):
    """tracks: {Blender's name of a value: (F, N)}, one row per picture from `first` on, straight lines between. held (F,): which row each picture
    shows instead (shots.held); a new pose begins half a picture early, because the lens opens before the picture's own moment and would still see the old one"""
    k = None if held is None else np.unique(held)
    act = bpy.data.actions.new(ob.name); ob.animation_data_create().action = act
    if hasattr(act, 'fcurves'): new = lambda path, i: act.fcurves.new(path, index=i)
    else: slot = act.slots.new(ob.id_type, ob.name); bag = act.layers.new('l').strips.new(type='KEYFRAME').channelbag(slot, ensure=True); ob.animation_data.action_slot = slot; new = lambda path, i: bag.fcurves.new(path, index=i)
    for path, V in tracks.items():
        fr = np.arange(first, first + len(V)) if k is None else first + k - .5
        if k is not None: V = V[k]
        for i in range(V.shape[1]): c = new(path, i); c.keyframe_points.add(len(fr)); c.keyframe_points.foreach_set('co', np.c_[fr, V[:, i]].astype(np.float32).ravel()); c.keyframe_points.foreach_set('interpolation', [1 if k is None else 0] * len(fr)); c.update()


def ground(floor):
    """the dancers and everything that rides with them hang from this point, the middle of their floor. The record turns once per bar, at the same angle at the start of every bar"""
    S = bpy.context.scene; hub = bpy.data.objects.new('hub', None); hub.location = floor.middle; S.collection.objects.link(hub); bpy.context.view_layer.update(); back = hub.matrix_world.inverted()
    if not floor.spins: return hub
    for o in TITLE: m = o.matrix_world.copy(); o.parent = hub; o.matrix_parent_inverse = back; o.matrix_world = m
    for o in list(bpy.data.collections['turntable'].objects):
        if o.name.split('.')[0] in TURNS: o.parent = hub; o.matrix_parent_inverse = back
    for f in (0, song.PICTURES): hub.rotation_euler.z = float(floor.turned(song.beat_at(f))); hub.keyframe_insert('rotation_euler', index=2, frame=f)
    straight(hub); return hub


FURNISH = dict(home=(home, light_record), deck=(deck, light_home), doorstep=(doorstep, light_doorstep), mirror=(mirror, light_mirror), speaker=(speaker, light_speaker), lantern=(lantern, light_lantern), cabinet=(cabinet, light_cabinet), label=(home, light_label))          # Floor.furnish -> what sets the place up, and what lights it


def quality(width, height, samples):
    """how it is filmed: only on the graphics card, colours like a film camera"""
    S = bpy.context.scene; r = S.render; r.resolution_x, r.resolution_y = width, height; r.engine = 'CYCLES'; r.use_persistent_data = True; r.fps = song.FPS; r.use_motion_blur = True; r.motion_blur_shutter = .5
    P = bpy.context.preferences.addons['cycles'].preferences; P.compute_device_type = 'OPTIX'; P.get_devices()
    for d in P.devices: d.use = d.type == 'OPTIX'
    c = S.cycles; c.device = 'GPU'; c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'; c.denoising_use_gpu = True; c.denoising_prefilter = 'ACCURATE'; c.adaptive_threshold = .02; c.max_bounces = 10; c.transmission_bounces = 10; c.glossy_bounces = 5; c.caustics_refractive = False; c.caustics_reflective = False; c.sample_clamp_indirect = 6
    S.view_settings.view_transform = 'AgX'; S.view_settings.look = 'AgX - Medium High Contrast'; S.view_settings.exposure = .55
    if not any(d.use for d in P.devices): raise NoCard('The graphics card is not usable right now. Nothing was filmed.')
    c.samples = samples


def open_room(width, height, samples, floor=floors.FLOORS['record']):
    bpy.ops.wm.read_factory_settings(use_empty=True); [q.clear() for q in (ARM, MIST, LANE, CHAKRI, PANES, PRINTS, POWDER, DOORS, LITTLE, DIMS, SOFT, KEYS, LIFTS, GLINT, HEART, BEAM, MOOD, TITLE)]; quality(width, height, samples); build, shine = FURNISH[floor.furnish]; flames = build(); dress(); burn(flames); shine(); return ground(floor)
