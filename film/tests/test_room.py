import math, pathlib, re, sys, types, unittest
from unittest.mock import patch
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(FILM))
import numpy as np
import arm
MODELS = FILM.parent / 'media/models'
BUILT = (MODELS / 'turntable.glb').exists()


class Doorstep(unittest.TestCase):
    def setUp(self):
        mathutils = types.SimpleNamespace(Vector=np.asarray, Matrix=None)
        with patch.dict(sys.modules, bpy=types.SimpleNamespace(), mathutils=mathutils):
            import room
        self.room = room

    def test_lit_houses_fill_the_open_side_only_during_the_low_spin(self):
        import shots
        room = self.room
        spin = next(s for s in shots.read() if s['id'] == 'g09')
        self.assertIn(MODELS / 'street.glb', shots.inputs(spin, shots.film()))
        with patch.object(room, 'put', side_effect=lambda *args: types.SimpleNamespace(args=args)):
            houses = room.whirl_lane()
        self.assertEqual(len(houses), 3)
        bearings = set()
        for house in houses:
            model, (x, y, z), turn = house.args
            self.assertEqual(model, 'street')
            # The nearest facade is 4.7 m from the model origin, behind the porch and bowls.
            a = math.radians(turn)
            self.assertGreater(-x * math.sin(a) + y * math.cos(a) + 4.7, 3.)
            bearings.add(turn % 360)
        self.assertEqual(bearings, {90, 180, 270})
        for n in (spin['first'] - 1, spin['first'], spin['last'], spin['last'] + 1, spin['first']):
            room.show_lane(houses, n)
            self.assertTrue(all(h.hide_render == (n < spin['first'] or n > spin['last']) for h in houses))

    def test_swags_in_the_spin_are_softer_than_the_original_window_view(self):
        obj = types.SimpleNamespace
        def bulb(name, strength):
            node = obj(type='BSDF_PRINCIPLED', inputs={'Emission Strength': obj(default_value=strength)})
            return obj(name=name, use_nodes=True, node_tree=obj(nodes=[node]))
        def light(visible):
            materials = [bulb('bulb_red', 16), bulb('bulb_warm.001', 14), bulb('far_room_cream', .3)]
            with patch.object(self.room.bpy, 'data', obj(materials=materials), create=True), patch.object(self.room, 'LANE', visible):
                self.room.dress()
            return [m.node_tree.nodes[0].inputs['Emission Strength'].default_value for m in materials]
        self.assertEqual(light([]), [16, 14, .3])
        red, warm, window = light([object()])
        self.assertTrue(0 < red < warm < 5)
        self.assertEqual(window, .3)


class Models(unittest.TestCase):
    def test_lettering_is_plain_capitals(self):
        for f in (FILM / 'sculta').glob('*.sculta'):
            for word in re.findall(r'text3d\(\s*"([^"]*)"', f.read_text()):
                self.assertRegex(word, r'^[A-Z0-9 .&-]*$', f'{f.name}: Sculta draws only capital Latin letters')

    @unittest.skipUnless(BUILT, 'run build.sh first')
    def test_every_model_is_built_from_its_present_script(self):
        for f in (FILM / 'sculta').glob('*.sculta'):
            glb = MODELS / f'{f.stem}.glb'
            self.assertTrue(glb.exists() and glb.stat().st_mtime >= f.stat().st_mtime, f'{f.stem}: run build.sh')


@unittest.skipUnless(BUILT, 'run build.sh first')
class NeedleArm(unittest.TestCase):
    def test_the_dancers_stand_on_the_grooves_of_the_record_in_the_room(self):
        rec = arm.meshes(MODELS / 'turntable.glb')['record'].reshape(-1, 3); mid = (rec[:, :2].min(0) + rec[:, :2].max(0)) / 2; self.assertAlmostEqual(arm.MIDDLE[2], arm.grooves(rec, mid) + arm.LIFT, delta=5e-5); np.testing.assert_allclose(arm.MIDDLE[:2], mid, atol=5e-5)
        self.assertIn("put('turntable', (0, 0, arm.LIFT))", (FILM / 'room.py').read_text())

    def test_the_arm_crosses_the_dancers_path_as_a_thin_bar(self):
        r, angle, height = arm.polar(arm.points(MODELS / 'turntable.glb'))
        on_path = (r > .110) & (r < .130)
        self.assertLessEqual(np.ptp(angle[on_path]), 11.5)
        self.assertLessEqual(height[on_path].max(), .0205)
        self.assertAlmostEqual((angle[on_path].min() + angle[on_path].max()) / 2, arm.CROSSING, delta=1)

    def test_gap_is_the_height_above_the_arm(self):
        """a point straight above Aboli's spot, on the beat when the arm is under her and half a turn later"""
        M = arm.height_map(MODELS / 'turntable.glb')
        for who, beat in (('aboli', 0), ('mogra', 2)):
            up = np.array([[[0, .30, 0]]]); top = .30 - arm.gap(up, np.array([beat]), who, M)[0, 0]
            self.assertTrue(.12 < top < .24, f'{who}: the arm is {top:.2f} m high for a person')
            self.assertEqual(arm.gap(up, np.array([beat + 2]), who, M)[0, 0], arm.FREE)

    def test_a_dancer_who_is_already_turned_is_not_turned_twice(self):
        M = arm.height_map(MODELS / 'turntable.glb'); q = np.random.default_rng(3).uniform((-.5, .25, -.3), (.5, .40, .3), (400, 3))[None]
        for who, beat, a in (('aboli', 0, arm.FACING), ('mogra', 2, -arm.FACING)):
            c, s = np.cos(np.radians(a)), np.sin(np.radians(a)); there = q @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T; own = arm.gap(q, np.array([beat]), who, M); self.assertGreater((own < arm.FREE).sum(), 10); np.testing.assert_allclose(arm.gap(there, np.array([beat]), who, M, facing=0), own, atol=1e-6)


@unittest.skipUnless(BUILT, 'run build.sh first')
class Showcase(unittest.TestCase):
    def test_wherever_a_doll_stands_in_the_showcase_something_is_under_her_feet(self):
        """every key of the cabinet's dances that is meant to stand: velvet (the stand, or the step in front of it) under toes and heels, as high as her soles"""
        sys.path.insert(0, str(FILM / 'dance')); import cabinet, floors, morning, palm
        M = arm.meshes(MODELS / 'showcase.glb'); case = np.array((-1.42, .468, .10)); middle = np.array(floors.FLOORS['cabinet'].middle)
        ground = [(M[k].reshape(-1, 3).min(0) + case, M[k].reshape(-1, 3).max(0) + case) for k in ('stand', 'runner')]
        from pose import ry
        for dance in (cabinet, palm, morning):
            for who, keys in dance.WHO.items():
                for beat, pose in keys:
                    x, y, facing, up, _ = floors.FLOORS['cabinet'].path(who, beat, dance.PATH[who])
                    if min(abs(up), abs(up + .0165)) > 1e-4: continue                                # in the air, or on the way down
                    c, s = math.cos(math.radians(facing)), math.sin(math.radians(facing))
                    for foot in (pose.lf, pose.rf):
                        if foot.at[1] > .02 or beat > 102: continue                                  # lifted, or thrown out through the door
                        fx, _, fz = ry(pose.turn) @ (foot.at[0], 0, foot.at[2]); toe = math.radians(pose.turn + foot.toe * (1 if foot is pose.lf else -1))
                        for along in (-.04, .15):                                                    # heel and toes, metres on a person
                            u, v = .0865 * (fx + along * math.sin(toe)), -.0865 * (fz + along * math.cos(toe)); px, py = middle[0] + x + c * u - s * v, middle[1] + y + s * u + c * v
                            top = max((hi[2] for lo, hi in ground if lo[0] <= px <= hi[0] and lo[1] <= py <= hi[1]), default=0)
                            self.assertAlmostEqual(top, middle[2] + up, delta=.0009, msg=f'{dance.NAME} {who} at beat {beat}: {px:.3f} {py:.3f}')


@unittest.skipUnless(BUILT, 'run build.sh first')
class Push(unittest.TestCase):
    def test_in_the_push_every_foot_at_the_decks_height_has_the_deck_or_the_books_under_it(self):
        sys.path.insert(0, str(FILM / 'dance')); import floors, push
        from pose import ry
        f = floors.FLOORS['deck']; middle = np.array(f.middle); deck = arm.meshes(MODELS / 'turntable.glb'); top = arm.meshes(MODELS / 'books.glb')['top_b'].reshape(-1, 3) + (.2565, -.028, 0)
        self.assertIn('BOOKS = (.2565, -.028, 0)', (FILM / 'room.py').read_text()); self.assertAlmostEqual(top[:, 2].max(), middle[2], delta=.0005); self.assertLess(top[:, 0].max(), .299)
        lo, hi = top.min(0), top.max(0); right = deck['body'].reshape(-1, 3)[:, 0].max(); beyond = 0
        for who, keys in push.WHO.items():
            for beat, pose in keys:
                x, y, facing, up, _ = f.path(who, beat, push.PATH[who])
                if abs(up) > 1e-4: continue
                c, s = math.cos(math.radians(facing)), math.sin(math.radians(facing))
                for foot in (pose.lf, pose.rf):
                    if foot.at[1] > .02: continue
                    fx, _, fz = ry(pose.turn) @ (foot.at[0], 0, foot.at[2]); toe = math.radians(pose.turn + foot.toe * (1 if foot is pose.lf else -1))
                    for along in (-.04, .15):
                        u, v = .0865 * (fx + along * math.sin(toe)), -.0865 * (fz + along * math.cos(toe)); px, py = middle[0] + x + c * u - s * v, middle[1] + y + s * u + c * v
                        if px <= right + .002: continue
                        beyond += 1; self.assertTrue(px <= hi[0] + .002 and lo[1] <= py <= hi[1], f'{who} at beat {beat}: {px:.3f} {py:.3f}')
        self.assertGreater(beyond, 0)

    def test_nobody_stands_on_the_record_while_it_waits_and_starts(self):
        sys.path.insert(0, str(FILM / 'dance')); import floors, push
        f = floors.FLOORS['deck']; rec = arm.meshes(MODELS / 'turntable.glb')['record'].reshape(-1, 3); edge = np.ptp(rec[:, 0]) / 2
        for who, keys in push.WHO.items():
            for beat, _ in keys:
                x, y, _, up, _ = f.path(who, beat, push.PATH[who])
                if abs(up) < 1e-4: self.assertGreater(np.linalg.norm(np.array(f.middle[:2]) + (x, y) - arm.MIDDLE[:2]), edge + .012, (who, beat))


if __name__ == '__main__':
    unittest.main()
