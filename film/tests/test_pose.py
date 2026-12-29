import pathlib, sys, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import numpy as np
from pose import Foot, Hand, I, Pose, flip, local, solve
from clean import fk, soles


def low(R, P):
    """lowest point of the left and the right sole"""
    return soles(R[None], P[None])[0, ..., 1].min(1)


class Poses(unittest.TestCase):
    def test_standing_plainly_both_soles_are_on_the_floor(self):
        np.testing.assert_allclose(low(*solve(Pose())), 0, atol=.001)

    def test_a_squat_and_a_turned_body_keep_the_feet_on_the_floor(self):
        for p in (Pose(hips=(0, -.36, -.05), tilt=(16, 0)), Pose(turn=70, hips=(.08, -.10, 0))):
            np.testing.assert_allclose(low(*solve(p)), 0, atol=.003)

    def test_flipping_twice_changes_nothing(self):
        p = Pose(hips=(.1, -.1, .02), turn=20, tilt=(5, 8), chest=(1, 2, 3), head=(4, 5, 6), lh=Hand((.2, .1, .3)), rf=Foot((-.2, .1, .3), 20, 30))
        self.assertEqual(flip(flip(p)), p)

    def test_hands_and_feet_reach_what_the_pose_asks(self):
        p = Pose(lh=Hand((.17, .06, .40), (0, .05, 1), (-.12, 1, .05)), lf=Foot((.12, .30, .10), 0, 0)); R, P = solve(p)
        C, mid = R[I['Chest']], P[I['Chest']] + R[I['Chest']] @ [0, .20, .02]
        np.testing.assert_allclose(P[I['LeftHand']], mid + C @ np.array(p.lh.at), atol=.005)
        self.assertAlmostEqual(low(R, P)[0], .30, delta=.005)

    def test_a_knee_can_rise_past_the_hip_without_the_thigh_twisting(self):
        before = None
        for h in np.linspace(0, .75, 40):
            R, _ = solve(Pose(lf=Foot((.10, h, .20 * min(h / .3, 1)), 0, 20))); thigh = R[I['LeftLeg']]
            if before is not None: self.assertLess(np.degrees(np.arccos(np.clip((np.trace(before.T @ thigh) - 1) / 2, -1, 1))), 12, f'foot at {h:.2f} m')
            before = thigh
        self.assertGreater((thigh @ [0, 0, 1])[1], 0)               # the front of a lifted thigh looks up

    def test_local_turns_rebuild_the_pose(self):
        R, P = solve(Pose(hips=(.05, -.2, 0), chest=(5, 10, 15))); R2, P2 = fk(local(R)[None], P[:1]); np.testing.assert_allclose(P2[0], P, atol=1e-9); np.testing.assert_allclose(R2[0], R, atol=1e-9)

    def test_a_changed_step_is_noticed(self):
        import types, chorus1_b as C
        from pose import replace, steps
        D = types.SimpleNamespace(**{k: getattr(C, k) for k in dir(C) if k[0] != '_'}); self.assertEqual(steps(C, 'aboli'), steps(D, 'aboli')); keys = list(C.WHO['aboli']); b, p = keys[4]; keys[4] = (b, replace(p, turn=p.turn + 1)); D.WHO = dict(C.WHO, aboli=keys); self.assertNotEqual(steps(C, 'aboli'), steps(D, 'aboli')); self.assertEqual(steps(C, 'mogra'), steps(D, 'mogra'))

    def test_her_mark_follows_shape_bones_and_weights_but_no_colour(self):
        import json, struct, tempfile, made_up
        from pose import mark
        def glb(change=None, paint=b'red.', bone=0.):
            parts = [np.array(x) if isinstance(x, np.ndarray) else x for x in made_up.body()]
            if change is not None: parts[change] = parts[change].copy(); parts[change][0] = parts[change][0] + 1
            with tempfile.TemporaryDirectory() as d: p = pathlib.Path(d) / 'a.glb'; made_up.glb(p, parts); b = p.read_bytes()
            n = struct.unpack('<I', b[12:16])[0]; g = json.loads(b[20:20 + n]); data = paint + b[28 + n:]
            for v in g['bufferViews']: v['byteOffset'] += len(paint)          # a larger picture moves everything behind it
            g['bufferViews'].append(dict(buffer=0, byteOffset=0, byteLength=len(paint))); g['images'] = [dict(bufferView=len(g['bufferViews']) - 1)]; g['nodes'][0]['matrix'][12] += bone; j = json.dumps(g).encode(); j += b' ' * (-len(j) % 4); return struct.pack('<4sII', b'glTF', 2, 28 + len(j) + len(data)) + struct.pack('<I4s', len(j), b'JSON') + j + struct.pack('<I4s', len(data), b'BIN\0') + data
        plain = mark(glb()); self.assertEqual(plain, mark(glb(paint=b'blueblue')))
        for k in (4, 5, 6, 7): self.assertNotEqual(plain, mark(glb(k)), k)          # points, triangles, joints, weights
        self.assertNotEqual(plain, mark(glb(bone=.01)))


if __name__ == '__main__':
    unittest.main()
