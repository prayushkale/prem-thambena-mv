import os
import types
import pathlib, sys, tempfile, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'tests')]
import numpy as np
from scipy.spatial import cKDTree
import body, made_up
SAGE = pathlib.Path(os.environ['TRIPO_TEST_GLB']) if os.environ.get('TRIPO_TEST_GLB') else pathlib.Path('/nonexistent/tripo-body.glb')          # optional real rigged Tripo body; set TRIPO_TEST_GLB to enable


class Bodies(unittest.TestCase):
    def setUp(self): self.dir = tempfile.TemporaryDirectory(); self.file = pathlib.Path(self.dir.name) / 'her.glb'
    def tearDown(self): self.dir.cleanup()
    def load(self, **k): return body.load(made_up.glb(self.file, made_up.body(**k)))

    def test_a_small_body_that_looks_sideways_is_turned_and_scaled(self):
        b = self.load(turn=90, size=.98 / 1.735); at = dict(zip(b.names, b.rest_P))
        self.assertAlmostEqual(b.points[:, 1].min(), 0, places=5); self.assertAlmostEqual(np.ptp(b.points[:, 1]), 1.735, places=4)
        self.assertGreater(at['LeftArm'][0], .1); self.assertGreater((at['LeftToeBase'] - at['LeftFoot'])[2], .08); self.assertGreater(at['Head'][1], 1.4)

    def test_turned_back_it_is_the_same_body(self):
        a, b = self.load(), self.load(turn=-90, size=.4)
        np.testing.assert_allclose(a.points, b.points, atol=1e-4); np.testing.assert_allclose(a.rest_P, b.rest_P, atol=1e-4); np.testing.assert_allclose(a.rest_R, b.rest_R, atol=1e-4); self.assertEqual(a.parents, b.parents)

    def test_a_dance_made_for_another_body_is_recognised(self):
        a, b = self.load(), self.load(leg=1.08); P = np.stack([a.rest_P] * 2); T = np.array([[0, 0, 1.], [0, 1, 0], [-1, 0, 0]]); self.assertTrue(body.fits(a, a.names, P)); self.assertTrue(body.fits(a, a.names, P @ T.T + .3)); self.assertFalse(body.fits(b, a.names, P)); self.assertFalse(body.fits(a, a.names[::-1], P))

    def test_a_missing_finger_is_named(self):
        with self.assertRaisesRegex(body.BadBody, 'LeftHandIndex1'): self.load(leave_out=('LeftHandIndex1',))

    def test_skin_that_hangs_on_no_bone_is_refused(self):
        with self.assertRaisesRegex(body.BadBody, '3 points'): self.load(loose=3)

    def test_a_crooked_body_is_refused(self):
        with self.assertRaisesRegex(body.BadBody, 'crooked'): self.load(turn=40)

    def test_at_rest_the_skin_does_not_move(self):
        b = self.load(turn=90); np.testing.assert_allclose(body.skin(b, b.rest_R[None], b.rest_P[None])[0], b.points, atol=1e-5)

    @unittest.skipUnless(SAGE.exists(), 'the stand-in body is not on this computer')
    def test_a_real_packed_tripo_body_loads(self):
        b = body.load(SAGE); self.assertEqual(len(b.names), 65); self.assertGreater(len(b.points), 50000); self.assertAlmostEqual(np.ptp(b.points[:, 1]), 1.735, places=3); at = dict(zip(b.names, b.rest_P))
        self.assertGreater(at['LeftArm'][0], .1); self.assertGreater((at['LeftToeBase'] - at['LeftFoot'])[2], .05)


class Thin(unittest.TestCase):
    def test_a_dense_face_takes_nothing_away_from_the_rest(self):
        rng = np.random.default_rng(2); sparse, dense = rng.uniform(0, 1, (20000, 3)) * [1, 1, 0], rng.uniform(0, .1, (60000, 3)) * [1, 1, 0] + [2, 0, 0]; b = types.SimpleNamespace(points=np.vstack([sparse, dense])); k = np.arange(80000); some = body.thin(b, k, 5000)
        self.assertLessEqual(len(some), 5000); self.assertGreater(len(some), 3500); self.assertGreater((some < 20000).mean(), .95); far = cKDTree(b.points[some]).query(b.points)[0].max(); self.assertLess(far, .03); np.testing.assert_array_equal(some, body.thin(b, k, 5000)); np.testing.assert_array_equal(body.thin(b, k[:100], 5000), k[:100])


if __name__ == '__main__':
    unittest.main()
