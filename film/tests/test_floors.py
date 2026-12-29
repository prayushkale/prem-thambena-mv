import pathlib, sys, types, unittest, unittest.mock
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import numpy as np
import arm, clean, floors, shots, song, wear
REC = floors.FLOORS['record']; ICE = floors.Floor(('room',), (1., 2., .5)); NAMES = clean.NAMES


def stand(n):
    """n pictures of standing still, both feet flat"""
    L = np.tile(np.eye(3), (n, 30, 1, 1)); P = clean.fk(L, np.zeros((n, 3)))[1]; return L, np.tile([0, .024 - P[0, clean.I['LeftToeBase'], 1], 0], (n, 1))


class Record(unittest.TestCase):
    def test_the_record_is_what_it_was(self):
        b = np.linspace(-1, 30, 40); np.testing.assert_allclose(REC.path('aboli', b), np.tile([-.120, 0, 14, 0, 0], (40, 1))); np.testing.assert_allclose(REC.path('mogra', 3.), [.120, 0, -14, 0, 0])
        np.testing.assert_array_equal(REC.turned(b), arm.turned(b)); np.testing.assert_array_equal(REC.middle, arm.MIDDLE); self.assertTrue(REC.arm); self.assertIs(floors.of(types.SimpleNamespace()), REC)

    def test_every_floor_has_its_models_listed_once(self):
        for n, f in floors.FLOORS.items():
            self.assertEqual(len(set(f.models)), len(f.models), n)
            for m in f.models: self.assertTrue((FILM / f'sculta/{m}.sculta').exists(), (n, m))


class Others(unittest.TestCase):
    def test_a_floor_that_does_not_turn(self): self.assertFalse(np.any(ICE.turned(np.arange(9.)))); self.assertEqual(ICE.turned(3.), 0)

    def test_nobody_steps_over_an_arm_that_is_not_there(self):
        n = 61; L, root = stand(n); beat = np.linspace(-1, 1, n)
        with unittest.mock.patch.object(arm, 'gap', side_effect=AssertionError('asked for the arm')): out = clean.over_the_arm(L, root, beat, 'aboli', None, ICE, [0], 30)
        np.testing.assert_array_equal(out, L)

    def test_a_path_goes_through_its_points_and_rests_where_two_are_the_same(self):
        way = [(0, 0, 0, 0), (2, .3, .1, 180), (4, .3, .1, 180), (8, -.2, 0, 720)]; b = np.linspace(0, 8, 801); p = ICE.path('mogra', b, way)
        for q, *at in way: np.testing.assert_allclose(p[round(q * 100)], [*at, 0, 0], atol=1e-9)
        np.testing.assert_allclose(p[200:401], np.tile([.3, .1, 180, 0, 0], (201, 1)), atol=1e-9); self.assertLess(abs(np.diff(p, 2, axis=0)[:, :2]).max(), 2e-4); self.assertLessEqual(p[:, 0].max(), .3 + 1e-9)          # no jump, no swinging past

    def test_a_path_that_is_too_fast_is_refused(self):
        C = types.SimpleNamespace(FLOOR='ice', PATH=dict(aboli=[(0, 0, 0, 0), (1, .5, 0, 0)])); b = np.arange(0, 1, .08)
        with unittest.mock.patch.dict(floors.FLOORS, ice=ICE), self.assertRaisesRegex(floors.TooFast, 'aboli is carried at'): floors.carried(C, 'aboli', b, .08 * song.BEAT)

    def test_her_whole_body_goes_along_with_the_path(self):
        F = 5; R = np.tile(np.eye(3), (F, 3, 1, 1)); P = np.random.default_rng(1).normal(size=(F, 3, 3)); by = np.c_[np.linspace(0, .1, F), np.linspace(0, .2, F), np.zeros(F), np.linspace(0, .05, F), np.zeros(F)]; w = types.SimpleNamespace(R=R, P=P.copy()); wear.carry(w, by)
        np.testing.assert_allclose((w.P - P)[:, 0] * arm.SMALL, np.c_[by[:, 0], by[:, 3], -by[:, 1]], atol=1e-12); np.testing.assert_allclose(np.ptp(w.P - P, axis=1), 0, atol=1e-12); np.testing.assert_array_equal(w.R, R)

    def test_she_leans_around_the_point_she_stands_on(self):
        """90 degrees to our right: what was above her feet is now to the right of them"""
        w = types.SimpleNamespace(R=np.eye(3)[None, None], P=np.array([[[0, 1.6, 0], [0, 0, 0.]]])); wear.carry(w, np.array([[.02, 0, 0, .01, 90.]])); np.testing.assert_allclose(w.P[0] * arm.SMALL, [[.02 + 1.6 * arm.SMALL, .01, 0], [.02, .01, 0]], atol=1e-12); np.testing.assert_allclose(w.R[0, 0] @ [0, 1, 0], [1, 0, 0], atol=1e-12)

    def test_a_path_may_also_go_up_and_lean(self):
        p = ICE.path('mogra', [0, 1, 2], [(0, 0, 0, 0), (1, .1, 0, 0, .05), (2, .1, 0, 0, 0, 20)]); np.testing.assert_allclose(p[:, 3:], [[0, 0], [.05, 0], [0, 20]], atol=1e-12)

    def test_a_shot_on_another_floor_than_its_dance_is_refused(self):
        s = dict(id='x', floor='ice', dance='chorus1_b')
        with unittest.mock.patch.dict(floors.FLOORS, ice=ICE), self.assertRaisesRegex(shots.WrongFloor, 'x'): shots.right_floor(s)
        shots.right_floor(dict(s, floor='record'))


if __name__ == '__main__':
    unittest.main()
