import pathlib, sys, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import numpy as np
import arm, clean
from pose import Foot, Pose, local, solve
DOLL = arm.SMALL * 1000             # metres at a person's size -> millimetres on the doll
GLB = FILM.parent / 'media/models/turntable.glb'


def still(p, n): R, P = solve(p); return np.repeat(local(R)[None], n, 0), np.repeat(P[:1], n, 0)


class CleanUp(unittest.TestCase):
    def test_a_planted_foot_stays_put(self):
        L, root = still(Pose(), 60); t = np.arange(60) / 30; root = root + np.c_[.02 * np.sin(5 * t), 0 * t, .02 * np.cos(4 * t)]
        L2, _ = clean.pin(L, root, 30); R, P = clean.fk(L2, root); ball = clean.soles(R, P)[:, :, 1]
        self.assertLess(np.ptp(ball[5:-5], axis=0).max() * DOLL, 1.5)

    def test_key_poses_are_hit(self):
        a, b = Pose(), Pose(hips=(.05, -.2, 0), turn=15); L, root = still(a, 31); KL = np.array([local(solve(p)[0]) for p in (a, b)]); Kr = np.array([solve(p)[1][0] for p in (a, b)])
        L2, r2 = clean.hit(L, root, np.array([0, 30]), KL, Kr); P = clean.fk(L2, r2)[1]; np.testing.assert_allclose(P[30], solve(b)[1], atol=.005)

    def test_corrections_never_go_the_long_way_round(self):
        L, root = still(Pose(), 61); j = clean.I['LeftHand']; turn = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]); fr = np.array([0, 30, 60]); KL = L[fr].copy()
        for i, a in enumerate(np.radians((0, 170, 190))): KL[i, j] = turn(a) @ KL[i, j]                             # 190 degrees one way is 170 the other way
        S = clean.hit(L, root, fr, KL, root[fr])[0]; step = [np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))) for a, b in zip(S[30:, j], S[31:, j])]; self.assertLess(sum(step), 25)

    @unittest.skipUnless(GLB.exists(), 'run build.sh first')
    def test_a_foot_in_the_arms_way_steps_over_it(self):
        M = arm.height_map(GLB); n = 61; beat = np.linspace(-1, 1, n)
        for who in ('aboli', 'mogra'):
            p = Pose(hips=(0, -.12, 0), lf=Foot((.11, .02, 0)), rf=Foot((-.11, .02, 0))); L, root = still(p, n); b = beat + (0 if who == 'aboli' else 2)
            L2 = clean.step_over(L, root, b, who, M); R, P = clean.fk(L2, root); feet = clean.feet(R, P).reshape(n, -1, 3)
            self.assertGreaterEqual(arm.gap(feet, b, who, M).min() * DOLL, 5, who)

    def test_over_the_needle_the_feet_stay_high_long_enough(self):
        L, root = still(Pose(hips=(0, .05, 0), lf=Foot((.1, .25, 0)), rf=Foot((-.1, .25, 0))), 31); L2 = clean.guard(L, root, [.5], 30); R, P = clean.fk(L2, root)
        low = clean.soles(R, P)[..., 1].min((1, 2)); self.assertGreater(low[15], .30); self.assertGreater(low[[13, 17]].min(), .26)

    def test_a_snapped_arm_waits_at_the_keys_and_hurries_between_them(self):
        L, root = still(Pose(), 31); arm_ = clean.I['LeftArm']; hip = clean.I['LeftLeg']; a = np.radians(np.linspace(0, 90, 31))
        for j in (arm_, hip): L[:, j] = np.array([[[np.cos(x), -np.sin(x), 0], [np.sin(x), np.cos(x), 0], [0, 0, 1]] for x in a])
        S = clean.snap(L, np.array([0, 30]), 2.2); angle = lambda f, j: np.degrees(np.arctan2(S[f, j, 1, 0], S[f, j, 0, 0]))
        self.assertAlmostEqual(angle(0, arm_), 0, 3); self.assertAlmostEqual(angle(30, arm_), 90, 3); self.assertAlmostEqual(angle(15, arm_), 45, 3)
        self.assertLess(angle(6, arm_), 9); self.assertGreater(angle(24, arm_), 81); self.assertAlmostEqual(angle(6, hip), 18, 3)            # the legs keep their own time

    def test_no_joint_moves_faster_than_a_hand_can(self):
        L, root = still(Pose(), 41); j = clean.I['LeftArm']; up = np.clip((np.arange(41) - 19) / 2, 0, 1) * 2.6; L[:, j] = clean.exp(up[:, None] * [0, 0, 1.]) @ L[:, j]          # the arm flies up within two pictures
        speed = lambda L: np.linalg.norm(np.diff(clean.fk(L, root)[1], axis=0), axis=2).max() * 30; L2 = clean.calm(L, 30)
        self.assertGreater(speed(L), 20); self.assertLessEqual(speed(L2), clean.FASTEST * 1.02); np.testing.assert_allclose(L2[:14], L[:14], atol=1e-6); np.testing.assert_allclose(L2[27:], L[27:], atol=1e-6)
        P, P2 = clean.fk(L, root)[1], clean.fk(L2, root)[1]; k = clean.I['LeftHand']; half = lambda P: np.argmax(P[:, k, 1] > (P[0, k, 1] + P[-1, k, 1]) / 2); self.assertLessEqual(abs(half(P2) - half(P)), 1)          # still on the same beat

    def hop(self, g=13.):
        """a person's hop over the needle at beat 0, two beats before and after it: 30 pictures a second, hips and feet"""
        beat = np.arange(-60, 61) / 30 / .505475; t = beat * .505475; up = np.maximum(.40 - g / 2 * t ** 2, 0); L, root = still(Pose(hips=(0, 0, 0)), 121); L = clean.lift(L, root + up[:, None] * [0, 1, 0], np.zeros((121, 2))); return L, root + up[:, None] * [0, 1, 0], beat, root[0, 1]

    def test_a_doll_is_in_the_air_for_a_shorter_time_than_a_person(self):
        L, root, beat, ground = self.hop(); L2, r2 = clean.quicken(L, root, beat, (0,)); air = lambda r: (r[:, 1] > ground + .02).sum() / 30
        self.assertGreater(air(root), .45); self.assertLess(air(r2), .75 * air(root)); self.assertAlmostEqual(r2[:, 1].max(), root[:, 1].max(), delta=.02); self.assertEqual(r2[:, 1].argmax(), 60)          # as high as before and still over the needle on the beat
        A = L.copy(); A[:, clean.I['LeftArm']] = clean.exp(np.linspace(0, 1, 121)[:, None] * [0, 0, 1.]); np.testing.assert_allclose(clean.quicken(A, root, beat, (0,))[0][:, clean.I['LeftArm']], A[:, clean.I['LeftArm']])          # her arms stay on the music
        far = abs(beat) > 1.05; np.testing.assert_allclose(r2[far], root[far], atol=1e-9); np.testing.assert_allclose(L2[far], L[far], atol=1e-9)

    def test_when_she_lands_her_body_gives_way_and_comes_back(self):
        L, root, beat, _ = self.hop(); c = clean.I['Chest']; lean = lambda L: np.degrees(np.arctan2(L[:, c, 2, 1], L[:, c, 1, 1])); L2 = clean.give(L, root, 30); d = lean(L2) - lean(L); after = (beat > .4) & (beat < 1.)
        self.assertGreater(d[after].max(), 2.5); self.assertLess(abs(d).max(), 15); self.assertLess(abs(d[beat > 1.9]).max(), 1.5); self.assertLess(abs(d[beat < -1.5]).max(), .5)
        S, r = still(Pose(), 60); np.testing.assert_allclose(clean.give(S, r, 30), S, atol=1e-6)          # who stands still doesn't sway

    def test_a_foot_that_changes_place_is_picked_up(self):
        a, b = Pose(), Pose(lf=Foot((.30, 0, 0)), rf=Foot((-.11, 0, 0))); L, root = still(a, 41); KL = np.array([local(solve(p)[0]) for p in (a, b)]); u = np.clip((np.arange(41) - 16) / 7, 0, 1); G = clean.between(np.repeat(KL[:1], 41, 0), np.repeat(KL[1:], 41, 0), u); q = clean.soles(*clean.fk(clean.pick_up(G, root, 30), root))[..., 1].min(2)
        self.assertGreater(q[16:24, 0].max(), .03); self.assertLess(q[16:24, 0].max(), .10); self.assertLess(abs(q[:, 1] - q[0, 1]).max(), .004); self.assertLess(abs(q[[5, 35], 0] - clean.soles(*clean.fk(G, root))[..., 1].min(2)[[5, 35], 0]).max(), .002)          # only the one that moves, only while it moves

    def test_sliding_feet_are_noticed(self):
        L, root = still(Pose(), 31); goal = clean.fk(L, root)[1][[0, 30]]; self.assertLess(clean.judge(L, root, [0, 30], goal, 30)[2], .1)
        glide = root + np.linspace(0, 1, 31)[:, None] * [.6, 0, 0]; self.assertAlmostEqual(clean.judge(L, glide, [0, 30], goal, 30)[2], 60, delta=1)      # 60 cm in a second


if __name__ == '__main__':
    unittest.main()
