import os
import pathlib, sys, tempfile, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance'), str(FILM / 'tests')]
import numpy as np
import arm, body, chorus1, chorus1_b, made_up, wear
from pose import Foot, I, Pose, ry, solve
SAGE = pathlib.Path(os.environ['TRIPO_TEST_GLB']) if os.environ.get('TRIPO_TEST_GLB') else pathlib.Path('/nonexistent/tripo-body.glb')          # optional real rigged Tripo body; set TRIPO_TEST_GLB to enable
ARM = FILM.parent / 'media/models/turntable.glb'


def her(**k):
    made = made_up.body(**k)                                # at her own size, so that lengths stay what the test says
    with tempfile.TemporaryDirectory() as d: return body.load(made_up.glb(pathlib.Path(d) / 'her.glb', made), height=np.ptp(made[4][:, 1]))
def moves(poses): s = [solve(p) for p in poses]; return np.array([r for r, _ in s]), np.array([p for _, p in s])
def between(a, b, n): return [Pose(hips=tuple(np.array(a) * (1 - u) + np.array(b) * u)) for u in np.linspace(0, 1, n)]


class Wear(unittest.TestCase):
    def test_a_body_like_the_dance_tools_own_takes_the_same_poses(self):
        b = her(frame=made_up.like_the_tool()); R, P = moves([p for _, p in chorus1.WHO['aboli'][:14]] + [p for _, p in chorus1_b.WHO['mogra'][:14]]); w = wear.wear(b, R, P, skin=False)
        for ours, tools in wear.MAP.items(): np.testing.assert_allclose(w.P[:, b.names.index(ours)], P[:, I[tools]], atol=.005 if 'ForeArm' in ours else .002 if ours == 'Head' or 'Hand' in ours else .001, err_msg=ours)

    def test_longer_legs_keep_planted_soles_on_the_floor_and_in_place(self):
        b = her(leg=1.08); R, P = moves(between((0, -.02, 0), (.12, -.22, .05), 40)); w = wear.wear(b, R, P); skin = body.skin(b, w.R, w.P); feet = [i for i, n in enumerate(b.names) if 'Foot' in n or 'ToeBase' in n]; low = np.isin(b.joints[:, 0], feet) & (b.points[:, 1] < .001)
        np.testing.assert_allclose(skin[:, low, 1], 0, atol=.001); self.assertLess(np.ptp(skin[:, low][..., [0, 2]], axis=0).max(), .001)

    def test_with_shorter_legs_steps_get_smaller_instead_of_deeper(self):
        b = her(leg=.85); wide = Pose(hips=(.10, -.10, 0), lf=Foot((.42, 0, 0)), rf=Foot((-.42, 0, 0))); R, P = moves([wide] * 12); w = wear.wear(b, R, P); legs = wear.legs_against_the_tool(b); np.testing.assert_allclose(w.at('Hips')[:, 0], P[:, 0, 0] * legs, atol=1e-6)
        for s in ('Left', 'Right'): np.testing.assert_allclose(w.at(s + 'ToeBase')[:, [0, 2]], P[:, I[s + 'ToeBase']][:, [0, 2]] * legs, atol=.002)
        self.assertGreater(w.at('Hips')[0, 1], b.rest_P[b.names.index('Hips')][1] - .13)

    def test_the_turns_of_her_bones_rebuild_her(self):
        b = her(leg=1.05); R, P = moves([p for _, p in chorus1.WHO['mogra'][:10]]); w = wear.wear(b, R, P); R2, P2 = wear.rebuild(b, wear.turns(b, w.R), w.P[:, 0]); np.testing.assert_allclose(P2, w.P, atol=1e-6); np.testing.assert_allclose(R2, w.R, atol=1e-6)

    def test_the_elbow_follows_the_hand_without_flipping(self):
        b = her(); R, P = moves([Pose()] * 40); w = wear.wear(b, R, P, skin=False); sh, el, wr = (w.at('Left' + n)[0] for n in ('Arm', 'ForeArm', 'Hand')); u, e = wear.norm(wr - sh), wear.norm(el - sh); side = wear.norm(e - u * (e @ u)); a = np.linspace(0, 1.4, 40)[:, None]       # the hand swings through where the elbow was
        goal = sh + .30 * (u * np.cos(a) + side * np.sin(a)); w.limb('LeftArm', 'LeftForeArm', 'LeftHand', goal); np.testing.assert_allclose(w.at('LeftHand'), goal, atol=1e-6); self.assertLess(np.linalg.norm(np.diff(w.at('LeftForeArm'), axis=0), axis=1).max(), .03)

    def test_fingers_do_what_the_hand_shape_says(self):
        b = her(); R, P = moves([Pose()] * 6); at = lambda w, n: w.P[-1, b.names.index(n)]
        for s in ('Left', 'Right'):
            w = wear.wear(b, R, P, shapes={s: [(0, 'flat')]}); a, c, e = (at(w, f'{s}HandMiddle{k}') for k in (1, 2, 4)); self.assertGreater(np.dot(c - a, e - c) / np.linalg.norm(c - a) / np.linalg.norm(e - c), .995)
            open_ = np.linalg.norm(at(w, s + 'HandMiddle4') - at(w, s + 'Hand')); w = wear.wear(b, R, P, shapes={s: [(0, 'closed')]}); palm = w.palm(s)[-1]
            self.assertLess(np.linalg.norm(at(w, s + 'HandMiddle4') - at(w, s + 'Hand')), .75 * open_); self.assertGreater((at(w, s + 'HandMiddle2') - at(w, s + 'HandMiddle1')) @ palm, .015)          # bent towards the palm, not over the back of the hand
            w = wear.wear(b, R, P, shapes={s: [(0, 'flower')]}); self.assertGreater(np.linalg.norm(at(w, s + 'HandIndex4') - at(w, s + 'HandPinky4')), .115)                                       # spread wide

    def test_what_a_hand_lies_on_is_read_from_the_poses(self):
        h = wear.holds([(0, Pose(**chorus1.HEART)), (1, Pose(**chorus1.HEART)), (2, Pose(**chorus1.STOP)), (3, Pose(**chorus1.EARS))]); self.assertIn(('Right', 'chest', 0, [0, 1]), h); self.assertIn(('Left', 'ear', 0, [3]), h); self.assertEqual(len(h), 4)


@unittest.skipUnless(SAGE.exists() and ARM.exists(), 'the stand-in body or the record player is not on this computer')
class OnARealBody(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.b = body.load(SAGE)

    def test_palms_lie_on_the_skin_and_never_inside(self):
        for C, who, beat in ((chorus1, 'aboli', 1), (chorus1, 'aboli', 21), (chorus1_b, 'mogra', 25), (chorus1_b, 'aboli', 15)):
            p = dict(C.WHO[who])[beat]; R, P = moves([p] * 8); w = wear.wear(self.b, R, P, holds=wear.holds([(4, p)]), shapes={s: [(0, getattr(p, h).fingers)] for s, h in (('Left', 'lh'), ('Right', 'rh'))})
            for s, h in (('Left', p.lh), ('Right', p.rh)):
                if h.on: d = wear.distance(self.b, w, 4, s, h.on) - h.lift; self.assertGreater(d, -.004, (C.NAME, who, beat, s)); self.assertLess(d, .010, (C.NAME, who, beat, s))

    def test_a_palm_stays_on_the_hip_between_two_poses_though_she_leans_and_the_hand_turns_away(self):
        C = chorus1; key = Pose(**C.hip('l')); n = 17; u = np.sin(np.linspace(0, np.pi, n)); q = key.lh; away = [key.but(tilt=(0, 9 * k), lh=C.Hand(tuple(np.array(q.at) + np.array([.02, -.10, 0]) * k), (-1, 0, .2 + 1.6 * k), q.tips, q.elbow)) for k in u]; R, P = moves([key] * 6 + away + [key] * 6); held = wear.holds([(6, key), (6 + n - 1, key)])
        w = wear.wear(self.b, R, P, holds=held); far = np.array([wear.distance(self.b, w, f, 'Left', 'hip') for f in range(6, 6 + n)]) * arm.SMALL * 1000; self.assertGreater(far.min(), -1.2); self.assertLess(far.max(), 2); self.assertLess(np.linalg.norm(np.diff(w.at('LeftHand'), axis=0), axis=1).max() * 24, 5)

    def test_a_hold_that_is_right_already_is_left_alone(self):
        p = Pose(**chorus1.hip('l')); R, P = moves([p] * 12); held = wear.holds([(2, p), (9, p)]); w = wear.wear(self.b, R, P, holds=held); was = w.R.copy(), w.P.copy(); wear.settle(w, held); np.testing.assert_array_equal(w.R, was[0]); np.testing.assert_array_equal(w.P, was[1])

    def test_a_hand_that_leaves_the_hip_does_not_jump(self):
        C = chorus1; keys = dict(C.WHO['aboli']); n = 13; at = lambda u: Pose(**{**vars(keys[6]), 'rh': C.Hand(tuple(np.array(keys[6].rh.at) * (1 - u) + np.array(keys[7].rh.at) * u), keys[6].rh.palm, keys[6].rh.tips, keys[6].rh.elbow)}); poses = [keys[6]] * n + [at(u) for u in np.linspace(.2, 1, 5)] + [at(1)] * 6
        R, P = moves(poses); w = wear.wear(self.b, R, P, holds=wear.holds([(0, keys[5]), (n - 1, keys[6]), (n + 6, keys[7])])); step = np.linalg.norm(np.diff(w.at('RightHand'), axis=0), axis=1); self.assertLess(step[:n - 1].max(), .02); self.assertLess(step.max(), .20)

    def test_a_hand_that_would_cut_through_the_chin_goes_round_it_without_a_twitch(self):
        C = chorus1; a, z = C.HEART['lh'], C.EARS['lh']; mid = lambda u: Pose(lh=C.Hand(tuple(np.array(a.at) * (1 - u) + np.array(z.at) * u), a.palm, a.tips, a.elbow)); R, P = moves([mid(0)] * 6 + [mid(u) for u in np.linspace(0, 1, 14)] + [mid(1)] * 6)
        w = wear.wear(self.b, R, P); jump = np.linalg.norm(np.diff(w.at('LeftHand'), 2, axis=0), axis=1) * 24 ** 2; plain = wear.wear(self.b, R, P, skin=False); before = np.linalg.norm(np.diff(plain.at('LeftHand'), 2, axis=0), axis=1) * 24 ** 2
        self.assertGreater(np.linalg.norm(w.at('LeftHand') - plain.at('LeftHand'), axis=1).max(), .005); self.assertLess(jump.max(), before.max() + 25)

    def test_on_the_turning_record_her_feet_are_lifted_over_the_arm(self):
        from scipy.spatial import cKDTree
        A = arm.points(ARM); top = cKDTree(A[:, :2]); M = arm.height_map(ARM); foot = np.concatenate(list(wear.feet_of(self.b).values())); foot = foot[self.b.points[foot, 1] < .30][::3]
        for who, beat, a in (('aboli', 0, arm.FACING), ('mogra', 2, -arm.FACING)):
            for side in (.34, -.34):                    # one foot far to the side, too low, exactly while the arm comes by. The dance is already turned the way she faces
                R, P = moves([Pose(hips=(0, .16, 0), lf=Foot((.10 + max(side, 0), .13, .10)), rf=Foot((-.10 + min(side, 0), .13, .10)))] * 13); Y = ry(a); beats = beat + np.linspace(-.6, .6, 13); w = wear.wear(self.b, Y @ R, P @ Y.T, beat=beats, who=who, M=M); low = []
                for f, q in enumerate(beats):           # measured in the room, against the arm's own points
                    p = body.skin(self.b, w.R[f:f + 1], w.P[f:f + 1], foot)[0].astype(float) * arm.SMALL; t = float(arm.turned(q)); x = np.stack([p[:, 0] + arm.spot(who), -p[:, 2]], 1) @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]); near = top.query_ball_point(x, .0007); low += [p[i, 1] - A[k, 2].max() for i, k in enumerate(near) if k]
                self.assertGreater(min(low), .005, (who, side)); self.assertLess(min(low), .009, (who, side))

    def test_hands_cover_the_ears_and_rest_at_the_side_of_the_hips(self):
        p = Pose(**chorus1.EARS, head=(4, 14, 18)); R, P = moves([p] * 8); w = wear.wear(self.b, R, P, holds=wear.holds([(4, p)]), shapes={s: [(0, 'cup')] for s in ('Left', 'Right')})
        for s in ('Left', 'Right'):
            n = w.palm(s)[4]; off = w.middle(s)[4] - w.ear(s)[4]; self.assertLess(np.linalg.norm(off - n * (off @ n)), .02, s)
        p = Pose(**chorus1.hip('l'), **chorus1.hip('r')); R, P = moves([p] * 8); w = wear.wear(self.b, R, P, holds=wear.holds([(4, p)])); i = w.i['Hips']; frame = w.R[4, i] @ self.b.rest_R[i].T
        for s, g in (('Left', 1), ('Right', -1)):
            x, _, z = frame.T @ (w.middle(s)[4] - w.P[4, i]); self.assertLess(abs(z), .045, s); self.assertGreater(x * g, .09, s)


if __name__ == '__main__':
    unittest.main()
