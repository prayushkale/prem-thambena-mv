import math, pathlib, sys, types, unittest
import numpy as np
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import arm, grip, pose
from wear import Worn

NAMES = ['Hips'] + [s + n for s in ('Left', 'Right') for n in ('Arm', 'ForeArm', 'Hand', 'HandMiddle4')]
PARENTS = [-1, 0, 1, 2, 3, 0, 5, 6, 7]
HOMES = dict(aboli=(-.06, 0), mogra=(.06, 0))


def body():
    at = [(0, 1.0, 0)] + [(g * x, y, z) for g in (1, -1) for x, y, z in ((.18, 1.4, 0), (.45, 1.33, 0), (.70, 1.4, 0), (.86, 1.4, 0))]
    return types.SimpleNamespace(names=NAMES, parents=PARENTS, rest_P=np.array(at, float), rest_R=np.tile(np.eye(3), (len(NAMES), 1, 1)))


def woman(x=0., F=60):
    """arms bent forwards and down, so that there is room to reach"""
    b = body(); R = np.tile(np.eye(3), (F, len(NAMES), 1, 1)); P = np.zeros((F, len(NAMES), 3)); P[:, 0] = (x, 1.0, 0)
    hands = {s: (np.array([g, 0, 0.]), np.array([0, -1., 0]), np.array([0, 0, 1.])) for s, g in (('Left', 1), ('Right', -1))}
    w = Worn(b, R, P, hands); w.lay()
    for s, g in (('Left', 1), ('Right', -1)): w.limb(s + 'Arm', s + 'ForeArm', s + 'Hand', w.at(s + 'Arm') + [g * .20, -.15, .25])
    return w


def arm_lengths(w): return [np.linalg.norm(w.at(s + b) - w.at(s + a), axis=1) for s in ('Left', 'Right') for a, b in (('Arm', 'ForeArm'), ('ForeArm', 'Hand'))]
BEAT = np.arange(60) / 12.          # 0 to 4.9 beats
def doll(p, who): return (HOMES[who][0] + p[0] * arm.SMALL, HOMES[who][1] - p[2] * arm.SMALL, p[1] * arm.SMALL)


class Grip(unittest.TestCase):
    def test_palm_lies_on_a_point_and_nothing_else_moves(self):
        w = woman(); was = w.R.copy(), w.P.copy(); want = grip.palm(w, 'Left')[0] + [.03, .05, .02]; lengths = arm_lengths(w)
        short = grip.hold(dict(aboli=w), BEAT, [(1.5, 3, 'aboli', 'Left', lambda b: doll(want, 'aboli'))], HOMES)
        self.assertEqual(short, []); inside = (BEAT >= 1.5) & (BEAT <= 3); self.assertLess(np.linalg.norm(grip.palm(w, 'Left')[inside] - want, axis=1).max(), .001)
        for a, b in zip(lengths, arm_lengths(w)): np.testing.assert_allclose(a, b, atol=1e-9)
        out = (BEAT <= 1.0) | (BEAT >= 3.5); np.testing.assert_array_equal(w.R[out], was[0][out]); np.testing.assert_allclose(w.P[out], was[1][out], atol=1e-12)
        self.assertLess(np.linalg.norm(np.diff(w.P, axis=0), axis=2).max(), .03)
        r = [w.i['RightArm'], w.i['RightForeArm']]; np.testing.assert_array_equal(w.R[:, r], was[0][:, r])

    def test_two_palms_each_go_half_the_way(self):
        a, m = woman(), woman(); homes = dict(aboli=(-.025, 0), mogra=(.025, 0)); at = lambda w, who, s: grip.palm(w, s) + [homes[who][0] / arm.SMALL, 0, 0]
        pa, pm = at(a, 'aboli', 'Left')[0], at(m, 'mogra', 'Right')[0]; mid = (pa + pm) / 2
        short = grip.hold(dict(aboli=a, mogra=m), BEAT, [(1.5, 3, 'aboli', 'Left', ('mogra', 'Right'))], homes)
        self.assertEqual(short, []); k = 24; qa, qm = at(a, 'aboli', 'Left')[k], at(m, 'mogra', 'Right')[k]
        self.assertLess(np.linalg.norm(qa - mid), .001); self.assertLess(np.linalg.norm(qm - mid), .001)

    def test_out_of_reach_ends_with_a_straight_arm_and_is_reported(self):
        w = woman(); short = grip.hold(dict(aboli=w), BEAT, [(1.5, 3, 'aboli', 'Left', lambda b: (.5, -.3, .1))], HOMES)
        self.assertEqual(len(short), 1); self.assertEqual(short[0][:4], (1.5, 3, 'aboli', 'Left')); self.assertGreater(short[0][4], .1)
        d = np.linalg.norm(w.at('LeftHand') - w.at('LeftArm'), axis=1)[24]; self.assertGreater(d, .99 * (w.off[2] @ w.off[2]) ** .5 + .99 * np.linalg.norm(w.off[3]))


class Files(unittest.TestCase):
    def test_twice_is_once(self):
        w = woman(); d = dict(names=np.array(NAMES), R=w.R.copy(), P=w.P.copy(), turns=w.R.copy(), root=w.P[:, 0].copy(), first=1, steps='x', body='y')
        C = [(1.5, 3, 'aboli', 'Left', lambda b: doll(grip.palm(woman(), 'Left')[0] + [.03, .05, .02], 'aboli'))]
        def run(d): v = grip.bare(d, w.body, w.hands); grip.hold(dict(aboli=v), BEAT, C, HOMES); return grip.kept(d, v)
        one = run(d); two = run(one); self.assertGreater(abs(one['R'] - d['R']).max(), .01)
        for k in one: np.testing.assert_array_equal(one[k], two[k])
        self.assertEqual(set(one), set(d) | {'bare'})


class Choreographies(unittest.TestCase):
    def test_fugdi_holds_crossed_hands_through_both_whirls(self):
        import fugdi
        for s in ('Left', 'Right'):
            for q in (20, 30, 40, 46): self.assertTrue(any(a <= q <= z and who == 'aboli' and side == s and to == ('mogra', s) for a, z, who, side, to in fugdi.GRIPS), (s, q))
        self.assertFalse(any(a <= 36 <= z for a, z, *_ in fugdi.GRIPS))

    def test_lantern_holds_the_paper_where_the_poses_hang_on_it(self):
        import lantern as C
        S = dict(Left='l', Right='r')
        for a, z, who, side, to in C.GRIPS:
            if not callable(to): continue
            for q, p in C.WHO[who]:
                if a <= q <= z: self.assertLess(np.linalg.norm(pose.solve(p)[1][pose.I[side + 'Hand']] - C.GRIP[who][S[side]]), .04, (who, side, q))
            x, y, up = to(a); tail = C.tail_of(who, a); r = math.radians(C.sway(tail, a)); k = x - C.TAILS[tail]; h = C.LONG - up
            self.assertLess(abs(k * math.cos(r) - h * math.sin(r)), .006, (who, side, a))          # within 6 mm (doll) of the paper's line
        for who in C.WHO:
            self.assertFalse(any(a <= 22 <= z and w == who for a, z, w, *_ in C.GRIPS)); self.assertTrue(any(a <= 0 and w == who for a, z, w, *_ in C.GRIPS))


if __name__ == '__main__':
    unittest.main()
