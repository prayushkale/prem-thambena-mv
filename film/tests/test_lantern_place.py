import math, pathlib, sys, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import numpy as np
import arm, floors, lantern, tails
MODEL = FILM.parent / 'media/models/paper_tail.glb'
BEATS = (0, 3, 7, 10, 14, 18, 23, 26, 30, 33.4, 36, 39)


class Tails(unittest.TestCase):
    def test_the_tail_at_the_soles_is_where_the_dance_hangs_her(self):
        floor = np.array(floors.FLOORS['lantern'].middle)
        for b in BEATS:
            for who in lantern.TAILS:
                t = lantern.tail_of(who, b); x, _, _, up, _ = lantern.hung(who, b); got = tails.knot(t) + tails.swung(np.array([[0, 0, -lantern.LONG]]), t, b)[0]
                np.testing.assert_allclose(got[[0, 2]], (floor + (x, 0, up))[[0, 2]], atol=.002, err_msg=f'{who} at {b}')

    def test_the_free_end_comes_late_and_only_it(self):
        rest = np.array([[0, 0, -.1], [0, 0, -lantern.LONG], [0, 0, -tails.END]]); p = tails.swung(rest, 'aboli', 9.)          # between two turning points
        a = [math.degrees(math.atan2(q[0], -q[2])) for q in p]; self.assertAlmostEqual(a[0], lantern.sway('aboli', 9.), 6); self.assertAlmostEqual(a[1], a[0], 6); self.assertGreater(abs(a[2] - a[0]), .3)

    @unittest.skipUnless(MODEL.exists(), 'run build.sh first')
    def test_the_palms_lie_on_the_paper(self):
        rope = np.concatenate([v.reshape(-1, 3) for n, v in arm.meshes(MODEL).items() if n.startswith('rope')]); floor = np.array(floors.FLOORS['lantern'].middle)
        for a, z, who, side, palm in lantern.GRIPS:
            if not callable(palm): continue
            for b in np.linspace(a, z, 5):
                t = lantern.tail_of(who, b); at = floor + palm(float(b)); d = np.linalg.norm(tails.knot(t) + tails.swung(rope, t, float(b)) - at, axis=1).min()
                self.assertLess(d, .003, f'{who} {side} at {b}: the paper is {d * 1000:.1f} mm from the palm')


if __name__ == '__main__':
    unittest.main()
