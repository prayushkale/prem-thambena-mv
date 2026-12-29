"""The coloured powder on the loudspeaker's cloth: patterns of true waves, grains that fly like thrown balls, and splashes where feet land."""
import pathlib, sys, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import numpy as np
from scipy import ndimage, special
import cymatics as C, drum

FIRST = C.picture_of(-1.5)


def one_foot(down):
    """one foot that comes down on this picture and stays; three others stay in the air"""
    f = np.zeros((420, 4, 2, 3)); f[..., 2] = .05; f[:, 0, 0, :2] = (.05, .01); f[:, 0, 1, :2] = (.05, -.01); f[down - FIRST:, 0, :, 2] = 0; return f


STAMP = C.picture_of(20)                        # long after a throw, no drum near
P = C.Powder(FIRST, one_foot(STAMP))


class Patterns(unittest.TestCase):
    def test_the_waves_are_bessels(self):
        for n in (0, 6, 12, 24): x, j = C.bessel(n); np.testing.assert_allclose(j, special.jn(n, x), atol=1e-6)
        self.assertAlmostEqual(C.still(6, 3), special.jn_zeros(6, 3)[2], places=3)

    def test_they_have_as_many_arms_as_they_say_and_never_lie_beyond_the_edge(self):
        r = C.ground()[2]
        for i, (_, waves) in enumerate(C.PATTERNS):
            u = C.wave(waves); np.testing.assert_allclose(u, u[:, ::-1], atol=1e-9); self.assertEqual(C.pattern(i)[1][r > C.ROUND].max(), 0)
            arms = np.gcd.reduce([n for _, n, _ in waves])
            if arms: a = np.arange(720) * np.pi / 360; j, k = (np.clip(((.6 * C.ROUND * f(a) + C.SPAN / 2) / C.PX).astype(int), 0, C.SIZE - 1) for f in (np.cos, np.sin)); q = np.abs(np.fft.rfft(u[k, j])); self.assertEqual(int(np.argmax(q[1:]) + 1) % arms, 0)

    def test_there_are_rings_then_6_8_and_12_arms_and_the_last_is_the_richest(self):
        arms = [np.gcd.reduce([n for _, n, _ in w]) for _, w in C.PATTERNS]; self.assertEqual(arms[0], 0); self.assertLessEqual({6, 8, 12}, set(arms))
        r = C.ground()[2]; cells = [sum(ndimage.label((s * C.wave(w) > 0) & (r < C.ROUND))[1] for s in (1, -1)) for _, w in C.PATTERNS]          # the fields between the white lines
        self.assertTrue(cells[0] < cells[2] < cells[6] < cells[-1] == max(cells), cells)

    def test_every_pattern_begins_with_a_kick_of_the_drum(self): self.assertLessEqual(set(C.THROWS), set(drum.KICKS))


class Grains(unittest.TestCase):
    def test_never_too_many_and_always_the_same(self):
        self.assertLessEqual(len(P.size), 60000); q = C.Powder(FIRST, one_foot(STAMP)); n = C.THROWS[3] + 7
        for a, b in zip(P.at(n), q.at(n)): np.testing.assert_array_equal(a, b)

    def test_a_throw_lifts_them_highest_in_the_middle_and_they_fall_as_the_dolls_do(self):
        n = C.THROWS[6] + 10; x, *_ = P.grains(n); r = np.hypot(x[:, 0], x[:, 1]); self.assertGreater(x[r < .03, 2].max(), .06); self.assertLess(x[r > .10, 2].max(), .5 * x[r < .03, 2].max())
        z = np.array([P.grains(n + k)[0][:, 2] for k in range(3)]); up = (z > .005).all(0); np.testing.assert_allclose((z[0] - 2 * z[1] + z[2])[up], -C.GRAVITY * C.PER ** 2, atol=2e-5)

    def test_grains_never_jump(self):
        for n in range(FIRST, C.picture_of(33)):
            a, b = P.grains(n)[0], P.grains(n + 1)[0]; far = np.linalg.norm(b - a, axis=1); self.assertLess(far.max(), .035, n)

    def test_before_the_next_throw_nearly_all_lie_in_the_pattern(self):
        for i in range(1, 8):
            x, colour, _, fly = P.grains(C.THROWS[i + 1] - 1); self.assertLess((x[:, 2] > .004).mean(), .06, i); c = C.pattern(i)[1]; j, k = np.clip(((x[:, :2] + C.SPAN / 2) / C.PX).astype(int), 0, C.SIZE - 1).T; self.assertGreater((c[k, j] == colour)[~fly].mean(), .7, i)

    def test_only_a_light_veil_hangs_before_their_faces(self):
        """a face is 1.5 cm wide and its middle .135 m above her soles; she flies up to 8 cm"""
        for beat in (.9, 3.1, 5.1, 7.1, 11.1, 13.1, 15.1):
            x, _, size, _ = P.grains(C.picture_of(beat))
            for side in (-.058, .058): near = (np.abs(x[:, 0] - side) < .0075) & (x[:, 1] < 0) & (x[:, 2] > .115) & (x[:, 2] < .23); self.assertLess((np.pi * size[near] ** 2).sum() / (.015 * .115), .06, beat)

    def test_none_is_ever_below_the_cloth(self):
        for n in range(C.THROWS[2] - 3, C.THROWS[2] + 12):
            x = P.at(n)[2]; self.assertGreaterEqual((x[:, 2] + C.rides(x) * drum.push(n) / 1000 - C.give(np.hypot(x[:, 0], x[:, 1])) * drum.push(n) / 1000).min(), 0)


class Feet(unittest.TestCase):
    def test_a_foot_wipes_its_place_bare_and_splashes_a_little(self):
        before, after = P.layer(STAMP - 1)[1], P.layer(STAMP + 12)[1]; x, y, _, _ = C.ground(); d = C.from_foot(one_foot(STAMP)[-1, 0], x, y)[0]
        self.assertGreater((before[d < .003] > 0).mean(), .2); self.assertEqual(after[d < .003].max(), 0); np.testing.assert_array_equal(before[d > .021], after[d > .021])
        g, _, _, fly = P.grains(STAMP + 2); self.assertTrue(100 < fly.sum() < 9000, fly.sum()); self.assertLess(g[:, 2].max(), .02); far = C.from_foot(one_foot(STAMP)[-1, 0], *g[fly][:, :2].T)[0]; self.assertLess(far.max(), .04)
        g, *_ = P.grains(STAMP + 12); lie = C.from_foot(one_foot(STAMP)[-1, 0], *g[:, :2].T)[0]; self.assertLess((lie < .003).sum(), 30)

    def test_the_next_throw_heals_the_print(self): n = C.THROWS[8]; np.testing.assert_array_equal(P.layer(n + 17)[1] > 0, C.pattern(8)[1] > 0)


if __name__ == '__main__': unittest.main()
