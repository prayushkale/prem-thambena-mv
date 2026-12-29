import pathlib, sys, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'face')]
import numpy as np
import tuck


def tube(x, y, rx, ry, z0, z1, rows=60, n=24):
    """a closed upright tube, points and triangles; x = out of the face, y = her left, z up"""
    a = np.arange(n) / n * 2 * np.pi; Z = np.linspace(z0, z1, rows); P = np.stack([x + rx * np.cos(a)[None].repeat(rows, 0), y + ry * np.sin(a)[None].repeat(rows, 0), Z[:, None].repeat(n, 1)], -1).reshape(-1, 3)
    T = [q for r in range(rows - 1) for k in range(n) for q in ((r * n + k, r * n + (k + 1) % n, (r + 1) * n + k), (r * n + (k + 1) % n, (r + 1) * n + (k + 1) % n, (r + 1) * n + k))]; return P, np.array(T)


def legs(strip=True):
    parts = [tube(0, .06, .05, .05, .05, .45), tube(0, -.06, .05, .05, .05, .45)] + ([tube(-.065, -.03, .006, .01, .2, .42)] if strip else []); n = np.cumsum([0] + [len(p) for p, _ in parts]); P = np.vstack([p for p, _ in parts]); T = np.vstack([t + n[i] for i, (_, t) in enumerate(parts)])
    J = np.zeros((len(P), 4), 'u1'); W = np.zeros((len(P), 4), 'f4'); W[:, 0] = 1; J[:n[1], 0] = 1; J[n[1]:n[2], 0] = 2; J[n[2]:, 0] = 1; return P, T, J, W, n


class Tuck(unittest.TestCase):
    def test_it_finds_the_strip_and_nothing_else(self):
        P, T, J, W, n = legs(); s = tuck.strip(P, T); self.assertGreater(s[n[2]:].mean(), .95); self.assertFalse(s[:n[2]].any())

    def test_without_a_strip_nothing_is_found(self):
        P, T, *_ = legs(False); self.assertFalse(tuck.strip(P, T).any())

    def test_a_bump_on_the_leg_is_no_strip(self):
        P, T, *_ = legs(False); q, t = tube(-.056, -.06, .005, .01, .3, .33, 8); self.assertFalse(tuck.strip(np.vstack([P, q]), np.vstack([T, t + len(P)])).any())

    def test_the_strip_ends_up_inside_the_leg_and_moves_with_it(self):
        P, T, J, W, n = legs(); s = tuck.strip(P, T); Q, J2, W2 = tuck.tuck(P, T, J, W, s); d = np.hypot(Q[s, 0], Q[s, 1] + .06); self.assertLess(d.max(), .03)
        np.testing.assert_array_equal(Q[~s], P[~s]); np.testing.assert_array_equal(J2[~s], J[~s]); self.assertTrue(np.all((J2[s] == 2) | (W2[s] < 1e-6))); np.testing.assert_allclose(W2.sum(1), 1, atol=1e-5)

    def test_a_fold_that_sticks_out_of_a_leg_is_laid_inside_it(self):
        P, T, *_ = legs(False); a = np.degrees(np.arctan2(P[:, 1] + .06, -P[:, 0])); fold = (P[:, 1] < 0) & (abs(a - 40) < 9) & (P[:, 2] > .15) & (P[:, 2] < .3); self.assertGreater(fold.sum(), 15); F = P.copy(); F[fold, :2] = [0, -.06] + (F[fold, :2] - [0, -.06]) * 1.5
        Q, k, n = tuck.scrap(F, T, (-1, 22, 60, .13, .32)); r = np.hypot(Q[:, 0], Q[:, 1] + .06); self.assertLess(r[fold].max(), .0505); self.assertGreater(r[fold].min(), .040); self.assertLessEqual(set(np.nonzero(fold)[0]), set(k)); np.testing.assert_allclose((n[:, :2] * (Q[k, :2] - [0, -.06])).sum(1) / r[k], 1, atol=.02)
        rest = np.setdiff1d(np.arange(len(P)), k); np.testing.assert_array_equal(Q[rest], F[rest]); np.testing.assert_allclose(Q[k], P[k], atol=.006)          # and the leg is round again


if __name__ == '__main__': unittest.main()
