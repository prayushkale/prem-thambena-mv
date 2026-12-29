import os
import pathlib, sys, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance'), str(FILM / 'tests')]
import numpy as np
import swing
SAGE = pathlib.Path(os.environ['TRIPO_TEST_GLB']) if os.environ.get('TRIPO_TEST_GLB') else pathlib.Path('/nonexistent/tripo-body.glb')          # optional real rigged Tripo body; set TRIPO_TEST_GLB to enable
DOWN = np.array([0, -1., 0])


def globe(r=.15, n=4000):
    """a ball as skin: points and the directions they look"""
    k = np.arange(n) + .5; a, h = np.pi * (1 + 5 ** .5) * k, 1 - 2 * k / n; d = np.stack([np.cos(a) * np.sqrt(1 - h * h), h, np.sin(a) * np.sqrt(1 - h * h)], 1); return d * r, d
def still(p, F): return np.repeat(np.asarray(p, float)[None], F, 0)


class Braid(unittest.TestCase):
    def test_at_rest_it_hangs_straight_down(self):
        x = swing.chain(still([0, 1.5, 0], 30), still(DOWN, 30), None, 15, .042)[-1]; np.testing.assert_allclose(x[:, [0, 2]], 0, atol=.001); np.testing.assert_allclose(x[:, 1], 1.5 - .042 * np.arange(15), atol=.004)

    def test_links_keep_their_length_when_she_jumps(self):
        t = np.arange(60) / 24; top = np.stack([.10 * np.sin(6 * t), 1.5 + .30 * np.abs(np.sin(3.1 * t)), 0 * t], 1); x = swing.chain(top, still(DOWN, 60), None, 15, .042); l = np.linalg.norm(np.diff(x, axis=1), axis=2); np.testing.assert_allclose(l, .042, rtol=.02)

    def test_it_rests_on_the_skin_and_never_goes_in(self):
        p, n = globe(); skin = swing.Skin(still(p, 40), still(n, 40)); t = np.arange(40) / 24; top = np.stack([.03 * np.sin(5 * t), .24 + 0 * t, .02 + 0 * t], 1); x = swing.chain(top, still([0, -.3, 1], 40), skin, 12, .04, thick=.02); self.assertGreater(np.linalg.norm(x[5:, 2:], axis=2).min(), .15 + .015)

    def test_beyond_the_edge_of_the_skin_nothing_gets_pushed(self):
        p, n = globe(); open_ = p[:, 0] < .10; skin = swing.Skin(still(p[open_], 2), still(n[open_], 2)); q = np.array([[.19, .0, .0], [.16, .04, 0], [-.149, 0, 0]])          # the ball has a hole where the arm would be
        np.testing.assert_allclose(skin.push(0, 1, .5, q[:2], .01), q[:2]); self.assertGreater(skin.gap(0, q[:2]).min(), 0); self.assertAlmostEqual(skin.push(0, 1, .5, q[2:], .01)[0, 0], -.16, delta=.002)

    def test_it_never_passes_a_wall(self):
        top = still([0, 1.5, 0], 40) + np.array([0, 0, .2]) * np.linspace(0, 1, 40)[:, None]; wall = (still([0, 0, .1], 40), still([0, 0, 1.], 40)); x = swing.chain(top, still(DOWN, 40), None, 15, .042, walls=(wall,)); self.assertLess(x[:, 6:, 2].max(), .11); np.testing.assert_allclose(np.linalg.norm(np.diff(x, axis=1), axis=2), .042, rtol=.02)

    def test_when_she_moves_fast_only_what_is_too_near_gets_pushed(self):
        p, n = globe(); on = np.array([.10, .04, 0]); skin = swing.Skin(np.stack([p, p + on]), still(n, 2)); d = globe(1., 150)[0]          # 11 cm within one picture
        for u in (.5, 1.): np.testing.assert_allclose(skin.push(0, 1, u, d * .162 + on * u, .01), d * .162 + on * u, atol=1e-9); np.testing.assert_allclose(np.linalg.norm(skin.push(0, 1, u, d * .147 + on * u, .01) - on * u, axis=1), .16, atol=.001)

    def test_her_body_does_not_throw_it_into_the_air(self):
        p, n = globe(); up = np.interp(np.arange(40), [10, 14, 16, 22], [0, .32, .32, 0])[:, None, None] * -DOWN; skin = swing.Skin(still(p, 40) + up, still(n, 40)); top = still([0, .66, -.17], 40)          # a ball shoots up under the hanging plait within four pictures
        x = swing.chain(top, still(DOWN, 40), skin, 15, .042, thick=.02); v = x[:, -1] - x[:, 3]; self.assertLess(np.degrees(np.arccos(-v[:, 1] / np.linalg.norm(v, axis=1))).max(), 75)

    def test_it_does_not_float_when_she_drops_fast(self):
        y = 1.5 - np.interp(np.arange(40), [10, 14], [0, .55]); x = swing.chain(np.stack([0 * y, y, 0 * y], 1), still([0, -.9, -.44], 40), None, 15, .042); v = np.diff(x[:, 3:], axis=1); self.assertLess(np.degrees(np.arccos(-v[..., 1] / np.linalg.norm(v, axis=2))).max(), 66)

    def test_two_runs_give_the_same_numbers(self):
        t = np.arange(20) / 24; top = np.stack([.1 * np.sin(9 * t), 1.5 + 0 * t, 0 * t], 1); np.testing.assert_array_equal(swing.chain(top, still(DOWN, 20), None, 15, .042), swing.chain(top, still(DOWN, 20), None, 15, .042))


class SareeEnd(unittest.TestCase):
    def held(self, F): x = np.linspace(-.03, .03, 17); return still(np.stack([x, 1.4 + 0 * x, .012 * np.sin(np.arange(17) * np.pi / 2)], 1)[None], F)

    def test_at_rest_it_hangs_down_in_folds(self):
        x = swing.cloth(self.held(30), None, wide=.24, long=.55, rows=20)[-1]; self.assertEqual(x.shape, (20, 17, 3)); self.assertLess(x[-1, :, 1].max(), 1.4 - .52); self.assertGreater(np.ptp(x[-1, :, 0]), .066); self.assertLess(np.ptp(x[-1, :, 0]), .235)          # it opens a little towards the bottom

    def test_it_opens_like_a_fan_towards_its_end(self):
        x = swing.cloth(self.held(40), None, wide=.30, long=.52, rows=20)[-1]; wide = np.ptp(x[:, :, 0], axis=1); self.assertLess(wide[4], .125); self.assertGreater(wide[-1], .15); self.assertLess(wide[-1], .24); self.assertGreater(np.diff(wide[::3]).min(), -.004)          # narrow at the shoulder, ever wider further down

    def test_it_does_not_stretch_when_she_turns(self):
        a = np.linspace(0, 14, 48)[:, None]; h = self.held(48)[:, 0]; h = np.stack([h[..., 0] * np.cos(a) + (h[..., 2] - .12) * np.sin(a), h[..., 1], (h[..., 2] - .12) * np.cos(a) - h[..., 0] * np.sin(a)], 2)[:, None]; x = swing.cloth(h, None, wide=.24, long=.55, rows=20)
        down = np.linalg.norm(np.diff(x, axis=1), axis=3); np.testing.assert_allclose(down, .55 / 19, rtol=.06)
        self.assertGreater(np.linalg.norm(x[-1, -1, :, [0, 2]].T, axis=1).mean(), .14)                              # a turn makes it fly out

    def test_it_never_passes_a_wall(self):
        h = self.held(20) + np.array([0, 0, .5]) * np.linspace(0, 1, 20)[:, None, None, None]; wall = (still([0, 0, .1], 20), still([0, 0, 1.], 20)); x = swing.cloth(h, None, wide=.24, long=.45, rows=16, walls=(wall,)); self.assertLess(x[:, 6:, :, 2].max(), .101)

    def test_a_pull_draws_it_aside(self):
        x = swing.cloth(self.held(40), None, wide=.24, long=.45, rows=16, pull=still([0, 0, -60.], 40))[-1]; self.assertLess(x[-1, :, 2].mean(), -.2); np.testing.assert_array_equal(swing.cloth(self.held(5), None, wide=.24, long=.45, rows=16), swing.cloth(self.held(5), None, wide=.24, long=.45, rows=16, pull=np.zeros((5, 3))))

    def test_it_lies_only_on_her_whose_dance_says_so_and_only_then(self):
        from types import SimpleNamespace as N
        C = N(LIES=[(4, 6, 'aboli')]); b = np.array([3, 3.75, 4, 5, 6, 6.25, 7]); np.testing.assert_allclose(swing.lying(C, 'aboli', b), [0, .5, 1, 1, 1, .5, 0]); self.assertFalse(swing.lying(C, 'mogra', b).any()); self.assertFalse(swing.lying(N(), 'aboli', b).any())

    def test_it_lies_on_her_and_never_goes_in(self):
        p, n = globe(.2); skin = swing.Skin(still(p, 30), still(n, 30)); x = swing.cloth(self.held(30) + [0, -1.15, .02], skin, wide=.24, long=.45, rows=16); self.assertGreater(np.linalg.norm(x[5:, 1:], axis=3).min(), .2)


def ball(r, at=(0, 0, 0), n=1500):
    from scipy.spatial import ConvexHull
    p, d = globe(r, n); t = ConvexHull(p).simplices; out = (np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]) * p[t[:, 0]]).sum(1) > 0; return p + at, d, np.where(out[:, None], t, t[:, ::-1])


class Layers(unittest.TestCase):
    def test_skin_hidden_under_other_skin_does_not_count(self):
        (a, na, ta), (b, nb, tb) = ball(.15), ball(.06, (.12, 0, 0)); P, T = np.r_[a, b], np.r_[ta, tb + len(a)]; keep = swing.shows(P, T, np.r_[na, nb], np.arange(len(P)))          # a small ball stuck half into a big one
        d = np.linalg.norm(P - [.12, 0, 0], axis=1); e = np.linalg.norm(P, axis=1); hidden = np.r_[d[:len(a)] < .055, e[len(a):] < .145]; self.assertFalse(np.isin(np.nonzero(hidden)[0], keep).any()); clear = np.r_[d[:len(a)] > .07, e[len(a):] > .16]; self.assertTrue(np.isin(np.nonzero(clear)[0], keep).all())

    def test_the_braid_is_pushed_until_it_is_out_not_once(self):
        class Half(swing.Skin):                             # a floor at 1.2 that one push gets only half of the way out of, as between two layers
            def push(s, g, h, u, q, thick): q = q.copy(); q[:, 1] += .5 * np.maximum(1.2 - q[:, 1], 0); return q
        x = swing.chain(still([0, 1.5, 0], 20), still(DOWN, 20), Half(np.zeros((20, 1, 3)), np.zeros((20, 1, 3))), 15, .042); self.assertGreater(x[-1, 3:, 1].min(), 1.14)

    def test_what_is_far_from_all_skin_is_not_inside_it(self):
        p, n = globe(.2); skin = swing.Skin(still(p[p[:, 0] < 0], 1), still(n[p[:, 0] < 0], 1)); q = np.array([[.12, 0, 0], [-.17, 0, 0]])          # behind the only skin there is, but 12 cm off
        g = skin.gap(0, q); self.assertGreater(g[0], 0); self.assertAlmostEqual(g[1], -.03, delta=.005)


class Report(unittest.TestCase):
    def test_it_says_where_the_worst_spot_is_and_in_how_many_pictures_it_is_too_deep(self):
        import song
        g = np.full(60, .002); g[[7, 8, 30]] = -.015, -.079, -.004; first = song.picture_of(40, 1); p = first + 8
        self.assertEqual(swing.spot(g, first, 40), f'-79 mm (picture {p}, beat {song.beat_at(p, 40):.1f}; 2 under -10)')


@unittest.skipUnless(SAGE.exists(), 'the stand-in body is not on this computer')
class OnARealBody(unittest.TestCase):
    def test_in_a_hop_both_hang_behind_her_and_outside_her_body(self):
        import body, chorus1, wear
        from pose import I, solve
        b = body.load(SAGE); (R0, P0), (R1, P1) = solve(dict(chorus1.WHO['aboli'])[2]), solve(dict(chorus1.WHO['aboli'])[4]); P = []; F = 37
        for f in range(F): u = .5 - .5 * np.cos(f / 12 * 2 * np.pi); P.append(P1 + [0, (P0[0, 1] - P1[0, 1]) * u, 0])                   # up and down once per beat
        w = wear.wear(b, np.array([R1] * F), np.array(P), skin=False); skin = swing.Skin.of(w); x = swing.braid(w, skin); y = swing.saree_end(w, skin, across=17, rows=18); neck = w.at('Neck')
        shoulder = w.at('LeftArm'); self.assertLess(abs(y[:, 0].mean(1) - (shoulder + w.at('LeftShoulder')) / 2).max(), .12); self.assertLess((x[:, -1, 2] - neck[:, 2]).max(), 0); self.assertLess((y[:, -1, :, 2].max(1) - neck[:, 2]).max(), .02); self.assertLess((y[:, -1, :, 1].max(1) - neck[:, 1]).max(), -.10)
        for name, q in (('braid', x[:, 3:]), ('saree end', y[:, 4:].reshape(F, -1, 3))): self.assertGreater(min(skin.gap(f, q[f]).min() for f in range(F)), .004, name)

    def test_it_adds_both_to_the_motion_file_and_keeps_the_rest(self):
        import tempfile
        import body, chorus1, wear
        from pose import solve
        b = body.load(SAGE); R1, P1 = solve(dict(chorus1.WHO['aboli'])[2]); w = wear.wear(b, np.array([R1] * 3), np.array([P1] * 3), skin=False)
        with tempfile.TemporaryDirectory() as d:
            f = pathlib.Path(d) / 'dance.npz'; np.savez(f, names=np.array(b.names), turns=wear.turns(b, w.R), root=w.P[:, 0], R=w.R, P=w.P, first=1405); swing.add_to(f, b); q = np.load(f)
            self.assertEqual({k: q[k].shape[0] for k in ('braid', 'saree_end', 'R')}, dict(braid=3, saree_end=3, R=3)); self.assertEqual(int(q['first']), 1405); np.testing.assert_array_equal(q['P'], w.P)

    def test_when_she_bows_to_the_side_the_braid_stays_behind_her_arm(self):
        import body, chorus1_b, wear
        from pose import rx, rz, solve
        b = body.load(SAGE); R1, P1 = solve(dict(chorus1_b.WHO['mogra'])[1]); T = [rz(-35 * u) @ rx(45 * u) for u in np.interp(np.arange(30), [4, 14], [0, 1])]; w = wear.wear(b, np.array([t @ R1 for t in T]), np.array([(P1 - P1[0]) @ t.T + P1[0] for t in T]), skin=False)          # both arms out
        x = swing.braid(w, swing.Skin.of(w))[:, 3:]; near = []
        for p, q in (('LeftArm', 'LeftForeArm'), ('RightArm', 'RightForeArm')): p, q = w.at(p)[:, None], w.at(q)[:, None]; v = np.clip(((x - p) * (q - p)).sum(2) / ((q - p) ** 2).sum(2), 0, 1)[..., None]; near.append(np.linalg.norm(x - p - (q - p) * v, axis=2).min())
        self.assertGreater(min(near), .06, np.round(near, 3))


if __name__ == '__main__':
    unittest.main()
