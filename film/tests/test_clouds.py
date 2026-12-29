"""The clouds of colour over the doorstep: when they burst, that they sink and are gone in time, that the same picture is always the same."""
import pathlib, sys, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import numpy as np
import clouds as C, grains, rangoli, shots

HERE = {s['id']: s for s in shots.read()}
MADE = all((grains.MEDIA / f'motion/{C.DANCE}_{w}.npz').exists() for w in grains.WOMEN)


def feet(*downs):
    """one woman's left foot lifted 4 cm and put down on these rows; the other three stand"""
    f = np.zeros((100, 4, 2, 3)); f[:, 0, :, 2] = .04
    for k in downs: f[k:k + 5, 0, :, 2] = 0
    return f


def mass(picture): g = C.haze(picture); return 0. if g is None else float(g[2].sum() * g[1] ** 3)
def middle(picture): lo, h, thick, _ = C.haze(picture); return float((thick.sum((0, 1)) * (lo[2] + h * (np.arange(thick.shape[2]) + .5))).sum() / thick.sum())


class Throws(unittest.TestCase):
    B = C.Burst(3000, 'puff', ((.01, .02, .002),), (C.PINK, C.TEAL), .05, .08, 1., 2., many=5000, seed=3)

    def test_a_foot_that_comes_down_from_high_up_stamps_and_a_shuffle_does_not(self):
        self.assertEqual([(p, i) for p, i, *_ in C.steps(2900, feet(20, 60))], [(2920, 0), (2960, 0)]); low = feet(20); low[:20, 0, :, 2] = .004; low[25:, 0, :, 2] = .004; self.assertEqual(C.steps(2900, low), [])

    def test_the_haze_opens_quickly_then_slowly_and_never_goes_through_the_floor(self):
        for kind in ('puff', 'ring', 'plume'):
            b = C.replace(self.B, kind=kind); wide = [np.ptp(C.places(b, t, 5000)[:, 0]) for t in (.05, .3, .6, 1.8)]; self.assertGreater(wide[1] - wide[0], wide[2] - wide[1], kind); self.assertGreater(wide[3], wide[1], kind)
            for t in (.02, .5, 1.9): self.assertGreaterEqual(C.places(b, t, 5000)[:, 2].min(), 0, kind)

    def test_nothing_of_a_throw_is_left_at_its_end(self): self.assertEqual(C.left(self.B, 0), 0); self.assertAlmostEqual(C.left(self.B, .4), 1); self.assertEqual(C.left(self.B, self.B.life), 0)

    def test_a_ring_runs_outwards(self):
        b = C.replace(self.B, kind='ring', wide=.07, high=.013); r = [np.median(np.hypot(*(C.places(b, t, 5000)[:, :2] - (.01, .02)).T)) for t in (.1, .3, .8)]; self.assertTrue(r[0] < r[1] < r[2], r)

    def test_tracers_never_jump(self):
        for kind in ('puff', 'ring', 'plume'):
            b = C.replace(self.B, kind=kind); x = np.stack([C.places(b, t, 5000) for t in np.arange(4, 46) / 24]); self.assertLess(np.linalg.norm(np.diff(x, axis=0), axis=2).max(), .03, kind)


@unittest.skipUnless(MADE, 'the dance is not made')
class Film(unittest.TestCase):
    def test_the_air_is_clear_before_and_after_the_scene(self):
        self.assertEqual(C.TO, HERE['f01']['first'])
        for n in (HERE['d01']['first'] - 1, HERE['f01']['first'], HERE['f01']['last']): self.assertIsNone(C.haze(n)); self.assertEqual(len(C.crumbs(n)[2]), 0)

    def test_the_same_picture_is_the_same_whatever_was_shown_before(self):
        a = C.haze(3448); C.haze.cache_clear(); C.haze(3300); C.haze(3470); b = C.haze(3448); [np.testing.assert_array_equal(p, q) for p, q in zip(a, b)]; [np.testing.assert_array_equal(p, q) for p, q in zip(C.crumbs(3448), C.crumbs(3448))]

    def test_the_first_cloud_is_pink(self):
        _, _, thick, rgb = C.haze(3110); r, g, b = (rgb * thick[..., None]).sum((0, 1, 2)) / thick.sum(); self.assertGreater(r, 3 * g); self.assertGreater(r, b)

    def test_the_last_one_is_the_biggest_has_all_five_colours_reaches_over_their_heads_and_sinks(self):
        self.assertEqual(max(HERE['d01']['first'], *range(2875, 3479, 5), key=mass) // 1 >= HERE['d17']['first'], True)
        colours = set(np.unique(C.crumbs(3450)[1])); self.assertLessEqual(set(C.FIVE), colours)
        lo, h, thick, _ = C.haze(3450); z = lo[2] + h * np.arange(thick.shape[2]); high = thick.sum((0, 1)); self.assertGreater(high[z > .16].sum() / high.sum(), .15)
        self.assertGreater(middle(3452), middle(3476) + .01); self.assertLess(mass(HERE['d17']['last']), .45 * max(mass(n) for n in range(3444, 3460, 3)))

    def test_two_rings_in_d10_and_two_in_d11(self):
        p = [b.picture for b in C.bursts() if b.kind == 'ring']; self.assertEqual(sum(abs(q - HERE['d10']['first']) <= 1 for q in p), 2); self.assertEqual(sum(abs(q - HERE['d11']['first']) <= 2 for q in p), 2)          # the foot may come down a picture before the cut

    def test_every_stamp_has_its_puff(self):
        import powder
        first, f = powder.tracks()[C.DANCE]; hits = [h for h in C.steps(first, f) if C.FROM <= h[0] < C.TO]; at = {(b.picture, b.from_[0][:2]) for b in C.bursts() if b.kind == 'puff'}; self.assertGreater(len(hits), 40)
        for p, _, xy, _ in hits: self.assertIn((p, tuple(xy)), at)

    def test_no_picture_asks_too_much(self):
        for n in (3084, 3115, 3222, 3450, 3475): self.assertLess(C.haze(n)[2].size, 1.6 * C.VOXELS); self.assertLess(len(C.crumbs(n)[2]), 60000)

    def test_the_way_to_her_face_is_thin(self):
        s = HERE['d07']; n = s['first'] + 5; first, head, *_ = C.bodies()['mogra']; eye, face = shots.lens(s, n), head[n - first]; q = C.before_faces(np.array([eye + .7 * (face - eye), face + (0, .05, 0)], 'f4'), n); self.assertLess(q[0], .15); self.assertGreater(q[1], .95)


class Faces(unittest.TestCase):
    def test_the_touch_is_there_in_its_shot_and_gone_by_f01(self):
        for who, shot in (('aboli', 'd08'), ('mogra', 'd13')):
            s = HERE[shot]; self.assertGreater(min(C.touched(who, s['first']), C.touched(who, s['last'])), .5); self.assertEqual(C.touched(who, HERE['f01']['first']), 0); self.assertEqual(C.touched(who, HERE['d06']['first']), 0)
            _, _, _, a, b = C.TOUCH[who]; self.assertLessEqual({a, b}, {q['first'] for q in HERE.values()}, 'it may only come and go at a cut')


if __name__ == '__main__': unittest.main()
