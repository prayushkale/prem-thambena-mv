import pathlib, sys, tempfile, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import numpy as np
import arm, grains, powder, rangoli


def stamps(n=40):
    """one foot that comes down twice and slides, the other three stay in the air. -> (n, 4 feet, heel and toe, x y z) in metres on the doll"""
    f = np.zeros((n, 4, 2, 3)); f[..., 2] = .05; f[:, 0, 0, :2] = (0, 0); f[:, 0, 1, :2] = (.018, 0)
    z = np.full(n, .02); z[5:15] = 0; z[25:] = 0; f[:, 0, :, 2] = z[:, None]; f[28:34, 0, :, 0] += np.linspace(0, .03, 6)[:, None]; f[34:, 0, :, 0] += .03; return f


class Feet(unittest.TestCase):
    def test_from_the_body_to_the_floor(self):
        names = [s + n for s in ('Left', 'Right') for n in ('Foot', 'ToeBase', 'Toe_End')]; P = np.zeros((2, 6, 3)); P[:, :, 0] = .5; P[:, :, 2] = 1.; P[:, 0, 1] = P[:, 3, 1] = .08; P[:, 1, 1] = P[:, 4, 1] = .03
        f = grains.feet_of(names, P, (-.06, .01, 0))
        self.assertEqual(f.shape, (2, 2, 2, 3)); np.testing.assert_allclose(f[0, 0, 1], [-.06 + .5 * arm.SMALL, .01 - arm.SMALL, 0], atol=1e-12)


class Grains(unittest.TestCase):
    def run_all(self, first=100): return list(grains.simulate(first, stamps()))

    def test_two_runs_give_the_same_grains(self):
        for a, b in zip(self.run_all(), self.run_all()):
            for x, y in zip(a, b): np.testing.assert_array_equal(x, y)

    def test_no_grain_disappears_and_none_is_below_the_floor(self):
        was = 0; colour = size = np.empty(0)
        for picture, x, c, r in self.run_all():
            self.assertGreaterEqual(len(x), was); np.testing.assert_array_equal(c[:was], colour); np.testing.assert_array_equal(r[:was], size); was, colour, size = len(x), c, r
            self.assertTrue(np.all(x[:, 2] >= r - 1e-7)); self.assertEqual((len(c), len(r)), (len(x), len(x))); self.assertTrue(np.all((c >= 1) & (c <= 6)))
        self.assertGreater(was, 0)

    def test_powder_flies_up_where_a_foot_lands_and_lies_there(self):
        out = self.run_all(); self.assertEqual(len(out[4][1]), 0); self.assertGreater(len(out[5][1]), 100)
        self.assertGreater(max(x[:, 2].max() for _, x, _, _ in out[5:15]), .004); x = out[-1][1]
        self.assertLess(np.hypot(*(x[:, :2] - (.02, 0)).T).max(), .09); self.assertGreater((x[:, 2] < .001).mean(), .9)

    def test_a_picture_does_not_depend_on_where_the_writing_starts(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            grains.write(100, stamps(), 100, 130, a); grains.write(100, stamps(), 129, 130, b)
            self.assertEqual(sorted(p.name for p in pathlib.Path(b).iterdir()), ['129.npz', '130.npz'])
            for k in ('places', 'colour', 'size'): np.testing.assert_array_equal(np.load(f'{a}/130.npz')[k], np.load(f'{b}/130.npz')[k])


class Maps(unittest.TestCase):
    def one_line(self):
        h, c = np.zeros((rangoli.SIZE,) * 2, 'f4'), np.zeros((rangoli.SIZE,) * 2, 'u1'); rangoli.lay(h, c, (-.05, 0), (.05, 0), .006, .001, 2); return h, c

    def test_the_skin_rises_under_the_powder_and_hides_where_there_is_none(self):
        skin, rgba = powder.maps(*self.one_line()); self.assertEqual(rgba.shape, (rangoli.SIZE, rangoli.SIZE, 4))
        self.assertTrue(.0008 < powder.height(skin, 0, 0) < .0015); self.assertAlmostEqual(float(powder.height(skin, 0, .05)), powder.UNDER, places=6); self.assertGreaterEqual(skin[skin > powder.UNDER].min(), powder.SKIN - 1e-6)

    def test_the_picture_has_its_colour_on_the_same_place_bottom_row_first(self):
        h, c = self.one_line(); rgba = powder.maps(h, c)[1]; on = rgba[::-1, :, 3] > .5; rows, cols = np.nonzero(on); x, y = rangoli.places(cols, rows)
        self.assertLess(np.abs(y).max(), .009); self.assertTrue(-.059 < x.min() < -.052 and .052 < x.max() < .059)
        np.testing.assert_allclose(np.median(rgba[::-1][on & (rangoli.grit() > .28)][:, :3], axis=0), rangoli.COLOURS[2], atol=.08)

    def test_a_line_has_uneven_edges_and_the_same_ones_every_time(self):
        h, c = self.one_line(); a = powder.maps(h, c)[1]; np.testing.assert_array_equal(a, powder.maps(h, c)[1])
        mid = a[::-1, 900:1150, 3] > .5; top = mid.argmax(axis=0); self.assertGreaterEqual(np.ptp(top), 2); self.assertLess(np.ptp(top), 20)


class Tracks(unittest.TestCase):
    @unittest.skipUnless((grains.MEDIA / 'motion/doorstep_mogra.npz').exists(), 'no motion on this computer')
    def test_the_same_feet_as_grains_load_gives(self):
        got = powder.tracks()
        for d, (first, feet) in got.items(): a, b = grains.load(d); self.assertEqual(a, first); np.testing.assert_array_equal(b, feet)


class Loose(unittest.TestCase):
    TRACKS = dict(doorstep=(100, stamps()), flower=(130, stamps()))

    def test_on_a_held_pose_the_grains_are_those_of_that_pose(self):
        loose = powder.Loose(self.TRACKS); seen = {p: q for p, *q in grains.simulate(100, stamps())}
        for pose in (110, 126, 106):          # backwards too
            got = loose.at(pose, 'doorstep'); shown = powder.Loose.shown(100, *seen[pose])
            for a, b in zip(got, shown): np.testing.assert_array_equal(a, b)

    def test_a_shown_grain_stays_shown_and_some_are_shown(self):
        loose = powder.Loose(self.TRACKS); was = None
        for p in (106, 120, 139):
            _, colour, size = loose.at(p, 'doorstep')
            if was is not None: np.testing.assert_array_equal(size[:len(was)], was)
            was = size
        self.assertTrue(0 < len(was) < len(list(grains.simulate(100, stamps()))[-1][3]))

    def test_the_grains_of_an_earlier_dance_stay_lying(self):
        loose = powder.Loose(self.TRACKS); end = loose.at(139, 'doorstep'); later = loose.at(131, 'flower')
        for a, b in zip(later, end): np.testing.assert_array_equal(a[:len(b)], b)
        self.assertEqual(len(loose.at(99)[2]), 0); self.assertLessEqual(len(later[2]), powder.MOST)


    def test_the_whirl_starts_on_a_tidied_floor_and_its_grains_end_on_their_own_petals(self):
        feet = stamps(); feet[..., 0] *= .8; loose = powder.Loose(dict(self.TRACKS, fugdi=(4214, feet))); x, c, r = loose.at(4253, 'fugdi'); self.assertGreater(len(r), 20)
        (rows, cols), hue = rangoli.middle()[0], rangoli.wheel()[1][1]; j = ((x[:, 0] - rangoli.X0) / rangoli.PX).astype(int) - cols.start; i = ((rangoli.Y1 - x[:, 1]) / rangoli.PX).astype(int) - rows.start; np.testing.assert_array_equal(hue[i, j], c)
        self.assertLess(np.hypot(x[:, 0], x[:, 1]).max(), rangoli.WHEEL + .001); early = loose.at(4230, 'fugdi'); np.testing.assert_array_equal(early[1], c[:len(early[1])]); np.testing.assert_array_equal(early[2], r[:len(early[2])])


if __name__ == '__main__': unittest.main()
