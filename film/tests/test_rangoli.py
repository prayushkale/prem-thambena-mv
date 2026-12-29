import pathlib, sys, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import numpy as np
from scipy import ndimage
import powder, rangoli as R, song

FIRST, END = R.FEET_FROM, song.PICTURES


def one_foot():
    """one foot, down from the start, slides 3 cm to our right over pictures 10 to 20; three more stay in the air"""
    f = np.zeros((40, 4, 2, 3)); f[..., 2] = .05; f[:, 0, :, 2] = 0; f[:, 0, 0, :2] = (.05, -.04); f[:, 0, 1, :2] = (.068, -.04); f[:, 0, :, 0] += np.clip((np.arange(40) - 10) * .003, 0, .03)[:, None]; return [(FIRST, f)]


def whirl():
    """four feet that go round the middle as fugdi does: six turns, a stop, three turns back"""
    first = 4214; n = np.arange(first, 4911); (a, b), (c, d) = R.WHIRLS; turn = 2 * np.pi * (6 * np.clip((n - a) / (b - a), 0, 1) - 3 * np.clip((n - c) / (d - c), 0, 1)); f = np.zeros((len(n), 4, 2, 3))
    for i, (side, off) in enumerate(((np.pi, .3), (np.pi, -.3), (0, .3), (0, -.3))):
        for e, r in enumerate((.026, .013)): f[:, i, e, 0] = r * np.cos(turn + side + off); f[:, i, e, 1] = r * np.sin(turn + side + off)
    return [(first, f)]


def radius(): x, y = R.places(np.arange(R.SIZE)[None], np.arange(R.SIZE)[:, None]); return np.hypot(x, y), x, y


class His(unittest.TestCase):
    def test_at_the_start_there_is_only_his_half_ring(self):
        h, c = R.at(0, one_foot()); self.assertEqual((h.shape, c.shape), ((2048, 2048), (2048, 2048))); rows, cols = np.nonzero(c); x, y = R.places(cols, rows); r = np.hypot(x, y)
        self.assertGreater(len(x), 1000); self.assertLess(y.max(), 0); self.assertTrue(R.RING[0] - .001 < r.min() and r.max() < R.RING[1]); np.testing.assert_array_equal(h > 0, c > 0)

    def test_the_finished_ring_is_his_ring_gone_on_with(self):
        his, done = R.at(0, [])[1], R.at(END, [])[1]; self.assertGreater((his == done)[his > 0].mean(), .999); self.assertGreater((done > 0).sum(), 3 * (his > 0).sum())


class Feet(unittest.TestCase):
    def test_all_six_colours_lie_where_they_dance(self): self.assertEqual({R.colour_at(x, 0.) for x in np.linspace(-.16, .22, 90)}, set(range(1, 7)))

    def test_it_grows_only_where_a_foot_has_been(self):
        ring = R.at(0, [])[0] > 0; h = R.at(FIRST + 30, one_foot())[0]; rows, cols = np.nonzero((h > 0) & ~ring); x, y = R.places(cols, rows)
        self.assertGreater(len(x), 500); self.assertLess(np.hypot(x - np.clip(x, .05, .098), y + .04).max(), .025)

    def test_the_same_picture_whatever_was_asked_before(self):
        t = one_foot() + [(FIRST + 15, one_foot()[0][1] * (-1, 1, 1))]; fresh = {p: R.Band(t).at(p) for p in (FIRST + 8, FIRST + 22, FIRST + 38)}
        for p in (FIRST + 8, FIRST + 38, FIRST + 22, FIRST + 22):
            for a, b in zip(R.at(p, t), fresh[p]): np.testing.assert_array_equal(a, b)

    def test_nothing_changes_in_an_answer_that_was_given(self):
        t = one_foot(); a = R.at(FIRST + 5, t); keep = a[1].copy(); R.at(FIRST + 30, t); a[1][:] = 0; np.testing.assert_array_equal(R.at(FIRST + 5, t)[1], keep)


class Words(unittest.TestCase):
    def test_every_sign_is_there(self):
        shape = R.write(); pieces, n = ndimage.label(shape); y = [R.places(0, c[0])[1] for c in ndimage.center_of_mass(shape, pieces, range(1, n + 1))]
        self.assertEqual(n, 3); self.assertEqual(sorted(v > 0 for v in y), [False, False, True])          # प्रेम, थांबेना and its dot
        size = sorted(ndimage.sum(shape, pieces, range(1, n + 1))); self.assertGreater(size[0] * R.PX ** 2, 7e-5); self.assertGreater(size[1], 20000)
        holes = ndimage.label(~shape)[1] - 1; self.assertGreaterEqual(holes, 4)          # inside प, in the two halves of ब, between the stems

    def test_the_dot_stands_free(self):
        _, _, (x, y, r) = R.words(); shape = R.write(dotted=0); rows, cols = np.nonzero(shape); u, v = R.places(cols, rows); self.assertGreater(np.hypot(u - x, v - y).min() - r, .002); self.assertGreater(np.hypot(x, y) - r - R.WHEEL, .003)

    def test_signs_and_dots_are_free_of_colour_in_every_part_of_the_last_chorus(self):
        shape = R.write(); halo = ndimage.binary_dilation(shape, iterations=5) & ~shape
        for p in (R.LAST_STEP, 4480, 4560, 4640, 4760, END):
            h, c = R.at(p, whirl()); self.assertTrue(np.isin(c[shape], (R.WHITE, R.SAND)).all()); self.assertTrue((h[shape] >= R.LETTER).all()); self.assertEqual((c[halo] > 0).sum(), 0, p)

    def test_in_the_picture_the_camera_sees_the_dot_is_still_round_and_free(self):
        rgba = powder.maps(*R.at(END, []))[1][::-1]; _, _, (x, y, r) = R.words(); at, u, v = R.box(x - .009, x + .009, y - .009, y + .009); d = np.hypot(u - x, v - y); on = rgba[at][..., 3] > .5; white = rgba[at][..., :3].min(-1) > .45
        self.assertTrue(white[d < r - .0012].all()); self.assertFalse(on[(d > r + .0012) & (d < r + .0022)].any())

    def test_the_last_two_strokes_come_under_their_feet(self):
        lacks = R.write(0, 0); self.assertEqual((R.at(R.WRITE_TO, [])[1][R.write() & ~lacks] > 0).sum(), 0)
        half = R.at(sum(R.SIGN) // 2, [])[1] > 0; sign = R.write(1, 0) & ~lacks; self.assertTrue(.2 < half[sign].mean() < .9); dot = R.write() & ~R.write(1, 0)
        self.assertEqual((R.at(R.DOT[0] - 1, [])[1][dot] > 0).sum(), 0); self.assertTrue((R.at(R.DOT[1], [])[1][R.write()] > 0).all())

    def test_words_paisleys_ring_and_wheel_do_not_touch(self):
        r, x, y = radius(); w = R.write(); self.assertGreater(r[w].min(), R.WHEEL + .002); self.assertLess(r[w].max(), R.RING[0] - .001)
        side = R.side().c > 0; self.assertFalse((side & (R.ring().c > 0)).any()); self.assertFalse((side & ndimage.binary_dilation(w, iterations=6)).any()); self.assertGreater(r[side].min(), .11)          # their feet come .108 far


class Beauty(unittest.TestCase):
    def test_the_ring_is_the_same_all_round(self):
        c = R.ring().c > 0; r, x, y = radius(); a = np.arctan2(y, x); rows, cols = np.nonzero(c)
        for k in (2, 5, 16):          # turned by k pairs of petals
            t = k * np.pi / 8; u, v = R.places(cols, rows); i = ((R.Y1 - (u * np.sin(t) + v * np.cos(t))) / R.PX).astype(int); j = ((u * np.cos(t) - v * np.sin(t) - R.X0) / R.PX).astype(int); self.assertGreater(c[i, j].mean(), .985)

    def test_left_is_right_beside_the_ring(self): on = R.side().c > 0; self.assertGreater((on & on[:, ::-1]).sum() / on.sum(), .985)

    def test_two_shades_in_every_petal_and_no_empty_ring(self):
        c = R.at(END, [])[1]; self.assertEqual(set(np.unique(c)), set(range(14))); r, _, _ = radius(); self.assertGreater((c[(r > .169) & (r < .205)] > 0).mean(), .97)

    def test_nothing_is_cut_off_at_the_edge_of_the_map(self): c = R.at(END, [])[1]; self.assertEqual((c[0] > 0).sum() + (c[-1] > 0).sum() + (c[:, 0] > 0).sum() + (c[:, -1] > 0).sum(), 0)


class Whirl(unittest.TestCase):
    def test_it_changes_only_where_a_foot_sweeps_by(self):
        t = whirl(); feet = t[0][1]
        for p in (4470, 4540, 4600, 4740, 4780):
            a, b = R.at(p, t), R.at(p + 2, t); rows, cols = np.nonzero(a[1] != b[1]); x, y = R.places(cols, rows); self.assertGreater(len(x), 20, p); self.assertLess(np.hypot(x, y).max(), R.WHEEL + .001)
            q = [np.arctan2(*(feet[k - t[0][0], 2:].mean((0, 1)) - feet[k - t[0][0], :2].mean((0, 1)))[1::-1]) for k in (p, p + 2)]; mid, half = q[0] + ((q[1] - q[0] + np.pi) % (2 * np.pi) - np.pi) / 2, abs((q[1] - q[0] + np.pi) % (2 * np.pi) - np.pi) / 2
            self.assertLess(np.abs((np.arctan2(y, x) - mid + np.pi / 2) % np.pi - np.pi / 2).max(), half + .02, p)

    def test_it_grows_from_the_leaf_to_the_perfect_wheel_without_a_jump(self):
        t = whirl(); done = R.wheel()[1][1]; w = R.middle()[0]; part = [(R.at(p, t)[1][w] == done)[done > 0].mean() for p in (4420, 4480, 4540, 4600, 4655, 4720, 4770, 4813, 4815)]
        self.assertTrue(all(b >= a - .02 for a, b in zip(part, part[1:])), part); self.assertLess(part[0], .3); self.assertEqual(part[-1], 1); self.assertGreater(part[-2], .999)

    def test_no_dancing_after_it_disturbs_it(self):
        t = whirl(); a = R.at(R.WHIRLS[1][1] + 1, t)
        for p in (4850, 4910, END):
            for q, z in zip(a, R.at(p, t)): np.testing.assert_array_equal(q, z)

    def test_the_real_feet_finish_it(self):
        t = powder.tracks()
        if 'fugdi' not in t: self.skipTest('no motion on this computer')
        done = R.wheel()[1][1]; self.assertGreater((R.at(R.WHIRLS[1][1], [t['fugdi']])[1][R.middle()[0]] == done)[done > 0].mean(), .999)


if __name__ == '__main__': unittest.main()
