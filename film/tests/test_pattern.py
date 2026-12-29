"""The woven pattern of the saree's loose end."""
import pathlib, sys, unittest
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pattern


class Pattern(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.color, cls.gold = (np.asarray(i) for i in pattern.draw('mogra', 3))

    def test_it_has_the_shape_of_the_cloth(s): s.assertEqual(s.color.shape, (520 * 3, 300 * 3, 3)); s.assertEqual(s.gold.shape, (520 * 3, 300 * 3))

    def test_the_borders_mirror_each_other(s): a, b = s.gold[600:1200, :120].astype(float), s.gold[600:1200, ::-1][:, :120].astype(float); s.assertLess(abs(a - b).mean(), 6)

    def test_silk_in_the_middle_border_at_the_edges_and_at_the_end(s):
        silk, border = pattern.COLORS['mogra']; near = lambda c, want: abs(np.asarray(c, float) - want).max() < 14
        s.assertTrue(near(np.median(s.color[30:700, 300:600].reshape(-1, 3), 0), silk)); s.assertTrue(near(s.color[400, 4], border)); s.assertTrue(near(s.color[-4, 450], border))

    def test_the_gold_is_rich_but_the_silk_stays_visible(s): g = s.gold > 100; s.assertGreater(g[1000:1450].mean(), .3); s.assertLess(g[1000:1450].mean(), .7); s.assertLess(g[60:700, 200:700].mean(), .15); s.assertGreater(g[60:700, 200:700].mean(), .03)

    def test_twice_the_same(s): np.testing.assert_array_equal(np.asarray(pattern.draw('mogra', 3)[0]), s.color)


if __name__ == '__main__': unittest.main()
