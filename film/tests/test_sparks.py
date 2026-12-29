import pathlib, sys, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(FILM))
import numpy as np
import song, sparks


class Fireworks(unittest.TestCase):
    def test_a_burst_opens_sinks_and_goes_out(self):
        self.assertIsNone(sparks.burst(-.01)); self.assertIsNone(sparks.burst(sparks.LIFE + .01)); t = np.linspace(.001, sparks.LIFE, 60); size, drop, glow = np.array([sparks.burst(x) for x in t]).T
        self.assertTrue((np.diff(size) > 0).all()); self.assertLess(size[0], .05); self.assertGreater(size[-1], .95); self.assertTrue((np.diff(drop) > 0).all()); self.assertLess(glow[-1], .02); self.assertGreater(glow.max(), .95); self.assertLessEqual(glow.max(), 1)

    def test_they_open_on_a_beat(self):
        for s in sparks.SHOW: self.assertEqual(s.beat, round(s.beat), s); self.assertTrue(1 <= s.beat <= 4, s)

    def test_the_sky_is_never_dark_for_long_over_the_mirror(self):
        lit = [max((a[3] for a in sparks.alive(n)), default=0) for n in range(song.picture_of(40, 2), song.picture_of(48, 2))]; dark = longest = 0
        for g in lit: dark = dark + 1 if g < .1 else 0; longest = max(longest, dark)
        self.assertLess(longest, song.FPS)

    def test_only_a_few_at_once(self): self.assertLessEqual(max(len(sparks.alive(n)) for n in range(song.PICTURES)), 5)


if __name__ == '__main__':
    unittest.main()
