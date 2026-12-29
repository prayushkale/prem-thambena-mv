"""The loudspeaker's cloth kicks when a dancer lands or leaves, and lies still soon after."""
import pathlib, sys, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import drum, song, speaker


def at(beat): return song.picture_of(speaker.BAR, 1 + beat)


class Drum(unittest.TestCase):
    def test_it_kicks_when_a_dancer_leaves_and_when_she_lands(self):
        for who in speaker.THROWS:
            for a, b, _ in speaker.THROWS[who]:
                for m in (a, b): self.assertAlmostEqual(drum.push(at(m)), drum.HIGHEST, msg=(who, m))

    def test_never_more_than_six_millimetres_and_never_below_rest(self):
        p = [drum.push(n) for n in range(at(-4), at(36))]; self.assertLessEqual(max(p), 6); self.assertGreaterEqual(min(p), 0)

    def test_it_is_still_before_the_first_throw_and_soon_after_the_last(self):
        self.assertEqual(drum.push(at(0) - 1), 0); self.assertEqual(drum.push(at(35)), 0); self.assertEqual(drum.push(0), 0)

    def test_it_dies_away_quickly(self):
        n = at(8.3); self.assertGreater(drum.push(n), drum.push(n + 2)); self.assertGreater(drum.push(n + 2), 0); self.assertLess(drum.push(n + 6), .6)          # a quarter of a second

    def test_the_same_picture_gives_the_same_cloth(self): self.assertEqual(drum.push(at(12) + 1), drum.push(at(12) + 1))


if __name__ == '__main__': unittest.main()
