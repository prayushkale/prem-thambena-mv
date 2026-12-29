import json, pathlib, re, sys, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import song, words


class Words(unittest.TestCase):
    def test_words_stand_in_order_and_inside_the_song(self):
        t = [s for s, _ in json.loads(words.FILE.read_text()).values()]; self.assertEqual(t, sorted(t)); self.assertLess(t[-1], song.PICTURES / song.FPS); self.assertEqual(list(json.loads(words.FILE.read_text())), list(words.NEAR))

    def test_a_beat_counts_from_its_bar(self):
        s, b = json.loads(words.FILE.read_text())['smile']; self.assertAlmostEqual(words.beat('smile', 77), b - 304); self.assertAlmostEqual(song.time_of(77, 1 + words.beat('smile', 77)), s, delta=.01)

    def test_no_lyrics_in_the_file(self): self.assertIsNone(re.search('[\u0900-\u097f]', words.FILE.read_text() + pathlib.Path(words.__file__).read_text()))

    @unittest.skipUnless(words.VOICE.exists(), 'the voice alone is not on this computer')
    def test_it_finds_the_words_that_were_measured_by_hand_in_chorus_1(self):
        from chorus1_b import SUNG
        by_hand = dict(hide=2.9, this=5.5, heart=13.7, love=24.4); self.assertLessEqual(by_hand.items(), SUNG.items()); found = words.measure({k: song.time_of(30, 1 + v) + .08 for k, v in by_hand.items()})
        for k, v in by_hand.items(): self.assertAlmostEqual(found[k][1] - 116, v, delta=.5, msg=k)          # near enough for a step; lips need it finer


if __name__ == '__main__':
    unittest.main()
