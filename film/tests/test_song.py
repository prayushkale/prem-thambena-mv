import json, pathlib, subprocess, sys, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(FILM))
import song
MP3 = FILM.parent / 'mv/song.mp3'


class Clock(unittest.TestCase):
    def test_bars_and_beats_count_from_one(self):
        self.assertAlmostEqual(song.time_of(1), 0.403, places=6)
        self.assertAlmostEqual(song.time_of(30), 59.038, delta=.001)
        self.assertAlmostEqual(song.time_of(30, 3) - song.time_of(30), 2.0219 / 2, places=6)

    def test_pictures_of_chorus_one(self):
        self.assertEqual(song.picture_of(30), 1417)
        self.assertEqual(song.picture_of(37), 1757)

    def test_beat_at_is_the_way_back(self):
        self.assertAlmostEqual(song.beat_at(1417, bar=30), 0, delta=.03)
        for bar in range(1, 105):
            self.assertAlmostEqual(song.beat_at(song.picture_of(bar)), 4 * (bar - 1), delta=.05)

    @unittest.skipUnless(MP3.exists(), 'the song is not here')
    def test_the_film_is_as_long_as_the_song(self):
        out = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'json', str(MP3)], capture_output=True, text=True, check=True).stdout
        self.assertEqual(song.PICTURES, int(float(json.loads(out)['format']['duration']) * song.FPS))


if __name__ == '__main__':
    unittest.main()
