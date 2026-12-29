import json, pathlib, subprocess, sys, tempfile, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(FILM))
import numpy as np
from PIL import Image
from scipy.signal import correlate
import join, shots, song
SONG = FILM.parent / 'mv/song.mp3'; RATE = 22050


def sound(path, start=0., seconds=1.):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-ss', str(start), '-t', str(seconds), '-map', '0:a', '-ac', '1', '-ar', str(RATE), '-f', 'f32le', '-'], capture_output=True, check=True).stdout; return np.frombuffer(raw, '<f4').astype(float)


def late(clip, whole, start, at=0.):
    """seconds by which the clip's sound at `at` differs from the song's sound at `start`"""
    a, b = sound(clip, at, .9), sound(whole, start - .1, 1.1); c = correlate(b, a[:int(.7 * RATE)], 'valid', method='fft'); return .1 - np.argmax(c) / RATE


def packets(path):
    """a fingerprint of every sound block, in order"""
    text = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-map', '0:a', '-c', 'copy', '-f', 'framehash', '-'], capture_output=True, check=True, text=True).stdout
    return [line.split(',')[5].strip() for line in text.splitlines() if not line.startswith('#')]


class Join(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.dir = pathlib.Path(self.tmp.name); self.addCleanup(self.tmp.cleanup)
        self.one = self.dir / 'one.png'; Image.new('RGB', (128, 72), (220, 60, 30)).save(self.one)

    def pictures(self, first, last): return {n: self.one for n in range(first, last + 1)}

    def test_a_missing_picture_is_named(self):
        p = self.pictures(1417, 1440); del p[1420], p[1433]
        with self.assertRaises(join.Missing) as e: join.join(p, 1417, 1440, self.dir / 'x.mp4')
        self.assertIn('1420', str(e.exception)); self.assertIn('1433', str(e.exception)); self.assertFalse((self.dir / 'x.mp4').exists())

    def test_a_half_written_picture_and_a_wrong_name_are_noticed(self):
        d = self.dir / 'half'; d.mkdir(); (d / '01417.png').symlink_to(self.one); (d / 'part_01417.png').write_bytes(b'x'); (d / 'part_01418.png').write_bytes(b'x'); self.assertEqual(join.found(d), {1417: d / '01417.png'})
        with self.assertRaises(join.Missing) as e: join.filmed(f"{shots.read()[0]['id']},c9z", 320, 8, root=self.dir)
        self.assertIn('c9z', str(e.exception))

    def test_only_pictures_that_are_still_right_go_into_a_clip(self):
        film = shots.film(); a, b = shots.read()[:2]
        for s in (a, b): d = shots.folder(s, film, 320, 8, self.dir); d.mkdir(parents=True); [(d / f'{n:05d}.png').symlink_to(self.one) for n in range(s['first'] - 1, s['last'] + 1)]
        p, first, last = join.filmed(f"{a['id']},{b['id']}", 320, 8, root=self.dir); self.assertEqual((first, last), (a['first'], b['last'])); self.assertEqual(sorted(p), list(range(first, last + 1))); self.assertIn(b['id'], str(p[b['first']])); self.assertIn(a['id'], str(p[b['first'] - 1]))
        old = self.dir / 'film.json'; film['shots'][1]['camera']['lens'] += 1; old.write_text(json.dumps(film)); p, first, last = join.filmed(f"{a['id']},{b['id']}", 320, 8, old, self.dir); self.assertEqual(sorted(p), list(range(a['first'], a['last'] + 1)))          # the second shot was changed after filming

    @unittest.skipUnless(SONG.exists(), 'the song is not here')
    def test_in_a_clip_sound_and_picture_start_together(self):
        out = self.dir / 'clip.mp4'; join.join(self.pictures(1417, 1464), 1417, 1464, out); self.assertLess(abs(late(out, SONG, 1417 / song.FPS)), .003)

    @unittest.skipUnless(SONG.exists(), 'the song is not here')
    def test_the_whole_film_carries_the_song_untouched(self):
        out = self.dir / 'film.mp4'; join.join(self.pictures(0, song.PICTURES - 1), 0, song.PICTURES - 1, out)
        self.assertEqual(packets(out), packets(SONG)); self.assertLess(abs(late(out, SONG, 20., 20.)), .03)
        d = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type,duration,nb_frames', '-of', 'json', str(out)], capture_output=True, check=True, text=True).stdout)['streams']
        self.assertEqual(int(next(s for s in d if s['codec_type'] == 'video')['nb_frames']), song.PICTURES)

    def test_colours_stay_as_filmed(self):
        for name in ('one.png', 'one.jpg'):
            src = self.dir / name; Image.open(self.one).save(src, **(dict(quality=95) if name.endswith('jpg') else {})); out = self.dir / f'{name}.mp4'; join.join({n: src for n in range(1417, 1429)}, 1417, 1428, out, song=None)
            back = self.dir / f'{name}_back.png'; subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(out), '-frames:v', '1', '-vf', 'scale=in_color_matrix=bt709:in_range=tv,format=rgb24', str(back)], check=True)
            np.testing.assert_allclose(np.array(Image.open(back))[36, 64], (220, 60, 30), atol=4, err_msg=name)


if __name__ == '__main__':
    unittest.main()
