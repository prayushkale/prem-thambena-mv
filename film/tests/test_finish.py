"""Production run checks, with tiny pictures and the original packet boundaries."""
from pathlib import Path
import subprocess, sys, tempfile, unittest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import join, shots
import finish


class Finish(unittest.TestCase):
    def setUp(self):
        box = tempfile.TemporaryDirectory()
        self.addCleanup(box.cleanup)
        self.root = Path(box.name)
        self.frame = self.root / '00000.png'
        Image.linear_gradient('L').resize((160, 90)).convert('RGB').save(self.frame)

    def test_a_batch_never_mixes_floors_or_skips_a_picture(self):
        plan = shots.read()
        groups = list(finish.batches(plan, 360))
        self.assertEqual([s for g in groups for s in g], plan)
        for g in groups:
            self.assertEqual(len({(s['floor'], s['dance']) for s in g}), 1)
            self.assertLessEqual(g[-1]['last'] - g[0]['first'] + 1, 360)
        self.assertEqual([n for g in groups for n in finish.numbers(g, 7)], list(range(0, 5048, 7)))

    def test_resume_rejects_missing_partial_or_wrong_size_frames(self):
        self.assertTrue(finish.valid_png(self.frame, 160))
        self.assertFalse(finish.valid_png(self.frame, 320))
        self.frame.write_bytes(self.frame.read_bytes()[:70])
        self.assertFalse(finish.valid_png(self.frame, 160))
        self.assertFalse(finish.valid_png(self.root / 'missing.png', 160))

    def test_40gb_must_remain_after_the_write(self):
        finish.reserve(40_001_000_000, 1_000_000)
        with self.assertRaises(OSError): finish.reserve(40_000_999_999, 1_000_000)

    def test_segments_join_once_with_exact_frames_and_sound(self):
        audio = self.root / 'music.mp3'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'sine=frequency=440:duration=1', str(audio)], check=True)
        parts = []
        for a, b in [(0, 6), (7, 16), (17, 23)]:
            path = self.root / f'p{a}.mp4'
            join.join({n: self.frame for n in range(a, b+1)}, a, b, path, song=None)
            self.assertTrue(finish.valid_video(path, 160, b-a+1))
            self.assertFalse(finish.valid_video(path, 160, b-a+2))
            self.assertFalse(finish.packets(path))
            parts.append(path)
        out = self.root / 'full.mp4'
        finish.assemble(parts, audio, out, 160, 24)
        self.assertTrue(finish.valid_video(out, 160, 24))
        self.assertEqual(len(finish.packets(audio)), 40)
        self.assertEqual(finish.packets(out), finish.packets(audio))
        times = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'packet=pts_time', '-of', 'csv=p=0', str(out)], text=True)
        for i, t in enumerate(sorted(map(float, times.splitlines()))):
            self.assertAlmostEqual(t, i / 24, places=5)
        parts[0].write_bytes(parts[0].read_bytes()[:120])
        self.assertFalse(finish.valid_video(parts[0], 160, 7))

    def test_retries_keep_both_women_in_the_flower_and_whirl(self):
        plan = shots.read()
        for name in ['f04', 'g08']:
            single = next(s for s in plan if s['id'] == name)
            whole = finish.scene(plan, single)
            self.assertIn(single, whole)
            self.assertEqual({who for s in whole for who in s['cast']}, {'aboli', 'mogra'})
            self.assertEqual({s['dance'] for s in whole}, {single['dance']})
            self.assertEqual({s['floor'] for s in whole}, {single['floor']})
