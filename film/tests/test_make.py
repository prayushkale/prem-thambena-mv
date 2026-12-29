import importlib, pathlib, sys, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import make, shots


class Make(unittest.TestCase):
    def test_every_picture_of_the_dance_is_covered(self):
        for n in ('doorstep', 'mirror', 'palm'):
            first, last = make.pictures(importlib.import_module(n)); s = [s for s in shots.read(drafts=True) if s['dance'] == n]; self.assertLess(first, s[0]['first']); self.assertGreater(last, s[-1]['last'])

    def test_it_can_start_later(self):
        self.assertEqual([s for s, _ in make.commands('palm', 1, 9, 'wear')], ['wear', 'grip', 'swing']); self.assertEqual(make.commands('lantern', 1, 9, 'grip')[0][1], [['sh', 'gpu.sh', 'long', sys.executable, 'grip.py', 'lantern']]); self.assertIn('long', make.commands('palm', 1, 9)[0][1][0])


if __name__ == '__main__':
    unittest.main()
