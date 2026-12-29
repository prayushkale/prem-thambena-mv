import pathlib, sys, time, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM)]
import cool


class Cool(unittest.TestCase):
    def test_it_freezes_when_hot_and_goes_on_only_when_really_cool(self):
        self.assertFalse(cool.frozen(dict(cpu=83, gpu=70), False)); self.assertTrue(cool.frozen(dict(cpu=83, gpu=60), True)); self.assertTrue(cool.frozen(dict(cpu=60, gpu=77), False)); self.assertTrue(cool.frozen(dict(cpu=88, gpu=50), False)); self.assertFalse(cool.frozen(dict(cpu=70, gpu=60), True))

    def test_a_hot_pc_makes_the_job_wait_and_it_still_ends_well(self):
        seen = iter([dict(cpu=60), dict(cpu=90), dict(cpu=82), dict(cpu=82), dict(cpu=82)]); t = time.time()
        self.assertEqual(cool.run([sys.executable, '-c', 'import time; [time.sleep(.05) for _ in range(6)]; raise SystemExit(3)'], .1, lambda: next(seen, dict(cpu=50))), 3); self.assertGreater(time.time() - t, .55)


if __name__ == '__main__':
    unittest.main()
