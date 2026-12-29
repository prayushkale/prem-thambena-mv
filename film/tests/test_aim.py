import pathlib, sys, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(FILM))
import numpy as np
import aim


def seen(cam, u, p):
    """where a point lies in the picture, -1 to 1 both ways"""
    e, l = (np.array(cam[k][0]) + (np.array(cam[k][1]) - cam[k][0]) * u for k in ('eye', 'look')); return aim.project(e, l, cam['lens'], np.array(p))


class Aim(unittest.TestCase):
    def setUp(s):
        r = np.random.default_rng(2); u = np.linspace(0, 1, 24); s.u = u; s.Q = r.uniform((-.10, -.03, 0), (.10, .03, .16), (24, 40, 3)) + np.c_[.12 * u, 0 * u, 0 * u][:, None]          # two dolls on the move

    def test_everyone_stays_in_the_picture_and_fills_it(self):
        for side, up in (((20, 5), (12, 8)), ((-60, -40), (4, 4)), ((0, 0), (70, 80))):
            cam = aim.frame(self.Q, self.u, dict(side=side, up=up, lens=30, fill=.85)); far = np.abs(np.concatenate([seen(cam, u, q) for u, q in zip(self.u, self.Q)])).max(0); self.assertLess(far.max(), .9, side); self.assertGreater(far.max(), .8, side)

    def test_it_looks_from_the_side_that_was_asked(self):
        cam = aim.frame(self.Q, self.u, dict(side=(30, 30), up=(10, 10), lens=30)); d = np.array(cam['eye'][0]) - cam['look'][0]; self.assertAlmostEqual(np.degrees(np.arctan2(d[0], -d[1])), 30, delta=.5); self.assertAlmostEqual(np.degrees(np.arcsin(d[2] / np.linalg.norm(d))), 10, delta=.5)

    def test_a_push_comes_closer(self):
        cam = aim.frame(self.Q, self.u, dict(side=(0, 0), up=(10, 10), lens=30, push=.7)); far = [np.linalg.norm(np.array(cam['eye'][i]) - cam['look'][i]) for i in (0, 1)]; self.assertAlmostEqual(far[1] / far[0], .7, delta=.01)

    def test_a_standing_camera_does_not_follow(self):
        cam = aim.frame(self.Q, self.u, dict(side=(0, 0), up=(10, 10), lens=30, still=True)); np.testing.assert_allclose(cam['eye'][0], cam['eye'][1])

    def test_changing_an_aim_leaves_every_other_line_alone(self):
        import shots
        text = shots.FILE.read_text(); out, told = aim.change(text, dict(d02=dict(lens=31, push=None)), work=lambda s: dict(rides=False, lens=s['aim']['lens'])); a, b = text.split('\n'), out.split('\n'); self.assertEqual(len(a), len(b)); self.assertEqual([i for i, (x, y) in enumerate(zip(a, b)) if x != y], [next(i for i, x in enumerate(a) if '"id": "d02"' in x)]); self.assertEqual(told[0][1]['lens'], 31)
        with self.assertRaises(SystemExit): aim.change(text, dict(nope={}))

    def test_riding_with_the_pair_keeps_her_face_still(self):
        import arm, shots
        if not shots.motion('fugdi', 'aboli').exists(): self.skipTest('fugdi motion not on this computer')
        shot = dict(next(s for s in shots.read() if s['id'] == 'g08')); want = dict(rides='pair', side=(80, 80), up=(12, 12), lens=60, part='head', on=['aboli'], fill=.5, shutter=.8); shot['aim'] = want
        c = aim.camera(shot); self.assertEqual((c['rides'], c['shutter']), ('pair', .8)); shot['camera'] = c; m = np.load(shots.motion('fugdi', 'aboli')); head = [x.split(':')[-1] for x in m['names']].index('Head'); seen_at = []
        for n in range(shot['first'], shot['last'] + 1):
            p = m['P'][n - int(m['first']), head] * arm.SMALL; p = np.array([p[0] - .060, -p[2], p[1]]); o, t = shots.pair(shot, n); l = np.array(c['look'][0]) + (np.array(c['look'][1]) - c['look'][0]) * (n - shot['first']) / (shot['last'] + 1 - shot['first'])
            look = o + [np.cos(t) * l[0] - np.sin(t) * l[1], np.sin(t) * l[0] + np.cos(t) * l[1], l[2]]; seen_at.append(aim.project(shots.lens(shot, n), look, c['lens'], p))
        self.assertLess(np.abs(seen_at).max(), .7); self.assertLess(np.ptp(seen_at, axis=0).max(), .6)

    def test_it_can_aim_at_the_ground_spinner(self):
        import moves, shots
        shot = next(s for s in shots.read() if s['id'] == 'g16'); c = aim.camera(dict(shot, aim=dict(side=(0, 0), up=(15, 15), lens=50, on=['spinner'], fill=.4, still=True))); eye, look = np.array(c['eye'][0]), np.array(c['look'][0])
        self.assertLess(np.linalg.norm(look[:2] - moves.SPINNER), .02); self.assertLess(np.linalg.norm(eye - look), .6); self.assertGreater(eye[2], .02)


if __name__ == '__main__':
    unittest.main()
