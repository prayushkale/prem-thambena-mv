import pathlib, sys, unittest
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'face')]
import express


def lids(w, s): return {k: v for k, v in w.items() if k.startswith(f'{s}_b') and k[3].isdigit()}
def step(name): b, q = name.split('_')[1:]; return int(b[1:]) / 100, int(q[1:])


class Express(unittest.TestCase):
    def test_a_calm_face_is_the_face_as_it_was_built(self): self.assertEqual({k for k, v in express.weights().items() if np.any(v != 0)}, set())

    def test_the_lid_steps_add_up_to_the_blink_and_squint_that_were_asked_for(self):
        for b in (0, .1, .25, .6, 1):
            for q in (0, .3, 1):
                w = lids(express.weights(blinkL=b, squintL=q), 'L'); self.assertAlmostEqual(sum(step(k)[0] * v for k, v in w.items()), b); self.assertAlmostEqual(sum(v for k, v in w.items() if step(k)[1]), q); self.assertLessEqual(sum(w.values()), 1 + 1e-9)
                self.assertTrue(all(v == 0 for v in lids(express.weights(blinkL=b, squintL=q), 'R').values()))

    def test_a_whole_dance_at_once_gives_the_same_as_picture_by_picture(self):
        b, y = np.linspace(-.1, 1, 9), np.linspace(-20, 20, 9); all_ = express.weights(blinkR=b, blinkL=b, pitch=y, smile=.3)
        for i in range(9):
            for k, v in express.weights(blinkR=b[i], blinkL=b[i], pitch=y[i], smile=.3).items(): self.assertAlmostEqual(float(np.broadcast_to(all_[k], 9)[i]), float(v))

    def test_the_lids_go_along_when_she_looks_down_or_up(self): self.assertGreater(express.weights(pitch=-20)['L_blink'], .2); self.assertLess(express.weights(pitch=15)['L_blink'], 0); self.assertEqual(express.weights(pitch=-20, blinkL=1)['L_blink'], 1)

    def test_the_mouth_letters(self):
        for v in 'XA': self.assertEqual(express.mouth(v), {})
        self.assertEqual(express.mouth(None), {}); wide = {v: express.mouth(v).get('aa', 0) for v in 'ABCDEFGHX'}; self.assertEqual(max(wide, key=wide.get), 'D'); self.assertGreater(express.mouth('F')['oh'], express.mouth('E')['oh'] - .5)
        for v in 'ABCDEFGHX': self.assertLessEqual(set(express.mouth(v)), {'aa', 'oh', 'ee'}); express.weights(**express.mouth(v))

    def test_where_she_looks(self):
        up = np.eye(3)[None]; at = lambda *p: express.gaze(up, np.zeros((1, 3)), np.array([p], float))
        np.testing.assert_allclose(at(0, 0, 1), [[0, 0]], atol=1e-9); y, p = at(.2, 0, 1)[0]; self.assertAlmostEqual(y, np.degrees(np.arctan(.2))); self.assertAlmostEqual(p, 0)          # her left is +x
        self.assertGreater(at(0, .2, 1)[0, 1], 5); self.assertEqual(at(5, 0, 1)[0, 0], express.FAR[0]); self.assertEqual(at(0, -5, 1)[0, 1], -express.FAR[1]); self.assertEqual(at(0, 5, 1)[0, 1], express.FAR[2])          # the eyes only turn so far
        a = np.radians(10); left = np.array([[[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]]); np.testing.assert_allclose(express.gaze(left, np.zeros((1, 3)), np.array([[0, 0, 1.]])), [[-10, 0]], atol=1e-9)          # her head turns left, the eyes stay on the point

    def test_an_eye_turn_carries_the_look(self):
        R = express.eye(np.array([20.]), np.array([0.]))[0]; np.testing.assert_allclose(R @ [1, 0, 0], [np.cos(np.radians(20)), 0, -np.sin(np.radians(20))], atol=1e-9); self.assertGreater((express.eye(np.array([0.]), np.array([10.]))[0] @ [1, 0, 0])[1], .1)          # the eye bone: x out of the face, y up, z to her right


if __name__ == '__main__': unittest.main()
