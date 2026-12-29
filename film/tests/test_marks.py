"""the mark of a choreography: the same in Blender's Python and ours, new when a step changes"""
import pathlib, sys, types, unittest
F = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(F / 'dance'), str(F)]
import numpy as np, pose


def dance(x, foot=.1): return types.SimpleNamespace(WHO={'a': [(0, pose.Pose(hips=(x, 0, 0), lf=pose.Foot((foot, 0, 0), 4)))]}, PASSES={'a': ()}, PIECES=((0, 4),), LEAD=1, LAST=4, FPS=30, BEAT=.505475)


class Marks(unittest.TestCase):
    def test_last_digits_do_not_count(self): self.assertEqual(pose.steps(dance(.123), 'a'), pose.steps(dance(np.nextafter(.123, 1)), 'a')); self.assertEqual(pose.steps(dance(0.), 'a'), pose.steps(dance(-0.), 'a'))
    def test_a_changed_step_counts(self): self.assertNotEqual(pose.steps(dance(.123), 'a'), pose.steps(dance(.124), 'a')); self.assertNotEqual(pose.steps(dance(.1), 'a'), pose.steps(dance(.1, .11), 'a'))


if __name__ == '__main__': unittest.main()
