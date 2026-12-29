"""What the camera sees after the dance's poses have been held and the jewellery fitted."""
import pathlib, sys, types, unittest
from unittest.mock import patch
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import numpy as np
import arm, hang, him, shots, song
with patch.dict(sys.modules, bpy=types.SimpleNamespace(), mathutils=types.SimpleNamespace(Matrix=None), room=types.SimpleNamespace()):
    import woman

PLAN, POSES = shots.read(), shots.film()['poses']


class Freeze(unittest.TestCase):
    def test_the_first_picture_he_sees_has_the_frozen_pose(self):
        for dance, (a, z) in him.SEES.items():
            bar = shots.dance(dance).BAR
            first, last = song.picture_of(bar, a), song.picture_of(bar, z + 2)
            at = np.arange(first, last)
            visible = np.array([him.he_sees(dance, n) for n in at])
            held, rows = woman.timing(dance, PLAN, first, len(at), POSES)
            shown = np.arange(len(at)) if held is None else held
            start = np.flatnonzero(visible)[0]
            self.assertTrue((rows[shown[visible]] == start).all(), dance)
            if held is not None:
                np.testing.assert_array_equal(held[~visible], shots.held(PLAN, first, len(at), POSES)[~visible])

    def test_the_dolls_hold_still_while_the_mirror_keeps_sliding(self):
        checked = 0
        for dance in him.SEES:
            for who in ('aboli', 'mogra'):
                path = shots.motion(dance, who)
                if not path.exists(): continue
                with np.load(path) as file:
                    motion = {k: file[k] for k in ('first', 'names', 'P', 'R', 'turns', 'root', 'saree_end', 'braid') if k in file}
                m = him.stone(shots.dance(dance), who, motion); checked += 1
                first, count = int(m['first']), len(m['P'])
                held, _ = woman.timing(dance, PLAN, first, count, POSES)
                on = np.flatnonzero([him.he_sees(dance, first + i) for i in range(count)])
                show = on if held is None else held[on]
                hip = list(m['names']).index('Hips')
                centre, turn = m['P'][show, hip], m['R'][show, hip]
                if dance == 'mirror':
                    self.assertGreater(np.linalg.norm(centre[-1] - centre[0]) * arm.SMALL, .01)
                for key in ('P', 'saree_end', 'braid'):
                    if key not in m: continue
                    local = (m[key][show].reshape(len(show), -1, 3) - centre[:, None]) @ turn
                    mm = np.linalg.norm(local - local[0], axis=-1) * arm.SMALL * 1000
                    self.assertLess(mm.max(), .05, (dance, who, key))
        if not checked: self.skipTest('no saved dances')

    def test_earrings_stop_swinging_even_on_the_turning_mirror(self):
        b = types.SimpleNamespace(names=['Head'], rest_P=np.zeros((1, 3)), rest_R=np.eye(3)[None])
        turn = np.array([him.ry(angle) for angle in (0, 0, 0, 15, 30, 40, 45)])
        top = np.zeros((7, 3)); top[:, 0] = [0, .01, .04, .07, .10, .13, .16]
        m = dict(R=turn[:, None], P=top[:, None], freeze=np.array([0, 1, 2, 2, 2, 2, 6]))
        with patch.object(hang, 'lobe', return_value=np.zeros(3)):
            for side in (-1, 1):
                e = woman.earring(b, m, side)[0][:, 0]
                raw = hang.dangle(top, -side * turn[:, :, 0])[:, 0]
                np.testing.assert_allclose(e[[0, 1, 2, 6]], raw[[0, 1, 2, 6]])
                np.testing.assert_allclose(e[:, :3, 3], top)
                local = turn.transpose(0, 2, 1) @ e[:, :3, :3]
                np.testing.assert_allclose(local[2:6], local[[2] * 4], atol=1e-8)

    def test_the_last_wink_is_free(self):
        shot = next(s for s in PLAN if s['id'] == 'z04')
        first = song.picture_of(101); n = song.PICTURES - first
        held, rows = woman.timing('morning', PLAN, first, n, POSES)
        self.assertIsNone(held)
        start = shot['first'] - first
        np.testing.assert_array_equal(rows[start:], np.arange(start, n))
