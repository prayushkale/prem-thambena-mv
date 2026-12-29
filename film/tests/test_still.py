"""Where a dance names STILL beats, a woman is a doll: exactly the key pose."""
import pathlib, sys, tempfile, types, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import numpy as np
import cabinet, clean, fill, morning
from chorus1 import BEAT, FPS, WINGS
from pose import NAMES, Pose, local, solve

D = Pose(); M = Pose(hips=(.05, -.15, 0), head=(10, 0, 20), **WINGS)


def made_up(**k):
    """a doll to beat 8, then she moves"""
    C = types.SimpleNamespace(NAME='made_up', BAR=1, LEAD=.9, LAST=20, FLOOR='cabinet', BEAT=BEAT, FPS=FPS, PIECES=((-.9, 5), (3.6, 12), (10.6, 20)), PASSES=dict(aboli=()), LANDS=dict(aboli=[]), GROOVE=0, SNAP=1.5,
                              WHO=dict(aboli=[(-.9, D), (8, D), (11, M), (14, D), (20, M)]), frame_of=lambda b: round((.9 + b) * BEAT * FPS))
    C.__dict__.update(k); return C


class Still(unittest.TestCase):
    def cleaned(self, C):
        """clean() on a filled-in movement that never holds still"""
        with tempfile.TemporaryDirectory() as tmp:
            raw = pathlib.Path(tmp) / 'dance/raw'; raw.mkdir(parents=True); old = clean.MEDIA; R, P = solve(D)
            for a, b in C.PIECES:
                if clean.wholly(C, a, b): continue
                n = C.frame_of(b) - C.frame_of(a) + 1; t = np.arange(n) / C.FPS; L = np.repeat(local(R)[None], n, 0)
                L[:, NAMES.index('Chest')] = L[:, NAMES.index('Chest')] @ clean.exp(np.c_[.2 * np.sin(4 * t), 0 * t, 0 * t]); np.savez(raw / f'{C.NAME}_aboli_{a:g}_0.npz', local30=L, root=P[0] + np.c_[.03 * np.sin(3 * t), 0 * t, 0 * t])
            clean.MEDIA = pathlib.Path(tmp)
            try: return clean.clean(C, 'aboli', None)
            finally: clean.MEDIA = old

    def test_a_doll_is_exactly_the_key_pose(self):
        C = made_up(STILL=((-.9, 8),)); L, root = self.cleaned(C); R, P = solve(D); e = C.frame_of(8) + 1
        np.testing.assert_array_equal(L[:e], np.repeat(local(R)[None], e, 0)); np.testing.assert_array_equal(root[:e], np.repeat(P[:1], e, 0))

    def test_she_eases_into_the_movement_without_a_jump(self):
        for still in (((-.9, 8),), ((14, 20),), ((8, 11),)):
            C = made_up(STILL=still, WHO=dict(aboli=[(-.9, D), (8, D), (11, D if still == ((8, 11),) else M), (14, D), (20, D)])); L, root = self.cleaned(C); step = np.linalg.norm(np.diff(clean.fk(L, root)[1], axis=0), axis=-1).max(1)
            usual = np.percentile(step, 95)
            for edge in still[0]: f = C.frame_of(edge); self.assertLess(step[max(f - 5, 0):f + 6].max(), usual * 1.2 + .005, (still, edge))

    def test_a_still_edge_without_a_key_of_its_own_is_one_anyway(self):
        C = made_up(STILL=((-.9, 8),), WHO=dict(aboli=[(-.9, D), (11, M), (14, D), (20, M)])); L, root = self.cleaned(C); step = np.linalg.norm(np.diff(clean.fk(L, root)[1], axis=0), axis=-1).max(1); f = C.frame_of(8)
        self.assertLess(step[f - 5:f + 6].max(), np.percentile(step, 95) * 1.2 + .005)

    def test_every_piece_that_is_filled_in_has_a_key(self):
        for C in (cabinet, morning, made_up(STILL=((-.9, 12.5),), WHO=dict(aboli=[(-.9, D), (20, M)]))):
            for who in C.WHO:
                for a, b in C.PIECES:
                    if not clean.wholly(C, a, b): self.assertTrue(fill.asked(C, who, a, b)[0][0]['frame_indices'], (C.NAME, who, a))

    def test_the_dolls_of_the_showcase(self):
        self.assertEqual([(a, b) for a, b in cabinet.PIECES if clean.wholly(cabinet, a, b)], [(-.9, 14), (12.4, 30.9)])
        self.assertTrue(all(clean.wholly(morning, a, b) for a, b in morning.PIECES))
        for C in (cabinet, morning):
            for who in C.WHO:
                for f, t in C.STILL: held = [p for b, p in C.WHO[who] if f <= b <= t]; self.assertEqual(held, held[:1] * len(held), (C.NAME, who))

    def test_without_still_nothing_is_held(self):
        C = made_up(); self.assertFalse(clean.wholly(C, -.9, 5)); self.assertEqual(clean.stills(C, 'aboli'), []); self.assertEqual(fill.asked(C, 'aboli', -.9, 5)[0][0]['frame_indices'], [0])


if __name__ == '__main__':
    unittest.main()
