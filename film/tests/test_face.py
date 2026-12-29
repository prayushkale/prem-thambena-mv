import pathlib, sys, tempfile, unittest
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / 'face')]
import body, face, made_up, maps
from mesh import raster
MM = 1000 / 150 * .981                                      # a millimetre on the doll in face units


def quiet(*a): pass


class FaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(k): k.given = made_up.head(turn=-90); k.f = face.Face(*k.given, log=quiet).build(); k.parts = {p['name']: p for p in k.f.parts}          # turned like the made-up body

    def test_at_rest_her_skin_is_where_it_was(self):
        f = self.f; p = f.mesh.P; away = np.min([np.maximum(np.abs(p[:, 1] - e['mid']) / 15, np.abs(p[:, 2] - 874) / 13) for e in f.eyes.values()], 0) > 1; on = (((p[away] - [-14, 0, 862]) / [60, 50, 78]) ** 2).sum(1) ** .5          # 1 = on the made-up head
        self.assertLess(np.abs(on - 1).max() * 50, .05 * MM); self.assertGreater(away.sum(), 30000)

    def test_no_cliff_stands_over_the_lid(self):          # the made-up nose stands 4.5 units over the inner corner of the eye
        f = self.f
        for e in f.eyes.values(): rim = np.vstack([e['Kup'], e['Klo']]); self.assertLess(np.linalg.norm(rim - e['C'], axis=1).max() - f.R0, 2.2 * f.moves.k)

    def test_a_shut_eye_shows_no_eyeball(self):
        f = self.f
        for s, shut in (('L', 1), ('R', 1), ('L', .8), ('L', 0)):
            P, T, who = [], [], []
            def add(p, t, i): T.append(t + sum(map(len, P))); P.append(p); who.append(np.full(len(t), i))
            add(self.parts[f'glass_{s}']['p'], self.parts[f'glass_{s}']['t'], 1); [add(q['p'] + shut * q['shapes'][f'{s}_b100_s0'], q['t'], 0) for q in (self.parts[f'lid_{s}_up'], self.parts[f'lid_{s}_lo'])]; skin = f.mesh.P + shut * f.skin[f'{s}_blink']; near = np.linalg.norm(f.mesh.P[f.mesh.T].mean(1) - f.eyes[s]['C'], axis=1) < 22; add(skin, f.mesh.T[near], 0)
            P, T, who = np.vstack(P), np.vstack(T), np.concatenate(who); C = f.eyes[s]['C']; keep = (P[T][:, :, 0] > C[0] - 1).all(1); T, who = T[keep], who[keep]; ids, _ = raster((P[T][:, :, 1:] - C[1:] + 15) / .1, 300, 300, P[T][:, :, 0]); seen = ((ids >= 0) & (who[ids] == 1)).sum() * .01
            if shut == 1: self.assertLess(seen, .2)          # square units: a few specks on the rim, 0.015 mm on the doll
            else: self.assertGreater(seen, 60 if shut == 0 else 1)          # the open eye shows about 95

    def test_singing_does_not_move_the_eyes(self):
        f = self.f; near = np.min([np.linalg.norm(f.mesh.P - e['C'], axis=1) for e in f.eyes.values()], 0) < f.R0 + 4
        for n in face.SUNG: self.assertLess(np.linalg.norm(f.skin[n][near], axis=1).max(), .02 * MM); self.assertFalse([p['name'] for p in f.parts if n in p['shapes'] and p['name'][:3] in ('lid', 'las', 'eye', 'gla')])

    def test_lids_hang_on_the_skin_in_every_shape(self):          # no gap opens between the skin's edge and the lid that starts there
        f = self.f; e = np.sort(np.vstack([f.mesh.T[:, [0, 1]], f.mesh.T[:, [1, 2]], f.mesh.T[:, [2, 0]]]), 1); e, n = np.unique(e, axis=0, return_counts=True); rim = e[n == 1]          # sides that belong to one triangle only
        for s in 'RL':
            own = rim[np.linalg.norm(f.mesh.P[rim].mean(1) - f.eyes[s]['C'], axis=1) < 20]; self.assertGreater(len(own), 100)
            for up in ('up', 'lo'):
                q = self.parts[f'lid_{s}_{up}']; first = lambda v: v.reshape(face.NC, face.NR, 3)[:, 1]
                for lid, skin in ((None, None), (f'{s}_b100_s0', f'{s}_blink'), (f'{s}_b0_s1', f'{s}_squint'), ('smile', 'smile'), (f'{s}_brow', f'{s}_brow')):
                    p = first(q['p'] + (q['shapes'][lid] if lid else 0)); r = f.mesh.P + (f.skin[skin] if skin else 0); a, d = r[own[:, 0]], r[own[:, 1]] - r[own[:, 0]]; w = p[:, None] - a; t = np.clip((w * d).sum(2) / (d ** 2).sum(1), 0, 1); gap = np.linalg.norm(w - t[..., None] * d, axis=2).min(1); self.assertLess(gap.max(), .1 * MM, (s, up, lid))

    def test_the_painted_eye_is_gone_from_the_skin(self): col = self.f.col[:, 220:300]; old = np.array(self.given[2]['color'])[:, 220:300]; band = slice(200, 260); self.assertGreater((old[band] < 60).all(2).sum(), 0); self.assertEqual((col[band] < 60).all(2).sum(), 0)

    def test_a_face_that_stands_elsewhere_turned_and_smaller_comes_out_the_same(self):
        given = made_up.head(turn=30, size=.0007, at=(.3, -.2, .1)); f = face.Face(*given, log=quiet); f.cut(); np.testing.assert_allclose(f.mesh.P[:2000], self.f.mesh.P[:2000], atol=1e-3)
        for s in 'RL': np.testing.assert_allclose(f.eyes[s]['C'], self.f.eyes[s]['C'], atol=1e-3)
        np.testing.assert_allclose(f.to_file(f.eyes['L']['C']), (self.f.eyes['L']['C'] * .0007) @ np.array(given[1]['frame']['turn']) + [.3, -.2, .1], atol=1e-9)

    def test_her_eyes_middles_are_enough_to_bring_a_face_into_place(self):
        D, K, _ = made_up.head(turn=50, size=.0013, at=(.02, .01, .3)); D['turn'] = np.array(K['frame']['turn']); mid = lambda s: (np.array([np.array(K[s]['lid_up'])[:, 0].mean(), 874]) - K['frame']['shift'][1:]) / K['frame']['scale'] * 1000
        f = maps.frame(D, mid('R'), mid('L')); self.assertAlmostEqual(f['scale'] * .0013, 1, 4); np.testing.assert_allclose(f['shift'][1:], K['frame']['shift'][1:], atol=.05); P = D['P'] @ np.array(f['turn']).T * f['scale'] + f['shift']; self.assertLess(abs(P[np.linalg.norm(P[:, 1:] - [21.75, 874], axis=1) < 3, 0].max() - maps.DEEP), 1.5)

    def test_the_file_can_be_read_as_a_body_with_two_eye_bones(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d); made_up.glb(d / 'before.glb', made_up.body()); face.write(self.f, d / 'before.glb', d / 'after.glb'); b = body.load(d / 'after.glb'); self.assertEqual(len(b.names), 67); at = dict(zip(b.names, b.rest_P))
            for s in 'RL': self.assertEqual(b.names[b.parents[b.names.index(f'eye{s}')]], 'Head')
            self.assertGreater(at['eyeL'][0], at['eyeR'][0])


if __name__ == '__main__': unittest.main()
