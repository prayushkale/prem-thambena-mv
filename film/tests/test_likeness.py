import io, json, pathlib, struct, sys, unittest
import numpy as np
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / 'face')]
import face, likeness, made_up


def quiet(*a): pass


def to_lab(c):
    c = np.asarray(c, float) / 255; c = np.where(c > .04045, ((c + .055) / 1.055) ** 2.4, c / 12.92) @ np.array([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]]) / [.9505, 1, 1.089]; f = np.where(c > .008856, np.cbrt(c), 7.787 * c + 16 / 116); return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


class LikenessTest(unittest.TestCase):
    @classmethod
    def setUpClass(k):
        D, K, pics = made_up.head(turn=-90); D = dict(D); k.F = np.array(K['frame']['turn'], float); place = lambda P: P @ k.F.T * K['frame']['scale'] + K['frame']['shift']; k.place = staticmethod(place); P = place(D['P'].astype(float))
        k.knob = np.hypot(P[:, 1], P[:, 2] - 893) < 3; front = k.knob & (P[:, 0] > 20); P2 = P.copy(); P2[front, 0] += 2; D['P'] = ((P2 - K['frame']['shift']) / K['frame']['scale']) @ k.F; k.knob = front
        # the drawing: skin colour, 5 dots to a unit, everything 3 units further left than on her; a green dot where her chin's mark is
        k.draw = np.full((900, 900, 3), 180.); k.draw[:, :, 0] = 210; yy, xx = np.mgrid[0:900, 0:900]; k.draw[np.hypot(xx - (450 + 5 * (0 + 3)), yy - (450 - 5 * (845 - 874))) < 8] = [20, 200, 20]
        pairs = {n: [y, z, y + 3, z] for n, y, z in (('a', -40, 874), ('b', 40, 874), ('c', 0, 845), ('d', 0, 900), ('e', -20, 830), ('f', 20, 830), ('g', 0, 860), ('lipR', -16, 834), ('lipL', 16, 834), ('lipT', 0, 838), ('lipB', 0, 827))}
        K = dict(K, likeness=dict(zoom=1.2, middle=[450, 450], unit=5, bindi=[0, 893, 3.2], pairs=pairs)); k.K = K; k.D = D; k.pics = pics; k.out = likeness.apply(D, K, pics, Image.fromarray(k.draw.astype('u1')), log=quiet)

    def test_her_eyes_grow_and_the_rest_stays(self):
        D, K, _, _ = self.out; before, after = self.place(self.D['P'].astype(float)), self.place(D['P'].astype(float)); r = np.min([np.hypot(before[:, 1] - s * 21.75, before[:, 2] - 874) for s in (-1, 1)], 0); far = (r > 25) & ~(np.hypot(before[:, 1], before[:, 2] - 893) < 8); np.testing.assert_allclose(after[far], before[far], atol=1e-3)
        w = lambda k: np.ptp(np.array(k['L']['lid_up'])[:, 0]); self.assertAlmostEqual(w(K) / w(self.K), 1.2, 2)

    def test_there_and_back(self): q = np.random.default_rng(1).uniform([-50, 800], [50, 940], (4000, 2)); np.testing.assert_allclose(likeness.back(likeness.zoom(q, 1.2), 1.2), q, atol=.01)

    def test_the_knob_of_the_bindi_is_gone(self): P, on = self.place(self.out[0]['P'].astype(float))[self.knob], lambda p: (((p - [-14, 0, 862]) / [60, 50, 78]) ** 2).sum(1) ** .5; self.assertLess(np.abs(on(P) - 1).max() * 50, .5)

    def test_the_paint_lands_on_its_mark(self):
        plane = self.out[3]; c = plane['color']; green = (c[..., 1] > c[..., 0] + 40); y, x = np.nonzero(green); self.assertGreater(len(x), 100); np.testing.assert_allclose([plane['y0'] + x.mean() / plane['q'], plane['z0'] + y.mean() / plane['q']], [0, 845], atol=.4)

    def test_no_seam_where_the_paint_ends(self):
        D, K, pics, plane = self.out; f = face.Face(D, K, pics, log=quiet, plane=plane).build(); on = f.painted(); self.assertGreater(on.sum(), 1000); T = f.mesh.T; e = lambda t: np.unique(np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0); a, b = ({tuple(x) for x in e(T[m])} for m in (on, ~on)); rim = np.array(sorted(a & b)).reshape(-1); self.assertGreater(len(rim), 40)
        A = f.mesh.A[rim]; old = face.sample(f.col, *f.dots(A[:, 6:8], f.col)); new = face.sample(f.plane['color'], *f.on_plane(A[:, 1], A[:, 2])); self.assertLess(np.percentile(np.abs(old - new).max(1), 95), 12)

    def test_the_neck_gets_the_tone_of_the_face(self):
        neck, face_, wine = np.array([187, 122, 104.]), np.array([187, 120, 96.]), [90, 10, 40.]; col = np.full((400, 400, 3), wine); col[50:200, 50:350] = neck; col[230:380:16] = col[231:380:16] = col[232:380:16] = neck          # a neck, and the gold threads of a hem in the same colour
        out = likeness.follow(col, np.all(col == neck, 2).astype(np.float32), face_, neck); np.testing.assert_allclose(out[60:190, 60:340], np.broadcast_to(face_, (130, 280, 3)), atol=.5); np.testing.assert_array_equal(out[220:], col[220:]); np.testing.assert_array_equal(out[:40], col[:40])

    def test_the_throat_of_both_women_has_the_hue_of_the_face(self):
        """the face = cheeks and forehead together. Hue only: her throat may be a little lighter or paler, but not pink under a golden face"""
        for who in ('aboli', 'mogra'):
            f = HERE.parents[1] / 'media/models' / f'{who}.glb'
            if not f.exists(): self.skipTest('no models here')
            raw = f.read_bytes(); n = struct.unpack('<I', raw[12:16])[0]; g = json.loads(raw[20:20 + n]); view = lambda i: raw[28 + n + g['bufferViews'][i]['byteOffset']:][:g['bufferViews'][i]['byteLength']]; get = lambda i, w: np.frombuffer(view(g['accessors'][i]['bufferView']), 'f4').reshape(-1, w).astype(float); K = json.loads((HERE.parent / 'face' / f'marks_{who}.json').read_text())
            pic = lambda name: np.asarray(Image.open(io.BytesIO(view(next(i for i in g['images'] if i['name'] == name)['bufferView']))).convert('RGB'), float); hue = lambda c: np.degrees(np.arctan2(*to_lab(np.median(c, 0))[:0:-1]))
            flat = pic('face_colour')[::-1]; at = (np.arange(likeness.N) + .5) / likeness.Q; y, z = np.meshgrid(at - likeness.N / likeness.Q / 2, at + K['chin'] - 14); front = (np.abs(np.abs(y) - 24) < 6) & (np.abs(z - K['chin'] - 43) < 8) | (np.abs(y) < 16) & (np.abs(z - likeness.LINE - 32) < 6)
            a = next(m for m in g['meshes'] if m['name'] == 'skin')['primitives'][0]['attributes']; p = get(a['POSITION'], 3); p = np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1) @ np.array(K['frame']['turn']).T * K['frame']['scale'] + K['frame']['shift']; body = pic('skin_colour'); q = (np.abs(p[:, 1]) < 15) & (np.abs(p[:, 2] - K['chin'] + 16.5) < 8.5) & (p[:, 0] > 0); self.assertGreater(q.sum(), 20)
            with self.subTest(who): self.assertLess(abs(hue(flat[front]) - hue(face.sample(body, *(get(a['TEXCOORD_0'], 2)[q] * body.shape[1::-1]).T))), 1.5)


if __name__ == '__main__': unittest.main()
