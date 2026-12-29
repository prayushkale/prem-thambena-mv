"""What hangs on her: the plait, straight in its file, is bent along the swinging chain; the bun sits on the back of her head."""
import json, pathlib, struct, sys, tempfile, unittest
import numpy as np
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'tests')]
import body as bodies, hang, made_up
LINKS, STEP = 15, .042
D = np.linspace(0, .588, 400)
def plait():                                               # its middle and four points around it, hanging from the origin, its outer face away from her (-z)
    around = np.array([[0, 0], [.018, 0], [-.018, 0], [0, .011], [0, -.011]]); return np.concatenate([np.stack([np.full(len(D), x), -D, np.full(len(D), z)], 1) for x, z in around])
def turn(a, b):                                            # around y by a, then x by b
    A = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]); return np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]) @ A
def line(p): return np.linalg.norm(np.diff(p, axis=0), axis=1).sum()


class Plait(unittest.TestCase):
    def setUp(s): s.p = plait(); s.w = hang.weights(s.p, LINKS, STEP)

    def test_every_point_belongs_to_at_most_four_neighbours(s):
        np.testing.assert_allclose(s.w.sum(1), 1, atol=1e-12); s.assertGreaterEqual(s.w.min(), 0); s.assertLessEqual((s.w > 0).sum(1).max(), 4); jump = abs(np.diff(s.w[:len(D)], axis=0)).max(); s.assertLess(jump, .035)          # neighbours in the plait move alike

    def test_a_straight_chain_only_carries_it(s):
        R, at = turn(.7, .4), np.array([.1, 1.5, -.2]); chain = at + (np.array([0, -1., 0]) * STEP * np.arange(LINKS)[:, None]) @ R.T; M = hang.places(chain[None], (R @ [0, 0, -1.])[None]); np.testing.assert_allclose(hang.bend(s.p, M, s.w)[0], s.p @ R.T + at, atol=1e-9)

    def test_it_follows_a_curl_and_keeps_its_length_and_thickness(s):
        r = .11; a = STEP / r * np.arange(LINKS); chain = np.stack([np.zeros(LINKS), -r * np.sin(a), -r * (1 - np.cos(a))], 1); q = hang.bend(s.p, hang.places(chain[None], np.array([[0, 0, -1.]])), s.w)[0].reshape(5, -1, 3); mid = q[0]
        b = D / r; want = np.stack([0 * b, -r * np.sin(b), -r * (1 - np.cos(b))], 1); s.assertLess(np.linalg.norm(mid - want, axis=1).max(), .0045)          # such a tight curl is cut short a little; s.assertAlmostEqual(line(mid) / .588, 1, delta=.03)
        for i, size in ((1, .018), (2, .018), (3, .011), (4, .011)): t = np.linalg.norm(q[i] - mid, axis=1); s.assertLess(abs(t - size).max(), .0012)

    def test_its_outer_face_stays_outside_and_never_flips(s):
        f = np.linspace(0, 6.28, 60); sway = np.sin(f)[:, None] * np.linspace(0, .9, LINKS)[None]; step = np.stack([np.sin(sway), -np.cos(sway), 0 * sway], 2) * STEP; chain = np.concatenate([np.zeros((60, 1, 3)), np.cumsum(step[:, 1:], 1)], 1); M = hang.places(chain, np.tile([0, 0, -1.], (60, 1)))
        out = -M[..., :3, 2]; s.assertGreater((out @ [0, 0, -1.]).min(), .999); np.testing.assert_allclose(np.linalg.det(M[..., :3, :3]), 1, atol=1e-9); s.assertLess(abs(np.diff(M, axis=0)).max(), .12)


class Bun(unittest.TestCase):
    def test_it_sits_on_the_back_of_her_head_and_goes_with_it(s):
        with tempfile.TemporaryDirectory() as d: f = pathlib.Path(d) / 'her.glb'; b = bodies.load(made_up.glb(f, made_up.body()))
        k = b.names.index('Head'); g = np.stack(np.meshgrid(np.linspace(-.08, .08, 33), np.linspace(-.02, .2, 45), np.linspace(-.1, .1, 9), indexing='ij'), -1).reshape(-1, 3); b.points = b.rest_P[k] + g; b.joints = np.full((len(g), 4), k); b.weights = np.tile([1., 0, 0, 0], (len(g), 1)); at, Q = hang.nape(b, .09); own = b.points[(b.weights * (b.joints == k)).sum(1) > .6]; s.assertAlmostEqual(at[2], own[:, 2].min(), delta=1e-6); s.assertLess(abs(at[0]), .03); np.testing.assert_allclose(Q, np.eye(3), atol=1e-6)          # her made-up head is a block: its back looks straight back
        R, P = np.stack([b.rest_R, turn(.5, .3) @ b.rest_R]), np.stack([b.rest_P, b.rest_P @ turn(.5, .3).T + [0, .2, 0]]); M = hang.on_bone(b, R, P, 'Head', *hang.nape(b, .09)); s.assertEqual(M.shape, (2, 1, 4, 4)); np.testing.assert_allclose(M[0, 0, :3, 3], at, atol=1e-9); np.testing.assert_allclose(M[1, 0, :3, 3], turn(.5, .3) @ at + [0, .2, 0], atol=1e-9); np.testing.assert_allclose(M[1, 0, :3, :3], turn(.5, .3), atol=1e-6)


class SareeEnd(unittest.TestCase):
    wide, long, rows, across = .30, .52, 28, 25
    def flat(s): x, y = np.meshgrid(np.linspace(-.15, .15, s.across), -np.linspace(0, .52, s.rows)); return np.stack([x, y, 0 * x], 2)
    def sheet(s, deep=.0): x, y = np.meshgrid(np.linspace(-.15, .15, 61), -np.linspace(0, .56, 90)); return np.stack([x, y, 0 * x - deep], 2).reshape(-1, 3)          # its fringe reaches 4 cm beyond the cloth

    def test_a_flat_cloth_leaves_it_as_it_is(s):
        for deep in (0, .001): p = s.sheet(deep); np.testing.assert_allclose(hang.over(p, s.flat()[None], s.wide, s.long)[0], p, atol=1e-6)

    def test_it_lies_on_the_cloths_own_points(s):
        c = s.flat(); c[..., 0] *= .4; c[..., 2] = .006 * np.sin(np.arange(s.across) * np.pi / 2) - .1 * (c[..., 1] / .52) ** 2; q = hang.over(s.flat().reshape(-1, 3), c[None], s.wide, s.long)[0]; np.testing.assert_allclose(q, c.reshape(-1, 3), atol=1e-6)

    def test_its_outer_face_is_away_from_her_and_it_keeps_its_thickness(s):
        c = s.flat(); a = c[..., 1] / .3; c[..., 1], c[..., 2] = .3 * np.sin(a), .3 * (1 - np.cos(a)); inner, outer = (hang.over(s.sheet(d)[:4000], c[None], s.wide, s.long)[0] for d in (0, .001)); d = outer - inner; np.testing.assert_allclose(np.linalg.norm(d, axis=1), .001, atol=2e-5); s.assertLess(d[:, 2].max(), 0)

    @unittest.skipUnless((FILM.parent / 'media/models/pallu.glb').exists(), 'the strip has not been built')
    def test_the_strip_from_sculta_lies_the_way_hang_expects(s):
        b = (FILM.parent / 'media/models/pallu.glb').read_bytes(); g = json.loads(b[20:20 + struct.unpack('<I', b[12:16])[0]]); box = {n['name']: [g['accessors'][p['attributes']['POSITION']] for p in g['meshes'][n['mesh']]['primitives']][0] for n in g['nodes'] if 'mesh' in n}
        for name, x, y in (('silk', .15, -.52), ('hem', .1504, -.521), ('knots', .147, -.526)): s.assertAlmostEqual(box[name]['max'][0], x, delta=.001); s.assertAlmostEqual(box[name]['min'][0], -x, delta=.001); s.assertAlmostEqual(box[name]['min'][1], y, delta=.002); s.assertLess(box[name]['max'][2], .003)

    def test_the_fringe_goes_on_straight(s):
        q = hang.over(s.sheet(), s.flat()[None] @ turn(.4, .7).T, s.wide, s.long)[0]; np.testing.assert_allclose(q, s.sheet() @ turn(.4, .7).T, atol=1e-6)


class Bangles(unittest.TestCase):
    def test_they_fit_round_her_wrist_and_go_with_the_arm(s):
        with tempfile.TemporaryDirectory() as d: b = bodies.load(made_up.glb(pathlib.Path(d) / 'her.glb', made_up.body()))
        k, h = b.names.index('LeftForeArm'), b.names.index('LeftHand'); a = b.rest_P[k] - b.rest_P[h]; n = np.linalg.norm(a); a /= n; x = np.cross(a, [0, 0, 1.]); x /= np.linalg.norm(x); z = np.cross(x, a); u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 60), np.linspace(0, 1, 80)); u, v = u.ravel(), v.ravel()
        b.points = b.rest_P[h] + a * n * v[:, None] + x * (.028 * np.cos(u) + .004)[:, None] + z * (.020 * np.sin(u))[:, None]; b.joints = np.full((len(u), 4), k); b.weights = np.tile([1., 0, 0, 0], (len(u), 1))          # an oval arm that lies 4 mm beside its bone
        at, Q, r = hang.limb(b, 'LeftForeArm', 'LeftHand', .85); s.assertAlmostEqual(r, .028, delta=.0006); np.testing.assert_allclose(at, b.rest_P[h] + a * n * .15 + x * .004, atol=.0006); np.testing.assert_allclose(Q[:, 1], a, atol=1e-6); s.assertAlmostEqual(np.linalg.det(Q), 1)
        R, P = np.stack([b.rest_R, turn(.5, .3) @ b.rest_R]), np.stack([b.rest_P, b.rest_P @ turn(.5, .3).T]); M = hang.on_bone(b, R, P, 'LeftForeArm', at, Q); np.testing.assert_allclose(M[0, 0, :3, 3], at, atol=1e-9); np.testing.assert_allclose(M[1, 0, :3, 3], turn(.5, .3) @ at, atol=1e-9); np.testing.assert_allclose(M[1, 0, :3, :3], turn(.5, .3) @ Q, atol=1e-9)


class Earring(unittest.TestCase):
    top = np.tile([.07, 1.5, 0], (80, 1)); inward = np.tile([-1., 0, 0], (80, 1))
    def test_when_she_stands_still_it_hangs_straight_down(s):
        M = hang.dangle(s.top, s.inward); np.testing.assert_allclose(M[:, 0, :3, :3], np.tile(np.eye(3), (80, 1, 1)), atol=1e-9); np.testing.assert_allclose(M[:, 0, :3, 3], s.top)

    def test_it_swings_after_a_quick_step_never_into_her_neck_and_comes_to_rest(s):
        f = np.arange(80); top = s.top + np.outer(np.clip((f - 10) / 4, 0, 1) * .12, [1., 0, 0]); M = hang.dangle(top, s.inward); y = -M[:, 0, :3, 1]; np.testing.assert_allclose(M[:, 0, :3, 3], top); np.testing.assert_allclose(np.linalg.det(M[:, 0, :3, :3]), 1, atol=1e-9); np.testing.assert_allclose(M[:, 0, :3, :3] @ M[:, 0, :3, :3].transpose(0, 2, 1), np.tile(np.eye(3), (80, 1, 1)), atol=1e-9)
        s.assertGreater(abs(y[:, 0]).max(), .15); s.assertLess((y @ [-1., 0, 0]).max(), .37); s.assertLess(abs(y[-1, 0]), .12); np.testing.assert_allclose(M, hang.dangle(top, s.inward))


@unittest.skipUnless(all((FILM.parent / f'media/models/{w}.glb').exists() for w in ('aboli', 'mogra')), 'the two women are not on this computer')
class OnTheRealWomen(unittest.TestCase):
    def test_each_thing_sits_where_it_belongs(s):
        for who in ('aboli', 'mogra'):
            b = bodies.load(FILM.parent / f'media/models/{who}.glb'); e, u = hang.face(b); s.assertAlmostEqual(u, .00195, delta=.00015); chin, crown = e[1] - 62 * u, b.points[:, 1].max()
            for side in (1, -1): q = hang.lobe(b, side); s.assertGreater((q[0] - e[0]) * side / u, 40); s.assertLess((q[0] - e[0]) * side / u, 56); s.assertLess(q[1], e[1] - 14 * u); s.assertGreater(q[1], chin); s.assertLess(abs((q[2] - e[2]) / u + 39), 5); s.assertLess(np.linalg.norm(b.points - q, axis=1).min(), .012)
            at, Q = hang.nostril(b); s.assertAlmostEqual((at[0] - e[0]) / u, 10.6, delta=.01); s.assertGreater(at[2], e[2]); s.assertLess(np.linalg.norm(b.points - at, axis=1).min(), .006); s.assertAlmostEqual(np.linalg.det(Q), 1)
            for high in (.03, .05): at, Q = hang.nape(b, high); s.assertLess(np.linalg.norm(b.points - at, axis=1).min(), .013); s.assertAlmostEqual(at[1], b.rest_P[b.names.index('Head')][1] + high, delta=.009); s.assertGreater(Q[2, 2], .8); s.assertLess(at[2], b.rest_P[b.names.index('Head')][2] - .08)


if __name__ == '__main__': unittest.main()
