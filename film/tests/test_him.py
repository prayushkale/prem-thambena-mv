import importlib, pathlib, sys, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import numpy as np
import arm, body as bodies, him, shots, song
P = song.picture_of; I = lambda *n: [him.rest()['i'][k] for k in n]
PARTS = {s['him']: [] for s in shots.read(drafts=True) if s.get('him')}
for _s in shots.read(drafts=True):
    if _s.get('him'): PARTS[_s['him']].append(_s)


def skin(p, side, most=.6):
    """the skin of his hand in this pose, in the room (V, 3)"""
    b = him.man(); D, Q = him.solve(p); k = [i for i, n in enumerate(b.names) if n.startswith(side + 'Hand')]; v = np.nonzero((b.weights * np.isin(b.joints, k)).sum(1) > most)[0]; return him.room(bodies.skin(b, (D @ b.rest_R)[None], Q[None], v)[0])


@unittest.skipUnless(him.BODY.exists(), 'his body is not on this computer')
class His(unittest.TestCase):
    def test_it_is_the_body_the_numbers_were_fitted_to(self): self.assertTrue(him.body_is_right())

    def test_the_same_picture_gives_the_same_pose(self):
        for name, plan in PARTS.items(): n = plan[0]['first'] + 5; a = him.track(name, n); him.track(name, n + 40); self.assertEqual(a, him.track(name, n), name)

    def test_his_shots_have_him(self): self.assertEqual({s['id'] for q in PARTS.values() for s in q}, set('k01 k02 k03 k04 k05 n04 m05 p01 p02 p03 p04 d12 d14 z01 z03'.split()))

    def test_his_shadow_crosses_both_dolls_then_clears_the_rangoli(self):
        """Project his skin from the doorway lamp onto the powder at the dancers' feet."""
        lamp = np.asarray(him.LAMPS['shadow'][0][1])
        b = him.man()
        def edge(n):
            D, Q = him.solve(him.shadow(n))
            p = him.room(bodies.skin(b, (D @ b.rest_R)[None], Q[None], np.arange(len(b.points)))[0])
            floor = lamp + (p - lamp) * (lamp[2] / (lamp[2] - p[:, 2:3]))
            return floor[abs(floor[:, 1]) < .02, 0].min()
        arrive, leave = PARTS['shadow']
        self.assertGreater(edge(arrive['first']), .25)
        for s in (arrive, leave):
            self.assertTrue(-.07 < edge(s['first'] + 10) < .08, s['id'])
        self.assertLess(edge(arrive['last']), -.05)
        self.assertLess(edge(leave['first']), -.05)
        self.assertGreater(edge(leave['last']), .25)

    def test_the_colour_falls_from_his_fingers_onto_a_heap_that_grows(self):
        a, b = him.trickle(P(5, 3) + 2), him.trickle(P(7)); self.assertTrue(np.array_equal(b[0], him.trickle(P(7))[0])); k = slice(him.FALL, him.FALL + him.HEAP); self.assertGreater(b[0][k, 2].max(), 1.3 * a[0][k, 2].max())
        c = him.trickle(P(7) + 6); self.assertEqual(c[1][:him.FALL].max(), 0); self.assertEqual(c[0][k, 2].max(), him.trickle(P(7) - 6)[0][k, 2].max())          # he is called: no more falls, the heap stays
        for q, *_ in (a, b): self.assertGreaterEqual(q[:, 2].min(), 0); self.assertLess(q[:, 2].max(), .056); f = q[:him.FALL]; low = f[:, 2] < .02; wide = lambda g: np.std(g[:, :2], axis=0).max(); self.assertGreater(wide(f[low]), 2 * wide(f[f[:, 2] > .04]))

    def test_bones_keep_their_length_and_limbs_reach_their_places(self):
        b = him.man(); q = np.array(b.parents); k = np.nonzero(q >= 0)[0]; long = np.linalg.norm(b.rest_P[k] - b.rest_P[q[k]], axis=1)
        for name, plan in PARTS.items():
            for s in plan:
                for n in range(s['first'], s['last'] + 1, 6):
                    p = him.track(name, n); _, Q = him.solve(p); self.assertLess(abs(np.linalg.norm(Q[k] - Q[q[k]], axis=1) - long).max(), 1e-6, (s['id'], n))
                    for side, h in (('Left', p.lh), ('Right', p.rh)):
                        if h.at is not None: self.assertLess(np.linalg.norm(him.room(Q[I(side + 'Hand')[0]]) - h.at), .001, (s['id'], n, side))

    def test_a_foot_on_the_floor_stays_where_it_is(self):
        """the ball of a foot that is down doesn't slide, 24 pictures a second"""
        for name, plan in PARTS.items():
            for s in plan:
                for side, f in (('Left', 'lf'), ('Right', 'rf')):
                    last = None
                    for n in range(s['first'], s['last'] + 1):
                        p = him.track(name, n); _, Q = him.solve(p); ball = Q[I(side + 'ToeBase')[0]]; high = ball[1] - p.floor; down = abs(high - .031) < .0005
                        self.assertGreater(high, .030, (s['id'], n))
                        if down and last is not None: self.assertLess(np.linalg.norm(ball - last), .0015, (s['id'], n, side))
                        last = ball if down else None

    def test_nothing_of_him_jumps(self):
        for name, plan in PARTS.items():
            for s in plan:
                Q = np.array([him.solve(him.track(name, n))[1] for n in range(s['first'], s['last'] + 1)]); v = np.linalg.norm(np.diff(Q, axis=0), axis=2) * song.FPS; a = np.linalg.norm(np.diff(Q, 2, axis=0), axis=2) * song.FPS ** 2
                self.assertLess(v.max(), 4, s['id']); self.assertLess(a.max(), 90, s['id'])

    def test_his_palm_lies_on_the_pane_within_a_millimetre(self):
        for n in range(P(49, 2), P(52, 2), 4):
            p = skin(him.track('leans', n), 'Right', .15); off = np.array([him.pane(x) for x in p[:, 0]]) - p[:, 1]; self.assertGreater(off.min(), -.001, n); self.assertLess(abs(off.min()), .001, n)
        p = skin(him.track('kneels', P(103, 4.9)), 'Right', .15); off = np.array([him.pane(x) for x in p[:, 0]]) - p[:, 1]; self.assertLess(abs(off.min()), .0015)
        p = skin(him.track('leans', P(51)), 'Right'); near = p[abs(p[:, 1] - him.pane(-1)) < .004]; self.assertGreater(np.ptp(near[:, 2]), .10)          # from the ball of the hand to the fingertips

    @unittest.skipUnless(shots.motion('palm', 'aboli').exists(), 'no dance')
    def test_hers_lies_on_the_middle_of_his(self):
        m = np.load(shots.motion('palm', 'aboli')); n = P(51); q = m['P'][n - int(m['first'])][[str(k) for k in m['names']].index('LeftHandMiddle1')]; f = shots.floors.FLOORS['cabinet']; x, z = q[0] * arm.SMALL + f.middle[0] + f.home['aboli'][0], q[1] * arm.SMALL + f.middle[2]
        p = skin(him.track('leans', n), 'Right'); mid = p[abs(p[:, 1] - him.pane(-1)) < .006]; self.assertLess(np.hypot(*(mid[:, [0, 2]].mean(0) - (x, z))), .045)

    def test_his_fingers_close_on_the_glass_of_water(self):
        n = P(37, 8.4); g = him.glass(n); p = skin(him.track('drinks', n), 'Right'); r = lambda z: .0300 + .0626 * (z - .0026); off = np.hypot(p[:, 0] - g[0], p[:, 1] - g[1]) - np.array([r(z - g[2]) for z in p[:, 2]]); on = (p[:, 2] > g[2]) & (p[:, 2] < g[2] + .112)
        self.assertGreater(off[on].min(), -.003); self.assertGreater((abs(off[on]) < .002).sum(), 12)

    def test_he_only_looks_at_them_in_the_end(self):
        def way(name, n): D, Q = him.solve(him.track(name, n)); i = I('Head')[0]; return him.room(D[i] @ np.array((0, 0, 1.))), him.room(Q[i])
        for n in range(P(1), P(2, 3), 5):
            d, at = way('walks_past', n)
            to = np.array((-.94, .35, .6)) - at; self.assertLess(d @ to / np.linalg.norm(to), .9, n)
        for n in range(P(49), P(52, 2), 9): self.assertLess(way('leans', n)[0][1], .3, n)
        d, at = way('kneels', P(103, 4.8)); to = np.array((-.94, .35, .61)) - at; self.assertGreater(d @ to / np.linalg.norm(to), .97); self.assertLess(abs(at[2] + .10 - .61), .06)


class Stone(unittest.TestCase):
    """while he can see them nothing of them moves more than .05 mm on the doll against her own spot"""
    def test_nothing_moves(self):
        seen = 0
        for dance, (a, z) in him.SEES.items():
            C = importlib.import_module(dance)
            for who in ('aboli', 'mogra'):
                f = shots.motion(dance, who)
                if not f.exists(): continue
                m = him.stone(C, who, dict(np.load(f))); first = int(m['first']); on = [i for i in range(len(m['P'])) if him.he_sees(dance, first + i)]; self.assertGreater(len(on), 10); seen += 1; at = lambda q, i: ((q[i] - m['P'][i, 0]) @ m['R'][i, 0]).reshape(-1, 3)
                for q in ('P', 'braid', 'saree_end'):
                    if q in m: self.assertLess(max(abs(at(m[q], i) - at(m[q], on[0])).max() for i in on) * arm.SMALL * 1000, .05, (dance, who, q))
                h = [str(n) for n in m['names']].index('Hips'); rest = m['R'][:, h] @ m['turns'][:, h].transpose(0, 2, 1); self.assertLess(abs(rest - rest[0]).max(), 1e-6)          # what Blender gets says the same
        if not seen: self.skipTest('no dances')

    def test_the_glass_carries_them_on(self):
        f = shots.motion('mirror', 'mogra')
        if not f.exists(): self.skipTest('no dance')
        C = importlib.import_module('mirror'); live = dict(np.load(f)); m = him.stone(C, 'mogra', live); i = [k for k in range(len(m['P'])) if him.he_sees('mirror', int(m['first']) + k)]; self.assertGreater(np.linalg.norm(m['P'][i[-1], 0] - m['P'][i[0], 0]) * arm.SMALL, .01); self.assertLess(np.linalg.norm(m['P'][i[-1], 0] - live['P'][i[-1], 0]) * arm.SMALL, .003)

    def test_eyes_and_the_rest_of_the_dance(self):
        k = him.rows('needle', P(37), 200); b = song.beat_at(P(37) + np.arange(200), 37); on = (b >= 6) & (b < 8); self.assertEqual(len(set(k[on])), 1); self.assertTrue((k[~on] == np.arange(200)[~on]).all())


if __name__ == '__main__': unittest.main()
