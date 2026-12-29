import importlib, pathlib, sys, types, unittest
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / 'face'), str(HERE.parent / 'dance')]
import arm, floors, look, shots, song

F, FIRST = 60, 1405


def still(head=0.):
    """a woman who stands still, her head turned `head` degrees to her left"""
    a = np.radians(head); R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]); names = ['Head', 'eyeL', 'eyeR']; at = np.array([[0, 1.5, 0], [.03, 1.6, .08], [-.03, 1.6, .08]])
    b = types.SimpleNamespace(names=names, rest_R=np.tile(np.eye(3), (3, 1, 1)), rest_P=at); return b, dict(R=np.tile(R, (F, 3, 1, 1)), P=np.tile(at, (F, 1, 1)), first=FIRST)


def who(looks, blinks=(), moods=()): return types.SimpleNamespace(BAR=30, LOOKS=dict(aboli=looks, mogra=[(-9, 'ahead')]), BLINKS=dict(aboli=blinks, mogra=()), MOODS=dict(aboli=moods, mogra=()))


class Look(unittest.TestCase):
    def tracks(self, C, head=0.): return look.tracks(C, 'aboli', dict(aboli=still(head), mogra=still()), shots.read())

    def test_the_lens_is_where_the_camera_is(self):
        s = next(s for s in shots.read() if not s['camera']['rides']); np.testing.assert_allclose(shots.lens(s, s['first']), s['camera']['eye'][0]); np.testing.assert_allclose(shots.lens(s, s['last'] + 1), s['camera']['eye'][1])
        r = next(s for s in shots.read() if s['camera']['rides'] == 1); a, b = (shots.lens(r, n) - arm.MIDDLE for n in (r['first'], r['first'] + 6)); self.assertAlmostEqual(np.hypot(*a[:2]), np.hypot(*r['camera']['eye'][0][:2]), 6); turned = np.degrees(np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0])); self.assertLess(abs((turned + 180) % 360 - 180 + 6 / 24 / song.BEAT * 90), 3)          # it turns with the record, clockwise

    def test_a_new_look_has_arrived_on_its_beat_and_jumps(self):
        t = self.tracks(who([(-9, 'ahead'), (1, 'left')])); n = song.picture_of(30, 2) - FIRST; self.assertGreater(t['yaw'][n], 20); self.assertEqual(t['yaw'][n - look.JUMP], 0); self.assertTrue((np.diff(t['yaw']) >= 0).all())

    def test_the_eyes_stay_on_the_other_one_while_the_head_turns(self):
        a, b = self.tracks(who([(-9, 'her')]), head=75), self.tracks(who([(-9, 'her')]), head=83); np.testing.assert_allclose(b['yaw'] - a['yaw'], -8, atol=.3)

    def test_a_glance_at_the_other_one_keeps_the_iris_in_sight(self):
        for head in (0, 40, 180): t = self.tracks(who([(-9, 'her')]), head=head); self.assertLessEqual(np.abs(t['yaw']).max(), look.GLANCE[0]); self.assertGreaterEqual(t['pitch'].min(), -look.GLANCE[1])

    def test_the_other_one_stands_on_the_other_side_of_the_record(self):
        p = look.on_floor(np.array([[0, 1.6, 0.]]), 'mogra')[0]; self.assertAlmostEqual(p[0], .12); self.assertAlmostEqual(p[2], 1.6 * arm.SMALL); np.testing.assert_allclose(look.own(p[None], 'mogra'), [[0, 1.6, 0]], atol=1e-9)
        self.assertGreater(self.tracks(who([(-9, 'her')]))['yaw'][0], 0)          # both look out over the front edge of the record: Aboli, on the left of the picture, has Mogra at her left hand

    def test_a_blink_is_shut_on_its_beat_and_open_soon_after(self):
        t = self.tracks(who([(-9, 'ahead')], [1])); n = song.picture_of(30, 2) - FIRST; self.assertEqual(t['blinkL'][n], 1); self.assertEqual(t['blinkR'][n], 1); self.assertEqual(t['blinkL'][n - 3], 0); self.assertEqual(t['blinkL'][n + 6], 0)

    def test_moods_ease_in(self): t = self.tracks(who([(-9, 'ahead')], (), [(0, {}), (1, dict(smile=.5))])); n = song.picture_of(30, 2) - FIRST; self.assertAlmostEqual(t['smile'][n], .5); self.assertEqual(t['smile'][n - 9], look.PAINTED['smile']); self.assertLess(np.abs(np.diff(t['smile'])).max(), .15)

def rides(C, beat): n = song.picture_of(C.BAR, 1 + beat); return next(s for s in shots.read() if s['first'] <= n <= s['last'])['camera']['rides']


class Dances(unittest.TestCase):
    def test_blinks_lie_on_beats_and_not_too_close_together(self):
        import chorus1, chorus1_b
        for C in (chorus1, chorus1_b):
            for w in ('aboli', 'mogra'): b = np.array(C.BLINKS[w]); self.assertTrue(np.all(b == b.astype(int))); self.assertGreater(np.diff(b).min() * song.BEAT, 1.5); self.assertLessEqual({q for q in C.LOOKS[w][0:1]}, {(-2, 'ahead')}); self.assertGreater(min(abs(x - y) for x in b for y in (5, 9, 27)), .9)          # eyes are open when they look at us

    def test_until_her_smile_turns_real_the_mouth_stays_as_painted(self):
        real = song.picture_of(77, 2.5)                     # the word smile, 2:34.8
        for name in {s['dance'] for s in shots.read() if s['first'] < real}:
            C = importlib.import_module(name)
            for w in C.WHO:
                F = 400; b = types.SimpleNamespace(names=['Head', 'eyeL', 'eyeR'], rest_R=np.stack([np.eye(3)] * 3)); m = dict(P=np.zeros((F, 3, 3)) + [0, 1.6, 0], R=np.tile(np.eye(3), (F, 3, 1, 1)), first=np.array(song.picture_of(C.BAR) - 12)); t = look.tracks(C, w, {'aboli': (b, m), 'mogra': (b, m)}, shots.read())
                k = real - int(m['first']); np.testing.assert_allclose(t['smile'][:k], look.PAINTED['smile'], err_msg=name); self.assertTrue(name != 'flower' or t['smile'][k + 24] > .8, 'then it is a real smile'); [np.testing.assert_allclose(t[m][:k], 0, err_msg=name) for m in {'aa', 'oh', 'ee'} & set(t)]

    def test_on_the_word_smile_her_smile_grows_open_and_happy_and_stays(self):
        import flower as C
        first = song.picture_of(C.BAR) - 12; F = song.picture_of(C.BAR, 1 + C.LAST) - first; b = types.SimpleNamespace(names=['Head', 'eyeL', 'eyeR'], rest_R=np.stack([np.eye(3)] * 3)); m = dict(P=np.zeros((F, 3, 3)) + [0, 1.6, 0], R=np.tile(np.eye(3), (F, 3, 1, 1)), first=np.array(first)); t = look.tracks(C, 'aboli', {'aboli': (b, m), 'mogra': (b, m)}, shots.read()); k = 3716 - first
        self.assertGreater(t['smile'][k + 4], look.PAINTED['smile']); self.assertLess(t['aa'][k + 8], .1); self.assertGreaterEqual(np.diff(t['aa'][k:]).min(), 0); self.assertGreaterEqual(np.diff(t['smile'][k:]).min(), 0)          # it grows, never back
        n = k + 20; np.testing.assert_allclose(t['smile'][n:], 1); self.assertTrue(.12 <= t['aa'][n:].min() and t['aa'][n:].max() <= .25, 'teeth a little'); self.assertGreaterEqual(t['squintL'][n:].min(), .25)

    def test_with_the_smile_her_head_lifts_a_little_and_comes_round_to_the_lens(self):
        import flower as C, pose
        keys = dict(C.WHO['aboli']); shot = next(s for s in shots.read() if s['id'] == 'f06'); b = types.SimpleNamespace(names=['Head', 'eyeL', 'eyeR'], rest_R=np.stack([np.eye(3)] * 3))
        def seen(beat):                                     # -> how high her face points, and where the lens is from her face, degrees
            R, P = pose.solve(keys[beat]); h = pose.I['Head']; eyes = [P[h] + R[h] @ [x, .07, .08] for x in (.03, -.03)]; m = dict(P=np.array([[P[h], *eyes]]), R=np.tile(R[h], (1, 3, 1, 1)), first=np.array(song.picture_of(C.BAR, 1 + beat)))
            return np.degrees(np.arcsin(R[h][1, 2])), look.angles('lens', 'aboli', dict(aboli=(b, m)), [shot], floors.of(C))[0]
        before = seen(21.5)[0]
        for beat in (23, 27.5): up, (yaw, pitch) = seen(beat); self.assertTrue(3 < up - before < 12, up - before); self.assertLess(abs(yaw), 9, beat)

    def test_both_look_into_the_lens_on_wont_stop(self):
        import chorus1, chorus1_b, body
        all_ = [body.load(p) for p in (shots.MODELS / f'{n}.glb' for n in ('aboli', 'mogra', 'stand_in')) if p.exists()]
        if not all_: self.skipTest('no body with eyes on this computer')
        for C in (c for c in (chorus1, chorus1_b) if c.NAME in {s['dance'] for s in shots.read()}):          # a dance is checked with the shots that film it
            M = {w: dict(np.load(shots.motion(C.NAME, w))) for w in ('aboli', 'mogra')}; W = {w: (next(b for b in all_ if body.fits(b, m['names'], m['P'])), m) for w, m in M.items()}; S = shots.read()          # each dance on the body it was made for
            for w in W:
                t, a = look.tracks(C, w, W, S), look.angles('lens', w, W, S)
                for beat in {9, 19, 27} | {b for b, at in C.LOOKS[w] if at == 'lens'}: self.assertTrue(rides(C, beat), (C.NAME, w, beat)); f = song.picture_of(C.BAR, 1 + beat) - int(W[w][1]['first']); self.assertLess(abs(a[f][0]), 28, (C.NAME, w, beat)); self.assertLess(-23, a[f][1], (C.NAME, w, beat)); np.testing.assert_allclose([t['yaw'][f], t['pitch'][f]], a[f], atol=1e-6)



class Singing(unittest.TestCase):
    def face(self, name, who, first, last):
        b, m = still(); m['first'] = first
        for k in ('R', 'P'): m[k] = np.repeat(m[k][:1], last - first + 1, axis=0)
        return look.tracks(importlib.import_module(name), who, {'aboli': (b, m), 'mogra': (b, m)}, shots.read())

    def test_the_words_reach_the_face_without_losing_the_smile_or_the_laugh(self):
        import express
        flower = self.face('flower', 'aboli', 3698, 3769); spoken = express.weights(**flower)
        self.assertGreater(spoken['ee'][20], .04)
        self.assertGreater(spoken['oh'][33], .06)
        self.assertLess((spoken['aa'] + spoken['oh'] + .36 * spoken['ee']).max(), .32)
        for who in ('aboli', 'mogra'):
            t = self.face('lantern', who, 3892, 3939)
            self.assertGreater(t['ee'][3909 - 3892], .06)
            self.assertGreater(t['aa'][3930 - 3892], .22)
            f = self.face('fugdi', who, 4547, 4570)
            np.testing.assert_allclose(f['aa'], .45)          # the whirl is silent, their laugh stays

    def test_the_last_word_cannot_break_the_morning_freeze_or_the_wink(self):
        for who in ('aboli', 'mogra'):
            t = self.face('morning', who, 4984, 5047)
            for k in ('aa', 'oh', 'ee'): np.testing.assert_array_equal(t.get(k, 0), 0)
            np.testing.assert_allclose(t['smile'][:40], look.PAINTED['smile'])
            self.assertEqual(t['blinkL'][-1], float(who == 'aboli'))
            np.testing.assert_array_equal(t['blinkR'], 0)

    def test_a_small_breath_at_the_smile_leaves_her_palms_head_and_cloth_in_place(self):
        import flower, lantern, morning, wear
        names = ['Spine2', 'Head'] + [s + n for s in ('Left', 'Right') for n in ('Shoulder', 'Arm', 'ForeArm', 'Hand')]
        parents = [-1, 0, 0, 2, 3, 4, 0, 6, 7, 8]
        p = np.array([[0., 0, 0], [0, .3, 0]] + [[s * x, y, z] for s in (1, -1) for x, y, z in ((.05, .14, -.02), (.16, .10, -.04), (.22, -.12, .04), (.08, .05, .15))])
        b = types.SimpleNamespace(names=names, parents=parents, rest_R=np.tile(np.eye(3), (len(p), 1, 1)), rest_P=p)
        m = dict(first=3700, R=np.tile(b.rest_R, (70, 1, 1, 1)), P=np.tile(p, (70, 1, 1)), root=np.zeros((70, 3)), saree_end=np.ones((70, 2, 3)))
        m['turns'] = wear.turns(b, m['R'])
        for C, w in ((morning, 'aboli'), (lantern, 'aboli'), (flower, 'mogra')): self.assertIs(look.breathe(C, w, b, m), m)
        q = look.breathe(flower, 'aboli', b, m)
        self.assertIs(q['saree_end'], m['saree_end'])
        np.testing.assert_array_equal(m['P'], np.tile(p, (70, 1, 1)))
        np.testing.assert_array_equal(q['P'][:16], m['P'][:16])
        np.testing.assert_array_equal(q['P'][:, [0, 1, 5, 9]], m['P'][:, [0, 1, 5, 9]])
        lift = (q['P'] - m['P'])[:, [3, 7], 1]
        self.assertTrue((lift.max(0) > .0005).all() and lift.max() < .003)
        self.assertLess(lift[-1].max(), .0001)
        R, P = wear.rebuild(b, q['turns'], q['root'])
        np.testing.assert_allclose(q['P'], P, atol=1e-8)
        np.testing.assert_allclose(q['R'], R, atol=1e-8)


if __name__ == '__main__': unittest.main()
