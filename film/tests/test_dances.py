"""What every dance after chorus 1 has to keep to, checked on its key poses."""
import importlib, json, pathlib, sys, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import numpy as np
import arm, floors, shots, song
from clean import soles
from pose import I, solve
DANCES = [importlib.import_module(n) for n in ('doorstep', 'mirror', 'speaker', 'needle', 'palm', 'flower', 'fugdi', 'cabinet', 'push', 'morning', 'lantern')]
EACH = [(C, w) for C in DANCES for w in C.WHO]
BODIES = {}                                                 # the real bodies, loaded once


class Dances(unittest.TestCase):
    def test_keys_stand_in_order_with_room_to_move(self):
        for C, w in EACH: self.assertGreaterEqual(np.diff([b for b, _ in C.WHO[w]]).min(), .25, (C.NAME, w))

    def test_every_hand_reaches_its_place(self):
        for C, w in EACH:
            for b, p in C.WHO[w]:
                R, P = solve(p); mid = P[I['Chest']] + R[I['Chest']] @ [0, .20, .02]
                for s, h in (('Left', p.lh), ('Right', p.rh)): self.assertLess(np.linalg.norm(P[I[s + 'Hand']] - mid - R[I['Chest']] @ np.array(h.at)), .05, (C.NAME, w, b, s))

    def test_both_feet_are_in_the_air_at_every_hop_and_never_under_the_floor(self):
        for C, w in EACH:
            keys = dict(C.WHO[w])
            for b in C.PASSES[w]: R, P = solve(keys[b]); self.assertGreater(soles(R[None], P[None])[..., 1].min(), .18, (C.NAME, w, b))
            for b, p in C.WHO[w]: R, P = solve(p); self.assertGreater(soles(R[None], P[None])[..., 1].min(), -.03, (C.NAME, w, b))

    def test_pieces_overlap_and_are_short_enough_for_the_tool(self):
        for C in DANCES:
            self.assertEqual((C.PIECES[0][0], C.PIECES[-1][1]), (-C.LEAD, C.LAST), C.NAME)
            for a, b in C.PIECES: self.assertLessEqual(C.frame_of(b) - C.frame_of(a) + 1, 300, (C.NAME, a))
            for (_, b), (a, _) in zip(C.PIECES, C.PIECES[1:]): self.assertGreaterEqual(b - a, 1.4, (C.NAME, a))

    def test_the_dance_lasts_as_long_as_its_shots(self):
        for C in DANCES:
            s = [s for s in shots.read(drafts=True) if s['dance'] == C.NAME]; self.assertLessEqual(song.picture_of(C.BAR, 1 - C.LEAD), s[0]['first'] - 1); self.assertGreaterEqual(song.picture_of(C.BAR, 1 + C.LAST), s[-1]['last'] + 1)
            self.assertEqual({q['floor'] for q in s if q['cast']}, {floors.name(C)})

    def test_nobody_is_carried_too_fast(self):
        for C, w in EACH: b = np.arange(-C.LEAD, C.LAST, 1 / song.FPS / song.BEAT); floors.carried(C, w, b, 1 / song.FPS)

    def test_the_two_never_stand_in_each_other(self):
        for C in DANCES:
            f = floors.of(C); at = {w: np.array([[b, *(solve(p)[1][0, [0, 2]] * arm.SMALL * [1, -1] + f.path(w, b, floors.way(C, w))[:2])] for b, p in C.WHO[w]]) for w in C.WHO}; t = np.linspace(-C.LEAD, C.LAST, 400)
            way = {w: np.stack([np.interp(t, a[:, 0], a[:, k]) for k in (1, 2)], 1) for w, a in at.items()}; self.assertGreater(np.linalg.norm(way['aboli'] - way['mogra'], axis=1).min() / arm.SMALL, getattr(C, 'NEAR', .85), C.NAME)          # metres on a person, hips to hips


class Doorstep(unittest.TestCase):
    def test_the_phrase_comes_twice_the_other_way_round(self):
        import doorstep as D
        a, b = ({round(b - at, 2): p for b, p in k if not 2 <= b - at < 4} for k, at in ((D.A, 4), (D.B, 24))); self.assertEqual(list(a), list(b)); self.assertLess(D.X, 0); self.assertGreater(D.Y, 0)
        for q in a: self.assertAlmostEqual(a[q].turn, -b[q].turn)

    def test_the_second_run_ends_in_faster_feet_that_look_different(self):
        import doorstep as D
        steps = lambda k, a: [p for b, p in k if a <= b < a + 2]; slow, first, fast = steps(D.A, 6), steps(D.B, 24), steps(D.B, 26); self.assertEqual((len(slow), len(first), len(fast)), (4, 4, 6))
        for p in fast: self.assertEqual(p.turn, 0); self.assertGreater(abs(first[0].turn), 45); self.assertLess(p.hips[1], first[0].hips[1] - .1)
        for p, q in zip(fast, fast[1:]): self.assertNotEqual(p.lf.at[1] > .1, q.lf.at[1] > .1)          # one foot after the other

    def test_they_really_hold_hands_in_the_last_run(self):
        import doorstep as D, grip
        (a, z, *ends), = D.GRIPS; self.assertEqual(ends, ['aboli', 'Left', ('mogra', 'Right')]); keys = {w: dict(D.WHO[w]) for w in D.WHO}; run = [b for b in keys['aboli'] if a <= b <= z]; self.assertGreaterEqual(len(run), 8)
        for b in run:
            W = {w: Fugdi.real(self, D, w, b, keys[w][b]) for w in keys}; hands = (('aboli', 'Left'), ('mogra', 'Right')); middle = sum(grip.palm(W[w], s)[0] for w, s in hands) / 2; self.assertEqual((keys['aboli'][b].lh.fingers, keys['mogra'][b].rh.fingers), ('closed', 'closed'))
            for w, s in hands: v = W[w]; long = sum(np.linalg.norm(v.off[v.i[s + n]]) for n in ('ForeArm', 'Hand')); self.assertGreater(long - np.linalg.norm(v.at(s + 'Hand')[0] + middle - grip.palm(v, s)[0] - v.at(s + 'Arm')[0]), .02, (b, w))

    def test_both_do_the_part_anybody_can_copy(self):
        import doorstep as D
        a, m = (dict(D.WHO[w]) for w in ('aboli', 'mogra'))
        for b in (8, 8.5, 9, 10, 11, 14, 15): self.assertEqual(a[b], m[b]); self.assertEqual((a[b].lh.palm, a[b].rh.palm), (a[b + 20].lh.palm, a[b + 20].rh.palm))

    def test_they_stand_like_stone_while_the_shadow_is_there(self):
        import doorstep as D
        for w in D.WHO: k = dict(D.WHO[w]); self.assertEqual(k[35.6], k[39.4]); self.assertFalse([b for b in k if 35.6 < b < 39.4])


class Fugdi(unittest.TestCase):
    def place(self, C, who, b, p, *joints):
        """the middle of these joints in the room, metres on a person: x to our right, y up, z towards us"""
        P = solve(p)[1]; x, y, a = floors.of(C).path(who, b, C.PATH[who])[:3]; c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ P[[I[j] for j in joints]].mean(0) + np.array([x, 0, -y]) / arm.SMALL

    def test_their_hands_hold_through_both_whirls(self):
        import fugdi as D
        a, m = (dict(D.WHO[w]) for w in ('aboli', 'mogra')); held = [b for b in a if any(s <= b <= e for s, e in D.TOGETHER)]; self.assertGreater(len(held), 50); self.assertEqual(held, [b for b in m if any(s <= b <= e for s, e in D.TOGETHER)])
        for b in held:
            for side in ('Right', 'Left')[:1 if b == 12 else 2]: self.assertLess(np.linalg.norm(self.place(D, 'aboli', b, a[b], side + 'Hand', side + 'HandMiddleEnd') - self.place(D, 'mogra', b, m[b], side + 'Hand', side + 'HandMiddleEnd')), .03, (b, side))

    def real(self, C, who, b, p):
        """key pose p on her real body, where her path has her at beat b, before grip.py moves her arms; the room in metres on a person, as in place()"""
        import wear
        from pose import ry
        f = floors.of(C); path = wear.MEDIA / json.loads((FILM / 'film.json').read_text())['women'][who]
        if not path.exists(): self.skipTest(f'{path.name} is not here')
        if who not in BODIES: BODIES[who] = wear.bodies.load(path)
        way = f.path(who, np.array([b]), C.PATH[who]); Q = ry(way[0, 2]); R, P = solve(p); w = wear.wear(BODIES[who], (Q @ R)[None], (P @ Q.T)[None], shapes=dict(Left=[(0, p.lh.fingers)], Right=[(0, p.rh.fingers)]), skin=False)
        wear.carry(w, way - [*f.home[who][:2], 0, 0, 0]); w.P = w.P + np.array([f.home[who][0], 0, -f.home[who][1]]) / arm.SMALL; return w

    def held(self, C):
        """(beat, {who: her real body}) at every key pose of both whirls"""
        keys = {w: dict(C.WHO[w]) for w in C.WHO}
        for b in keys['aboli']:
            if any(s <= b <= e for s, e in C.TOGETHER): yield b, {w: self.real(C, w, b, keys[w][b]) for w in keys}

    def test_fingers_close_round_the_other_hand_and_palms_stay_beside_the_face(self):
        import fugdi as D
        for w in D.WHO:
            for b, p in D.WHO[w]:
                if any(s <= b <= e for s, e in D.TOGETHER): self.assertEqual(p.rh.fingers, 'closed', (w, b))
                if 48.5 <= b <= 50.5:
                    P = solve(p)[1]
                    for s in ('Left', 'Right'): self.assertGreater(abs(P[I[s + 'HandMiddleEnd']][0] - P[I['Head']][0]), .25, (w, b, s))

    def test_their_real_arms_reach_with_room_to_spare(self):
        import fugdi as D, grip
        for b, W in self.held(D):
            for a, z, who, side, (other, its) in D.GRIPS:
                if not a <= b <= z: continue
                ends = ((who, side), (other, its)); middle = sum(grip.palm(W[w], s)[0] for w, s in ends) / 2
                for w, s in ends:
                    v = W[w]; long = sum(np.linalg.norm(v.off[v.i[s + n]]) for n in ('ForeArm', 'Hand')); wrist = v.at(s + 'Hand')[0] + middle - grip.palm(v, s)[0]
                    self.assertGreater(long - np.linalg.norm(wrist - v.at(s + 'Arm')[0]), .02, (b, w, s))

    def test_their_real_bodies_have_room_for_each_other(self):
        import fugdi as D, wear
        from scipy.spatial import cKDTree
        for b, W in self.held(D):
            self.assertGreater(np.linalg.norm(W['aboli'].at('Hips') - W['mogra'].at('Hips')), .55, b)
            for name, bones, room in (('knees and shins', ('UpLeg', 'Leg'), .03), ('feet', ('Foot', 'ToeBase', 'Toe_End'), .05)):          # from skin to skin
                skins = [wear.bodies.skin(w.body, w.R, w.P, np.nonzero(wear.share(w.body, [s + n for s in ('Left', 'Right') for n in bones]) > .6)[0])[0] for w in W.values()]
                self.assertGreater(cKDTree(skins[0]).query(skins[1])[0].min(), room, (b, name))

    def test_they_whirl_one_way_and_then_the_other_and_stop_dead_on_the_heartbeat(self):
        import fugdi as D
        turned = lambda b: floors.of(D).path('mogra', b, D.PATH['mogra'])[..., 2] / 360
        t = np.arange(16, 35, .05); v = np.diff(turned(t)) / .05; self.assertGreaterEqual(v.min(), 0); self.assertLess(v.max(), .56); self.assertGreater(v.max(), .45); self.assertLess(v[:40].max(), v.max() / 4)
        self.assertLessEqual(np.diff(turned(np.arange(38, 47.2, .05))).max(), 0); self.assertEqual(np.ptp(turned(np.arange(35, 38, .1))), 0)
        self.assertLessEqual(max(b - a for (a, *_), (b, *_) in zip(D.PATH['mogra'], D.PATH['mogra'][1:]) if 16 <= a < 35 or 38 <= a < 47), .125)
        for w in D.WHO:
            k = dict(D.WHO[w])
            for b in (35.95, 36.7): self.assertEqual(k[b].rh.on, 'chest')


class Needle(unittest.TestCase):
    def air(self, C):
        """who -> [(metres on the doll between the needle arm and her soles, beat)] from her key poses and her path, the arm creeping as moves.needle has it"""
        import clean, moves, wear
        from scipy.interpolate import PchipInterpolator
        from scipy.spatial import cKDTree
        glb = wear.MEDIA / 'models/turntable.glb'
        if not glb.exists(): self.skipTest(f'{glb.name} is not here')
        P = arm.points(glb); rec = arm.meshes(glb)['record'].reshape(-1, 3)[:, :2]; pivot = arm.PIVOT - (rec.min(0) + rec.max(0)) / 2; P = P[np.unique(np.floor(P / .001).astype(int), axis=0, return_index=True)[1]]; tree = cKDTree(P); turn = lambda v, a: np.stack([np.cos(a) * v[..., 0] - np.sin(a) * v[..., 1], np.sin(a) * v[..., 0] + np.cos(a) * v[..., 1]], -1); out = {}
        pictures = np.arange(song.picture_of(C.BAR, 1 - C.LEAD) + 1, song.picture_of(C.BAR, 1 + C.LAST)); beat = np.array([song.beat_at(n, C.BAR) for n in pictures]); creep = np.radians([moves.needle(n) for n in pictures])[:, None]
        for w in C.WHO:
            b, S = [b for b, _ in C.WHO[w]], [solve(p) for _, p in C.WHO[w]]; f = clean.feet(np.array([R for R, _ in S]), np.array([Q for _, Q in S])).reshape(len(b), -1, 3); at = beat.copy(); now, then = np.array(clean.QUICK).T
            for q in C.PASSES[w]: m = abs(beat - q) < now[-1]; at[m] = q + np.interp(beat[m] - q, now, then)          # a hop is quicker than its keys, see clean.quicken
            p = PchipInterpolator(b, f, axis=0)(np.clip(at, b[0], b[-1])) * arm.SMALL; x, y, a = floors.of(C).path(w, beat, C.PATH[w])[:, :3].T; a = np.radians(a)[:, None]
            flat = np.stack([p[..., 0] * np.cos(a) + p[..., 2] * np.sin(a) + x[:, None], p[..., 0] * np.sin(a) - p[..., 2] * np.cos(a) + y[:, None]], -1); flat = turn(turn(flat, arm.turned(beat)[:, None]) - pivot, -creep) + pivot
            out[w] = list(zip(tree.query(np.concatenate([flat, p[..., 1:2]], -1))[0].min(1), beat))
        return out

    def test_the_needle_arm_never_comes_nearer_than_6_mm_while_they_move(self):
        import needle as D
        for w, a in self.air(D).items(): a = [q for q in a if not D.FREEZE < q[1] < D.THAW]; self.assertGreater(min(a)[0], .006, (w, min(a)[1]))

    def worn(self, C, who):
        """her finished movement -> (Body, motion), the beat of every picture"""
        import wear
        path, made = wear.MEDIA / json.loads((FILM / 'film.json').read_text())['women'][who], wear.MEDIA / f'motion/{C.NAME}_{who}.npz'
        if not path.exists() or not made.exists(): self.skipTest(f'{made.name} is not here')
        if who not in BODIES: BODIES[who] = wear.bodies.load(path)
        m = np.load(made); return (BODIES[who], m), np.array([song.beat_at(int(m['first']) + k, C.BAR) for k in range(len(m['P']))])

    def close(self, C):
        """picture -> millimetres on the doll from the skin of the nearest foot to the needle's tip and to the whole head of the arm, while they stand on the label"""
        import moves, wear
        from scipy.spatial import cKDTree
        if not (wear.MEDIA / 'models/turntable.glb').exists(): self.skipTest('turntable.glb is not built')
        G = arm.meshes(wear.MEDIA / 'models/turntable.glb'); rec = G['record'].reshape(-1, 3); mid = (rec[:, :2].min(0) + rec[:, :2].max(0)) / 2; n = 8; grid = [(i / n, j / n) for i in range(n + 1) for j in range(n + 1 - i)]; out = {}
        fine = lambda *k: np.concatenate([np.concatenate([t[:, 0] + u * (t[:, 1] - t[:, 0]) + v * (t[:, 2] - t[:, 0]) for u, v in grid]) for t in (G[q] for q in k)]) - [*mid, arm.grooves(rec, mid)]; parts = fine('tip'), fine('tip', 'needle', 'cartridge', 'headshell', 'shell_screws')
        spin = lambda p, a: np.concatenate([p[:, :2] @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]), p[:, 2:]], 1); pivot = np.array([*(arm.PIVOT - mid), 0])
        for who in C.WHO:
            (b, m), beat = self.worn(C, who); foot = np.concatenate(list(wear.feet_of(b).values()))
            for k in np.nonzero((beat >= C.FREEZE) & (beat <= C.THAW))[0]:
                p = wear.bodies.skin(b, m['R'][k:k + 1], m['P'][k:k + 1], foot)[0].astype(float) * arm.SMALL; p = spin(np.stack([p[:, 0] + arm.spot(who), -p[:, 2], p[:, 1]], 1), float(arm.turned(beat[k]))); N = int(m['first']) + int(k)
                d = [cKDTree(spin(q - pivot, np.radians(arm.TURN + moves.needle(N))) + pivot).query(p)[0].min() * 1000 for q in parts]; out[N] = min(out.get(N, d), d)
        return out

    def test_the_needle_threatens_their_toes_and_then_misses_them_by_a_hair(self):
        import needle as D
        near = self.close(D); tip = lambda a, b: min(near[n][0] for n in range(a, b + 1)); head = min(v[1] for v in near.values())
        self.assertAlmostEqual(tip(1810, 1823), 15, delta=1.5); self.assertLess(tip(1850, 1865), 10); self.assertLess(tip(1878, 1890), 7); self.assertGreater(head, .4); self.assertLess(head, 1.5)          # the cartridge is wider than the needle: no toe gets nearer to the tip than about 5 mm

    def test_nobody_lifts_a_foot_in_the_freeze(self):
        import needle as D
        for w in D.WHO:
            (b, m), beat = self.worn(D, w); held = (beat >= D.FREEZE) & (beat <= D.THAW)
            for s in ('Left', 'Right'):
                p = m['P'][held][:, b.names.index(s + 'ToeBase')] * 100; self.assertLess(np.ptp(p[:, 1]), .8, (w, s))          # centimetres on a person; .8 are .7 mm on the doll
                self.assertLess(np.linalg.norm(p[:, [0, 2]] - p[0, [0, 2]], axis=1).max(), D.DRAWN * 100 + .3 if (w, s) == ('mogra', 'Right') else .9, (w, s))


class Cabinet(unittest.TestCase):
    def room(self, D, who, b, p, joint):
        """a joint from the middle of the floor, metres on a person: x to our right, y away from us, z up"""
        P = solve(p)[1][I[joint]]; x, y, a = floors.of(D).path(who, b, D.PATH[who])[:3]; a = np.radians(a); return np.array([x / arm.SMALL + np.cos(a) * P[0] + np.sin(a) * P[2], y / arm.SMALL + np.sin(a) * P[0] - np.cos(a) * P[2], P[1]])

    def faces(self, D, who, b, p):
        """where her face points, degrees to her left of straight out of the showcase"""
        f = solve(p)[0][I['Head']][:, 2]; return (np.degrees(np.arctan2(f[0], f[2])) + floors.of(D).path(who, b, D.PATH[who])[2] + 180) % 360 - 180

    def test_aboli_watches_the_door_while_mogra_dances_to_the_camera(self):
        import cabinet as D
        shot = next(s for s in shots.read(drafts=True) if s['id'] == 'k12'); f = floors.of(D); a, m = ([(b, p) for b, p in D.WHO[w] if 56 <= b <= 60] for w in ('aboli', 'mogra'))
        door = np.array([0, -2.6]) - f.middle[:2] - [D.PATH['aboli'][0][1], 0]; door = np.degrees(np.arctan2(door[0], -door[1])); lens = np.mean(shot['aim']['side'])
        for b, p in a: self.assertLess(abs(self.faces(D, 'aboli', b, p) - door), 3, b); self.assertLess(np.linalg.norm(np.subtract(p.hips, a[0][1].hips)), .10, b)
        for b, p in m: self.assertLess(abs(self.faces(D, 'mogra', b, p) - lens), 12, b)
        self.assertLessEqual({56, 57, 58, 59, 60}, {b for b, _ in m}); way = lambda k: np.ptp([p.hips[0] for _, p in k]); self.assertGreater(way(m), 3 * way(a))

    def test_mogra_nudges_her_once_and_aboli_gives_after_it(self):
        import cabinet as D
        a, m = dict(D.WHO['aboli']), dict(D.WHO['mogra']); tip = self.room(D, 'mogra', 58, m[58], 'RightHandMiddleEnd'); e, w = (self.room(D, 'aboli', 57.8, a[57.8], 'Left' + n) for n in ('ForeArm', 'Hand'))
        u = np.clip((tip - e) @ (w - e) / ((w - e) @ (w - e)), 0, 1); self.assertLess(np.linalg.norm(tip - e - u * (w - e)), .08); self.assertGreater(np.linalg.norm(tip - e - u * (w - e)), .03)          # at her arm, not in it
        self.assertLess(a[58.25].hips[0], a[57.8].hips[0]); self.assertEqual(a[59], a[57.8])

    def test_both_hands_stay_under_the_flame_until_the_cut_and_she_looks_down_then_up(self):
        import cabinet as D
        shot = next(s for s in shots.read(drafts=True) if s['id'] == 'k19'); k = [(b, p) for b, p in D.WHO['aboli'] if 90.4 < b < 93.5]; self.assertGreater(k[-1][0], song.beat_at(shot['last'], D.BAR))
        for b, p in k: self.assertEqual((p.lh, p.rh), (D.CUP['lh'], D.CUP['rh']), b)
        nod = [p.head[0] for _, p in k]; self.assertGreater(max(nod), 20); self.assertLess(nod[-1], 0); self.assertEqual(k[-1][1], k[-2][1])

    def test_both_palms_stay_on_the_glass_and_she_tries_twice(self):
        import cabinet as D, wear
        keys = [(b, p) for b, p in D.WHO['aboli'] if 68.6 < b < 84.8]; out = {b: solve(p)[1][I['Chest']][2] for b, p in keys}; easy = out[68.63]; self.assertGreater(min(out[70], out[72]) - easy, .06); self.assertGreater(out[72], out[70]); self.assertAlmostEqual(out[71.2], easy, places=5)
        for b, p in keys:
            R, P = solve(p)
            for s, h in (('Left', p.lh), ('Right', p.rh)):
                self.assertEqual(h.fingers, 'spread'); C = R[I['Chest']]; self.assertGreater((C @ h.palm)[2], .96, (b, s)); self.assertGreater((C @ h.tips)[1], .96, (b, s)); self.assertAlmostEqual((C @ h.palm)[2], (solve(keys[0][1])[0][I['Chest']] @ keys[0][1].lh.palm)[2], places=5)          # flat on it, however she leans
        self.assertGreater(np.linalg.norm(solve(dict(keys)[72])[1][I['LeftArm']] - solve(dict(keys)[72])[1][I['LeftHand']]), .18)

    def test_no_sole_is_ever_under_what_it_stands_on(self):
        """in every picture of the motion file until she flies out: her real feet, over the red stand and in front of it"""
        import cabinet as D, wear
        for who in D.WHO:
            path, file = wear.MEDIA / json.loads((FILM / 'film.json').read_text())['women'][who], wear.MEDIA / f'motion/cabinet_{who}.npz'
            if not (path.exists() and file.exists()): self.skipTest('no motion here')
            if who not in BODIES: BODIES[who] = wear.bodies.load(path)
            b, d, home = BODIES[who], np.load(file), floors.of(D).home[who]; first = int(d['first']); n = np.arange(max(song.picture_of(1, 1 + 40), first), song.picture_of(1, 1 + 103.3)); k = wear.bodies.thin(b, np.nonzero((wear.share(b, [s + f for s in ('Left', 'Right') for f in ('Foot', 'ToeBase', 'Toe_End')]) > .6) & (b.points[:, 1] < .11))[0], 800)
            p = wear.bodies.skin(b, d['R'][n - first], d['P'][n - first], k).astype(float) * arm.SMALL; x, y = p[..., 0] + home[0], home[1] - p[..., 2]; top = np.where((abs(x) < .115) & (y > -.071) & (y < .060), 0, D.DOWN); deep = (top - p[..., 1]).max(1); self.assertLess(deep.max(), .0011, (who, int(n[deep.argmax()])))

    def test_the_fingertip_rests_on_her_closed_lips_and_nothing_hides_her_face(self):
        import cabinet as D, moves
        shot = next(s for s in shots.read(drafts=True) if s['id'] == 'k21'); k = [(b, p) for b, p in D.WHO['aboli'] if 98.9 < b < 101]; self.assertGreater(len(k), 1); self.assertLess(k[0][0], song.beat_at(shot['last'], D.BAR))
        for b, p in k:
            w = on_her(self, 'aboli', p); B = w.body; h = w.i['Head']; N = w.R[0, h] @ B.rest_R[h].T; own = lambda v: (np.asarray(v) - w.P[0, h]) @ N          # in her head's axes, as moves.MOUTH
            tip, hand = (own(skin_of(w, names)) for names in (['RightHandIndex3', 'RightHandIndex4'], [n for n in B.names if n.startswith('RightHand')]))
            self.assertLess(np.linalg.norm(tip - moves.MOUTH, axis=1).min(), .01, b); self.assertLess(hand[:, 1].max(), .01, b)          # her nose begins there, her eyes are 4 cm higher
            v = own(w.at('RightHandIndex4')[0]) - own(w.at('RightHandIndex1')[0]); self.assertGreater(v[1] / np.linalg.norm(v), .8, b); self.assertLess((N.T @ w.palm('Right')[0])[2], -.7, b)          # upright, the nail outwards
            self.assertLess(own(w.at('RightHand')[0])[1], own(skin_of(w, ['Head']))[:, 1].min(), b)          # the wrist is below her chin

    def test_her_heart_throws_her_out_chest_first_with_mogra_on_her_hand(self):
        import cabinet as D
        a, m = dict(D.WHO['aboli']), dict(D.WHO['mogra']); at = lambda who, b, p, j: self.room(D, who, b, p, j); out = lambda v: -v[1]          # y grows into the showcase
        for b in (102.92, 103.4):
            p = a[b]; hips, chest, head = (at('aboli', b, p, j) for j in ('Hips', 'Chest', 'Head')); self.assertGreater(out(chest - hips), .05, b)
            for s in ('Left', 'Right'): self.assertLess(out(at('aboli', b, p, s + 'Hand') - chest), 0, (b, s)); self.assertLess(out(at('aboli', b, p, s + 'Foot') - hips), -.3, (b, s))
            face = solve(p)[0][I['Head']][:, 2]; self.assertGreater(face[2], .7, b); self.assertGreater(face[1], 0, b)
        for w, k, first in (('aboli', a, 103), ('mogra', m, 103.5)):          # in the air until after the cut to the garland
            for b, p in k.items():
                if b > first: R, P = solve(p); self.assertGreater(soles(R[None], P[None])[..., 1].min(), .2, (w, b))
        last = a[103.85]; self.assertGreater(at('aboli', 103.85, last, 'RightHand')[2], at('aboli', 103.85, last, 'Chest')[2] + .1); self.assertGreater(out(at('aboli', 103.85, last, 'RightHand') - at('aboli', 103.85, last, 'Head')), .1)          # she reaches for the garland
        t0, t1, *_ = D.GRIPS[-1]; shot = next(s for s in shots.read(drafts=True) if s['id'] == 'k22'); self.assertLess(t0, 102.3); self.assertGreater(t1, song.beat_at(shot['last'], D.BAR))


def on_her(case, who, p):
    """key pose p on her real body, palms on what they lie on and hands kept out of her: as wear.py does it"""
    import wear
    path = wear.MEDIA / json.loads((FILM / 'film.json').read_text())['women'][who]
    if not path.exists(): case.skipTest(f'{path.name} is not here')
    if who not in BODIES: BODIES[who] = wear.bodies.load(path)
    R, P = solve(p); return wear.wear(BODIES[who], R[None], P[None], wear.holds([(0, p)]), dict(Left=[(0, p.lh.fingers)], Right=[(0, p.rh.fingers)]))


def skin_of(w, names):
    import wear
    return wear.bodies.skin(w.body, w.R, w.P, np.nonzero(wear.share(w.body, names) > .6)[0])[0]


class Palm(unittest.TestCase):
    def test_her_palm_lies_on_her_heart_and_not_on_her_shoulder(self):
        import moves, palm as D
        k = [p for b, p in D.WHO['aboli'] if b >= 14]; self.assertGreater(len(k), 1)
        for p in k:
            w = on_her(self, 'aboli', p); x, y, z = moves.heart(w.P[0], w.body.names, (0, 0)); heart = np.array([x, z, -y]) / arm.SMALL; hand = w.middle('Right')[0]
            self.assertLess(np.linalg.norm((hand - heart)[:2]), .07); self.assertGreater(hand[0], heart[0]); self.assertLess(hand[0], w.at('LeftArm')[0][0] - .08); self.assertGreater(-w.palm('Right')[0][2], .8)
            self.assertLess(w.at('RightForeArm')[0][1], w.at('RightHand')[0][1] - .10)          # the elbow hangs


class Mirror(unittest.TestCase):
    def test_she_kneels_on_the_glass_with_her_face_close_above_it(self):
        import mirror as D, moves, wear
        b = Fugdi.real(self, D, 'aboli', 27, D.BREATH).body
        for q, p in D.WHO['aboli']:
            if not 24 <= q <= 28.4: continue
            v = Fugdi.real(self, D, 'aboli', q, p); low = lambda *n: wear.bodies.skin(b, v.R, v.P, np.nonzero(wear.share(b, n) > .6)[0])[0][:, 1].min() * arm.SMALL
            for s in ('Left', 'Right'): self.assertLess(abs(low(s + 'Leg', s + 'UpLeg')), .002, (q, s)); self.assertLess(abs(low(s + 'Foot', s + 'ToeBase')), .001, (q, s))
            self.assertGreater(low(*(s + n for s in ('Left', 'Right') for n in ('Arm', 'ForeArm'))), -.0003, q)          # no elbow in the glass
            h = v.i['Head']; T = v.R[0, h] @ b.rest_R[h].T; mouth = v.P[0, h] + T @ [0, -.014, .131]; face = T[:, 2]          # measured on her own head
            if p == D.BREATH: self.assertGreater(mouth[1], .08); self.assertLess(mouth[1], .13); self.assertGreater(low('Head'), .004)          # a hand's width
            if p != D.UP: self.assertLess(face[1], -.3, q); self.assertGreater(face[1], -.6, q)          # she looks down at herself, but a camera low over the glass sees her face and not her crown
        self.assertGreater(solve(D.LOW)[0][I['Head']][1, 2], -.1)          # and the chin is up on the way down

    def test_every_number_of_a_key_pose_is_the_same_in_every_python(self):
        import dataclasses, mirror as D
        def numbers(v):
            if dataclasses.is_dataclass(v): v = [getattr(v, f.name) for f in dataclasses.fields(v)]
            return [x for q in v for x in numbers(q)] if isinstance(v, (tuple, list)) else [] if v is None or isinstance(v, str) else [v]
        for w in D.WHO:
            for b, p in D.WHO[w]:
                for x in numbers(p): self.assertIn(type(x), (int, float), (w, b)); self.assertEqual(repr(x), repr(round(x, 5) + type(x)(0)), (w, b))

    def test_her_hands_reach_the_glass_and_stay_there(self):
        import grip, mirror as D
        for q, p in D.WHO['aboli']:
            for a, z, who, side, to in D.GRIPS:
                if not a <= q <= z: continue
                v = Fugdi.real(self, D, who, q, p); x, y, up = to(q); goal = np.array([x, up, -y]) / arm.SMALL; long = sum(np.linalg.norm(v.off[v.i[side + n]]) for n in ('ForeArm', 'Hand')); self.assertLess(up, .003)
                self.assertLess(np.linalg.norm((goal - grip.palm(v, side)[0])[[0, 2]]), .03, (q, side)); self.assertGreater(long - np.linalg.norm(v.at(side + 'Hand')[0] + goal - grip.palm(v, side)[0] - v.at(side + 'Arm')[0]), .02, (q, side))

    def test_they_stand_like_stone_and_do_not_run_on_between_two_equal_keys(self):
        import mirror as D
        for w in D.WHO:
            for (a, p), (b, q) in zip(D.WHO[w], D.WHO[w][1:]):
                if 20.7 < a and b < 28.5 and p == q: self.assertTrue((a, b) in D.STILL or b - a < .6 and all(any(e in s for s in D.STILL) for e in (a, b)), (w, a, b))          # so short a gap between two still beats is filled by easing out of one and into the other

    def test_mogra_freezes_in_one_pose_and_only_the_glass_moves_her(self):
        import mirror as D
        held = [p for b, p in D.WHO['mogra'] if 21 <= b <= 28.4]; self.assertGreater(len(held), 2); self.assertEqual(held, held[:1] * len(held))
        way = floors.of(D).path('mogra', np.array([21, 24.]), D.PATH['mogra']); self.assertGreater(np.linalg.norm(way[1, :2] - way[0, :2]), .03); self.assertGreater(abs(way[1, 2] - way[0, 2]), 10)
        sinks = [b for b, p in D.WHO['aboli'] if p == D.OVER][0]; self.assertLess(sinks, 22)          # and Aboli is down early in the shot

    def seen(self, shot, who, picture):
        """her joints as this shot's camera sees them: right and up, -1 to 1"""
        import aim, mirror as D
        b = song.beat_at(picture, D.BAR); p = [p for k, p in D.WHO[who] if k <= b + 1e-6][-1]; P = solve(p)[1]; x, y, a = floors.of(D).path(who, b, D.PATH[who])[:3]; c, s = np.cos(np.radians(a)), np.sin(np.radians(a)); u = (picture - shot['first']) / (shot['last'] + 1 - shot['first'])
        Q = np.stack([x + (P[:, 0] * c + P[:, 2] * s) * arm.SMALL, y - (P[:, 2] * c - P[:, 0] * s) * arm.SMALL, P[:, 1] * arm.SMALL], 1) + floors.of(D).middle; eye, look = (np.array(shot['camera'][k][0]) * (1 - u) + np.array(shot['camera'][k][1]) * u for k in ('eye', 'look')); return aim.project(eye, look, shot['camera']['lens'], Q)

    def test_the_camera_sees_air_between_them_in_the_freeze(self):
        s = next(s for s in shots.read() if s['id'] == 'm06')
        for n in range(s['first'] + 10, s['last'] + 1, 4): a, m = (self.seen(s, w, n)[:, 0] for w in ('aboli', 'mogra')); self.assertGreater(m.min() - a.max(), .1, n)          # a twentieth of the picture

    def test_they_run_with_long_strides_off_a_foot_on_the_glass(self):
        import mirror as D
        for w in D.WHO:
            k = dict(D.WHO[w]); was = None
            for b in D.RUN:
                R, P = solve(k[b]); toes = soles(R[None], P[None])[0]; low = int(toes[..., 1].min(1).argmin()); self.assertIn((b, b), D.STILL); self.assertLess(abs(toes[low, :, 1].min()), .015, (w, b)); self.assertGreater(toes[1 - low, :, 1].min(), .25, (w, b))
                self.assertGreater(toes[1 - low, 1, 2] - toes[low, 1, 2], .8, (w, b)); self.assertNotEqual(low, was); was = low          # metres on a person, one leg after the other
                v = P[I['Chest']] - P[0]; self.assertGreater(np.degrees(np.arctan2(v[2], v[1])), 20, (w, b))
        s = next(s for s in shots.read() if s['id'] == 'm08'); a, m = (floors.of(D).path(w, np.linspace(28, 33, 50), D.PATH[w]) for w in ('aboli', 'mogra')); self.assertGreater((m[:, 0] - a[:, 0]).min(), .12); self.assertGreater((m[:, 1] - a[:, 1]).min(), .05)
        for n in range(s['first'], s['last'] + 1, 2):       # the dolls show every second picture: never one with both feet off the glass
            b = float(song.beat_at(n, D.BAR))
            if b > D.RUN[0]: self.assertLess(min(abs(b - q) for q, _ in D.WHO['aboli']), .11, n)

    def test_the_saree_end_stays_behind_her_shoulder_while_she_kneels(self):
        import dataclasses, mirror as D, swing, wear
        def mix(a, b, u):
            if dataclasses.is_dataclass(a): return dataclasses.replace(a, **{f.name: mix(getattr(a, f.name), getattr(b, f.name), u) for f in dataclasses.fields(a)})
            if isinstance(a, tuple) and isinstance(b, tuple): return tuple(mix(x, y, u) for x, y in zip(a, b))
            return a * (1 - u) + b * u if isinstance(a, (int, float)) and isinstance(b, (int, float)) else a
        keys = D.WHO['aboli']; beat = np.arange(20.9, 28.4, 1 / song.FPS / song.BEAT); all_ = []
        for q in beat: (a, p), (b, r) = next(z for z in zip(keys, keys[1:]) if z[0][0] <= q <= z[1][0]); all_.append(Fugdi.real(self, D, 'aboli', q, mix(p, r, float((q - a) / (b - a)))))
        w = wear.Worn(all_[0].body, np.concatenate([v.R for v in all_]), np.concatenate([v.P for v in all_]), all_[0].hands); up = swing.ahead(w, 1)
        x = swing.saree_end(w, swing.Skin.of(w), lies=swing.lying(D, 'aboli', beat)); on = beat >= 24; above = np.einsum('frcj,fj->frc', x[:, 4:] - x[:, 3].mean(1)[:, None, None], up).max((1, 2)); self.assertLess(above[on].max(), .01)          # without LIES it hangs 28 cm over her shoulder, across her cheek
        self.assertLess(np.linalg.norm(np.diff(x[on], axis=0), axis=3).max(), .06)          # and it doesn't jump

    def test_she_breathes_when_the_mist_comes_and_looks_up_after_it(self):
        import mirror as D, moves
        k = dict(D.WHO['aboli']); self.assertEqual(k[moves.MIST], D.BREATH); self.assertGreater(solve(D.UP)[0][I['Head']][1, 2], -.35); self.assertEqual(k[27.9], D.UP)


class Push(unittest.TestCase):
    def test_every_number_of_a_key_pose_is_the_same_in_every_python(self):
        import dataclasses, push as D
        def numbers(v):
            if dataclasses.is_dataclass(v): v = [getattr(v, f.name) for f in dataclasses.fields(v)]
            return [x for q in v for x in numbers(q)] if isinstance(v, (tuple, list)) else [] if v is None or isinstance(v, str) else [v]
        for w in D.WHO:
            for b, p in D.WHO[w]:
                for x in numbers(p): self.assertIs(type(x), float, (w, b)); self.assertEqual(repr(x), repr(round(x, 5) + 0.), (w, b))

    def test_all_four_palms_have_their_place_on_the_metal_while_the_arm_gives(self):
        import push as D, wear
        from scipy.spatial import cKDTree
        glb = wear.MEDIA / 'models/turntable.glb'
        if not glb.exists(): self.skipTest('turntable.glb is not here')
        held = {(w, s) for a, z, w, s, _ in D.GRIPS if a <= 6.7 and z >= D.GIVE}; self.assertEqual(held, {(w, s) for w in D.WHO for s in ('Left', 'Right')})
        for beat in (6.7, 6.8, 7.4, 8.35, 10.2):
            P = arm.points(glb, arm.TURN + np.interp(beat, *zip(*D.ARM))) + arm.MIDDLE - np.array(floors.of(D).middle); tree = cKDTree(P)
            for a, z, w, s, to in D.GRIPS:
                q = np.array(to(beat)); self.assertLess(tree.query(q)[0], .0006, (w, s, beat)); near = P[(abs(P[:, 1] - q[1]) < .001) & (abs(P[:, 2] - q[2]) < .001)]; self.assertGreater(q[0], near[:, 0].max() - .001, (w, s, beat))          # on the side they stand on

    def test_their_arms_are_long_enough_for_it(self):
        import grip, push as D
        for a, z, w, s, to in D.GRIPS:
            for b, p in D.WHO[w]:
                if not a <= b <= z: continue
                v = Fugdi.real(self, D, w, b, p); x, y, up = to(b); long = sum(np.linalg.norm(v.off[v.i[s + n]]) for n in ('ForeArm', 'Hand'))
                self.assertGreater(long - np.linalg.norm(v.at(s + 'Hand')[0] + np.array([x, up, -y]) / arm.SMALL - grip.palm(v, s)[0] - v.at(s + 'Arm')[0]), 0, (w, s, b))

    def test_their_feet_run_away_backwards_in_turn_and_never_creep_forward(self):
        import push as D
        f = floors.of(D); t = np.linspace(6.7, D.GIVE, 400); back, on = {}, {}
        for w in D.WHO:
            way = f.path(w, t, D.PATH[w]); a = np.radians(D.TO[w]); back[w] = ((way[:, :2] - way[0, :2]) @ [-np.sin(a), np.cos(a)]) / arm.SMALL * 100; self.assertGreater(np.diff(back[w]).min(), -1e-6, w); on[w] = np.gradient(back[w], t) > 1
            self.assertIn(len(D.SLIPS[w]), (2, 3))
            for b, _ in D.SLIPS[w]: d = np.interp([b, b + D.RUN], t, back[w]); self.assertTrue(15 <= d[1] - d[0] <= 25, (w, b))
            feet = [(p.lf.at, p.rf.at) for b, p in D.WHO[w] if 6.7 <= b <= D.GIVE]; self.assertEqual(len(set(feet)), 1, w)          # in her own frame they stand: all of the slip is the floor's
            keys = dict(D.WHO[w]); caught = [solve(keys[q]) for q in [6.7] + [b + D.RUN for b, _ in D.SLIPS[w]]]; high = [P[I['Head'], 1] for _, P in caught]; self.assertLess(np.diff(high).max(), -.03, w)          # lower every time
        self.assertFalse((on['aboli'] & on['mogra']).any())

    def test_the_needle_is_in_the_groove_before_the_cut_and_stays_there(self):
        import moves, push as D
        s = [s for s in shots.read(drafts=True) if s['dance'] == 'push'][-1]; at = lambda b: song.picture_of(D.BAR, 1 + b)
        self.assertAlmostEqual(moves.needle(at(10.2) - 1), 33.5); self.assertGreater(at(10.2), s['first']); self.assertLess(moves.needle(at(10.7)), 25)
        self.assertGreater(moves.needle(at(11.3) - 2), 1); self.assertGreater(s['last'] - at(11.3), 6)
        for n in range(at(11.3) + 1, s['last'] + 3): self.assertEqual(moves.needle(n), 0)          # over the cut into the chorus


class Lantern(unittest.TestCase):
    def test_both_hang_from_the_knot_of_their_tail(self):
        import lantern as D
        f = floors.of(D)
        for w in D.WHO:
            for b in np.arange(0, D.LAST, .1):
                if D.LET_GO <= b <= D.CATCH or (w == 'aboli' and b >= D.LEAVES): continue
                x, y, _, up, lean = f.path(w, b, D.PATH[w]); a = np.radians(lean); knot = [x + D.LONG * np.sin(a), up + D.LONG * np.cos(a)]
                np.testing.assert_allclose([*knot, y], [D.TAILS[D.tail_of(w, b)], D.LONG, 0], atol=.0015, err_msg=f'{w} {b}')
            self.assertLessEqual(max(abs(D.sway(w, b)) for b in np.arange(0, D.LAST, .1)), 38)

    def test_a_hand_that_holds_never_moves(self):
        import lantern as D
        for w in D.WHO:
            for b, p in D.WHO[w]:
                P = solve(p)[1]; held = [s for s, h in (('l', p.lh), ('r', p.rh)) if h.fingers == 'closed']; self.assertEqual(bool(held), not (w == 'aboli' and b > D.LEAVES or D.LET_GO < b < D.CATCH), (w, b))
                for s in held: self.assertLess(np.linalg.norm(P[I[D.SIDE[s] + 'Hand']] - D.GRIP[w][s]), .015, (w, b, s))

    def test_the_paper_hangs_beside_her_face_and_not_over_it(self):
        import lantern as D
        for w in D.WHO:
            for b, p in D.WHO[w]:
                if 'closed' not in (p.lh.fingers, p.rh.fingers): continue
                P = solve(p)[1]; x = P[I['Neck1']][0] * (-1 if w == 'aboli' else 1); self.assertGreater(x, .045, (w, b)); self.assertLess(x, .18, (w, b)); self.assertGreater(P[I['Head']][2], .10, (w, b))          # beside it, and her head before it

    def test_her_real_arms_reach_the_paper_with_room_to_spare(self):
        import lantern as D, grip
        for w in D.WHO:
            for b, p in D.WHO[w]:
                for a, z, who, side, to in D.GRIPS:
                    if who != w or not a <= b <= z or not callable(to): continue
                    v = Fugdi.real(self, D, w, b, p); x, y, up = to(b); goal = np.array([x, up, -y]) / arm.SMALL; long = sum(np.linalg.norm(v.off[v.i[side + n]]) for n in ('ForeArm', 'Hand'))
                    self.assertGreater(long - np.linalg.norm(v.at(side + 'Hand')[0] + goal - grip.palm(v, side)[0] - v.at(side + 'Arm')[0]), .03, (w, b, side))

    def test_palms_meet_on_the_beat_and_both_hands_hold_until_she_lets_go(self):
        import lantern as D
        self.assertIn((30, 30.75, 'aboli', 'Right', ('mogra', 'Left')), D.GRIPS)
        for a, _, w, side, to in D.GRIPS: self.assertFalse(callable(to) and (w, side) in (('aboli', 'Right'), ('mogra', 'Left')) and 30 <= a < 31.25, (w, side))          # the paper doesn't pull at a palm that still lies on the other one's
        for s in D.SIDE.values(): self.assertTrue(any(a <= 37 and z == D.LEAVES and (w, side) == ('aboli', s) for a, z, w, side, _ in D.GRIPS), s)
        for b, p in D.WHO['aboli']: self.assertTrue(b <= D.LEAVES or 'closed' not in (p.lh.fingers, p.rh.fingers), b)

    def test_she_is_in_the_air_with_open_hands_before_the_cut(self):
        import lantern as D
        s = next(s for s in shots.read(drafts=True) if s['id'] == 'l11'); a, z = (song.beat_at(s[k], D.BAR) for k in ('first', 'last')); self.assertGreater(D.LEAVES, a + 1); self.assertLess(D.LEAVES, z - 1.2)
        free = [p for b, p in D.WHO['aboli'] if D.LEAVES < b < z]; self.assertGreaterEqual(len(free), 2)
        x = floors.of(D).path('aboli', np.array([D.LEAVES, z]), D.PATH['aboli']); self.assertGreater(x[1, 3] - x[0, 3], .05); self.assertGreater(x[1, 0] - x[0, 0], .10)

    def test_no_foot_reaches_the_other_one_in_the_long_swing(self):
        import lantern as D
        self.assertLess(max(self.world(D, 'mogra', 36, s + 'ToeBase')[0] for s in ('Left', 'Right')) + .35, min(self.world(D, 'aboli', 36, j)[0] for j in ('Hips', 'Chest', 'LeftToeBase', 'RightToeBase')))

    def test_feet_hang_free_so_that_nothing_pins_them(self):
        import lantern as D
        for w in D.WHO:
            for b, p in D.WHO[w]: self.assertGreater(solve(p)[1][[I['LeftToeBase'], I['RightToeBase']], 1].min(), .06, (w, b))

    def world(self, D, w, b, joint):
        from pose import rz
        x, y, turn, up, lean = floors.of(D).path(w, b, D.PATH[w]); return rz(-lean) @ solve(dict(D.WHO[w])[b])[1][I[joint]] + np.array([x, up, -y]) / arm.SMALL

    def test_palms_meet_and_toes_nearly(self):
        import lantern as D
        a, m = self.world(D, 'aboli', 30, 'RightHand'), self.world(D, 'mogra', 30, 'LeftHand'); self.assertLess(abs(np.linalg.norm(a - m) - .07), .03)
        a, m = self.world(D, 'aboli', 18, 'LeftToeBase'), self.world(D, 'mogra', 18, 'RightToeBase'); self.assertGreater(m[0] - a[0], .08); self.assertLess(m[0] - a[0], .30)

    def test_they_fly_past_each_other_with_room(self):
        import lantern as D
        t = np.arange(D.LET_GO, D.CATCH, .02); a, m = (floors.of(D).path(w, t, D.PATH[w]) for w in ('aboli', 'mogra')); self.assertGreater(np.linalg.norm((a - m)[:, :2], axis=1).min() / arm.SMALL, .85)
        self.assertLess(a[len(t) // 2, 1], m[len(t) // 2, 1]); self.assertGreater((m - a)[len(t) // 2, 3] / arm.SMALL, .9)          # one above the other, so that both are seen


if __name__ == '__main__': unittest.main()
