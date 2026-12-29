"""The small moving things: the needle arm, the drum cloth under their feet, her breath on the mirror, the spinner beside the whirl."""
import math, pathlib, sys, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import numpy as np
import arm, cabinet, drum, floors, fugdi, mirror, moves, needle, push, song, speaker


def at(C, beat): return song.picture_of(C.BAR, 1 + beat)


class Needle(unittest.TestCase):
    def test_parked_before_the_push_and_in_the_groove_after(self):
        for n in (0, at(push, -1) - 30): self.assertEqual(moves.needle(n), 37)
        for n in (at(push, 13) + 2, song.picture_of(30), song.picture_of(60)): self.assertEqual(moves.needle(n), 0)

    def test_it_follows_the_beats_of_the_push(self):
        for beat, turn in push.ARM: self.assertAlmostEqual(moves.needle(at(push, beat)), turn, delta=4.5, msg=beat)          # a picture is not exactly the beat
        a = at(push, 7.4); self.assertAlmostEqual(moves.needle(a), 34.5)

    def test_it_creeps_inwards_while_they_stand_on_the_label(self):
        p = [moves.needle(n) for n in range(song.picture_of(37), song.picture_of(40, 2))]
        self.assertAlmostEqual(p[0], 0, delta=.05); self.assertAlmostEqual(p[-1], moves.GROOVE[-1][1]); d = np.diff(p); self.assertLessEqual(d.max(), 1e-12); self.assertGreater(d.min(), -.3)
        self.assertEqual(moves.needle(song.picture_of(40, 2)), 0)

    def test_it_jerks_every_half_turn_and_creeps_in_between(self):
        d = lambda beat: moves.needle(at(needle, beat - .15)) - moves.needle(at(needle, beat + .15))
        for beat in (1, 3, 5, 7, 9): self.assertGreater(d(beat), 2 * d(beat + .5), beat); self.assertGreater(d(beat + .5), 0, beat)

    def test_it_jerks_every_half_turn_and_creeps_in_between(self):
        d = lambda beat: moves.needle(at(needle, beat - .15)) - moves.needle(at(needle, beat + .15))
        for beat in (1, 3, 5, 7, 9): self.assertGreater(d(beat), 2 * d(beat + .5), beat); self.assertGreater(d(beat + .5), 0, beat)


class Lift(unittest.TestCase):
    def test_the_cloth_stands_highest_in_the_middle_and_is_held_at_the_rim(self):
        n = at(speaker, 8); self.assertAlmostEqual(moves.lift(n, 0, 0), drum.push(n) / 1000); self.assertEqual(moves.lift(n, moves.CONE, 0), 0); self.assertEqual(moves.lift(n, .2, .2), 0)
        self.assertAlmostEqual(moves.lift(n, .06, 0), moves.lift(n, 0, -.06)); self.assertLess(moves.lift(n, .06, 0), moves.lift(n, 0, 0))

    def test_the_cone_is_the_one_room_py_bends(self): self.assertIn(f'CONE = {str(moves.CONE)[1:]} ', (FILM / 'room.py').read_text())

    def test_no_sole_sinks_and_she_is_never_lowered(self):
        n = np.arange(at(speaker, -1), at(speaker, 20)); z = .01 * np.abs(np.sin(n / 5.)) - .001; soles = np.zeros((len(n), 2, 3)); soles[:, 0] = np.stack([.05 + 0 * z, 0 * z, z], 1); soles[:, 1] = (.058, .01, .02)
        up = moves.raised(n, soles); self.assertGreaterEqual(up.min(), 0)
        for i, k in enumerate(n):
            for x, y, h in soles[i]: self.assertGreaterEqual(h + up[i], moves.lift(k, x, y) - 1e-12)

    def test_it_raises_her_by_how_much_the_cloth_is_above_her_sole(self):
        k = at(speaker, 8); soles = np.array([[[.05, 0, .001]]]); self.assertAlmostEqual(moves.raised([k], soles)[0], moves.lift(k, .05, 0) - .001)

    def test_no_jump_larger_than_the_cloths_own(self):
        n = np.arange(at(speaker, -1), at(speaker, 34)); soles = np.zeros((len(n), 1, 3)); soles[:, 0, 0] = .058; feet = soles[:, 0, 2] + moves.raised(n, soles); cloth = np.array([moves.lift(k, .058, 0) for k in n])
        self.assertLessEqual(np.abs(np.diff(feet)).max(), np.abs(np.diff(cloth)).max() + 1e-12)


class Breath(unittest.TestCase):
    def test_it_comes_in_and_fades(self):
        a = song.picture_of(mirror.BAR, 1 + moves.MIST); self.assertEqual(moves.breath(a - 1), 0); self.assertEqual(moves.breath(0), 0)
        self.assertGreater(moves.breath(a + round(.4 * song.FPS)), .95); self.assertGreater(moves.breath(a + 24), moves.breath(a + 40)); self.assertEqual(moves.breath(a + round(2.5 * song.FPS)), 0)
        p = [moves.breath(n) for n in range(a - 5, a + 70)]; self.assertGreaterEqual(min(p), 0); self.assertLessEqual(max(p), 1)

    def test_it_is_seen_in_its_shot(self):
        self.assertEqual(max(moves.breath(n) for n in range(song.picture_of(46), song.picture_of(47))) > .9, True)

    def test_it_lies_under_her_mouth_on_the_glass(self):
        x, y = moves.mouth(); self.assertLess(math.hypot(x, y), .2); px, py = .004, -.08          # where she has come to rest, facing front and to her left
        self.assertGreater(x, px + .015); self.assertLess(y, py - .015); self.assertLess(math.hypot(x - px, y - py), .06)


class Spinner(unittest.TestCase):
    def test_it_keeps_clear_of_both_womens_paths(self):
        for w in fugdi.PATH.values():
            for q in w:
                x, y, *_ = moves.spinner(at(fugdi, 20)); self.assertGreaterEqual(math.hypot(q[1] - x, q[2] - y), .11)

    def test_it_burns_through_the_whirl_and_dies_out(self):
        light = lambda b: moves.spinner(at(fugdi, b))[3]
        self.assertEqual(light(8.5), 0); self.assertEqual(light(0), 0); self.assertEqual(light(54), 0); self.assertEqual(light(56), 0)
        for b in (10.5, 17, 34, 51): self.assertEqual(light(b), 1)
        self.assertGreater(light(52.2), light(53.2)); self.assertGreater(light(53), 0)

    def test_it_turns_while_it_burns(self):
        a = at(fugdi, 24); self.assertGreater(moves.spinner(a + 1)[2], moves.spinner(a)[2]); self.assertEqual(moves.spinner(at(fugdi, 54))[2], moves.spinner(at(fugdi, 55.5))[2])

    def test_the_same_picture_gives_the_same(self): self.assertEqual(moves.spinner(at(fugdi, 20)), moves.spinner(at(fugdi, 20)))


class OnThePane(unittest.TestCase):
    def test_a_point_on_the_pane_goes_with_it(self):
        mid = np.array(floors.FLOORS['cabinet'].middle)
        for b in (69, 70.2, 72.5, 95):
            n = at(cabinet, b); h, _, out = moves.panel(0, moves.doors(n)[0] + moves.rattle(n))
            for x in (-.08, -.03): p = np.array(moves.on_pane(x, .1, n)); self.assertAlmostEqual((p[:2] + mid[:2] - h) @ out, -.0008, places=6); self.assertEqual((p[0], p[2]), (x, .1))

    def test_the_pane_shivers_only_while_she_pushes_and_never_more_than_two_millimetres(self):
        q = np.array([moves.rattle(at(cabinet, b)) for b in np.arange(40, 110, .05)]); self.assertGreater(q.max(), .1); self.assertLess(abs(q).max() * np.pi / 180 * .42, .002)
        for b in (50, 69, 71.6, 76, 90, 103): self.assertLess(abs(moves.rattle(at(cabinet, b))), .02, b)

    def test_prints_and_mist_come_and_stay_for_a_moment(self):
        self.assertEqual(moves.print_of('Right', at(cabinet, 68)), (0, 0)); self.assertEqual(moves.print_of('Right', at(cabinet, 72))[0], 1); skin, mark = moves.print_of('Right', at(cabinet, 86)); self.assertEqual(skin, 0); self.assertGreater(mark, .5)
        self.assertEqual(moves.mist(at(cabinet, 69)), 0); self.assertGreater(moves.mist(at(cabinet, 73)), .9); self.assertGreater(moves.mist(at(cabinet, 75.4)), .5); self.assertEqual(moves.mist(at(cabinet, 79)), 0)
        held = {side: [(a, z) for a, z, _, s, to in cabinet.GRIPS if s == side and callable(to)] for side in moves.ON_IT}
        for side, spans in moves.ON_IT.items(): self.assertEqual(len(spans), len(held[side])); self.assertLess(abs(np.array(spans) - held[side]).max(), .25, side)

    def test_the_print_has_the_shape_of_what_touches(self):
        g = np.stack(np.meshgrid(np.arange(-.005, .005, .0004), np.arange(-.003, .003, .0004)), -1).reshape(-1, 2); m = moves.pressed(g[:, 0], g[:, 1], np.where(g[:, 0] < 0, 0, .003)); h, w = m.shape[:2]
        self.assertGreater(m[h // 2, w // 2 - 40, 0], .9); self.assertLess(m[h // 2, w // 2 + 40, 0], .05); self.assertLess(m[5, 5].max(), .01)


class Doors(unittest.TestCase):
    def test_shut_until_k10_then_a_fingers_width_by_themselves(self):
        self.assertEqual(cabinet.BAR, 1); self.assertEqual(moves.doors(0), (0, 0)); self.assertEqual(moves.doors(at(cabinet, 46.9)), (0, 0))
        h, edge, _ = moves.panel(1, moves.doors(at(cabinet, 49))[1]); self.assertAlmostEqual(h[1] - edge[1], .03, delta=.004)
        self.assertEqual(moves.doors(at(cabinet, 49)), moves.doors(at(cabinet, 101)))

    def test_nobody_goes_through_glass(self):
        """wherever her path takes her up to the end of her dance, a body's width around it is clear of both doors"""
        f = floors.FLOORS['cabinet']; mid = np.array(f.middle[:2])
        for who in cabinet.WHO:
            for b in np.arange(99, 104.9, .05):
                q = mid + f.path(who, b, cabinet.PATH[who])[:2]
                for side, a in enumerate(moves.doors(at(cabinet, b))):
                    h, e, _ = moves.panel(side, a); u = min(max((q - h) @ (e - h) / ((e - h) @ (e - h)), 0), 1); self.assertGreater(np.linalg.norm(q - h - u * (e - h)), .02, (who, b, side))

    def test_the_left_one_stands_open_by_beat_103_and_all_is_shut_again_later(self):
        self.assertGreater(moves.doors(at(cabinet, 103))[0], 80); self.assertEqual(moves.doors(song.picture_of(48, 2)), (0, 0)); self.assertGreater(moves.doors(song.picture_of(30) - 1)[0], 80); self.assertEqual(moves.doors(song.picture_of(30)), (0, 0))

    def test_no_jump_and_the_right_one_never_behind_the_left(self):
        a = np.array([moves.doors(n) for n in range(at(cabinet, 40), at(cabinet, 104))]); self.assertTrue((a[:, 1] >= a[:, 0]).all()); self.assertTrue((np.diff(a, axis=0) >= 0).all()); self.assertLess(np.diff(a, axis=0).max(), 12)


class LittleLamps(unittest.TestCase):
    def test_one_lights_on_every_beat_of_k06_and_stays_lit(self):
        for b in range(8): n = at(cabinet, moves.LIGHTING + b + .5); self.assertEqual([moves.little(i, n) for i in range(moves.LITTLE)], [1] * (b + 1) + [0] * (7 - b), b)
        self.assertEqual(moves.little(7, song.picture_of(60)), 1); self.assertEqual(moves.little(0, 0), 0)

    def test_then_the_room_goes_dark_until_the_dance_is_over(self):
        self.assertEqual(moves.dark(at(cabinet, 28)), 0); self.assertEqual(moves.dark(at(cabinet, 36.5)), 1); self.assertEqual(moves.dark(at(cabinet, 100)), 1); self.assertEqual(moves.dark(song.picture_of(48, 2)), 0)


class Flame(unittest.TestCase):
    def test_it_wanders_in_k18_and_rests_on_her_heart_in_k19(self):
        self.assertEqual(moves.wander(at(cabinet, 84.9))[0], 0); self.assertEqual(moves.wander(at(cabinet, 93.05))[0], 0)
        far = [math.hypot(*moves.wander(at(cabinet, b))[1:]) for b in (85.5, 86, 87)]; self.assertGreater(max(far), .012)
        for n in range(at(cabinet, 90.7), at(cabinet, 92.9)): self.assertEqual(moves.wander(n)[1:], (0, 0))
        self.assertEqual(moves.wander(1115)[1:], (0, 0)); self.assertGreater(moves.wander(1115)[0], .7)
        steps = np.diff([moves.wander(n)[1:] for n in range(at(cabinet, 85), at(cabinet, 93))], axis=0); self.assertLess(abs(steps).max(), .005)

    def test_the_heart_is_on_the_front_of_her_chest_whichever_way_she_faces(self):
        names = ['LeftArm', 'RightArm', 'Neck', 'Hips', 'Spine2']; P = np.array([[.2, 1.4, 0], [-.2, 1.4, 0], [0, 1.5, 0], [0, 1, 0], [0, 1.3, 0]]); x, y, z = moves.heart(P, names, (-.06, 0))
        self.assertAlmostEqual(x, -.06); self.assertAlmostEqual(y, -.13 * arm.SMALL); self.assertAlmostEqual(z, 1.35 * arm.SMALL)
        x, y, _ = moves.heart(P * (-1, 1, -1), names, (-.06, 0)); self.assertAlmostEqual(y, .13 * arm.SMALL)

    def test_its_lamp_is_seen_in_the_door_at_her_heart_from_anywhere(self):
        for a in (0, 2.4):
            H = np.array((-.99, .27, .59)); L = moves.mirrored(H, 0, a); h, _, out = moves.panel(0, a); face = h + .0008 * out
            for eye in ((-1.2, 0, .65), (-.8, -.3, .7)):
                eye = np.array(eye); d = L - eye          # glass shows a lamp where the eye's ray, bounced off it, meets the lamp
                on = lambda t: eye + t * (H - eye); t = ((face - eye[:2]) @ out) / ((H - eye)[:2] @ out); G = on(t); r = H - eye; r = r.copy(); r[:2] -= 2 * (r[:2] @ out) * out
                np.testing.assert_allclose(np.cross(r, L - G), 0, atol=1e-9)


class Record(unittest.TestCase):
    def test_it_stands_until_the_needle_is_in_then_is_at_speed_within_six_pictures(self):
        n = moves.NEEDLE_IN; self.assertEqual(n, 1408); v = np.diff([moves.record(k) for k in range(1270, 1430)]); full = float(arm.turned(1.) - arm.turned(0.)) / song.BEAT / song.FPS
        np.testing.assert_allclose(v[:n - 1270], 0, atol=1e-9); np.testing.assert_allclose(v[n + 6 - 1270:], full, atol=1e-9); self.assertTrue((np.diff(np.abs(v)) >= -1e-9).all())

    def test_no_jump_at_the_cut_to_the_chorus(self):
        c = song.picture_of(30); self.assertEqual(moves.record(c), float(arm.turned(song.beat_at(c))))


class Showing(unittest.TestCase):
    def test_the_dolls_are_lifted_as_the_last_lamps_light_and_less_after_k06(self):
        self.assertEqual(moves.faces(at(cabinet, 31)), 0); self.assertEqual(moves.faces(song.picture_of(10) - 1), 1); self.assertEqual(moves.faces(song.picture_of(10)), .3); self.assertEqual(moves.faces(song.picture_of(48, 2)), 0)

    def test_the_flame_grows_warmer_on_her_heart_and_breathes_a_little(self):
        w = [moves.tender(n) for n in range(1101, 1138)]; self.assertGreaterEqual(min(np.diff(w)), 0); self.assertLess(w[0], .05); self.assertGreater(w[-1], .95); self.assertEqual(moves.tender(900), 0)
        s = np.array([moves.flame(n) for n in range(1041, 1138)]); self.assertLess(abs(s[:, 0] - 1).max(), .11); self.assertLess(abs(s[:, 1]).max(), .0015); self.assertGreater(np.ptp(s[:, 0]), .05)

    def test_the_pane_shows_its_reflection_only_in_p03(self):
        self.assertEqual(moves.sheen(2411), 1); self.assertEqual(moves.sheen(1115), 0); self.assertEqual(moves.sheen(song.picture_of(51, 2)), 0)


class Doorway(unittest.TestCase):
    def test_it_opens_in_n01_and_the_streak_only_grows(self):
        self.assertEqual(moves.doorway(song.picture_of(37) - 1), 0); self.assertGreater(moves.doorway(1762), .05); self.assertGreater(moves.doorway(1775), moves.doorway(1762))
        w = [moves.doorway(n) for n in range(song.picture_of(37), song.picture_of(40, 2))]; self.assertGreaterEqual(min(np.diff(w)), 0); self.assertEqual(moves.doorway(song.picture_of(40, 2)), 0)


class Morning(unittest.TestCase):
    def test_the_light_changes_hard_at_bar_101_3_and_the_title_has_its_own_beat_of_bars(self):
        n = song.picture_of(101, 3); self.assertEqual((moves.morning(n - 1), moves.morning(n)), (False, True))
        a, b = song.picture_of(11, 4), song.picture_of(12, 4); self.assertEqual([moves.title(k) for k in (a - 1, a, b - 1, b)], [False, True, True, False])

    def test_two_pairs_of_bare_feet_go_from_the_wheel_into_the_house_each_print_paler(self):
        import rangoli
        a = moves.footsteps(); self.assertEqual(a, moves.footsteps())
        for who in (0, 1):
            own = [q for q in a if q[3] == who]; self.assertEqual([q[5] for q in own], sorted((q[5] for q in own), reverse=True)); self.assertGreater(own[0][5], own[-1][5] + .5)
            self.assertEqual({q[4] for q in own}, {True, False}); self.assertEqual(len(own) - len({q[5] for q in own}), 1)          # one hop: two feet at once
            self.assertLess(math.hypot(*own[0][:2]), .09); self.assertGreater(own[-1][1], .60)
        for x, y, *_ in a:
            for left, right, low, high in ((-.060, .060, .058, .147), (-.085, .090, -.127, -.058)): self.assertFalse(left < x < right and low < y < high, (x, y))          # never on the words
            for bx, by in ((-.118, .352), (.116, .356), (.338, .262)): self.assertGreater(math.hypot(x - bx, y - by), .082, (x, y))


if __name__ == '__main__': unittest.main()
