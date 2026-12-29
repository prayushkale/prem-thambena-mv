import pathlib, sys, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import numpy as np
import chorus1, chorus1_b
from clean import soles
from pose import I, solve


BOTH = (chorus1, chorus1_b)


class Chorus1(unittest.TestCase):
    def test_the_needle_passes_aboli_on_beat_1_and_mogra_on_beat_3(self):
        for C in BOTH: self.assertEqual(C.PASSES, dict(aboli=(0, 4, 8, 12, 16, 20, 24), mogra=(2, 6, 10, 14, 18, 22, 26)))

    def test_both_feet_are_up_at_every_pass(self):
        for C, who in ((C, w) for C in BOTH for w in C.WHO):
            keys = dict(C.WHO[who])
            for beat in C.PASSES[who]:
                R, P = solve(keys[beat]); self.assertGreater(soles(R[None], P[None])[..., 1].min(), .22, f'{C.NAME} {who} beat {beat}')

    def test_in_the_see_saw_one_is_low_while_the_other_is_up(self):
        C = chorus1
        for who, other in (('aboli', 'mogra'), ('mogra', 'aboli')):
            keys = dict(C.WHO[other])
            for beat in C.PASSES[who]:
                if beat in keys: self.assertLess(keys[beat].hips[1], -.07 if beat == 14 else -.2, f'{other} beat {beat}')

    def test_as_puppets_both_do_the_same_on_every_odd_beat(self):
        a, m = (dict(chorus1_b.WHO[w]) for w in ('aboli', 'mogra'))
        self.assertEqual(len(chorus1_b.SAME), 16)
        for beat in chorus1_b.SAME: self.assertEqual(a[beat], m[beat], beat)

    def test_the_hands_say_what_is_being_sung(self):
        C = chorus1_b; S = C.SUNG; hands = lambda p: (p.lh.at, p.rh.at); is_ = lambda p, q: hands(p) == (q['lh'].at, q['rh'].at)
        for w in C.WHO:
            keys = C.WHO[w]; first = lambda q, after: min(b for b, p in keys if is_(p, q) and b > after)
            for word, q, after in (('hide', C.SHUT, 0), ('hidden', C.OPEN, 0), ('heart', C.HEART, 13), ('listen', C.EARS, 0), ('without', C.you('r'), 0), ('bear', C.SWOON, 0), ('love', C.HEART, 20), ('stop2', C.STOP, 20)):
                late = first(q, after) - S[word]; self.assertGreater(late, -.6, (w, word)); self.assertLess(late, 1.7, (w, word))          # a sign may come a little before its word and lies on a beat while it is still being sung
            out = [b for b, p in keys if is_(p, C.POP) or p is C.HEART_UP]
            for d in S['dhak']: self.assertLess(min(abs(b - d) for b in out), .25, (w, d))
            back = [b for b, p in keys if is_(p, C.HEART)]
            for a, z in zip(S['dhak'], S['dhak'][1:]): self.assertTrue(any(a < b < z for b in back), (w, a))          # back on the heart between two beats

    def test_keys_leave_room_to_move(self):
        for C, who in ((C, w) for C in BOTH for w in C.WHO):
            self.assertGreaterEqual(np.diff([b for b, _ in C.WHO[who]]).min(), .25, f'{C.NAME} {who}')

    def test_every_hand_reaches_its_place(self):
        for C, who in ((C, w) for C in BOTH for w in C.WHO):
            for beat, p in C.WHO[who]:
                R, P = solve(p); mid = P[I['Chest']] + R[I['Chest']] @ [0, .20, .02]
                for side, h in (('Left', p.lh), ('Right', p.rh)):
                    miss = np.linalg.norm(P[I[side + 'Hand']] - mid - R[I['Chest']] @ np.array(h.at)); self.assertLess(miss, .05, f'{C.NAME} {who} beat {beat} {side}')


if __name__ == '__main__':
    unittest.main()
