"""The dance as it is filmed, on the two real women: her skin, not only her joints. Skipped where their bodies are missing."""
import functools, importlib, pathlib, sys, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import numpy as np
import arm, body, floors, grip, shots, song, wear
WHO = ('aboli', 'mogra'); DANCES = sorted({s['dance'] for s in shots.read()}); MM = arm.SMALL * 1000          # from her size as a person to millimetres on the record
OWN_ARM = ('needle', 'push')          # there the arm goes its own way (moves.needle): test_dances and test_moves look after it
READY = all((shots.MODELS / f'{w}.glb').exists() and shots.motion(d, w).exists() for w in WHO for d in DANCES) and (shots.MODELS / 'turntable.glb').exists()


@unittest.skipUnless(READY, 'the two women, their dance or the record player is not on this computer')
class Real(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.all = {}; load = body.load; body.load = functools.lru_cache(maxsize=None)(load)          # each body is read once
        try:
            for d in DANCES:
                for w in WHO: m = np.load(shots.motion(d, w)); a = int(m['first']); cls.all[d, w] = (a, *wear.main(d, w, shots.MODELS / f'{w}.glb', a, a + len(m['P']) - 1))
        finally: body.load = load
        for d in DANCES:                                    # then the arms take hold, as dance/make.py has grip.py do after wear.py
            C = importlib.import_module(d)
            if getattr(C, 'GRIPS', None): grip.hold({w: cls.all[d, w][3] for w in WHO}, cls.all[d, WHO[0]][5], C.GRIPS, {w: floors.of(C).home[w][:2] for w in WHO})

    def test_the_saved_dance_is_the_one_these_scripts_make(self):
        for (dance, who), (first, C, b, w, P, beat, M) in self.all.items():
            with self.subTest(dance=dance, who=who): np.testing.assert_allclose(np.load(shots.motion(dance, who))['P'], w.P, atol=1e-4)

    def test_the_skin_of_her_legs_stays_clear_of_the_arm(self):
        for (dance, who), (first, C, b, w, P, beat, M) in self.all.items():
            if M is None or dance in OWN_ARM: continue          # no arm on her floor, or see OWN_ARM
            with self.subTest(dance=dance, who=who):
                legs = np.nonzero(wear.share(b, [s + n for s in ('Left', 'Right') for n in ('UpLeg', 'Leg', 'Foot', 'ToeBase')]) > .5)[0]; legs = body.thin(b, legs, 9000); seen = 0
                for f in range(len(beat)): g = arm.gap(body.skin(b, w.R[f:f + 1], w.P[f:f + 1], legs).astype(float), beat[f:f + 1], who, M, facing=0).min(); seen += g < arm.FREE - 1; self.assertGreater(g * MM, 5, (who, round(beat[f], 2)))
                if dance == 'chorus1_b': self.assertGreater(seen, 20, who)               # the arm did pass under her, seven times

    def test_a_palm_that_should_touch_does(self):
        for (dance, who), (first, C, b, w, P, beat, M) in self.all.items():
            with self.subTest(dance=dance, who=who):
                keys = [(song.picture_of(C.BAR, 1 + q) - first, p) for q, p in C.WHO[who]]; held = wear.holds([k for k in keys if 0 <= k[0] < len(w.R)]); bad = []
                if dance == 'chorus1_b': self.assertGreater(len(held), 5)
                for side, on, lift, times in held:
                    d, f = max((((wear.distance(b, w, f, side, on) - lift) * MM, f) for f in range(times[0], times[-1] + 1)), key=lambda x: max(x[0] - 2, -1.2 - x[0]))          # the worst picture of this hold
                    if not -1.2 < d < 2: bad.append((side, on, 'beat', round(float(beat[f]), 2), 'mm', round(d, 2)))          # cloth, cheek and hair give way a little
                self.assertFalse(bad)

if __name__ == '__main__': unittest.main()
