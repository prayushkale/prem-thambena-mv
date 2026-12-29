"""The white flower, the garland and the water glass: pure numbers, checked against the dances' motion files."""
import importlib, pathlib, sys, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import numpy as np
import arm, floors, props, shots, song

READY = all(shots.motion(d, w).exists() for d in ('flower', 'lantern', 'fugdi', 'morning', 'push') for w in ('aboli', 'mogra')) and all((shots.MODELS / f'{m}.glb').exists() for m in ('aboli', 'turntable'))


def at_beat(beat): return song.picture_of(props.BAR['flower'], 1 + beat)


class Numbers(unittest.TestCase):
    def test_the_bars_and_floors_are_those_of_the_dances(self):
        for d, bar in props.BAR.items(): C = importlib.import_module(d); self.assertEqual((C.BAR, C.FLOOR), (bar, props.FLOOR_OF[d]), d)


@unittest.skipUnless(READY, 'the dances or the models are not on this computer')
class Flower(unittest.TestCase):
    def test_it_lies_then_she_has_it_then_it_is_in_the_bun(self):
        for beat, who in ((2, 'floor'), (8, 'hands'), (12, 'hands'), (20, 'bun'), (26, 'bun')): self.assertEqual(props.flower(at_beat(beat))[2], who, beat)
        self.assertLess(np.linalg.norm(props.flower(at_beat(2))[0] - props.REST[0]), 1e-9)

    def test_no_jump_when_it_changes_hands(self):
        """her hands and her head are faster than 3 mm a picture at times, and it goes with them. What it may not do: move 3 mm more than whoever has
        it, or be 3 mm off its new holder's way at the picture it is handed over"""
        first, at, turns, who = props.track('flower'); _, hand = props.hands(); _, bun, _, _ = props.bun('flower'); step = lambda v: np.linalg.norm(np.diff(v, axis=0), axis=1)
        self.assertLess((step(at) - np.maximum(step(hand), step(bun))).max(), .003)
        for i in np.nonzero(who[1:] != who[:-1])[0]:
            new = {'hands': hand, 'bun': bun}.get(who[i + 1], None)
            if new is not None: self.assertLess(np.linalg.norm((at[i + 1] - at[i]) - (new[i + 1] - new[i])), .003, (first + i, who[i + 1]))
        for i in np.nonzero(who == 'hands')[0]: self.assertLess(np.linalg.norm(at[i] - hand[i]), 1e-9)
        for i in np.nonzero(who == 'bun')[0]: self.assertLess(np.linalg.norm(at[i] - bun[i]), 1e-9)

    def test_it_stays_in_her_hair_to_the_end_and_is_not_there_before(self):
        seen = set()
        for s in shots.read(drafts=True):
            got = props.flower(s['first'] + 2)
            if s['dance'] in props.WEARS_IT and 'aboli' in s['cast']: self.assertEqual(got[2], 'bun', s['id']); seen.add(s['dance'])
            elif s['dance'] not in ('flower', *props.WEARS_IT) or not s['cast']: self.assertIsNone(got, s['id'])
        self.assertEqual(seen, set(props.WEARS_IT))

    def test_in_the_bun_it_goes_with_her_head_and_stays_near_it(self):
        for d in ('flower', *props.WEARS_IT):
            _, p, _, _ = props.bun(d); _, names, P, _ = props.motion(d, 'aboli'); head = props.base(d, 'aboli') + P[:, names.index('Head')] @ props.UP.T * arm.SMALL
            r = np.linalg.norm(p - head, axis=1); self.assertLess(r.max() - r.min(), .0005, d); self.assertLess(r.max(), .03, d)

    def test_it_never_sinks_into_the_floor(self):
        self.assertGreater(props.track('flower')[1][:, 2].min(), .005)


class Garland(unittest.TestCase):
    def test_the_heads_are_close_together_and_nothing_hangs_over_the_record_player(self):
        g = props.garland(); self.assertLess(np.linalg.norm(np.diff(g, axis=0), axis=1).max(), props.STEP * 1.05); self.assertTrue(((g[:, 2] > .15) | (g[:, 0] > .27)).all())

    @unittest.skipUnless(READY, 'the dances are not on this computer')
    def test_their_hands_are_on_it_while_they_slide_and_their_heads_are_below_it(self):
        g = props.garland(); f = floors.FLOORS['deck']
        for who in ('aboli', 'mogra'):
            first, names, P, _ = props.motion('push', who); base = np.array(f.middle) + [*f.home[who][:2], 0]
            for beat in (0, 1, 2):
                i = song.picture_of(27, 1 + beat) - first; q = base + P[i] @ props.UP.T * arm.SMALL; grip = q[[names.index(s + 'HandMiddle1') for s in ('Left', 'Right')]].mean(0)
                self.assertLess(np.linalg.norm(g - grip, axis=1).min(), .006, (who, beat)); self.assertGreater(np.linalg.norm(g - q[names.index('Head')], axis=1).min(), .008, (who, beat))


class Glass(unittest.TestCase):
    @unittest.skipUnless(READY, 'the models are not on this computer')
    def test_it_stands_clear_of_the_record_and_of_the_playing_arm(self):
        M = arm.meshes(shots.MODELS / 'turntable.glb'); g = np.array(props.GLASS_AT[:2]); r = .0372
        self.assertGreater(np.linalg.norm(g - arm.MIDDLE[:2]) - r, .1535)
        for turn in np.linspace(arm.TURN - 4, arm.TURN, 5):
            a = np.radians(turn); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            for k in arm.PARTS:
                if k in M: self.assertGreater(np.linalg.norm((M[k].reshape(-1, 3)[:, :2] - arm.PIVOT) @ R.T + arm.PIVOT - g, axis=1).min() - r, .012, k)


if __name__ == '__main__': unittest.main()
