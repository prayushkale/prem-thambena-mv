"""On the paper tails her arms are up all through the dance. The user saw the two bodies "morph": shoulders turned half round, where the film's skin flips over (wear.unwind), and knees thrown up to the shoulder between two poses (clean.direct).
LANTERN=FOLDER looks at another folder's lantern_WHO.npz and clean_WHO.npz instead of the ones in use, for instance ../../media/dance/old_lantern, which has to fail."""
import os, pathlib, sys, tempfile, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'dance'), str(FILM / 'tests')]
import numpy as np
from types import SimpleNamespace
from scipy.spatial.transform import Rotation
import body, clean, lantern, made_up, shots, song, wear
from pose import I
OTHER = os.environ.get('LANTERN'); WHO = ('aboli', 'mogra')
def worn(who): return pathlib.Path(OTHER) / f'lantern_{who}.npz' if OTHER else shots.motion('lantern', who)
def made(who): return pathlib.Path(OTHER) / f'clean_{who}.npz' if OTHER else shots.MEDIA / f'dance/lantern_{who}.npz'
READY = all(p.exists() for w in WHO for p in (worn(w), made(w), shots.MODELS / f'{w}.glb'))


@unittest.skipUnless(READY, 'the two women or their dance on the paper tails is not on this computer')
class NothingFlips(unittest.TestCase):
    def test_no_arm_stays_near_half_a_turn_against_what_it_grows_from(self):
        for who in WHO:
            b = body.load(shots.MODELS / f'{who}.glb'); R = np.load(worn(who))['R']
            for s, _ in wear.SIDES:
                for one, other in (('Spine1', s + 'Arm'), ('Spine2', s + 'Arm'), (s + 'Shoulder', s + 'Arm'), (s + 'Arm', s + 'ForeArm')):
                    with self.subTest(who=who, one=one, other=other): self.assertLessEqual(int((wear.apart(b, R, one, other) > 165).sum()), 6)          # of 503 pictures; it was up to 306

    def test_her_hand_goes_round_her_face_on_the_way_back_to_the_paper(self):
        d = np.load(worn('aboli')); n = [str(x) for x in d['names']]; P = d['P']; at = lambda x: P[:, n.index(x)]; up = wear.norm(at('Head') - at('Neck')); face = at('Head') + up * .09; beat = np.array([song.beat_at(int(d['first']) + k, lantern.BAR) for k in range(len(P))])
        for a, z in ((13.4, 15.3), (33.5, 35)):
            m = (beat > a) & (beat < z)
            for one, other in (('ForeArm', 'Hand'), ('Hand', 'HandMiddle4')):
                for u in np.linspace(0, 1, 9): q = (at('Right' + one) * (1 - u) + at('Right' + other) * u - face)[m]; self.assertFalse(((np.linalg.norm(q[:, :2], axis=1) < .09) & (q[:, 2] > .03)).any(), (a, z, one))

    def test_her_hand_goes_up_to_the_paper_one_way(self):
        d = np.load(worn('aboli')); n = [str(x) for x in d['names']]; P = d['P']; beat = np.array([song.beat_at(int(d['first']) + k, lantern.BAR) for k in range(len(P))]); m = (beat > 13.3) & (beat < 14.75)
        high = (P[:, n.index('RightHand')] - P[:, n.index('RightArm')])[m, 1]; self.assertLess((np.maximum.accumulate(high) - high).max(), .05)          # over her shoulder, metres on a person; she once dipped 25 cm on the way

    def test_no_thigh_gets_near_half_a_turn(self):
        for who in WHO:
            b = body.load(shots.MODELS / f'{who}.glb'); R = np.load(worn(who))['R']
            for s, _ in wear.SIDES:
                for one in ('Hips', 'Spine'):
                    with self.subTest(who=who, one=one, side=s): self.assertLess(wear.apart(b, R, one, s + 'UpLeg').max(), 160)

    def test_no_knee_goes_much_higher_between_two_poses_than_in_both(self):
        for who in WHO:
            d = np.load(made(who)); R, P = clean.fk(d['local30'], d['root']); at = [lantern.frame_of(b) for b, _ in lantern.WHO[who]]
            for s, _ in wear.SIDES:
                high = np.einsum('fba,fb->fa', R[:, 0], P[:, I[s + 'Shin']] - P[:, 0])[:, 1]; worst = max(high[a:z + 1].max() - max(high[a], high[z]) for a, z in zip(at, at[1:]))
                with self.subTest(who=who, side=s): self.assertLess(worst, .09)          # metres on a person; it was up to .51


class Unwind(unittest.TestCase):
    def test_a_wound_up_arm_is_rolled_back_and_no_joint_moves(self):
        with tempfile.TemporaryDirectory() as d: f = pathlib.Path(d) / 'her.glb'; b = body.load(made_up.glb(f, made_up.body()))
        F = 30; w = wear.Worn(b, np.repeat(b.rest_R[None], F, 0), np.repeat(b.rest_P[None], F, 0), wear.fit(b)[1])
        for s, g in wear.SIDES: w.limb(s + 'Arm', s + 'ForeArm', s + 'Hand', w.at(s + 'Arm') + [g * .30, .20, .12])
        for s, g in wear.SIDES:
            k, e = w.i[s + 'Arm'], w.i[s + 'ForeArm']; u = wear.norm(w.P[:, e] - w.P[:, k]); w.R[:, k] = Rotation.from_rotvec(u * 2.6 * g).as_matrix() @ w.R[:, k]
        was = w.P.copy(), w.R.copy(); wide = max(wear.apart(b, w.R, 'Spine1', s + 'Arm').max() for s, _ in wear.SIDES); wear.unwind(w); again = w.P.copy(); w.lay(); self.assertGreater(wide, 160)
        for s, _ in wear.SIDES: self.assertLess(wear.apart(b, w.R, 'Spine1', s + 'Arm').max(), 150); self.assertLess(wear.apart(b, w.R, s + 'Arm', s + 'ForeArm').max(), 150)
        np.testing.assert_array_equal(again, was[0]); still = [k for k, n in enumerate(b.names) if n not in ('LeftArm', 'RightArm', 'LeftForeArm', 'RightForeArm')]; np.testing.assert_array_equal(w.R[:, still], was[1][:, still])
        for s, _ in wear.SIDES: np.testing.assert_allclose(w.at(s + 'ForeArm'), was[0][:, w.i[s + 'ForeArm']], atol=1e-9); np.testing.assert_allclose(w.at(s + 'Hand'), was[0][:, w.i[s + 'Hand']], atol=1e-9)


class Direct(unittest.TestCase):
    def test_only_the_named_leg_changes_and_only_between_the_two_poses(self):
        C = SimpleNamespace(**{k: getattr(lantern, k) for k in ('WHO', 'frame_of')}, DIRECT=dict(aboli=[(2, 3, 'Left')])); n = lantern.frame_of(5); L = Rotation.from_rotvec(np.random.default_rng(1).normal(0, .3, (n * 30, 3))).as_matrix().reshape(n, 30, 3, 3); out = clean.direct(C, 'aboli', L); a, z = lantern.frame_of(2), lantern.frame_of(3); changed = np.argwhere(abs(out - L).max((2, 3)) > 1e-9)
        self.assertEqual(set(changed[:, 1]), set(clean.LEGS['Left'])); self.assertGreater(changed[:, 0].min(), a); self.assertLess(changed[:, 0].max(), z)


if __name__ == '__main__': unittest.main()
