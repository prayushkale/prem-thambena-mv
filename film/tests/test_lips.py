"""The song and the painted smile share one clock. No audio or bodies needed here."""
import json, pathlib, sys, unittest
import numpy as np
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(FILM), str(FILM / 'face')]
import express, lips, shots, song, words

TIMES = json.loads(words.FILE.read_text())
SMILE = round(song.FPS * TIMES['smile'][0])


class Lips(unittest.TestCase):
    def test_the_last_held_pose_and_the_first_breath_share_the_word(self):
        f = shots.film(); self.assertEqual(f['alive'], 'smile'); self.assertEqual(SMILE, 3716)
        h = shots.held(shots.read(), SMILE - 4, 9, f['poses'])
        np.testing.assert_array_equal(h, [0, 0, 2, 2, 4, 5, 6, 7, 8])
        self.assertIsNone(shots.held(shots.read(), SMILE, 30, f['poses']))
        mouth = lips.track(0, song.PICTURES - 1); self.assertEqual(set(mouth), set(express.SUNG))
        for v in mouth.values():
            self.assertEqual(len(v), song.PICTURES)
            np.testing.assert_array_equal(v[:SMILE], 0)
        self.assertGreater(sum(mouth.values())[SMILE], 0)

    def test_every_measured_word_and_syllable_opens_within_two_pictures(self):
        onsets = {round(s * song.FPS) for s, _ in TIMES.values() if TIMES['smile'][0] <= s < 203}
        onsets.update(round(t * song.FPS) for t in (155.29, 157.26, 158.06, 159.30, 161.62, 163.63, 164.90, 166.91, 170.22, 170.60, 171.13, 173.03, 177.03, 181.09, 185.88, 195.40, 197.27, 201.30))
        t = lips.track(0, song.PICTURES - 1); opened = t['aa'] + t['oh'] + .36 * t['ee']
        for n in onsets: self.assertGreater(opened[n:n + 3].max(), .045, n)
        for start, end, consonant, vowel in lips.cues():
            shape = max(express.mouth(vowel), key=express.mouth(vowel).get)
            self.assertGreater(t[shape][start:min(start + 3, end)].max(), .06, (start, vowel))

    def test_quiet_gaps_and_the_last_echo_stay_silent(self):
        t = lips.track(0, song.PICTURES - 1)
        for a, b in ((156.91, 157.0), (159, 159.20), (169.1, 170.1), (175.4, 176.4), (178.8, 180.4), (187, 194.35), (195.12, 195.29), (199.7, 200.7), (203, 210.3)):
            for v in t.values(): np.testing.assert_array_equal(v[round(a * song.FPS):round(b * song.FPS)], 0)

    def test_a_held_vowel_a_closure_and_no_single_picture_pops(self):
        t = lips.track(0, song.PICTURES - 1)
        self.assertGreater(t['oh'][3731], .16)
        self.assertGreater(t['aa'][4271:4278].min(), .21)
        for n in ('love_c', 'love_c2', 'love_d', 'love_e', 'love_g'):
            i = round(TIMES[n][0] * song.FPS)
            self.assertLess(sum(t.values())[i], .08, n)
            self.assertGreater(t['ee'][i + 2], .07, n)
        self.assertLessEqual(sum(t.values()).max(), .5)
        for v in t.values():
            self.assertGreaterEqual(v.min(), 0)
            self.assertLess(abs(np.diff(v)).max(), .2)

    def test_one_picture_or_one_cut_is_identical_to_the_whole_track(self):
        t = lips.track(0, song.PICTURES - 1)
        for first, last in ((3716, 3716), (3721, 3769), (3909, 3939), (4231, 4885), (4507, 4508)):
            for k, v in lips.track(first, last).items(): np.testing.assert_array_equal(v, t[k][first:last + 1])

    def test_the_film_depends_on_the_measured_times(self):
        shots_by_id = {s['id']: s for s in shots.read()}
        for shot in ('f06', 'l03', 'g13'):
            self.assertLessEqual({'lips.py', 'words.json'}, {f.name for f in shots.inputs(shots_by_id[shot], shots.film())})
