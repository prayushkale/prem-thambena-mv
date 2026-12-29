"""The sung part after the smile, in Preston-Blair / Rhubarb-style mouth viseme letters (A-H, X).
Named starts come from words.json. Between them the numbers are seconds at
attacks on the isolated voice (words.newness), chosen by hand. Only timings
and mouth shapes are needed at render time. The last echo belongs to the
soundtrack alone: they are dolls again by then.
"""
import json, pathlib, sys
import numpy as np
FILM = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(FILM), str(FILM / 'face')]
import express, song, words

# End, consonant/vowel pairs, starts. The gaps are the measured quiet
# stretches in the part 2 plan. No lyrics or audio in the film.
TITLE = 'AC BD AC BD'
PHRASES = (
    (156.83, 'BC BF BC BC BC', ('smile', 155.29, 'this_smile', 'true', 156.48)),
    (158.88, 'BD BE AC BB XF BC BC', ('dance', 157.26, 157.52, 157.71, 158.06, 158.32, 158.49)),
    (160.65, 'BD GC BD BD', (159.30, 'town', 159.91, 160.13)),
    (164.53, TITLE + ' AC ' + TITLE, ('love_c', 161.62, 161.90, 162.18, 'love_c2', 163.14, 163.63, 163.93, 164.21)),
    (166.46, 'BB AB HD XF AB', (164.90, 165.19, 165.57, 165.82, 166.19)),
    (169.00, 'BC BD BB HC AC BD', (166.91, 167.19, 167.49, 167.86, 168.21, 168.60)),
    (170.90, 'BC BC', (170.22, 170.60)),
    (175.29, 'AC XD XB BC BD AF BD GB BD BC AC BD', (171.13, 171.51, 171.64, 172.00, 172.26, 173.03, 173.21, 173.65, 173.91, 174.07, 174.27, 174.54)),
    (178.66, TITLE, ('love_d', 177.03, 177.32, 177.74)),
    (182.61, TITLE, ('love_e', 181.09, 181.41, 181.74)),
    (186.84, TITLE, ('love_f', 185.88, 186.17, 186.46)),
    (194.63, 'BC', ('dhak_f',)),
    (195.03, 'BC', ('dhak_f2',)),
    (197.02, 'BD HD XB BC BD', (195.40, 195.76, 195.90, 196.27, 196.53)),
    (199.56, 'BF BD GC BD BF AC BD', (197.27, 197.46, 197.90, 198.04, 198.18, 198.54, 198.83)),
    (202.88, TITLE, ('love_g', 201.30, 201.72, 202.05)),
)


def cues():
    """(first picture, end exclusive, consonant, vowel). Use seconds: rounded beats can lose a picture."""
    times = json.loads(words.FILE.read_text())
    for end, pairs, starts in PHRASES:
        at = [round(song.FPS * (times[t][0] if isinstance(t, str) else t)) for t in (*starts, end)]
        for first, stop, (c, v) in zip(at[:-1], at[1:], pairs.split(), strict=True):
            yield first, stop, c, v


def sing(first, last, score, mood, strength):
    """Blend the sung mouth into the smile or laugh. Two extra pictures each side
    keep the easing identical whether one picture or a whole dance is filmed."""
    score = list(score); starts = {s for s, _, _, _ in score}
    n = np.arange(first - 2, last + 3)
    mouth = {k: np.zeros(len(n)) for k in express.SUNG}
    singing, closure = np.zeros(len(n)), np.ones(len(n))
    for start, stop, consonant, vowel in score:
        if stop < n[0] or start - 1 > n[-1]: continue
        on = (start <= n) & (n < stop)
        singing[on] = 1
        for letter, at in ((consonant, n == start), (vowel, on & (n > start))):
            for k, value in express.mouth(letter).items(): mouth[k][at] = .38 * strength * value
        # The lips meet for m, b and p. Prepare the closure one picture early.
        if consonant == 'A':
            shut = (n == start - 1) | (n == start)
            closure[n == start - 1], closure[n == start] = .8, .6
            for v in mouth.values(): v[shut] = 0
        if stop not in starts:              # release the held vowel as the phrase ends
            for v in mouth.values(): v[n == stop - 1] *= .2
    smooth = lambda v: np.convolve(v, [1, 4, 6, 4, 1], 'valid') / 16
    weight = smooth(singing)
    active = singing[2:-2]
    return {k: closure[2:-2] * (active * smooth(v) + (1 - weight) * mood.get(k, 0.)) for k, v in mouth.items()}


def track(first, last, mood=None, strength=1.):
    """aa, oh and ee from first through last, inclusive."""
    return sing(first, last, cues(), mood or {}, strength)
