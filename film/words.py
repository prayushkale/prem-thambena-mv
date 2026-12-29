"""When the sung words begin on which something happens in the picture. The names are ours, in English; the lyrics themselves stay out of the repo.
words.py   measures them on the voice alone and writes words.json: {name: [seconds, beat of the song, counted from 0]}
NEAR says about where a word was recognised; the measured moment is the strongest new sound within a fifth of a second of it."""
import json, pathlib, subprocess, sys
import numpy as np
FILM = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(FILM))
import song
VOICE, FILE = FILM.parent / 'media/timing/vocals.mp3', FILM / 'words.json'
RATE, STEP, REACH = 16000, 80, .20                          # samples a second, samples between two looks (5 ms), seconds
NEAR = dict(dhak_a=19.83, title=22.61, cold=31.40, lane=34.35, behind_glass=35.01, alone=37.52, every_day=39.37, you_go=40.09, never_look=41.65, back=42.29, in_my_heart=43.55, lamp=46.23, burns=46.59, how_tell=47.41, words=49.43, stuck=50.09, lips=50.61, beating=52.27, for_you=54.77, love_a=55.53, stop_a=56.31,
            diwali=79.69, night=81.15, fireworks=81.71, glance=84.97, steps=88.17, halted=89.85, moment=90.83, on_glass=91.77, appeared=92.81, breath=94.09, your_palm=96.77, there=97.31, my_palm=98.79, here=99.33, between=100.11, only_glass=101.05, heart=102.57,
            love_b=104.49, love_b2=106.33, hide_b=109.03, this_b=110.42, dhak_b=113.08, dhak_b2=113.59, dhak_b3=113.97, mind_b=114.50, love_b3=119.91,
            give=145.19, one_night=145.79, magic=146.31, let_down=149.89, wearing=150.53, flower=151.69, anklets=153.29, smile=154.75, this_smile=155.79, true=156.17, dance=157.07, town=159.47,
            love_c=161.09, love_c2=162.95, love_d=176.54, love_e=180.59, love_f=185.40, dhak_f=194.48, dhak_f2=194.85, love_g=200.82, last=208.91)


def newness(a):
    """how much new sound begins at every step: the growth of the voice's spectrum, in decibels, summed up"""
    n = 512; f = np.arange(0, len(a) - n, STEP); out = np.zeros(len(f)); w = np.hanning(n); gap = 4
    spec = np.concatenate([np.log10(np.abs(np.fft.rfft(a[f[i:i + 4000, None] + np.arange(n)] * w, axis=1)[:, 3:200]) + .02) for i in range(0, len(f), 4000)]); out[gap:] = np.maximum(spec[gap:] - spec[:-gap], 0).sum(1); return out, (f + n / 2 - gap * STEP / 2) / RATE


def measure(near=NEAR):
    a = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', str(VOICE), '-ac', '1', '-ar', str(RATE), '-f', 'f32le', '-'], capture_output=True, check=True).stdout, np.float32); new, t = newness(a); out = {}
    for name, at in near.items(): k = np.nonzero(abs(t - at) < REACH)[0]; s = float(t[k[new[k].argmax()]]); out[name] = [round(s, 3), round((s - song.START) / song.BEAT, 2)]
    return out


def beat(name, bar=1):
    """on which beat a word begins, counted from 0 at beat 1 of this bar"""
    return json.loads(FILE.read_text())[name][1] - 4 * (bar - 1)


if __name__ == '__main__':
    w = measure(); FILE.write_text('{\n' + ',\n'.join(f' "{k}": {json.dumps(v)}' for k, v in w.items()) + '\n}\n')
    for k, (s, b) in w.items(): print(f'{k:13s} {s:7.2f}  {int(b // 4) + 1}.{b % 4 + 1:.2f}  moved {s - NEAR[k]:+.2f}')
