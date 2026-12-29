"""Where every grain of loose colour is on every picture of a dance. Fixed seeds: the same numbers every time.

    grains.py DANCE FIRST LAST [WHERE]      -> WHERE/PICTURE.npz, by default ../media/grains/DANCE/

Needs media/motion/DANCE_aboli.npz and DANCE_mogra.npz (dance/make.py). A file holds places (N, 3: metres from the floor's middle, z up),
colour (N: 1..6, see rangoli.COLOURS) and size (N: radius in metres). Grain i is the same grain on every later picture; new ones are only added.
Every run starts at the dance's first picture, so a picture doesn't depend on FIRST. No dust cloud: that is not made here."""
import ctypes, importlib, os, pathlib, subprocess, sys
FILM = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(FILM), str(FILM / 'dance')]
import numpy as np
from numpy.ctypeslib import ndpointer
import arm, floors, song

MEDIA = FILM.parent / 'media'
WOMEN = ('aboli', 'mogra')
DOWN = .0015                        # a sole lower than this touches the floor, metres on the doll
_c = None


def feet_of(names, P, home):
    """joints (F, J, 3: metres on a person, y up, from where she stands at home) -> (F, 2 feet, heel and toe, x y z) on the floor, metres on the doll"""
    at = {str(n): P[:, i] for i, n in enumerate(names)}; out = []
    for s in ('Left', 'Right'):
        ankle, ball, tip = at[s + 'Foot'], at[s + 'ToeBase'], at[s + 'Toe_End']; heel = ankle - .35 * (ball - ankle)
        out.append([(heel[:, 0], heel[:, 2], ankle[:, 1] - .08), (tip[:, 0], tip[:, 2], np.minimum(ball[:, 1] - .03, tip[:, 1]))])
    q = np.array(out).transpose(3, 0, 1, 2)          # F, foot, end, (x, z, height)
    return np.stack([q[..., 0] * arm.SMALL + home[0], -q[..., 1] * arm.SMALL + home[1], q[..., 2] * arm.SMALL], -1)


def load(dance):
    """-> the film picture of the first row, and (F, 4 feet, 2, 3): Aboli's two feet, then Mogra's"""
    floor = floors.of(importlib.import_module(dance)); made = [np.load(MEDIA / f'motion/{dance}_{w}.npz') for w in WOMEN]
    if int(made[0]['first']) != int(made[1]['first']): raise SystemExit(f'The two motions of {dance} start on different pictures. Run dance/make.py {dance} again.')
    n = min(len(m['P']) for m in made)
    return int(made[0]['first']), np.concatenate([feet_of(m['names'], m['P'][:n], floor.home[w]) for m, w in zip(made, WOMEN)], 1)


def clib():
    global _c
    if _c: return _c
    src, so = FILM / 'grains.c', MEDIA / 'grains/grains.so'
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        so.parent.mkdir(parents=True, exist_ok=True); part = so.with_suffix(f'.{os.getpid()}')
        subprocess.run(['gcc', '-O2', '-ffp-contract=off', '-shared', '-fPIC', '-o', str(part), str(src), '-lm'], check=True); part.replace(so)
    fp = ndpointer('f4', flags='C'); _c = ctypes.CDLL(str(so)); _c.grains_step.argtypes = [ctypes.c_int, fp, fp, fp, ctypes.c_int, fp, fp, ctypes.c_int, ctypes.c_float]; return _c


def burst(rng, foot, speed):
    """powder thrown out all round a foot that comes down this fast (metres a second) -> places, velocities, sizes"""
    n = int(250 + 500 * min(speed / .2, 1)); r = .00025 * np.exp(rng.normal(0, .24, n))
    on = foot[0] + rng.random((n, 1)) * (foot[1] - foot[0]); a = rng.uniform(0, 2 * np.pi, n); out = np.stack([np.cos(a), np.sin(a)], 1)
    x = np.c_[on[:, :2] + out * rng.uniform(.0035, .006, (n, 1)), r + rng.uniform(0, .0012, n)]
    hard = .5 + .5 * min(speed / .2, 1); v = np.c_[out * (hard * rng.uniform(.015, .11, n))[:, None], hard * rng.uniform(.01, .14, n) ** 1.0]
    return x, v, r


def simulate(first, feet):
    """-> picture, places, colour, size for every picture of this motion, one after another"""
    import rangoli
    L = clib(); x, v = np.empty((0, 3), 'f4'), np.empty((0, 3), 'f4'); r, c = np.empty(0, 'f4'), np.empty(0, 'u1')
    low = feet[..., 2].min(2); down = low < DOWN; f4 = lambda a: np.ascontiguousarray(a, 'f4')
    for k in range(len(feet)):
        if k:
            L.grains_step(len(r), x, v, r, feet.shape[1], f4(feet[k - 1]), f4(feet[k]), 8, 1 / song.FPS)
            new = [(x, v, r, c)]
            for i in np.nonzero(down[k] & ~down[k - 1])[0]:
                a, b, s = burst(np.random.default_rng((first, k, int(i))), feet[k, i], (low[k - 1, i] - low[k, i]) * song.FPS)
                new.append((a, b, s, np.full(len(s), rangoli.colour_at(*feet[k, i, :, :2].mean(0)), 'u1')))
            if len(new) > 1: x, v, r, c = (f4(np.concatenate(q)) if j < 3 else np.concatenate(q) for j, q in enumerate(zip(*new)))
        yield first + k, x.copy(), c.copy(), r.copy()


def write(first, feet, a, b, where):
    """save pictures a to b of the motion that starts at picture first"""
    if not first <= a <= b < first + len(feet): raise SystemExit(f'This dance goes from picture {first} to {first + len(feet) - 1}.')
    where = pathlib.Path(where); where.mkdir(parents=True, exist_ok=True)
    for picture, x, c, r in simulate(first, feet):
        if picture >= a: np.savez(where / f'{picture}.npz', places=x, colour=c, size=r)
        if picture == b: break
    return len(r)


if __name__ == '__main__':
    dance, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); where = (sys.argv[4:] or [MEDIA / 'grains' / dance])[0]
    print(f'{write(*load(dance), a, b, where)} grains on picture {b}, {b - a + 1} pictures in {where}')
