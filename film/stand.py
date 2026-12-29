"""A quiet standing pose for each woman, breathing and swaying a little, for judging her from all sides. It comes back to where it began.
stand.py WHO BODY [PICTURES] -> media/motion/stand_WHO.npz, with plait, saree end and all"""
import pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / 'dance')]
import body as bodies, swing
from chorus1 import both, chest, flick, hip
from pose import Foot, Hand, Pose, solve
from wear import MEDIA, holds, turns, wear
QUIET = dict(lh=Hand((.235, -.40, .06), (-1, 0, .1), (.05, -1, .12), (.5, 0, -1)))
POSES = dict(aboli=Pose(hips=(-.045, -.045, 0), tilt=(1, 5), chest=(-1, -8, 0), head=(5, 9, 10), lf=Foot((.13, 0, .07), 24, 0, (.30, 0, 1)), rf=Foot((-.09, 0, -.02), 14), **both(QUIET, chest('r'))),
             mogra=Pose(hips=(.075, -.060, 0), tilt=(1, -9), chest=(-3, 14, 0), head=(-2, -9, -6), rf=Foot((-.17, 0, .11), 28, 0, (-.40, 0, 1)), lf=Foot((.10, 0, -.02), 16), **both(hip('l'), flick('r'))))


def main(who, path, pictures=192):
    n = int(pictures); b = bodies.load(path); p = POSES[who]; poses = [(lambda s, c: p.but(hips=(p.hips[0] + .006 * s, p.hips[1] + .002 * c, p.hips[2]), chest=(p.chest[0] - 1.0 * c, p.chest[1] - .8 * s, p.chest[2]), head=(p.head[0] + 1.2 * c, p.head[1] + 1.5 * s, p.head[2])))(np.sin(4 * np.pi * f / n), np.cos(4 * np.pi * f / n)) for f in range(n)]; R, P = (np.array(v) for v in zip(*map(solve, poses)))
    keys = [(f, q) for f, q in enumerate(poses)]; w = wear(b, R, P, holds(keys), {s: [(0, getattr(p, h).fingers), (n, getattr(p, h).fingers)] for s, h in (('Left', 'lh'), ('Right', 'rh'))}); f = MEDIA / f'motion/stand_{who}.npz'; np.savez(f, names=np.array(b.names), turns=turns(b, w.R), root=w.P[:, 0], R=w.R, P=w.P, first=1); swing.add_to(f, b); print('wrote', f.name, n)


if __name__ == '__main__': main(*sys.argv[1:])
