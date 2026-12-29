"""The two long paper tails of the star lantern on floor 'lantern': where their paper is at each beat. No Blender here.
A tail model (sculta/paper_tail.sculta) hangs from its knot down -z. Down to the soles it swings stiffly with the dance's sway(); below them the free end
follows a little later."""
import pathlib, sys
import numpy as np
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parent / 'dance')]
import floors, lantern

END = .37                                                   # knot to the tip of the free end, metres
LAG, MORE = .6, 1.5                                         # beats the tip comes late, and how much that shows


def knot(tail):
    x, y, z = floors.FLOORS['lantern'].middle; return np.array((x + lantern.TAILS[tail], y, z + lantern.LONG))


def turn(p, degrees):
    """around the y axis through the origin, + = what hangs below goes to our right. degrees: one, or one per point"""
    a = np.radians(degrees); c, s = np.cos(a), np.sin(a); x, y, z = p.T; return np.stack((c * x - s * z, y, s * x + c * z), axis=1)


def swung(rest, tail, beat):
    """rest (N, 3), from the knot -> the same points at this beat"""
    now = lantern.sway(tail, beat); hip = np.array((0, 0, -lantern.LONG)); free = np.clip((-rest[:, 2] - lantern.LONG) / (END - lantern.LONG), 0, 1)
    bent = turn(rest - hip, (lantern.sway(tail, beat - LAG) - now) * MORE * free) + hip
    return turn(bent, now)
