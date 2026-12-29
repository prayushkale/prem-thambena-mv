"""Hands that hold something stay on it in every picture, not only at the key poses. A choreography says what is held:
GRIPS = [(from beat, to beat, who, 'Left' or 'Right', target)]; target: the other palm, ('mogra', 'Left'), or a function(beat) -> (x, y, z), metres on the doll
from the floor's middle (x to our right, y away from us, z up). For two palms both arms go half the way. Wrist and elbow move, the hand keeps its turn.
grip.py MODULE   after wear.py and before swing.py: rewrites media/motion/MODULE_WHO.npz. The arms as wear.py left them are kept in `bare`, so twice is once.
UNWIND = True in a choreography: at the end her arms are unwound too, see wear.unwind()"""
import importlib, json, pathlib, sys
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parent / 'dance')]
import numpy as np
import arm, floors, body as bodies, pose
from wear import MEDIA, Worn, fit, smooth, turns, unwind

EASE = .5                                                   # beats in and out
SKIN = .012                                                 # from the middle of the palm to its skin, metres on a person
ARMS = [s + n for s in ('Left', 'Right') for n in ('Arm', 'ForeArm')]


def palm(w, side): return w.middle(side) + w.palm(side) * SKIN          # where the skin of the palm is, every picture


def weight(beat, a, z): return smooth((beat - a) / EASE + 1) * smooth((z - beat) / EASE + 1)


def hold(women, beat, grips, homes):
    """women: {who: Worn} after carry(), changed in place. beat (F,). homes: {who: (x, y)} on the doll, where her own places are counted from.
    -> [(from, to, who, side, metres short on a person)] for the grips that are out of reach"""
    F, S = len(beat), arm.SMALL; home = {who: np.array([x, 0, -y]) / S for who, (x, y) in homes.items()}
    was = {(who, s): (palm(w, s),) for who, w in women.items() for s in ('Left', 'Right')}; move, total, asked = {}, {}, []
    for n, (a, z, who, side, target) in enumerate(grips):
        k = weight(beat, a, z); on = np.nonzero(k)[0]
        if not len(on): continue
        p = was[who, side][0]
        if callable(target):
            goal = np.zeros((F, 3)); goal[on] = [(x / S, up / S, -y / S) for x, y, up in (target(float(q)) for q in beat[on])]; ends = [(who, side, goal - home[who])]
        else:
            other, its = target; q = was[other, its][0]; middle = (p + home[who] + q + home[other]) / 2          # the skin of both palms meets here
            ends = [(who, side, middle - home[who]), (other, its, middle - home[other])]
        for w_, s, goal in ends:
            key = w_, s; move[key] = move.get(key, 0) + k[:, None] * (goal - was[key][0]); total[key] = total.get(key, 0) + k; asked.append((n, w_, s, k >= 1))
    short = {}
    for (who, s), m in move.items():
        w = women[who]; on = np.nonzero(total[who, s])[0]; v = Worn(w.body, w.R[on], w.P[on], w.hands); shoulder, elbow, wrist = (s + x for x in ('Arm', 'ForeArm', 'Hand'))
        goal = v.at(wrist) + (m / np.maximum(total[who, s], 1)[:, None])[on]; full = (np.linalg.norm(v.off[v.i[elbow]]) + np.linalg.norm(v.off[v.i[wrist]])) * .9985; over = np.zeros(F); over[on] = np.linalg.norm(goal - v.at(shoulder), axis=1) - full
        v.limb(shoulder, elbow, wrist, goal); w.R[on], w.P[on] = v.R, v.P
        for n, w_, s_, held in asked:
            if (w_, s_) == (who, s) and held.any() and over[held].max() > .001: short[n, who, s] = float(over[held].max())
    return [(*grips[n][:2], who, s, d) for (n, who, s), d in sorted(short.items())]


def bare(d, b, hands):
    """-> Worn of a motion file with its arms as wear.py left them"""
    R = d['R'].copy(); P = d['P'].copy(); w = Worn(b, R, P, hands)
    if 'bare' in d: R[:, [w.i[n] for n in ARMS]] = d['bare']
    w.lay(); return w


def kept(d, w):
    """-> the motion file with these arms"""
    k = [w.i[n] for n in ARMS]; old = d['bare'] if 'bare' in d else d['R'][:, k].copy(); return dict(d, turns=turns(w.body, w.R), root=w.P[:, 0].copy(), R=w.R, P=w.P, bare=old)


def main(module, media=MEDIA):
    import song
    C = importlib.import_module(module)
    if not getattr(C, 'GRIPS', None): print(f'{module}: nothing is held'); return
    film = json.loads((pathlib.Path(__file__).resolve().parent / 'film.json').read_text()); files, women, was = {}, {}, {}
    for who in C.WHO:
        files[who] = media / f'motion/{module}_{who}.npz'; d = was[who] = dict(np.load(files[who])); path = MEDIA / film['women'][who]
        if str(d['body']) != pose.mark(path.read_bytes()): raise SystemExit(f"{files[who].name} was made for another body. Run wear.py again.")
        b = bodies.load(path); women[who] = bare(d, b, fit(b)[1])
    F = {len(d['R']) for d in was.values()}; first = {int(d['first']) for d in was.values()}
    if len(F) > 1 or len(first) > 1: raise SystemExit(f'the motion files of {module} do not cover the same pictures. Run wear.py again.')
    f = floors.of(C); start = first.pop(); beat = np.array([song.beat_at(start + k, C.BAR) for k in range(F.pop())])
    short = hold(women, beat, C.GRIPS, {who: f.home[who][:2] for who in women})
    moved = max(np.linalg.norm(w.P - was[who]['P'], axis=2).max() for who, w in women.items())
    for w in women.values() if getattr(C, 'UNWIND', False) else (): unwind(w)
    for who, w in women.items(): np.savez(files[who], **kept(was[who], w))
    for a, z, who, s, d in short: print(f'out of reach: {who} {s} hand, beats {a} to {z}, {d * 100:.1f} cm short, arm straight')
    print(f'{module}: {len(C.GRIPS)} grips, {len(short)} out of reach, arms moved at most {moved * 100:.1f} cm against the files before (human size)')


if __name__ == '__main__':
    main(sys.argv[1])
