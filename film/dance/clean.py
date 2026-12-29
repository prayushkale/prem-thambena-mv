"""Cleans what the dance tool filled in: picks the best try, joins the pieces, hits every key pose, pins planted feet, keeps the feet over the needle.
clean.py MODULE   reads media/dance/raw/MODULE_WHO_PIECE_TRY.npz, writes media/dance/MODULE_WHO.npz (30 pictures a second, 30 joints)"""
import glob, importlib, pathlib, sys
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
import arm, floors, song
from pose import I, NAMES, OFF, PARENT, local, solve, steps, two_bones, unit
MEDIA = pathlib.Path(__file__).resolve().parents[2] / 'media'
SIDES = ('Left', 'Right')


def log(R): return Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(*R.shape[:-2], 3)
def exp(v): return Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(*v.shape[:-1], 3, 3)
def T(R): return np.swapaxes(R, -1, -2)
def between(A, B, w): return A @ exp(log(T(A) @ B) * w[:, None, None])


def fk(L, root):
    """local turns (F, 30, 3, 3) and the hips' place -> global turns and places"""
    R = np.zeros_like(L); P = np.zeros((len(L), 30, 3))
    for j, p in enumerate(PARENT):
        if p < 0: R[:, j] = L[:, j]; P[:, j] = root
        else: R[:, j] = R[:, p] @ L[:, j]; P[:, j] = P[:, p] + R[:, p] @ OFF[j]
    return R, P


def back(R): return np.stack([R[:, i] if p < 0 else T(R[:, p]) @ R[:, i] for i, p in enumerate(PARENT)], 1)


def soles(R, P):
    """toe tip, ball and heel of both feet: (F, 2, 3, xyz)"""
    out = []
    for s in SIDES:
        t, a = I[s + 'ToeBase'], I[s + 'Foot']; out.append(np.stack([P[:, t] + R[:, t] @ [0, -.022, .075], P[:, t] + R[:, a] @ [0, -.024, 0], P[:, a] + R[:, a] @ [0, -.075, -.055]], 1))
    return np.stack(out, 1)


def feet(R, P):
    """nine points under each foot: (F, 2, 9, xyz)"""
    s = soles(R, P); out = []
    for q, n in enumerate(SIDES): side = (R[:, I[n + 'Foot']] @ np.array([.045, 0, 0]))[:, None]; out.append(np.concatenate([s[:, q], s[:, q] + side, s[:, q] - side], 1))
    return np.stack(out, 1)


def join(parts, starts, n):
    """overlapping pieces, faded into each other inside the overlap"""
    L, root = (a.copy() for a in parts[0]); end = len(L) + starts[0]
    for (l, r), s in zip(parts[1:], starts[1:]):
        k = end - s; w = np.clip((np.arange(k) - k * .25) / (k * .5), 0, 1); w = w * w * (3 - 2 * w)
        L = np.concatenate([L[:s], between(L[s:end], l[:k], w), l[k:]]); root = np.concatenate([root[:s], root[s:end] * (1 - w[:, None]) + r[:k] * w[:, None], r[k:]]); end = s + len(l)
    return L[:n], root[:n]


def shortest(v):
    """turns (K, J, 3) one after the other: each written the way that lies nearest to the one before, so that nothing goes the long way round"""
    v = v.copy()
    for k in range(1, len(v)):
        n = np.linalg.norm(v[k], axis=-1, keepdims=True); other = v[k] * (1 - 2 * np.pi / np.maximum(n, 1e-9)); nearer = np.linalg.norm(other - v[k - 1], axis=-1, keepdims=True) < np.linalg.norm(v[k] - v[k - 1], axis=-1, keepdims=True)
        v[k] = np.where(nearer & (n > 1e-6), other, v[k])
    return v


def hit(L, root, frames, KL, Kr):
    """carries the small error at every key pose away, smoothly"""
    c = np.clip(np.arange(len(L)), frames[0], frames[-1])
    return exp(PchipInterpolator(frames, shortest(log(KL @ T(L[frames]))), axis=0)(c)) @ L, root + PchipInterpolator(frames, Kr - root[frames], axis=0)(c)


ABOVE = [i for i, n in enumerate(NAMES) if i and not any(k in n for k in ('Leg', 'Shin', 'Foot', 'Toe'))]      # everything above the hips


def snap(L, frames, strength):
    """chest, head and arms wait at every key pose and hurry to the next one, like a puppet. The hips and legs keep their own time, so hops still fall"""
    f = np.arange(len(L), dtype=float); i = np.clip(np.searchsorted(frames, f, 'right') - 1, 0, len(frames) - 2); a, b = np.asarray(frames)[i], np.asarray(frames)[i + 1]; u = np.clip((f - a) / (b - a), 0, 1)
    at = np.where((f < frames[0]) | (f > frames[-1]), f, a + (b - a) * (.5 + .5 * np.tanh(strength * (2 * u - 1)) / np.tanh(strength))); lo = np.minimum(at.astype(int), len(L) - 2); out = L.copy()
    out[:, ABOVE] = between(L[lo][:, ABOVE], L[lo + 1][:, ABOVE], at - lo); return out


def groove(L, root, beat, down, chest, head):
    """a small bounce on every beat, so that nobody freezes while a pose is held: hips sink, knees give way, feet stay where they are"""
    g = (.5 + .5 * np.cos(2 * np.pi * beat)) ** 2; L, root = L.copy(), root.copy(); a = np.radians(np.stack([g * 0, g * 0, g * 0], 1))
    for name, deg in (('Chest', chest), ('Head', head)): v = a.copy(); v[:, 0] = np.radians(deg) * g; L[:, NAMES.index(name)] = L[:, NAMES.index(name)] @ exp(v)
    root[:, 1] -= down * g; return lift(L, root, np.repeat((down * g)[:, None], 2, 1)), root


QUICK = ((-.80, -.80), (-.40, -.55), (-.30, -.43), (0, 0), (.30, .42), (.44, .68), (.95, .95))          # beats around a pass: when it happens now, when the dance tool had it


def quicken(L, root, beat, passes):
    """the dance tool jumps like a person of 1.73 m, half a second in the air. She is 15 cm tall: small things fall faster, and a hop in a person's time looks as if
    she floats. So she waits longer, flies up and falls down in two thirds of the time, as high as before, and lands with more force. Chest, head and arms keep their own time: they are on the music"""
    at = np.asarray(beat, float).copy(); now, then = np.array(QUICK).T; way = PchipInterpolator(now, then)
    for q in passes: m = (beat > q + now[0]) & (beat < q + now[-1]); at[m] = q + way(beat[m] - q)
    f = np.clip(np.interp(at, beat, np.arange(len(beat))), 0, len(beat) - 1); lo = np.minimum(f.astype(int), len(L) - 2); u = f - lo; out = between(L[lo], L[lo + 1], u); out[:, ABOVE] = L[:, ABOVE]; return out, root[lo] * (1 - u[:, None]) + root[lo + 1] * u[:, None]


GIVES = dict(Chest=(2.7, .5, .85, 9), Head=(2.2, .45, .70, 11), Arm=(2.4, .45, 1.2, 15))          # swings a second, how fast it dies away, how much it feels (degrees per m/s2), at most (degrees)


def give(L, root, fps, sub=8):
    """nobody is one stiff piece: when her hips are stopped, chest, head and arms go on downwards a little and come back; when she flies up they stay behind. Worked out from the way her hips move"""
    a = np.gradient(np.gradient(gaussian_filter1d(root[:, 1], .8), 1 / fps), 1 / fps); out = L.copy(); dt = 1 / fps / sub
    for name, (hz, dies, feels, most) in GIVES.items():
        w = 2 * np.pi * hz; x = v = 0.; d = np.zeros(len(L))
        for f in range(len(L)):
            for s in range(sub): push = a[f - 1] + (a[f] - a[f - 1]) * (s + 1) / sub if f else a[0]; v += (-w * w * x - 2 * dies * w * v + feels * 60 * push) * dt; x += v * dt
            d[f] = most * np.tanh(x / most)
        r = np.radians(d); zero = 0 * r
        if name != 'Arm': out[:, I[name]] = out[:, I[name]] @ exp(np.stack([r, zero, zero], 1)); continue
        for side, sg in (('Left', 1), ('Right', -1)): k = I[side + 'Arm']; flat = np.hypot(out[:, k, 0, 0], out[:, k, 2, 0]); out[:, k] = exp(np.stack([zero, zero, -sg * r * flat], 1)) @ out[:, k]          # an arm that hangs down can't sink any further
    return out


def turn(a, b):
    """the smallest turn that takes direction a to direction b"""
    a, b = unit(a), unit(b); c = np.cross(a, b); K = np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]]); return np.eye(3) + K + K @ K / (1 + a @ b + 1e-9)


def move_ankle(R, P, f, side, by, forward=0.):
    """the ankle goes somewhere else, the leg follows. `forward` nudges the knee"""
    a, k, h = (I[side + x] for x in ('Foot', 'Shin', 'Leg')); kn, an = two_bones(P[f, h], P[f, a] + by, np.linalg.norm(OFF[k]), np.linalg.norm(OFF[a]), P[f, k] - P[f, h] + [1e-6, 1e-6, forward + 1e-6])
    q1, q2 = turn(P[f, k] - P[f, h], kn - P[f, h]), turn(P[f, a] - P[f, k], an - kn); R[f, h] = q1 @ R[f, h]; R[f, k] = q2 @ R[f, k]


FASTEST = 12.                                               # metres a second at a person's size: about what a hand can do
ARMS = {s: [j for j in range(len(PARENT)) if NAMES[j].startswith(s) and not any(k in NAMES[j] for k in ('Leg', 'Shin', 'Foot', 'Toe'))] for s in SIDES}


def calm(L, fps, most=FASTEST):
    """an arm that is snapped faster than any hand goes the same way in a little more time: it starts earlier and arrives later, the middle stays on the beat"""
    L = L.copy(); n = len(L); f = np.arange(n, dtype=float); root = np.zeros((n, 3))
    for side, joints in ARMS.items():
        for _ in range(6):
            P = fk(L, root)[1][:, joints]; step = np.linalg.norm(np.diff(P, axis=0), axis=2).max(1); m = most / fps
            if step.max() <= m * 1.01: break
            way = np.r_[0, np.cumsum(step + 1e-9)]; late, early = way.copy(), way.copy()
            for i in range(1, n): late[i] = min(way[i], late[i - 1] + m)
            for i in range(n - 2, -1, -1): early[i] = max(way[i], early[i + 1] - m)
            at = np.interp((late + early) / 2, way, f); lo = np.minimum(at.astype(int), n - 2); u = at - lo
            L[:, joints] = between(L[lo][:, joints], L[lo + 1][:, joints], u)
    return L


def pin(L, root, fps, low=.050, slow=.55):
    """planted feet stay where they are: the ball of the foot is held, the leg follows. -> local turns, and per side the stretches [(first, last)]"""
    R, P = fk(L, root); n = len(L); runs = {}
    for s in SIDES:
        b = I[s + 'ToeBase']; v = np.linalg.norm(np.gradient(P[:, b], axis=0), axis=1) * fps; on = (P[:, b, 1] < low) & (v < slow); found = []; f = 0
        while f < n:
            if not on[f]: f += 1; continue
            g = f
            while g + 1 < n and (on[g + 1] or (g + 2 < n and on[g + 2])): g += 1
            if g - f >= 2: found.append((f, g))
            f = g + 1
        by, w = np.zeros((n, 3)), np.zeros(n)
        for f, g in found:
            hold = np.median(P[f:g + 1, b], axis=0); hold[1] = .024; by[f:g + 1] = hold - P[f:g + 1, b]; w[f:g + 1] = 1
            for i in range(1, 4):                           # in and out over three pictures
                u = 1 - i / 4; u = u * u * (3 - 2 * u)
                for at, src in ((f - i, f), (g + i, g)):
                    if 0 <= at < n and w[at] < u: by[at] = (hold - P[src, b]) * u; w[at] = u
        by[:, 1] += np.maximum(.024 - (P[:, b, 1] + by[:, 1]), 0)                                       # never under the floor
        for f in range(n): move_ankle(R, P, f, s, by[f])
        runs[s] = found
    return back(R), runs


def pick_up(L, root, fps, high=.07):
    """a foot that goes somewhere else near the floor is picked up, the higher the faster it goes: nobody skates on a record"""
    y, b = soles(*fk(L, root))[..., 1].min(2), fk(L, root)[1][:, [I[s + 'ToeBase'] for s in SIDES]]; v = np.linalg.norm(np.gradient(b[..., [0, 2]], axis=0), axis=-1) * fps
    return lift(L, root, np.maximum(gaussian_filter1d(np.clip((v - .25) * .07, 0, high), .8, axis=0) - np.maximum(y, 0), 0))


def lift(L, root, need, knee=.02):
    """raises each foot by need (F, 2)"""
    R, P = fk(L, root)
    for q, s in enumerate(SIDES):
        for f in np.nonzero(need[:, q] > 1e-4)[0]: move_ankle(R, P, f, s, np.array([0, need[f, q], 0]), knee)
    return back(R)


def guard(L, root, times, fps, top=.325, fall=11.):
    """around every pass of the needle the lowest point of each foot stays above an arc: 32 cm at the pass, 27 cm 0.07 s before and after"""
    for _ in range(4):
        y = soles(*fk(L, root))[..., 1].min(2); f = np.arange(len(L)) / fps; need = np.zeros_like(y)
        for t in times: c = top - fall * (f - t) ** 2; need = np.maximum(need, np.where(c > 0, c, 0)[:, None] - y)
        if need.max() < .004: break
        L = lift(L, root, np.maximum(gaussian_filter1d(need, 1.0, axis=0), need))
    return L


def step_over(L, root, beat, who, M, room=.064):
    """a foot that would touch the arm steps over it, with 5.5 mm to spare on the doll. Looks a little before and after each picture, because the arm is fast"""
    for _ in range(5):
        f = feet(*fk(L, root)); g = np.stack([np.min([arm.gap(f[:, q], beat + e, who, M).min(1) for e in (-.05, -.025, 0, .025, .05)], 0) for q in (0, 1)], 1); need = np.maximum(room - g, 0)
        if need.max() < .002: break
        L = lift(L, root, np.maximum(gaussian_filter1d(need, 1.6, axis=0) * 1.15, need))
    return L


def over_the_arm(L, root, beat, who, M, floor, times, fps):
    """keeps her feet clear of the needle arm, on the one floor that has it"""
    return step_over(guard(L, root, times, fps), root, beat, who, M) if floor.arm else L


def judge(L, root, frames, goal, fps):
    """key poses missed by (cm), jerkiness (m/s2), how fast feet that are down slide (cm/s)"""
    P = fk(L, root)[1]; ball = P[:, [I[s + 'ToeBase'] for s in SIDES]]; down = (ball[1:, :, 1] < .04) & (ball[:-1, :, 1] < .04); v = np.linalg.norm(np.diff(ball[..., [0, 2]], axis=0), axis=-1) * fps
    return np.linalg.norm(P[frames] - goal, axis=-1).mean() * 100, np.percentile(np.linalg.norm(np.diff(P, 2, axis=0), axis=-1).max(1) * fps ** 2, 99), v[down].mean() * 100 if down.any() else 0.


def wholly(C, a, b):
    """nobody moves in this piece: all of it lies in one of the dance's STILL beats"""
    return any(f <= a and b <= t for f, t in getattr(C, 'STILL', ()))


def stills(C, who):
    """-> [(from, to, the pose she holds as a doll between these beats: the last key up to `from`)]"""
    return [(f, t, [p for b, p in C.WHO[who] if b <= f + 1e-6][-1]) for f, t in getattr(C, 'STILL', ())]


def keyed(C, who):
    """the key poses by picture; a still part's two edges are keys too"""
    at = {C.frame_of(e): p for f, t, p in stills(C, who) for e in (f, t)}; at.update({C.frame_of(b): p for b, p in C.WHO[who]}); return sorted(at.items())


def hold_still(C, who, L, root, ease=.15):
    """in STILL beats she is exactly the key pose; outside them the movement eases away from it, and into it, over `ease` seconds"""
    f = np.arange(len(L))
    for a, b, pose in stills(C, who):
        R, P = solve(pose); away = np.maximum(C.frame_of(a) - f, f - C.frame_of(b)) / C.FPS; u = np.clip(away / ease, 0, 1); w = 1 - u * u * (3 - 2 * u); inside = away <= 0; m = (w > 0) & ~inside
        L, root = L.copy(), root.copy(); K = local(R); L[m] = between(L[m], np.repeat(K[None], m.sum(), 0), w[m]); root[m] += (P[0] - root[m]) * w[m, None]; L[inside] = K; root[inside] = P[0]
    return L, root


LEGS = {s: [I[s + n] for n in ('Leg', 'Shin', 'Foot', 'ToeBase')] for s in SIDES}
LEGS.update({s + 'Arm': [I[s + n] for n in ('Shoulder', 'Arm', 'ForeArm', 'Hand')] for s in SIDES})          # or a whole arm


def direct(C, who, L, ramp=.25):
    """DIRECT = {who: [(from beat, to beat, side)]}, two keys one after the other: between them this leg ('Left') or arm ('LeftArm') takes the short way from pose to pose. In the air the dance tool likes to throw a knee up to her shoulder on the way"""
    L = L.copy(); keys = dict(keyed(C, who))
    for a, b, side in getattr(C, 'DIRECT', {}).get(who, ()):
        p, q = C.frame_of(a), C.frame_of(b); u = np.arange(p, q + 1) / (q - p) - p / (q - p); w = np.clip(np.minimum(u, 1 - u) / ramp, 0, 1); w = w * w * (3 - 2 * w); A, B = (local(solve(keys[f])[0]) for f in (p, q))
        k = LEGS[side]; way = between(np.repeat(A[None, k], len(u), 0), np.repeat(B[None, k], len(u), 0), u); L[p:q + 1, k] = between(L[p:q + 1][:, k], way, w)
    return L


def clean(C, who, M):
    """-> local turns, hips' place"""
    floor = floors.of(C); n = C.frame_of(C.LAST) + 1; keys = keyed(C, who); frames = np.array([f for f, _ in keys]); S = [solve(p) for _, p in keys]; KL = np.array([local(R) for R, _ in S]); goal = np.array([P for _, P in S]); best = []
    for a, b in C.PIECES:
        s0 = C.frame_of(a); tries = []
        if wholly(C, a, b):                                 # nothing was filled in: the doll as she is
            R, P = solve(next(p for f, t, p in stills(C, who) if f <= a and b <= t)); m = C.frame_of(b) - s0 + 1; best.append((np.repeat(local(R)[None], m, 0), np.repeat(P[:1], m, 0))); continue
        for f in sorted(glob.glob(str(MEDIA / f'dance/raw/{C.NAME}_{who}_{a:g}_*.npz'))):
            d = np.load(f); L, root = d['local30'].astype(float), d['root'].astype(float); m = (frames >= s0) & (frames < s0 + len(L)); miss, jerk, slide = judge(L, root, frames[m] - s0, goal[m], C.FPS)
            tries.append((miss + jerk * .01 + slide * .15, L, root))
            if floor.arm: beat = (np.arange(len(L)) + s0) / C.FPS / C.BEAT - C.LEAD; away = np.min([abs(beat - b) for b in C.PASSES[who]], 0) > .22; touch = np.maximum(.03 - arm.gap(feet(*fk(L, root)).reshape(len(L), -1, 3), beat, who, M).min(1), 0); tries[-1] = (tries[-1][0] + (touch * away).sum() * 12, L, root)
        if not tries: raise SystemExit(f'{who}: nothing filled in for the piece at beat {a:g}, run fill.py first')
        best.append(min(tries, key=lambda t: t[0])[1:])
    L, root = join(best, [C.frame_of(a) for a, _ in C.PIECES], n); L, root = hit(L, root, frames, KL, goal[:, 0])
    if getattr(C, 'DIRECT', None): L = direct(C, who, L)
    if getattr(C, 'SNAP', 0): L = snap(L, frames, C.SNAP)
    if getattr(C, 'GROOVE', 0): L, root = groove(L, root, np.arange(n) / C.FPS / C.BEAT - C.LEAD, *C.GROOVE)
    beat = np.arange(n) / C.FPS / C.BEAT - C.LEAD; L, root = quicken(L, root, beat, C.PASSES[who]); L = give(L, root, C.FPS); L, _ = pin(L, root, C.FPS)
    L = pick_up(L, root, C.FPS); L = over_the_arm(L, root, beat, who, M, floor, [(C.LEAD + b) * C.BEAT for b in C.PASSES[who]], C.FPS); return hold_still(C, who, calm(L, C.FPS), root)


def on_film(C, who, pictures):
    """the cleaned dance (30 a second) at film pictures, turned the way this dancer faces on her floor -> local turns, the hips' place"""
    d = np.load(MEDIA / f'dance/{C.NAME}_{who}.npz'); L, root = d['local30'], d['root']; t = np.arange(len(L)) / C.FPS; q = np.clip((C.LEAD + np.array([song.beat_at(p, C.BAR) for p in pictures])) * C.BEAT, 0, t[-1])
    L = np.stack([Slerp(t, Rotation.from_matrix(L[:, j]))(q).as_matrix() for j in range(30)], 1); root = np.stack([np.interp(q, t, root[:, i]) for i in range(3)], 1)
    a = np.radians(floors.of(C).path(who, [song.beat_at(p, C.BAR) for p in pictures], floors.way(C, who))[:, 2]); Y = exp(np.stack([0 * a, a, 0 * a], 1)); L[:, 0] = Y @ L[:, 0]; return L, (Y @ root[..., None])[..., 0]


if __name__ == '__main__':
    C = importlib.import_module(sys.argv[1]); floor = floors.of(C); M = arm.height_map(MEDIA / 'models/turntable.glb') if floor.arm else None
    for who in C.WHO:
        L, root = clean(C, who, M); np.savez(MEDIA / f'dance/{C.NAME}_{who}.npz', local30=L, root=root, steps=steps(C, who)); R, P = fk(L, root); beat = np.arange(len(L)) / C.FPS / C.BEAT - C.LEAD; frames = np.array([C.frame_of(b) for b, _ in C.WHO[who]])
        miss, jerk, slide = judge(L, root, frames, np.array([solve(p)[1] for _, p in C.WHO[who]]), C.FPS); g = arm.gap(feet(R, P).reshape(len(L), -1, 3), beat, who, M).min() if floor.arm else 0
        print(f'{who}: key poses missed by {miss:.2f} cm, {jerk:.0f} m/s2 at the most, feet slide {slide:.1f} cm/s' + f' and are at least {g * arm.SMALL * 1000:.1f} mm above the arm' * floor.arm)
