"""Where the two women look and when they blink, in every picture. The choreography says at whom or what (LOOKS) and on which beats (BLINKS); here that
becomes eye angles. Eyes jump, they don't glide: a new look takes three pictures and has arrived on its beat. In between they stay on the thing
they look at while the head moves.
LOOKS: her | lens | needle | ahead | left | right | up | down | (x, y, z) in the room. MOODS: [(beat, {smile, browL, ...})], eased; what a mood doesn't name stays as painted."""
import pathlib, sys
import numpy as np
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parent / 'face')]
import arm, express, floors, lips, shots as plan, song
JUMP, EASE = 3, 8                                           # pictures
BLINK = {-2: .35, -1: .85, 0: 1, 1: 1, 2: .6, 3: .25}       # how far shut, counted from the beat
GLANCE = (19, 15)                                           # degrees sideways and down: at each other only so far, else the iris slips behind the lids and the eyes go white
PAINTED = dict(smile=.35, browL=.2, browR=.2)              # the small smile their maker painted on; it doesn't change until it turns real late in the song (2:34.8)
FIXED = dict(ahead=(0, 0), left=(25, 0), right=(-25, 0), up=(0, 13), down=(0, -19))
NEEDLE = arm.MIDDLE + [arm.SPOT * np.cos(np.radians(arm.CROSSING)), arm.SPOT * np.sin(np.radians(arm.CROSSING)), .018]          # where the arm crosses the dancers' path


RECORD = floors.FLOORS['record']


def on_floor(p, who, floor=RECORD):
    """her own frame, a person's size -> from the middle of the floor, doll size, Z up, turning with it"""
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1) * arm.SMALL + [*floor.home[who][:2], 0]


def own(p, who, floor=RECORD): q = (p - [*floor.home[who][:2], 0]) / arm.SMALL; return np.stack([q[..., 0], q[..., 2], -q[..., 1]], -1)


def riding(p, picture, floor=RECORD):
    """a place in the room, seen from the floor, which may turn"""
    a = -floor.turned(song.beat_at(picture)); c, s = np.cos(a), np.sin(a); q = np.asarray(p) - floor.middle; return np.array([c * q[0] - s * q[1], s * q[0] + c * q[1], q[2]])


def eyes(b, motion): i = [b.names.index(n) for n in ('eyeL', 'eyeR')]; return motion['P'][:, i].mean(1)


def angles(what, who, women, shots, floor=RECORD):
    """(F, 2) degrees to her left and up, for one thing she looks at"""
    b, m = women[who]; F = len(m['P']); h = b.names.index('Head'); head = m['R'][:, h] @ b.rest_R[h].T
    if what in FIXED: return np.tile(np.array(FIXED[what], float), (F, 1))
    if what == 'her': other = 'mogra' if who == 'aboli' else 'aboli'; g = express.gaze(head, eyes(b, m), own(on_floor(eyes(*women[other]), other, floor), who, floor)); return np.stack([np.clip(g[:, 0], -GLANCE[0], GLANCE[0]), np.maximum(g[:, 1], -GLANCE[1])], 1)
    else:
        def place(n): s = min(shots, key=lambda s: max(s['first'] - n, n - s['last'], 0)); return plan.lens(s, n) if what == 'lens' else NEEDLE if what == 'needle' else what
        target = own(np.array([riding(place(int(m['first']) + f), int(m['first']) + f, floor) for f in range(F)]), who, floor)
    return express.gaze(head, eyes(b, m), target)


def tracks(C, who, women, shots):
    """women: {who: (Body, motion)} -> {yaw, pitch, blinkL, blinkR, smile, ...}: what express.weights() wants, one number per picture"""
    first, F = int(women[who][1]['first']), len(women[who][1]['P']); n = np.arange(first, first + F); at = lambda beat: song.picture_of(C.BAR, 1 + beat); S = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1)); look = None; seen = {}
    for beat, what in sorted(C.LOOKS[who], key=lambda q: q[0]):
        key = what if isinstance(what, str) else tuple(what); seen.setdefault(key, None); seen[key] = angles(what, who, women, shots, floors.of(C)) if seen[key] is None else seen[key]; look = seen[key] if look is None else look + (seen[key] - look) * S((n - at(beat) + JUMP) / JUMP)[:, None]
    blink = np.zeros(F)
    for beat in C.BLINKS[who]:
        for d, v in BLINK.items():
            f = at(beat) + d - first
            if 0 <= f < F: blink[f] = max(blink[f], v)
    out = dict(yaw=look[:, 0], pitch=look[:, 1], blinkL=blink, blinkR=blink); moods = getattr(C, 'MOODS', {}).get(who, ())
    for k in {*PAINTED, *(k for _, m in moods for k in m)}:
        v = np.full(F, PAINTED.get(k, 0.))
        for beat, m in sorted(moods, key=lambda q: q[0]): v = v + (m.get(k, PAINTED.get(k, 0)) - v) * S((n - at(beat) + EASE) / EASE)
        out[k] = np.maximum(out[k], v) if k in out else v
    name = getattr(C, 'NAME', None)
    if name == 'flower' and who == 'aboli':
        # The smile already has its own gentle jaw opening. Sing the first
        # syllables with the lips alone so the cheeks and jaw keep rising.
        t = lips.track(first, first + F - 1)
        opening = S((n - next(lips.cues())[0] + 1) / 4)
        out['ee'], out['oh'] = opening * (t['ee'] + .25 * t['aa']), .30 * t['oh']
    elif name in ('lantern', 'fugdi'):
        out.update(lips.track(first, first + F - 1, out, 1. if who == 'aboli' else .88))
    return out


def breathe(C, who, b, m):
    """Aboli takes one small breath in the close-up. Swing each arm about the
    line from collarbone to wrist so the shoulder rises but her palm stays on
    her heart. Her head, bun, flower and cloth keep their own tracks."""
    if C.NAME != 'flower' or who != 'aboli': return m
    import him
    start = next(lips.cues())[0]
    n = int(m['first']) + np.arange(len(m['P'])) - start
    breath = him.ease((n + 1) / 17) * him.ease((54 - n) / 38)
    q = dict(m, **{k: m[k].copy() for k in ('R', 'P', 'turns')})
    for side, degrees in (('Left', 1.15), ('Right', -.95)):
        shoulder, upper, elbow, wrist = (b.names.index(side + k) for k in ('Shoulder', 'Arm', 'ForeArm', 'Hand'))
        for f in np.flatnonzero(breath):
            p, r = m['P'][f], m['R'][f]
            pivot = p[shoulder]; turn = him.about(p[wrist] - pivot, degrees * breath[f])
            for j in (shoulder, upper, elbow):
                q['P'][f, j] = pivot + turn @ (p[j] - pivot)
                q['R'][f, j] = turn @ r[j]
            # Only the collarbone and wrist change relative to their parents.
            for j, delta in ((shoulder, turn), (wrist, turn.T)):
                q['turns'][f, j] = m['turns'][f, j] @ r[j].T @ delta @ r[j]
    return q
