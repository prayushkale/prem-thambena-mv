"""Places the cameras by where the dancers really are. A shot in film.json says with 'aim' what should be seen and from where; this works out its 'camera'.
aim.py SHOTS                                  e.g. d01,d02   writes the cameras into film.json
aim.py --set '{"d01": {"side": [0, 9], ...}}'   changes the aims of these shots first (null removes one entry), then the same. Several may run at once
aim: side = degrees round to our right at the start and the end; up = degrees above the floor, likewise; lens; part = all, half (hips and up), head or feet; on = whom (everybody in the shot if missing), or "spinner", the ground spinner on the doorstep;
fill (.84) = how much of the picture they may take up; push (1) = how near the camera is at the end, compared with the start; still = it doesn't follow them; shift = moves them right and up in the picture (-1 to 1);
rides: "pair" = the camera turns with the two dancers (shots.py), and side, up and shift are counted from them: side 90 = from their left (Mogra's side of the pair), -90 = from Aboli's;
stop and shutter (up to 1: the longer, the more the room streaks) go into the camera as they are, focus too ("look": sharp where it looks); without it the middle between them is sharp."""
import json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import arm, floors, moves, shots, song
WIDE = 16 / 9
COIL = .03                                                  # how far the ground spinner reaches round moves.SPINNER
HALF = ('Hips', 'Spine', 'Chest', 'UpperChest', 'Neck', 'Head', 'Shoulder', 'Arm', 'Hand')


def project(eye, look, lens, p):
    """-> right and up in a 16:9 picture, -1 to 1"""
    f = look - eye; f = f / np.linalg.norm(f); r = np.cross(f, (0, 0, 1.)); r /= np.linalg.norm(r); u = np.cross(r, f); d = p - eye; z = np.maximum(d @ f, 1e-4); return np.stack([d @ r / z * lens / 18, d @ u / z * lens / 18 * WIDE], -1)


def frame(Q, u, want):
    """Q (pictures, points, 3): what must be seen; u: 0 at the start of the shot, 1 at its end. -> eye, look and lens"""
    side, up, lens, fill, push, shift = np.radians(want['side']), np.radians(want['up']), want['lens'], want.get('fill', .84), want.get('push', 1), np.array(want.get('shift', (0, 0)), float)
    way = np.stack([np.sin(side) * np.cos(up), -np.cos(side) * np.cos(up), np.sin(up)], -1); mid = (Q.min(1) + Q.max(1)) / 2; k = np.polyfit(u, mid, 0 if want.get('still') else 1); look = np.stack([k[-1], k.sum(0)]); far = np.array([1., push])
    def cam(d): return look + way * (far * d)[:, None], look
    def spots(d): e, l = cam(d); return np.stack([project(e[0] + (e[1] - e[0]) * t, l[0] + (l[1] - l[0]) * t, lens, q) for t, q in zip(u, Q)])
    for _ in range(8):
        lo, hi = .02, 8.
        for _ in range(30): d = (lo * hi) ** .5; lo, hi = (lo, d) if np.abs(spots(d) - shift).max() <= fill else (d, hi)
        s = spots(hi); off = (s.min((0, 1)) + s.max((0, 1))) / 2 - shift; f = -way; r = np.cross(f, (0, 0, 1.)); r /= np.linalg.norm(r, axis=1, keepdims=True); v = np.cross(r, f); look = look + ((r * off[0] + v * off[1] / WIDE) * 18 / lens) * (far * hi)[:, None]
    e, l = cam(hi); return dict(eye=e.round(4).tolist(), look=l.round(4).tolist(), lens=lens)


def spots(shot, want):
    """-> her joints at every second picture of the shot, metres, as the camera counts them, and how far through the shot each picture is"""
    n = np.arange(shot['first'], shot['last'] + 1, 2); f = shots.ground(shot); out = []
    for who in want.get('on', shot['cast']):
        if who == 'spinner': a = np.arange(8) * np.pi / 4; ring = np.stack([moves.SPINNER[0] + COIL * np.cos(a), moves.SPINNER[1] + COIL * np.sin(a), 0 * a], -1); out.append(np.broadcast_to(ring - f.middle, (len(n), 8, 3))); continue          # the ground spinner beside the whirl
        m = np.load(shots.motion(shot['dance'], who)); names = [x.split(':')[-1] for x in m['names']]; P = m['P'][n - int(m['first'])]; part = want.get('part', 'all')
        keep = [i for i, x in enumerate(names) if part == 'all' or part == 'half' and any(x.endswith(k) or k in x for k in HALF) or part == 'head' and x in ('HeadTop_End', 'Head', 'Neck') or part == 'feet' and ('Foot' in x or 'Toe' in x)]
        q = P[:, keep] * arm.SMALL; out.append(np.stack([q[..., 0], -q[..., 2], q[..., 1]], -1) + [*f.home[who][:2], 0])
    Q = np.concatenate(out, 1)
    if shot['camera']['rides'] == 'pair': o, t = map(np.array, zip(*(shots.pair(shot, x) for x in n))); Q = Q + f.middle - o[:, None]; t = -t; c, s = np.cos(t)[:, None], np.sin(t)[:, None]; Q = np.stack([c * Q[..., 0] - s * Q[..., 1], s * Q[..., 0] + c * Q[..., 1], Q[..., 2]], -1)
    elif f.spins: t = f.turned(song.beat_at(n)) - (np.array([shots.riding(shot, x) for x in n]) if shot['camera']['rides'] else 0); c, s = np.cos(t)[:, None], np.sin(t)[:, None]; Q = np.stack([c * Q[..., 0] - s * Q[..., 1], s * Q[..., 0] + c * Q[..., 1], Q[..., 2]], -1)
    if not shot['camera']['rides']: Q = Q + f.middle
    return Q, (n - shot['first']) / (shot['last'] + 1 - shot['first'])


def camera(shot):
    want = shot['aim']; shot = dict(shot, camera=dict(rides=want.get('rides', False))); Q, u = spots(shot, want); c = frame(Q, u, want); mid = 0 if shot['camera']['rides'] else shots.ground(shot).middle[1]; sharp = round(float(Q[..., 1].mean() - mid), 3); return dict(rides=shot['camera']['rides'], **c, stop=want.get('stop', 4), focus=want.get('focus', sharp), **({'shutter': want['shutter']} if 'shutter' in want else {}))


def change(text, new=None, ids=(), work=camera):
    """film.json's text with these aims changed and these cameras worked out. Every shot keeps its own line"""
    new = new or {}; ids = {*ids, *new}; plan = {s['id']: s for s in shots.read(drafts=True)}; rows = text.split('\n'); told = []
    if ids - set(plan): raise SystemExit(f'film.json has no shot {sorted(ids - set(plan))}')
    for i, row in enumerate(rows):
        s = json.loads(row.strip().rstrip(',')) if row.strip().startswith('{"id"') else None
        if s and s['id'] in ids:
            s['aim'] = {k: v for k, v in {**s.get('aim', {}), **new.get(s['id'], {})}.items() if v is not None}; s['camera'] = work(dict(plan[s['id']], aim=s['aim'])); told.append((s['id'], s['camera'])); rows[i] = '  ' + json.dumps(s) + (',' if row.rstrip().endswith(',') else '')
    return '\n'.join(rows), told


if __name__ == '__main__':
    import fcntl
    new = json.loads(sys.argv[2]) if sys.argv[1] == '--set' else {}; ids = () if new else sys.argv[1].split(',')
    with open(shots.MEDIA / 'film.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX); text, told = change(shots.FILE.read_text(), new, ids); part = shots.FILE.with_suffix('.part'); part.write_text(text); part.replace(shots.FILE)
    for i, c in told: print(i, 'from', c['eye'][0], 'to', c['eye'][1], 'lens', c['lens'])
