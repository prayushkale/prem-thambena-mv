"""The shot list. film.json says from which beat to which beat a shot runs and where its camera stands; here that becomes film pictures, the files
those pictures depend on, and the folder they go to.
camera: 'rides' = it turns with the record, counted from the record's middle; false: it stands in the room. A number between 0 and 1 = it follows that much of the turning: the room behind them passes slower, and they
turn a little before it; its places are counted from the record as it stands halfway through the shot. 'pair' = it turns with the two dancers, on a floor that stands: places are counted from the middle between
them, x towards their left (Mogra, when they face the front), y away. 'eye' and 'look' drift from the first place to the second. 'from' and 'to': [bar, beat], or "start" and "end" of the song. 'focus' = how far in front of (-) or behind (+) the record's middle it is sharp, in metres; or aboli / mogra: sharp on her eyes; or look: sharp where it looks.
'shutter' (.35 if missing) = for how much of a picture's time the lens is open; a camera that stands sees them rush past and needs less.
women: her body from Tripo, a file under media/. wears: what hangs on her, Sculta models that woman.py knows how to hang. poses (24 if missing) = how many poses a second the dolls show, or [[from picture, poses a second], ...]; the camera always runs at 24.
size: how much of them is seen (wide, full, half, close, detail); story: what happens. Both only for people. aim: from where and how large, for aim.py, which works out the camera from it.
still_faces: true leaves eyes and lids as they were built, for comparing."""
import hashlib, importlib, json, pathlib, re, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import floors, rangoli, song, textures, words
FILM = pathlib.Path(__file__).resolve().parent; FILE = FILM / 'film.json'; MEDIA = FILM.parent / 'media'; MODELS = MEDIA / 'models'


class WrongFloor(ValueError): pass


HELPERS = ('moves', 'drum')          # the small moving things: they read dances for things that only show on some floors
SEEN = dict(push=lambda f: 'turntable' in f.models, fugdi=lambda f: f.furnish == 'doorstep', mirror=lambda f: f.furnish == 'mirror', speaker=lambda f: f.furnish == 'speaker')          # the needle arm, the ground spinner, her breath, the loudspeaker's cloth


PROPS = dict(needle=('glass',), push=('marigold',), flower=('flower',), lantern=('flower',), fugdi=('flower',), morning=('flower',))          # the models props.place() brings into a dance's scene


def unseen(floor): return tuple(d for d, shows in SEEN.items() if not shows(floor))


# the places of the shots without dancers that nobody aims: his hand and he don't exist yet, so the camera looks at the empty floor
STANDING = dict(k04=dict(rides=False, eye=[[-.20, -.36, .215], [-.19, -.335, .20]], look=[[-.08, -.135, .0]] * 2, lens=55, stop=4, focus='look'),
                k05=dict(rides=False, eye=[[.04, -.86, .60], [.03, -.83, .58]], look=[[0, .08, .0]] * 2, lens=33, stop=5.6, focus='look'))


def film(path=FILE):
    """The named word and the change to one pose per picture must agree."""
    f = json.loads(pathlib.Path(path).read_text())
    if 'alive' in f:
        at = round(song.FPS * json.loads(words.FILE.read_text())[f['alive']][0])
        if f.get('poses') != [[0, 12], [at, song.FPS]]: raise ValueError(f"The pose rate must change on {f['alive']} at picture {at}.")
    return f


def read(path=FILE, drafts=False):
    """every shot with its first and last picture. drafts: also those that have no camera yet, because their place isn't built"""
    at = lambda q: {'start': 0, 'end': song.PICTURES}[q] if isinstance(q, str) else song.picture_of(*q)
    shot = lambda s: dict(s, camera=STANDING[s['id']]) if 'camera' not in s and s['id'] in STANDING and not s['cast'] else s
    return [dict(s, first=at(s['from']), last=at(s['to']) - 1) for s in map(shot, film(path)['shots']) if drafts or 'camera' in s]


def ground(shot): return floors.FLOORS[shot.get('floor', 'record')]


def dance(name):
    sys.path[:0] = [d for d in [str(FILM / 'dance')] if d not in sys.path]; return importlib.import_module(name)


def right_floor(shot):
    """a dance made for the mirror looks wrong on the record: every shot must be on its dance's own floor. A shot without dancers needs no dance"""
    if shot.get('cast') == []: return
    its = floors.name(dance(shot['dance']))
    if its != shot['floor']: raise WrongFloor(f"Shot {shot['id']} is on the floor {shot['floor']}, but its dance {shot['dance']} was made for {its}.")


def rates(poses):
    """film.json's "poses" as [[from picture, poses a second], ...]; a plain number holds for the whole film"""
    return [[0, poses]] if isinstance(poses, int) else poses


def poses_in(poses, first, last):
    """what "poses" says about the pictures first to last only: a number where one rate covers them all, so that a change elsewhere leaves a shot's fingerprint alone"""
    a = rates(poses); here = [[max(p, first), r] for (p, r), end in zip(a, [p for p, _ in a[1:]] + [song.PICTURES]) if p <= last and end > first]; return here[0][1] if len(here) == 1 else here


def held(plan, first, n, poses):
    """which row of a dance (n rows, one per picture from `first` on) the dolls show in each picture when a pose stands for more than one. poses: as in
    film.json. Every cut and every change of rate begins with a new pose. None: a new one in every picture"""
    since, rate = np.array(rates(poses)).T; at = first + np.arange(n); step = 24 // rate[np.searchsorted(since, at, 'right') - 1]
    if (step == 1).all(): return None
    cuts = np.array(sorted({first, *(p for p in (*since.tolist(), *(q for s in plan for q in (s['first'], s['last'] + 1))) if p > first)})); start = cuts[np.searchsorted(cuts, at, 'right') - 1]; return start + (at - start) // step * step - first


def riding(shot, picture):
    """how far a camera that rides has turned with the record, radians"""
    r = float(shot['camera']['rides']); here, half = (ground(shot).turned(song.beat_at(p)) for p in (picture, (shot['first'] + shot['last'] + 1) / 2)); return half + (here - half) * r


def pair(shot, picture):
    """the two a camera with "rides": "pair" turns with, at any moment, between pictures too, by their dance's PATH: the middle between them in the room, and their heading, radians.
    On a floor that stands"""
    C = dance(shot['dance']); beat = song.beat_at(picture, C.BAR); ways = [np.array([q[:4] for q in w], float).T for w in C.PATH.values()]; x, y, facing = np.mean([[np.interp(beat, w[0], v) for v in w[1:]] for w in ways], axis=0)
    return np.array(ground(shot).middle) + [x, y, 0], np.radians(facing)


def lens(shot, picture):
    """the place of this shot's lens in the room"""
    q = shot['camera']; u = (picture - shot['first']) / (shot['last'] + 1 - shot['first']); a, b = np.array(q['eye'], float); eye = a + (b - a) * u
    if not q['rides']: return eye
    o, t = pair(shot, picture) if q['rides'] == 'pair' else (np.array(ground(shot).middle), riding(shot, picture)); c, s = np.cos(t), np.sin(t); return o + [c * eye[0] - s * eye[1], s * eye[0] + c * eye[1], eye[2]]


def motion(dance, who): return MEDIA / f'motion/{dance}_{who}.npz'


def code(*names, unseen=()):
    """these scripts and every script of ours they import, however deep. unseen: dances whose doings can't be seen there; what HELPERS read from them doesn't count"""
    todo, out = list(names), {}
    while todo:
        n = todo.pop(); f = next((d / f'{n}.py' for d in (FILM, FILM / 'dance', FILM / 'face') if (d / f'{n}.py').exists()), None)
        if f and n not in out: out[n] = f; todo += [w.split()[0] for a, b in re.findall(r'^\s*(?:from (\w+) import|import (.+))', f.read_text(), re.M) for w in (a or b).split(',') if w.split() and not (n in HELPERS and w.split()[0] in unseen)]
    return list(out.values())


def powder(shot, women):
    """the movement of the other dances whose feet the loose colour shows in this shot: on the doorstep, what was danced there before, or has begun by its last
    picture. From rangoli.WRITE_FROM on the floor is in order, and only the whirl's feet (the last of the dances there) still count"""
    if ground(shot).furnish != 'doorstep': return []
    out = []; own = rangoli.DANCES.index(shot['dance']) if shot['dance'] in rangoli.DANCES else 0
    for i, d in enumerate(rangoli.DANCES):
        files = [motion(d, w) for w in women]
        if d == shot['dance'] or not all(g.exists() for g in files): continue
        if d == rangoli.DANCES[-1]: used = shot['last'] >= rangoli.WRITE_FROM
        else: used = shot['first'] < rangoli.WRITE_FROM and (i < own or int(np.load(files[0])['first']) <= shot['last'])
        if used: out += files
    return out


def inputs(shot, f):
    """every file the pictures of this shot depend on; f: what film() gives"""
    cast = bool(shot['cast']); dances = (shot['dance'],) if cast else ()          # no dancers, no dance: the ground's state follows the picture alone
    timing = [words.FILE] if cast and shot['dance'] in ('flower', 'lantern', 'fugdi') else []
    return [*timing, *code('stage', *dances, unseen=unseen(ground(shot))), *(MODELS / f'{m}.glb' for m in dict.fromkeys((*ground(shot).models, *(PROPS.get(shot['dance'], ()) if cast else ())))), MODELS / 'label.png', *(textures.OUT / f'{n}_{k}.jpg' for n in textures.NAMES for k in ('Diffuse', 'nor_gl')), *(g for w in f['women'] if cast for g in (MEDIA / f['women'][w], motion(shot['dance'], w))), *(g for w in shot['cast'] for g in (*(MODELS / f'{m}.glb' for m in f.get('wears', {}).get(w, [])), *((MODELS / f'pallu_{w}.png', MODELS / f'pallu_{w}_gold.png') if 'pallu' in f.get('wears', {}).get(w, []) else ()))), *powder(shot, f['women'])]


def fingerprint(files, *settings):
    """changes when any of the files or settings changes, so that old and new pictures never end up in one clip. Worked out until two in a row agree:
    on 26 December one of 170 came out wrong while this PC was very busy, and its picture went to a folder of its own"""
    files = sorted(map(pathlib.Path, files), key=lambda f: (f.name, str(f)))
    def once():
        h = hashlib.sha256()
        for f in files: h.update(f.name.encode()); h.update(hashlib.sha256(f.read_bytes() if f.exists() else b'missing').digest())
        h.update(json.dumps(settings).encode()); return h.hexdigest()[:10]
    a, b = once(), once()
    while a != b: a, b = b, once()
    return a


def folder(shot, f, width, samples, root=None):
    """where the pictures of this shot go, in this size and quality, as long as nothing they depend on changes"""
    return pathlib.Path(root or MEDIA / 'pictures') / shot['id'] / fingerprint(inputs(shot, f), {k: v for k, v in shot.items() if k not in ('story', 'size', 'aim')}, int(width), int(samples), poses_in(f.get('poses', 24), shot['first'], shot['last']), bool(f.get('still_faces')), f.get('wears', {}))
