"""Flat pictures of a face with a measuring grid, to read her marks from: seen straight from the front, no perspective.
maps.py FOLDER                         -> FOLDER/whole.jpg. Read the middles of her two eyes there, then
maps.py FOLDER start R_SIDE,R_UP L_SIDE,L_UP OUT.json   writes her frame (place, size, direction) into a new marks file
maps.py FOLDER MARKS.json              -> FOLDER/eyeR.jpg, eyeL.jpg, mouth.jpg, face.jpg in face units, colours left, shape right, with the marks drawn in once they exist
FOLDER comes from open.py. R is her own right eye, on the left of the picture."""
import json, pathlib, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from face import LINE
APART, DEEP = 43.5, 46.                                     # face units: between her eyes' middles, and how far their surface lies out
WINDOWS = dict(face=(0, 858, 130, 10), eyeR=(-21.75, LINE, 32, 2), eyeL=(21.75, LINE, 32, 2), mouth=(0, 828, 60, 4))          # middle sideways and up, width, grid


def frame(D, right, left):
    """her eyes' middles, (sideways, up) in thousandths of the file's unit -> how the file's places become face units"""
    turn = D['turn']; P = D['P'] @ turn.T * 1000; r, l = np.array(right, float), np.array(left, float); s = APART / (l[0] - r[0]); deep = [np.sort(P[np.linalg.norm(P[:, 1:] - m, axis=1) < 6 / s, 0])[-12:].mean() for m in (r, l)]
    return dict(turn=turn.tolist(), scale=float(s * 1000), shift=[float(DEEP - np.mean(deep) * s), float(-(r[0] + l[0]) / 2 * s), float(LINE - (r[1] + l[1]) / 2 * s)])


def shoot(folder, f, windows):
    """films each window with Blender: colours only, and shape only"""
    job = pathlib.Path(folder) / 'job.json'; job.write_text(json.dumps(dict(source=(pathlib.Path(folder) / 'original.txt').read_text(), out=str(pathlib.Path(folder).resolve()), frame=f, windows=windows))); r = subprocess.run(['blender', '-b', '--factory-startup', '-t', '3', '-P', str(HERE / 'shoot.py'), '--', str(job)], capture_output=True, text=True, timeout=300); job.unlink()
    if 'T done' not in r.stdout: raise SystemExit('Blender could not film the face: ' + r.stdout[-600:] + r.stderr[-300:])


def draw(folder, name, window, marks=None):
    """puts the grid and the marks over the two pictures"""
    y0, z0, w, step = window; ims = []
    for kind in ('paint', 'clay'):
        im = Image.open(pathlib.Path(folder) / f'{name}_{kind}.png').convert('RGB'); d = ImageDraw.Draw(im); n = im.width; X, Y = lambda y: (y - y0) / w * n + n / 2, lambda z: n / 2 - (z - z0) / w * n
        for i in range(int(np.ceil((y0 - w / 2) / step)), int((y0 + w / 2) / step) + 1): d.line((X(i * step), 0, X(i * step), n), fill=(0, 255, 255) if i % 5 == 0 else (0, 120, 120)); d.text((X(i * step) + 2, 2), f'{i * step:g}', fill=(255, 255, 0))
        for i in range(int(np.ceil((z0 - w / 2) / step)), int((z0 + w / 2) / step) + 1): d.line((0, Y(i * step), n, Y(i * step)), fill=(0, 255, 255) if i % 5 == 0 else (0, 120, 120)); d.text((2, Y(i * step) + 1), f'{i * step:g}', fill=(255, 255, 0))
        for line, colour in marks or []:
            p = [(X(a), Y(b)) for a, b in line]; d.line(p, fill=colour, width=2) if len(p) > 1 else d.ellipse((p[0][0] - 4, p[0][1] - 4, p[0][0] + 4, p[0][1] + 4), outline=colour, width=2)
        ims.append(im)
    s = Image.new('RGB', (sum(i.width for i in ims), ims[0].height)); [s.paste(i, (sum(q.width for q in ims[:k]), 0)) for k, i in enumerate(ims)]; s.save(pathlib.Path(folder) / f'{name}.jpg', quality=92)


def drawn(K):
    """the marks as lines with a colour"""
    out = []
    for s in 'RL':
        e = K.get(s, {}); out += [(e[k], c) for k, c in (('cut_up', (255, 60, 60)), ('cut_lo', (255, 160, 60)), ('lid_up', (80, 255, 80)), ('lid_lo', (160, 255, 160))) if k in e]
        if e.get('wipe'): out.append((e['wipe'] + e['wipe'][:1], (255, 80, 255)))
    if 'mouth' in K: out.append((K['mouth']['line'], (255, 60, 60)))
    for k, both in (('cheek', 1), ('corner', 1)):
        if k in K: out += [([[g * K[k][0], K[k][1]]], (80, 255, 80)) for g in (-1, 1)]
    return out + [([[-60, K[k]], [60, K[k]]], (255, 255, 255)) for k in ('chin', 'brow') if k in K]


def main(folder, *a):
    D = np.load(pathlib.Path(folder) / 'body.npz')
    if not a: head = D['head'] @ D['turn'].T * 1000; w = float(np.linalg.norm(head[1] - head[0]) or 120) * 1.7; window = (float(head[0, 1]), float(head.mean(0)[2]), w, 10); shoot(folder, dict(turn=D['turn'].tolist(), scale=1000, shift=[0, 0, 0]), dict(whole=window)); draw(folder, 'whole', window)
    elif a[0] == 'start': right, left = ([float(x) for x in v.split(',')] for v in a[1:3]); pathlib.Path(a[3]).write_text(json.dumps(dict(frame=frame(D, right, left)), indent=1))
    else: K = json.loads(pathlib.Path(a[0]).read_text()); shoot(folder, K['frame'], WINDOWS); [draw(folder, n, w, drawn(K)) for n, w in WINDOWS.items()]


if __name__ == '__main__': main(*sys.argv[1:])
