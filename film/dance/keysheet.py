"""Draws a dance's key poses in plain grey, front and side, before the dance tool sees them. keysheet.py MODULE -> media/dance/look/MODULE_WHO.jpg"""
import importlib, pathlib, subprocess, sys, tempfile
import numpy as np
from PIL import Image, ImageDraw
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from figure import FACES, skin, to77
from pose import local, solve
C = importlib.import_module(sys.argv[1]); out = HERE.parents[1] / 'media/dance/look'; out.mkdir(parents=True, exist_ok=True); W, H, n = 200, 230, 13


def sheet(who):
    D = C.WHO[who]; S = [solve(p) for _, p in D]; R, P = to77(np.array([local(r) for r, _ in S]), np.array([p[0] for _, p in S]))
    with tempfile.TemporaryDirectory() as t:
        np.savez(f'{t}/v.npz', verts=skin(R, P), faces=FACES); subprocess.run(['blender', '-b', '--factory-startup', '-t', '3', '-P', str(HERE / 'grey.py'), '--', f'{t}/v.npz', f'{t}/p', str(W), str(H)], stdout=subprocess.DEVNULL, check=True)
        rows = -(-len(D) // n); im = Image.new('RGB', (W * n, H * rows * 2))
        for i, (beat, _) in enumerate(D):
            for s in (0, 1): im.paste(Image.open(f'{t}/p_{s}_{i:04d}.jpg'), (i % n * W, (i // n * 2 + s) * H))
            ImageDraw.Draw(im).text((i % n * W + 6, i // n * 2 * H + 5), f'{beat:g}', fill='yellow', font_size=20)
    im.save(out / f'{C.NAME}_{who}.jpg', quality=86); print(who, len(D), 'poses', im.size)


for who in C.WHO: sheet(who)
