"""A contact sheet: two test pictures of every shot. sheet.py OUT.jpg SHOTS [WIDTH SAMPLES] [at=.25,.8]"""
import pathlib, subprocess, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import shots
STILLS = shots.MEDIA / 'stills'


def numbers(plan, at): return [(s['id'], s['first'] + int((s['last'] - s['first']) * u)) for s in plan for u in at]


def picture(shot, f, n, width, samples, root=STILLS):
    """this picture as stage.py files it for the shot as it is now; folders of other states lie beside it"""
    p = shots.folder(shot, f, width, samples, root) / f'{n:05d}.png'
    if not p.exists(): sys.exit(f"Shot {shot['id']}: picture {n} is missing, {p}")
    return p


if __name__ == '__main__':
    from PIL import Image, ImageDraw
    opt = dict(a.split('=') for a in sys.argv[1:] if '=' in a); out, names, *size = [a for a in sys.argv[1:] if '=' not in a]; width, samples = size or ('640', '20'); at = [float(x) for x in opt.get('at', '.25,.8').split(',')]
    plan = [s for s in shots.read() if s['id'] in names.split(',')]; of = {s['id']: s for s in plan}; N = numbers(plan, at); film = shots.film(); r = subprocess.run(['sh', 'gpu.sh', 'small', 'blender', '-b', '--factory-startup', '-t', '3', '-P', 'stage.py', '--', names, width, samples, ''.join(f'{n},' for _, n in N), f'out={STILLS}'], cwd=shots.FILM, capture_output=True, text=True); ims = []
    if r.returncode or not N: sys.exit('\n'.join(l for l in (r.stdout + r.stderr).splitlines() if l.startswith('T ') or 'Error' in l)[-1500:] or 'nothing was filmed')
    for i, n in N:
        im = Image.open(picture(of[i], film, n, width, samples)).convert('RGB'); im.thumbnail((480, 270)); ImageDraw.Draw(im).text((6, 4), f'{i} {n}', fill='yellow', font_size=18); ims.append(im)
    w, h = ims[0].size; S = Image.new('RGB', (w * 4, h * -(-len(ims) // 4))); [S.paste(im, (i % 4 * w, i // 4 * h)) for i, im in enumerate(ims)]; S.save(out, quality=88); print(out, len(ims), 'pictures')
