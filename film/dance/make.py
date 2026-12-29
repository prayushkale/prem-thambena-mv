"""Everything between the key poses and a dance on both real bodies, without anybody watching: fill, clean, wear, grip, swing. Prints a few lines at the end.
make.py MODULE [from=clean]   needs the graphics card for the first step only; waits for its turn there"""
import importlib, pathlib, subprocess, sys, time
HERE = pathlib.Path(__file__).resolve().parent; FILM = HERE.parent; MEDIA = FILM.parent / 'media'; sys.path[:0] = [str(HERE), str(FILM)]
import song
STEPS = ('fill', 'clean', 'wear', 'grip', 'swing')


def pictures(C):
    """the first and last picture this dance can cover"""
    return song.picture_of(C.BAR, 1 - C.LEAD) + 1, song.picture_of(C.BAR, 1 + C.LAST) - 1


def commands(name, first, last, start='fill'):
    """-> [(step, [commands of this step])]"""
    py, body = sys.executable, lambda w: f'../media/models/{w}.glb'; W = ('aboli', 'mogra')
    all_ = dict(fill=[['sh', 'gpu.sh', 'long', py, 'dance/fill.py', name, '12', '100']], clean=[[py, 'dance/clean.py', name]], wear=[[py, 'wear.py', name, w, body(w), str(first), str(last)] for w in W], grip=[[py, 'grip.py', name]], swing=[[py, 'swing.py', name, w, body(w)] for w in W])
    turn = ['sh', 'gpu.sh', 'long']; return [(s, [c if c[:2] == turn[:2] else turn + c for c in all_[s]]) for s in STEPS[STEPS.index(start):]]          # every step waits its turn: one heavy job at a time


if __name__ == '__main__':
    name = sys.argv[1]; start = next((a.split('=')[1] for a in sys.argv[2:] if a.startswith('from=')), 'fill'); logs = MEDIA / 'dance/log'; logs.mkdir(parents=True, exist_ok=True)
    for step, group in commands(name, *pictures(importlib.import_module(name)), start):
        t = time.time(); files = [logs / f'{name}_{step}_{i}.log' for i in range(len(group))]; codes = [subprocess.run(c, cwd=FILM, stdout=open(f, 'w'), stderr=subprocess.STDOUT).returncode for c, f in zip(group, files)]
        for f, c in zip(files, codes): print(step, 'ok' if c == 0 else f'FAILED ({f})', f'{time.time() - t:.0f}s |', ([l for l in f.read_text().strip().splitlines() if not l.startswith('cool.py')] or [''])[-1][:200], flush=True)
        if any(codes): sys.exit(1)
