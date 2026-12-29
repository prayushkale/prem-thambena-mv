"""stale.py   which dances were changed after their movement was worked out: one line each, nothing heavy"""
import importlib, pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
import numpy as np
import pose, shots


def state(name, media=shots.MEDIA):
    C = importlib.import_module(name); out = []
    for who in C.WHO:
        made, worn = media / f'dance/{name}_{who}.npz', media / f'motion/{name}_{who}.npz'
        if not made.exists(): out.append(f'{who}: never made'); continue
        d = np.load(made)
        if 'steps' not in d or str(d['steps']) != pose.steps(C, who): out.append(f'{who}: steps changed, run make.py {name} (from=clean if no piece needs new movement)')
        elif not worn.exists() or worn.stat().st_mtime < made.stat().st_mtime: out.append(f'{who}: run make.py {name} from=wear')
    return out


if __name__ == '__main__':
    for name in sorted({s['dance'] for s in shots.read(drafts=True) if s.get('dance')}): print(f'{name:10}', '; '.join(state(name)) or 'ok')
