"""Lets the dance tool fill in the movement between the key poses. fill.py MODULE TRIES STEPS -> media/dance/raw/MODULE_WHO_PIECE_TRY.npz
The tool normally also reads words, through a text model that needs a licence. We give it no words: a stand-in returns zeros."""
import importlib, json, os, pathlib, sys, time
TOOL = pathlib.Path(os.environ.get('KIMODO_DIR', pathlib.Path.home() / '.cache/prem-thambena/tools/kimodo')); HERE = pathlib.Path(__file__).resolve()
os.environ.setdefault('CHECKPOINT_DIR', str(TOOL / 'weights')); os.environ.setdefault('HF_HUB_OFFLINE', '1')
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1]), str(TOOL / 'src')]
import numpy as np
from clean import keyed, wholly
from pose import NAMES, keys


def asked(C, who, a, b):
    """what the tool has to hit in one piece, and how far the piece's start lies from the tool's own start (always the origin)"""
    f0 = C.frame_of(a); full = keys([(f - f0, p, (0, 0)) for f, p in keyed(C, who) if f0 <= f <= C.frame_of(b)]); start = np.array(full[0]['smooth_root_2d'][0]) if full[0]['frame_indices'][0] == 0 else np.zeros(2)
    land = [(C.frame_of(t) - f0, p, (0, 0)) for t, p in C.LANDS[who] if a < t < b]
    if land: q = keys(land)[0]; full += [dict(q, type='left-foot'), dict(q, type='right-foot')]
    for k in full:
        k['root_positions'] = [[r[0] - start[0], r[1], r[2] - start[1]] for r in k['root_positions']]; k['smooth_root_2d'] = [[r[0], r[2]] for r in k['root_positions']]
    return full, start


if __name__ == '__main__':
    import torch
    from kimodo.constraints import load_constraints_lst
    from kimodo.model.load_model import load_model

    class NoWords(torch.nn.Module):
        def forward(self, texts): return torch.zeros(len(texts), 1, 4096), [0] * len(texts)

    C = importlib.import_module(sys.argv[1]); tries, steps = int(sys.argv[2]), int(sys.argv[3]); out = HERE.parents[2] / 'media/dance/raw'; out.mkdir(parents=True, exist_ok=True); names77 = None
    model = load_model('Kimodo-SOMA-RP-v1.2', device='cuda', text_encoder=NoWords()); torch.manual_seed(7); jobs = []
    from kimodo.skeleton.definitions import SOMASkeleton77
    order = [n for n, _ in SOMASkeleton77.bone_order_names_with_parents]; pick = [order.index(n) for n in NAMES]
    for who in C.WHO:
        for a, b in C.PIECES:
            if wholly(C, a, b): continue
            want, start = asked(C, who, a, b); f = out / f'asked_{C.NAME}_{who}_{a:g}.json'; f.write_text(json.dumps(want)); jobs += [(who, a, i, C.frame_of(b) - C.frame_of(a) + 1, f, start) for i in range(tries)]
    jobs.sort(key=lambda j: j[3]); t = time.time()
    for s in range(0, len(jobs), 6):
        J = jobs[s:s + 6]; o = model([''] * len(J), [j[3] for j in J], num_denoising_steps=steps, constraint_lst=[load_constraints_lst(str(j[4]), model.skeleton) for j in J], cfg_weight=[2.0, 2.0], cfg_type='separated', return_numpy=True, post_processing=False, progress_bar=lambda x: x)
        for i, (who, a, k, n, _, start) in enumerate(J):
            root = o['root_positions'][i][:n].copy(); root[:, [0, 2]] += start; np.savez(out / f'{C.NAME}_{who}_{a:g}_{k}.npz', local30=o['local_rot_mats'][i][:n][:, pick], root=root)
        print(f'{s + len(J)} of {len(jobs)}, {time.time() - t:.0f} s', flush=True)
