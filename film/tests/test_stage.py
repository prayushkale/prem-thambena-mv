import json, os, pathlib, subprocess, sys, tempfile, unittest
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(FILM))
import numpy as np
from PIL import Image
import shots, song
READY = all((shots.MODELS / f'{w}.glb').exists() for w in ('aboli', 'mogra')) and all(shots.motion('chorus1_b', w).exists() for w in ('aboli', 'mogra')) and (shots.MODELS / 'turntable.glb').exists()

RIDE = next(s for s in shots.read() if s['camera']['rides'] and s['first'] <= song.picture_of(30, 10) <= s['last']); R, N = RIDE['id'], RIDE['first']          # a shot that rides and holds the beat on which both look into the lens


class WithoutBlender(unittest.TestCase):
    def test_blender_makes_no_object(self):
        for name in ('stage.py', 'woman.py', 'room.py', 'camera.py'):
            text = (FILM / name).read_text()
            for word in ('from_pydata', 'primitive_', 'bmesh', "'NODES'", 'data.meshes.new', 'data.curves.new', 'metaballs'): self.assertNotIn(word, text, name)

    def test_the_fingerprint_covers_every_file(self):
        f = shots.film(); s = shots.read()[0]; files = {p.name for p in shots.inputs(s, f)}; self.assertLessEqual({'stage.py', 'woman.py', 'room.py', 'camera.py', 'arm.py', 'song.py', 'body.py', 'look.py', 'express.py', s['dance'] + '.py', 'pose.py', 'turntable.glb', 'label.png', 'hang.py', 'pallu_aboli.png', 'pallu_mogra_gold.png', 'bun.glb', 'braid.glb', 'pallu.glb', 'bangles.glb', 'ghungroo.glb', 'aboli.glb', 'mogra.glb', f"{s['dance']}_aboli.npz", f"{s['dance']}_mogra.npz"}, files)

    def test_a_changed_shot_gets_a_new_folder_and_the_others_keep_theirs(self):
        with tempfile.TemporaryDirectory() as d:
            w = {}
            for who in ('aboli', 'mogra'): w[who] = str(pathlib.Path(d) / f'{who}.glb'); pathlib.Path(w[who]).write_bytes(who.encode())
            f = dict(shots.film(), women=w); a, b = shots.read()[:2]; one, two = shots.folder(a, f, 640, 16), shots.folder(b, f, 640, 16); c = json.loads(json.dumps(a)); c['camera']['lens'] += 1
            self.assertNotEqual(shots.folder(c, f, 640, 16), one); self.assertEqual(shots.folder(b, f, 640, 16), two); self.assertNotEqual(shots.folder(a, f, 641, 16), one); self.assertNotEqual(shots.folder(a, dict(f, poses=6), 640, 16), one)
            pathlib.Path(w['aboli']).write_bytes(b'another body'); self.assertNotEqual(shots.folder(a, f, 640, 16), one)


@unittest.skipUnless(READY, 'the two women, their dance or the room is not on this computer')
class WithBlender(unittest.TestCase):
    def film(self, d, *args, change=lambda f: None, **env):
        f = json.loads(shots.FILE.read_text()); f['women'] = {w: str(shots.MODELS / f'{w}.glb') for w in ('aboli', 'mogra')}; change(f); p = pathlib.Path(d) / 'film.json'; p.write_text(json.dumps(f)); r = subprocess.run(['blender', '-b', '-t', '4', '--factory-startup', '-P', str(FILM / 'stage.py'), '--', *args, f'film={p}', f'out={d}/pictures'], capture_output=True, text=True, timeout=300, env={**os.environ, **env})
        return r.returncode, [l[2:] for l in r.stdout.splitlines() if l.startswith('T ')], r.stdout[-1500:] + r.stderr[-1500:]

    def test_the_same_picture_twice_looks_the_same_and_her_bones_are_where_the_dance_says(self):
        with tempfile.TemporaryDirectory() as d:
            shot = [[R, '160', '8', f'{N},{N + 1},'], [R, '160', '8', f'{N + 1},']]; seen = []
            for a in shot:
                code, said, text = self.film(d, *a); self.assertEqual(code, 0, text); last = pathlib.Path(said[-1].split(' ', 2)[2]) / f'{N + 1:05d}.png'; seen.append(np.array(Image.open(last))); last.unlink()
            self.assertLessEqual(abs(seen[0].astype(int) - seen[1]).max(), 2); self.assertGreater(seen[0].std(), 15)

    def test_eyes_and_lids_move_in_the_film(self):
        def near(f): next(s for s in f['shots'] if s['id'] == R)['camera'].update(eye=[[-.108, -.250, .140]] * 2, look=[[-.117, 0, .138]] * 2, lens=170, stop=11, focus='aboli')          # her face fills the picture
        with tempfile.TemporaryDirectory() as d:
            n = song.picture_of(30, 1 + 9) + 3; code, said, text = self.film(d, R, '240', '16', f'{n},', change=near); self.assertEqual(code, 0, text); a = np.array(Image.open(pathlib.Path(said[-1].split(' ', 2)[2]) / f'{n:05d}.png').convert('RGB')).astype(int)
            code, said, text = self.film(d, R, '240', '16', f'{n},', change=lambda f: (near(f), f.update(still_faces=True))); self.assertEqual(code, 0, text); b = np.array(Image.open(pathlib.Path(said[-1].split(' ', 2)[2]) / f'{n:05d}.png').convert('RGB')).astype(int); self.assertGreater(abs(a - b).max(), 25); self.assertLess((abs(a - b).max(2) > 12).mean(), .05)          # only a small part of the picture is different

    def test_a_held_pose_is_there_before_the_lens_opens(self):
        code = "import sys; sys.path[:0] = [%r]; import bpy, numpy as np, room; o = bpy.data.objects.new('x', None); room.keys(o, 100, {'location': np.arange(18.).reshape(6, 3)}, np.array([0, 0, 2, 2, 4, 5])); print('T', [o.animation_data.action.fcurves[0].evaluate(f) if hasattr(o.animation_data.action, 'fcurves') else o.animation_data.action.layers[0].strips[0].channelbags[0].fcurves[0].evaluate(f) for f in (100, 101.4, 101.6, 103.4, 103.6, 104.4, 104.6)])" % str(FILM)
        r = subprocess.run(['blender', '-b', '--factory-startup', '--python-expr', code], capture_output=True, text=True, timeout=120); self.assertIn('T [0.0, 0.0, 6.0, 6.0, 12.0, 12.0, 15.0]', r.stdout, r.stdout[-600:] + r.stderr[-900:])

    def test_a_dance_older_than_her_body_or_too_short_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            other = pathlib.Path(d) / 'aboli.glb'; b = bytearray((shots.MODELS / 'aboli.glb').read_bytes()); n = int.from_bytes(b[12:16], 'little'); g = json.loads(b[20:20 + n]); at = 28 + n + g['bufferViews'][g['accessors'][g['meshes'][0]['primitives'][0]['attributes']['POSITION']]['bufferView']].get('byteOffset', 0); b[at] ^= 1; other.write_bytes(b)          # one point of her skin a hair further
            code, said, text = self.film(d, R, '160', '8', f'{N},', change=lambda f: f['women'].update(aboli=str(other))); self.assertEqual(code, 2, text); self.assertIn("aboli's dance file is older", said[-1])
            code, said, text = self.film(d, 'far', '160', '8', change=lambda f: f['shots'].append(dict(next(s for s in f['shots'] if s['id'] == R), id='far', **{'from': [60, 1], 'to': [60, 2]}))); self.assertEqual(code, 2, text); self.assertIn("aboli's dance goes from picture", said[-1])

    def test_a_camera_that_runs_into_something_is_refused(self):
        def far(f): next(s for s in f['shots'] if s['id'] == R)['camera'].update(rides=False, eye=[[.43, .10, .15]] * 2)          # into the standing lamp
        with tempfile.TemporaryDirectory() as d: code, said, text = self.film(d, R, '160', '8', f'{N},', change=far); self.assertEqual(code, 2, text); self.assertIn(f'The camera of {R} runs into', said[-1])

    def test_without_a_graphics_card_it_says_so_and_stops(self):
        with tempfile.TemporaryDirectory() as d: code, said, text = self.film(d, R, '160', '8', f'{N},', CUDA_VISIBLE_DEVICES='-1'); self.assertEqual(code, 3, text); self.assertIn('graphics card', said[-1])


if __name__ == '__main__':
    unittest.main()
