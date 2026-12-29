import json, pathlib, shutil, subprocess, sys, tempfile, unittest, unittest.mock
FILM = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(FILM))
import numpy as np
sys.path.insert(0, str(FILM / 'dance'))
import arm, floors, fugdi, sheet, shots, song


class Shots(unittest.TestCase):
    def test_a_camera_that_follows_half_sees_the_room_turn_half_as_fast(self):
        place = dict(eye=[[0, -.4, .1]] * 2, look=[[0, 0, .09]] * 2); at = lambda r, p: shots.lens(dict(first=1417, last=1464, camera=dict(place, rides=r)), p); way = lambda r: abs(np.diff(np.unwrap([np.arctan2(*(at(r, p) - arm.MIDDLE)[[1, 0]]) for p in range(1417, 1465)]))).sum()
        self.assertAlmostEqual(way(.5) / way(True), .5, delta=.01); self.assertAlmostEqual(np.linalg.norm(at(.5, 1441) - at(True, 1441)), 0, places=3)          # halfway through the shot both stand at the same place

    def test_a_camera_that_rides_with_the_pair_turns_as_they_do_at_every_moment(self):
        f = floors.FLOORS['doorstep']; shot = dict(floor='doorstep', dance='fugdi', first=4500, last=4560, camera=dict(rides='pair', eye=[[.2, -.1, .15]] * 2, look=[[0, 0, .1]] * 2)); own = []
        for n in np.arange(4500, 4560, .5):
            p = f.path('mogra', song.beat_at(n, fugdi.BAR), fugdi.PATH['mogra']); d = shots.lens(shot, n) - f.middle; a = np.radians(p[2]); own.append([np.cos(a) * d[0] + np.sin(a) * d[1] - (np.cos(a) * p[0] + np.sin(a) * p[1]), np.cos(a) * d[1] - np.sin(a) * d[0] - (np.cos(a) * p[1] - np.sin(a) * p[0]), d[2]])
        self.assertLess(np.ptp(own, axis=0).max(), .002); self.assertGreater(np.ptp([shots.lens(shot, n) for n in range(4500, 4560)], axis=0)[:2].max(), .3)          # and it goes a long way round

    @unittest.skipUnless(shutil.which('blender'), 'no Blender')
    def test_the_ride_glides_with_24_poses_a_second_and_steps_with_held_ones(self):
        code = """import sys; sys.path.insert(0, %r); import bpy, numpy as np, camera, shots
S = bpy.context.scene; s = dict(id='a', floor='doorstep', dance='fugdi', first=4500, last=4520, camera=dict(rides='pair', eye=[[.2, -.1, .15]] * 2, look=[[0, 0, .1]] * 2, lens=50, stop=4, focus=0))
def at(o, f): S.frame_set(int(f // 1), subframe=float(f %% 1)); return np.array(o.matrix_world.translation)
o = camera.place([s], None)[0][1]; glide = max(np.linalg.norm(at(o, f) - shots.lens(s, f)) for f in (4500, 4509.6, 4510, 4510.4, 4520.4))
s['id'] = 'b'; o = camera.place([s], None, poses=12)[0][1]; held = max(np.linalg.norm(at(o, f) - shots.lens(s, 4510)) for f in (4509.6, 4510, 4511, 4511.4))
s['id'] = 'c'; s['camera']['focus'] = 'look'; o = camera.place([s], None)[0][1]; S.frame_set(4500); sharp = abs(o.data.dof.focus_distance - np.linalg.norm([.2, -.1, .05])) < .001
print('T', glide < .001, held < .001, np.linalg.norm(at(o, 4512) - at(o, 4510)) > .01, sharp)""" % str(FILM)
        r = subprocess.run(['blender', '-b', '--factory-startup', '-t', '3', '--python-expr', code], capture_output=True, text=True, timeout=120); self.assertIn('T True True True True', r.stdout, r.stdout[-600:] + r.stderr[-900:])

    def test_every_cut_is_on_a_beat_or_on_a_hit_of_the_band(self):
        hits = [[35, 3.5], [35, 4.5]]                       # measured in the song: three hits, at 35.3.5, 35.4 and 35.4.5, with silence in between
        for s in json.loads((FILM / 'film.json').read_text())['shots']:
            for bar, beat in (q for q in (s['from'], s['to']) if not isinstance(q, str)): self.assertTrue(beat in (1, 2, 3, 4) or [bar, beat] in hits, s['id'])

    def test_shots_are_long_enough_to_read_and_change_their_size(self):
        a = shots.read(drafts=True); beats = lambda s: (s['last'] + 1 - s['first']) / song.FPS / song.BEAT
        for s in a:
            n, sung = beats(s), any(song.picture_of(x) <= s['first'] < song.picture_of(y) for x, y in ((30, 37), (54, 60), (82, 101)))
            if s['id'] not in ('c1j', 'c1k', 'c1l', 'c1m', 'n07'): self.assertGreater(n, 1.9, s['id'])
            self.assertLess(n, 5.1 if sung else 8.1, s['id'])
        for s, t, u in zip(a, a[1:], a[2:]): self.assertGreater(len({s['size'], t['size'], u['size']}), 1, u['id'])

    def test_every_dance_is_on_its_own_floor(self):
        for s in shots.read(): shots.right_floor(s)

    def test_shots_join_without_gap_or_overlap(self):
        a = shots.read(drafts=True); self.assertEqual((a[0]['first'], a[-1]['last'] + 1), (0, song.PICTURES))
        for s, t in zip(a, a[1:]): self.assertEqual(s['last'] + 1, t['first'], (s['id'], t['id']))
        self.assertEqual(len({s['id'] for s in a}), len(a))

    def test_chorus_1_starts_and_ends_with_the_song(self):
        a = [s for s in shots.read() if s['id'].startswith('c1')]; self.assertEqual(a[0]['first'], song.picture_of(30)); self.assertEqual(a[-1]['last'] + 1, song.picture_of(37))

    def test_a_riding_camera_stays_clear_of_the_showcase(self):
        for s in shots.read():
            if s['camera']['rides']:
                for eye in s['camera']['eye']: self.assertLessEqual((eye[0] ** 2 + eye[1] ** 2) ** .5, .39, s['id'])          # once per turn it passes the corner

    def test_a_held_pose_lasts_two_pictures_and_never_across_a_cut(self):
        plan = [dict(first=105, last=109), dict(first=110, last=116)]; self.assertIsNone(shots.held(plan, 100, 20, 24)); h = shots.held(plan, 100, 20, 12) + 100
        self.assertEqual(h.tolist(), [100, 100, 102, 102, 104, 105, 105, 107, 107, 109, 110, 110, 112, 112, 114, 114, 116, 117, 117, 119])

    def test_from_the_switch_on_every_picture_has_its_own_pose(self):
        plan = [dict(first=100, last=119)]; h = shots.held(plan, 100, 12, [[0, 12], [107, 24]]) + 100
        self.assertEqual(h.tolist(), [100, 100, 102, 102, 104, 104, 106, 107, 108, 109, 110, 111]); self.assertIsNone(shots.held(plan, 108, 8, [[0, 12], [107, 24]])); self.assertIsNone(shots.held(plan, 100, 8, 24))

    def test_the_dolls_come_alive_on_the_word_smile(self):
        self.assertEqual(shots.film()['poses'], [[0, 12], [song.picture_of(77, 2.5), 24]]); self.assertEqual(song.picture_of(77, 2.5), 3716)

    def test_a_shot_on_one_side_of_the_switch_keeps_its_fingerprint(self):
        f = shots.film(); a = {s['id']: s for s in shots.read()}; folder = lambda i, poses: shots.folder(a[i], dict(f, poses=poses), 640, 16)
        for i, rate in (('f05', 12), ('f06', None), (next(iter(a)), 12)):
            if rate: self.assertEqual(folder(i, f['poses']), folder(i, rate), i)
            else: self.assertNotIn(folder(i, f['poses']), (folder(i, 12), folder(i, 24)))
        after = next(s for s in a.values() if s['first'] >= 3716); self.assertEqual(folder(after['id'], f['poses']), folder(after['id'], 24))

    def test_the_film_can_start_and_end_with_the_song(self):
        with tempfile.TemporaryDirectory() as d:
            f = pathlib.Path(d) / 'film.json'; f.write_text(json.dumps(dict(shots=[{'id': 'a', 'from': 'start', 'to': [2, 1]}, {'id': 'b', 'from': [2, 1], 'to': 'end'}]))); a, b = shots.read(f, drafts=True); self.assertEqual((a['first'], a['last'] + 1, b['last'] + 1), (0, b['first'], song.PICTURES))

    def test_a_shot_depends_only_on_what_can_be_seen_in_it(self):
        f = shots.film(); base = shots.read()[0]; names = lambda floor, dance: {p.name for p in shots.inputs(dict(base, floor=floor, dance=dance), f)}
        for floor, dance, seen in (('record', 'chorus1_b', {'push.py'}), ('doorstep', 'doorstep', {'fugdi.py'}), ('mirror', 'mirror', {'mirror.py'}), ('speaker', 'speaker', {'speaker.py'})):
            got = names(floor, dance); self.assertLessEqual(seen | {'moves.py', 'arm.py', 'song.py', 'pose.py'}, got, floor); self.assertFalse(got & ({'push.py', 'fugdi.py', 'mirror.py', 'speaker.py'} - seen), floor)
        self.assertIn('fugdi.py', names('mirror', 'fugdi'))          # a shot's own dance always counts

    def test_a_shot_depends_on_the_things_its_scene_brings_along(self):
        f = shots.film(); base = shots.read()[0]; names = lambda floor, dance: {p.name for p in shots.inputs(dict(base, floor=floor, dance=dance), f)}
        for floor, dance, model in (('label', 'needle', 'glass.glb'), ('deck', 'push', 'marigold.glb'), ('doorstep', 'flower', 'flower.glb'), ('lantern', 'lantern', 'flower.glb')): self.assertLessEqual({'props.py', model}, names(floor, dance), dance)
        self.assertFalse({'flower.glb', 'glass.glb'} & names('mirror', 'mirror'))
        self.assertIn("props.place(plan[0]['dance'], plan[0]['floor'], every", (FILM / 'stage.py').read_text())

    def test_a_shot_without_dancers_needs_no_dance(self):
        f = shots.film(); a = {s['id']: s for s in shots.read()}
        for i in ('k04', 'k05', 'k09', 'z01', 'z02'):
            names = {p.name for p in shots.inputs(a[i], f)}; self.assertEqual(a[i]['cast'], []); self.assertFalse([n for n in names if n.startswith(a[i]['dance']) and n.endswith(('.npz', '.py')) and n != 'doorstep.py'], i); self.assertNotIn('aboli.glb', names, i)

    def test_the_powder_on_the_doorstep_depends_on_every_dance_that_has_laid_it(self):
        f = shots.film(); a = {s['id']: s for s in shots.read()}
        with tempfile.TemporaryDirectory() as d, unittest.mock.patch.object(shots, 'MEDIA', pathlib.Path(d)):
            (pathlib.Path(d) / 'motion').mkdir()
            for dance, first in (('doorstep', 2855), ('flower', 3438), ('fugdi', 4214)):
                for w in f['women']: np.savez(shots.motion(dance, w), first=first)
            def laid(i, **k): s = dict(a[i], **k); return {p.name.split('_')[0] for p in shots.inputs(s, f) if p.parent.name == 'motion'}
            self.assertEqual(laid('d01'), {'doorstep'})          # nothing that comes later
            self.assertEqual(laid('d17'), {'doorstep', 'flower'})          # they sit down for the flower dance before the shot is over
            self.assertEqual(laid('f06'), {'doorstep', 'flower'})
            self.assertEqual(laid('g01'), {'fugdi'})          # the floor was set in order while nobody looked
            self.assertEqual(laid('f06', last=3800), {'doorstep', 'flower', 'fugdi'})          # in order already: the whirl's feet are asked for
            self.assertEqual(laid('m01'), {'mirror'})

    def test_the_sheet_takes_the_pictures_of_this_state_and_no_newer_ones_of_another(self):
        f = shots.film(); s = shots.read()[0]
        with tempfile.TemporaryDirectory() as d:
            right = shots.folder(s, f, '640', '20', d) / '00007.png'; other = right.parents[1] / 'other' / right.name
            for p in (right, other): p.parent.mkdir(parents=True); p.write_bytes(b'')
            self.assertEqual(sheet.picture(s, f, 7, '640', '20', d), right)
            right.unlink()
            with self.assertRaisesRegex(SystemExit, s['id']): sheet.picture(s, f, 7, '640', '20', d)

    def test_a_shot_of_one_woman_depends_on_the_other_too(self):          # she may look at her
        s, f = shots.read()[0], shots.film(); names = {p.name for p in shots.inputs(dict(s, cast=['aboli']), f)}; self.assertLessEqual({'mogra.glb', s['dance'] + '_mogra.npz'}, names)

    @unittest.skipUnless(shutil.which('blender'), 'no Blender')
    def test_what_is_not_filmed_is_not_in_the_way_of_the_lens(self):
        code = """import sys; sys.path.insert(0, %r); import bpy, camera
def thing(name, group=None):
    me = bpy.data.meshes.new(name); me.from_pydata([(-1, -1, 0), (1, -1, 0), (0, 1, 0)], [], [(0, 1, 2)]); o = bpy.data.objects.new(name, me); c = bpy.context.scene.collection
    if group: c = bpy.data.collections.new(group); bpy.context.scene.collection.children.link(c)
    c.objects.link(o); return o
[bpy.data.objects.remove(o) for o in list(bpy.data.objects)]; s = [dict(id='a', first=0, last=1, camera=dict(rides=False, eye=[[0, 0, .01]] * 2))]; said = []
o = thing('curtain'); said.append(bool(camera.in_the_way(s))); o.hide_render = True; said.append(bool(camera.in_the_way(s)))
thing('burst_gold'); thing('spark', 'firework_gold'); thing('wheel', 'chakri_sparks'); said.append(bool(camera.in_the_way(s)))
for m in ('powder_grains', 'powder_map'): thing(m + '_thing').data.materials.append(bpy.data.materials.new(m))
said.append(bool(camera.in_the_way(s))); print('T', said)""" % str(FILM)
        r = subprocess.run(['blender', '-b', '--factory-startup', '-t', '3', '--python-expr', code], capture_output=True, text=True, timeout=120); self.assertIn('T [True, False, False, False]', r.stdout, r.stdout[-600:] + r.stderr[-900:])

    def test_any_change_gives_another_fingerprint(self):
        with tempfile.TemporaryDirectory() as d:
            f, g = pathlib.Path(d) / 'a.glb', pathlib.Path(d) / 'b.py'; f.write_bytes(b'1'); g.write_bytes(b'2'); a = shots.fingerprint([f, g], 1280, 48)
            self.assertEqual(a, shots.fingerprint([g, f], 1280, 48)); self.assertNotEqual(a, shots.fingerprint([f, g], 1920, 48)); f.write_bytes(b'3'); self.assertNotEqual(a, shots.fingerprint([f, g], 1280, 48))

    def test_one_wrong_reading_does_not_change_the_fingerprint(self):
        with tempfile.TemporaryDirectory() as d:
            f = pathlib.Path(d) / 'a.glb'; f.write_bytes(b'1'); right = shots.fingerprint([f], 1); real, n = pathlib.Path.read_bytes, []
            def flaky(p): n.append(p); return b'0' if len(n) == 1 else real(p)
            with unittest.mock.patch.object(pathlib.Path, 'read_bytes', flaky): self.assertEqual(shots.fingerprint([f], 1), right)
            self.assertEqual(len(n), 3)


if __name__ == '__main__':
    unittest.main()
