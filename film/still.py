"""One photo of the room, for checking a model. No dancers.
blender -b --factory-startup -P still.py -- OUT.png WIDTH SAMPLES VIEW [FLOOR] [PICTURE]   VIEW: a name below, or x,y,z,x,y,z,lens,stop,focus (eye, look)"""
import pathlib, sys
import bpy
from mathutils import Vector
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import props, room, shots
VIEWS = dict(room=(-.16, -1.62, .70, -.10, .10, .385, 34, 4.0, 1.66), table=(.36, -.74, .36, .02, .0, .10, 48, 3.2, .80), treasures=(-.90, -.02, .60, -.94, .42, .49, 55, 5.6, .46), stand=(-.94, -.36, .60, -.94, .33, .585, 40, 2.8, .72), lining=(-1.06, .02, .66, -.98, .46, .64, 60, 8, .44), window=(.55, -.2, .95, .62, 1.6, 1.05, 50, 11, 5.0),
             low=(.02, -.62, .115, 0, .2, .115, 30, 4.0, .62), above=(0, -.30, 1.05, 0, .06, 0, 32, 5.6, 1.05), door=(-.35, -1.35, .55, 0, .4, .42, 32, 4.0, 1.5),
             glass=(.40, -.60, .14, .50, .30, .20, 28, 4.0, .66), sky=(.45, -.50, .62, .47, .10, 0, 28, 5.6, .84),
             needle=(.02, -.38, .50, .06, .0, .11, 45, 5.6, .55), breath=(.47, -.23, .20, .48, -.055, .012, 60, 5.6, .26), chakri=(.34, -.36, .22, .18, -.02, .0, 55, 4.0, .39),
             eyes=(.80, .06, .545, .80, .80, .545, 45, 2.8, .74), down=(1.14, .56, 1.02, .95, 2.6, -1.9, 24, 8, 3.0),
             writing=(0, -.04, .70, 0, -.001, 0, 36, 8, .70), grains=(.03, -.15, .055, -.03, 0, .004, 60, 5.6, .165), up=(.66, .28, .38, .82, .80, .66, 35, 4.0, .58))
out, width, samples, view, *floor = sys.argv[sys.argv.index('--') + 1:]; v = VIEWS.get(view) or tuple(float(x) for x in view.split(','))
try: room.open_room(int(width), int(width) * 9 // 16, int(samples), room.floors.FLOORS[floor[0] if floor else 'record'])
except room.NoCard as e: print('T', e); sys.exit(3)
S = bpy.context.scene; o = bpy.data.objects.new('still', bpy.data.cameras.new('still')); S.collection.objects.link(o); S.camera = o; eye, look = Vector(v[:3]), Vector(v[3:6]); o.location = eye; o.rotation_euler = (look - eye).to_track_quat('-Z', 'Y').to_euler()
d = o.data; d.lens = v[6]; d.clip_start = .01; d.dof.use_dof = True; d.dof.aperture_fstop = v[7]; d.dof.focus_distance = v[8]; S.render.image_settings.file_format = 'PNG'; S.render.filepath = str(pathlib.Path(out).resolve()); n = int(floor[1]) if len(floor) > 1 else 0
here = next((s['dance'] for s in shots.read(drafts=True) if s['first'] <= n <= s['last'] and s['floor'] == (floor[0] if floor else 'record')), None)
if here and all(shots.motion(here, w).exists() for w in ('aboli', 'mogra')): props.place(here, floor[0] if floor else 'record')          # the flower, his glass, the garland of that scene
room.flicker(n, dance=here); S.frame_set(n); bpy.ops.render.render(write_still=True); print('T done')
