"""One guarded job, with resumable silent sections and a single original audio track.
From a stable copy of film use sh gpu.sh long python3 finish.py smile|rough|seventh|final.
Use the same private RAM folder for the seventh-frame inspection and the final.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from PIL import Image
import join
import shots
import song


def scene(plan, shot):
    # Blender builds the cast from the whole selection, even on a one-frame retry.
    return [s for s in plan if (s['floor'], s['dance']) == (shot['floor'], shot['dance'])]


def batches(plan, limit=360):
    group = []
    for s in plan:
        if group and (s['floor'] != group[0]['floor'] or s['dance'] != group[0]['dance']
                      or s['last'] - group[0]['first'] + 1 > limit):
            yield group
            group = []
        group.append(s)
    if group:
        yield group


def numbers(group, step):
    a = group[0]['first']
    return range(a + (-a) % step, group[-1]['last'] + 1, step)


def reserve(free, need):
    if free - need < 40_000_000_000:
        raise OSError(f'Would breach the 40 GB disk reserve. Free {free}, need {need}.')


def valid_png(path, width):
    try:
        with Image.open(path) as im:
            if im.size != (width, width * 9 // 16) or im.format != 'PNG':
                return False
            im.verify()
        with Image.open(path) as im:
            im.load()
        return True
    except (OSError, ValueError, SyntaxError):
        return False


def valid_video(path, width, count):
    if not path.is_file():
        return False
    try:
        v = json.loads(subprocess.check_output([
            'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
            'stream=width,height,nb_frames,r_frame_rate', '-of', 'json', str(path)],
            stderr=subprocess.DEVNULL))['streams'][0]
        if (v['width'], v['height'], int(v['nb_frames']), v['r_frame_rate']) != (
                width, width * 9 // 16, count, f'{song.FPS}/1'):
            return False
        return subprocess.run(['ffmpeg', '-nostdin', '-xerror', '-v', 'error', '-threads', '3',
                               '-i', str(path), '-f', 'null', '-']).returncode == 0
    except (IndexError, KeyError, ValueError, subprocess.CalledProcessError):
        return False


def packets(path):
    data = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'a:0',
        '-show_packets', '-show_data_hash', 'sha256', '-show_entries', 'packet=data_hash',
        '-of', 'json', str(path)])
    return [p['data_hash'] for p in json.loads(data)['packets']]


def assemble(parts, audio, out, width, count):
    # Each segment has a 1/24 time base so the concat demuxer rounds at frame boundaries.
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        index = Path(tmp) / 'list.txt'
        for i, file in enumerate(parts):
            (Path(tmp) / f'{i}.mp4').symlink_to(file.resolve())
        index.write_text(''.join(f'file {i}.mp4\n' for i in range(len(parts))))
        part = Path(tmp) / 'joined.mp4'
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-f', 'concat',
                        '-i', str(index), '-i', str(audio), '-map', '0:v:0', '-map', '1:a:0',
                        '-c', 'copy', '-video_track_timescale', '24000', '-movflags', '+faststart',
                        str(part)], check=True)
        if not valid_video(part, width, count) or not packets(audio) or packets(part) != packets(audio):
            raise RuntimeError('Joined movie or sound verification failed')
        part.replace(out)


def film_frames(plan, group, width, samples, cache, paths, wanted):
    missing = []
    for n in wanted:
        path = paths[n]
        if not valid_png(path, width):
            if path.exists():
                path.replace(path.with_suffix('.damaged'))
            missing.append(n)
    if not missing:
        return
    need = len(missing) * (width * (width * 9 // 16) * 4 + 65536)
    if shutil.disk_usage(cache).free < need:
        raise OSError('Not enough temporary space for this batch')
    ids = ','.join(s['id'] for s in scene(plan, group[0]))
    command = ['blender', '-b', '--factory-startup', '-t', '3', '--python-exit-code', '1',
               '-P', 'stage.py', '--', ids, str(width), str(samples),
               ','.join(map(str, missing)) + ',', f'out={cache}']
    for attempt in range(2):
        code = subprocess.run(command, cwd=shots.FILM).returncode
        if code == 0:
            break
        if attempt or code == 2:
            raise subprocess.CalledProcessError(code, command)
    for n in missing:
        if not valid_png(paths[n], width):
            raise RuntimeError(f'Missing or damaged picture {n}, run again to repair')


def run(mode, cache, out):
    width, samples = (960, 32) if mode == 'rough' else (1920, 96)
    plan, film = shots.read(), shots.film()
    if [n for s in plan for n in range(s['first'], s['last']+1)] != list(range(song.PICTURES)):
        raise ValueError('The shot list must cover the song exactly')
    cache = cache.resolve()
    cache.mkdir(exist_ok=True, parents=True, mode=0o700)
    out.parent.mkdir(parents=True, exist_ok=True)
    if cache.stat().st_dev == out.parent.stat().st_dev:
        raise ValueError('Use a separate temporary filesystem for the frames')
    parts = []
    preview = mode in ('seventh', 'smile')
    if not preview and out.exists():
        raise FileExistsError(out)
    for group in batches(plan):
        a, b = group[0]['first'], group[-1]['last']
        if mode == 'smile' and not a <= 3716 <= b:
            continue
        reserve(shutil.disk_usage(out.parent).free, 0)
        folders = {s['id']: shots.folder(s, film, width, samples, cache) for s in group}
        paths = {n: folders[s['id']] / f'{n:05d}.png' for s in group for n in range(s['first'], s['last']+1)}
        wanted = range(3716, 3728) if mode == 'smile' else numbers(group, 7 if mode == 'seventh' else 1)
        key = hashlib.sha256(''.join(d.name for d in folders.values()).encode()).hexdigest()[:16]
        part = out.parent / 'segments' / f'{a:05d}-{b:05d}-{key}.mp4'
        if not preview:
            parts.append(part)
            if valid_video(part, width, b-a+1):
                print('Verified existing', part.name, flush=True)
                continue
        print('Rendering', mode, a, b, len(wanted), flush=True)
        film_frames(plan, group, width, samples, cache, paths, wanted)
        print('Verified frames', a, b, len(wanted), flush=True)
        if preview:
            continue
        part.parent.mkdir(exist_ok=True)
        temp = cache / (part.stem + '.part.mp4')
        join.join(paths, a, b, temp, song=None, quality=15 if mode == 'rough' else 14)
        if not valid_video(temp, width, b-a+1):
            raise RuntimeError(f'Bad video section {a} to {b}')
        reserve(shutil.disk_usage(part.parent).free, temp.stat().st_size)
        pending = part.with_suffix('.pending')
        shutil.copyfile(temp, pending)
        pending.replace(part)
        temp.unlink()
        # Reclaim only this job's temporary pictures after saving the verified section.
        for path in paths.values():
            path.unlink()
        print('Saved', part.name, part.stat().st_size, flush=True)
    if not preview:
        reserve(shutil.disk_usage(out.parent).free,
                sum(p.stat().st_size for p in parts) + join.SONG.stat().st_size + 5_000_000)
        assemble(parts, join.SONG, out, width, song.PICTURES)
        print('Verified', out, song.PICTURES, 'frames', len(packets(out)), 'audio packets', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smile', 'seventh', 'rough', 'final'])
    parser.add_argument('cache', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    run(args.mode, args.cache, args.out)
