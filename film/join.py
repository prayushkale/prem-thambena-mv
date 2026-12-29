"""Joins filmed pictures and the song into a clip.
join.py OUT.mp4 SHOTS WIDTH SAMPLES [film=FILE]   the shots of film.json (all, or names like c1a,c1b), only pictures nothing has changed for since they were filmed
join.py OUT.mp4 FIRST LAST FOLDER     every picture FOLDER/*NUMBER.jpg or .png from FIRST to LAST (film numbers, 24 a second)
The whole film carries the song's own sound, copied without converting it. A clip that starts mid-song can't: MP3 blocks lean on the ones
before them, so its sound is converted once, cut to the exact moment."""
import pathlib, re, subprocess, sys, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import shots
from song import FPS, PICTURES
SONG = pathlib.Path(__file__).resolve().parents[1] / 'mv/song.mp3'


class Missing(Exception): pass


def found(folder):
    """{film number: picture} for every numbered picture in a folder"""
    return {int(m[1]): p for p in sorted(pathlib.Path(folder).iterdir()) if (m := re.search(r'(\d{5})\.(?:jpg|png)$', p.name)) and not p.name.startswith('part_')}          # part_: still being written


def filmed(names, width, samples, file=shots.FILE, root=None):
    """-> ({film number: picture}, first, last) of these shots"""
    plan = [s for s in shots.read(file) if names == 'all' or s['id'] in names.split(',')]; p = {}; strange = set() if names == 'all' else set(names.split(',')) - {s['id'] for s in plan}
    if strange: raise Missing('no such shot: ' + ', '.join(sorted(strange)))
    for s in plan:
        d = shots.folder(s, shots.film(file), width, samples, root)
        if d.exists(): p.update({n: q for n, q in found(d).items() if s['first'] <= n <= s['last']})
    return p, plan[0]['first'], plan[-1]['last']


def join(pictures, first, last, out, song=SONG, quality=15):
    gone = [n for n in range(first, last + 1) if n not in pictures]
    if gone: raise Missing(f'{len(gone)} pictures are missing: ' + ', '.join(map(str, gone[:40])) + (' ...' if len(gone) > 40 else ''))
    whole = first == 0 and last == PICTURES - 1; kind = pathlib.Path(pictures[first]).suffix; matrix = 'in_color_matrix=bt601:in_range=pc:' if kind == '.jpg' else ''
    sound = ['-i', str(song), '-map', '0:v', '-map', '1:a', '-c:a', 'copy'] if whole else ['-ss', f'{first / FPS:.6f}', '-t', f'{(last - first + 1) / FPS:.6f}', '-i', str(song), '-map', '0:v', '-map', '1:a', '-c:a', 'aac', '-b:a', '320k']
    if song is None:
        sound = ['-an', '-video_track_timescale', str(FPS)]
    with tempfile.TemporaryDirectory() as d:
        for i, n in enumerate(range(first, last + 1)): (pathlib.Path(d) / f'{i:05d}{kind}').symlink_to(pathlib.Path(pictures[n]).resolve())
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-filter_threads', '2', '-threads', '2', '-framerate', str(FPS), '-i', f'{d}/%05d{kind}', *sound, '-vf', f'scale={matrix}out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p', '-c:v', 'libx264', '-threads', '3', '-preset', 'slow', '-crf', str(quality),
            '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv', '-movflags', '+faststart', str(out)], check=True)


if __name__ == '__main__':
    out, a, b, c, *film = sys.argv[1:]
    try: p, first, last = (found(c), int(a), int(b)) if a.isdigit() else filmed(a, b, c, film[0].removeprefix('film=') if film else shots.FILE); join(p, first, last, out)
    except Missing as e: raise SystemExit(str(e))
    print(f'{last - first + 1} pictures, ' + ("the whole film with the song's own sound" if (first, last) == (0, PICTURES - 1) else 'a part of the film, its sound converted once'))
