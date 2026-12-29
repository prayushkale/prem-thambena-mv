"""Fetches the scanned surfaces (Poly Haven, free for any use) into the cache, 2K. Run it once: python3 textures.py"""
import json, os, pathlib, urllib.request
from concurrent.futures import ThreadPoolExecutor
OUT = pathlib.Path(os.environ.get('TEXTURES_DIR', pathlib.Path.home() / '.cache/prem-thambena/textures'))
NAMES = 'black_walnut_veneer_02 crepe_satin lacquered_cherry_wood natural_walnut_veneer painted_plaster_wall rough_linen velour_velvet'.split()


def get(url): return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'texture-fetch/1.0'}), timeout=40).read()


def fetch(name):
    files = json.loads(get(f'https://api.polyhaven.com/files/{name}'))
    for kind in ('Diffuse', 'nor_gl', 'Rough'):
        f = OUT / f'{name}_{kind}.jpg'; key = next((k for k in files if k.lower() == kind.lower()), None)
        if key and not f.exists(): f.write_bytes(get(files[key]['2k']['jpg']['url']))
    return name


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        for name in pool.map(fetch, NAMES): print(name)
