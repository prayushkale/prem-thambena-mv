"""A silent moving preview (WebP, 12 pictures a second) of filmed pictures, small enough for a chat page. preview.py FOLDER FIRST LAST WIDTH OUT.webp [QUALITY]"""
import pathlib, sys
from PIL import Image
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from join import found
folder, first, last, width, out, *q = sys.argv[1:]; p = found(folder); im = [Image.open(p[n]).convert('RGB') for n in range(int(first), int(last) + 1, 2)]; w = int(width); h = round(im[0].height * w / im[0].width)
im = [i.resize((w, h), Image.LANCZOS) for i in im]; im[0].save(out, save_all=True, append_images=im[1:], duration=[83, 83, 84] * (len(im) // 3) + [83] * (len(im) % 3), loop=0, quality=int(q[0]) if q else 50, method=4); print(out, len(im), 'pictures', pathlib.Path(out).stat().st_size // 1024, 'KB')
