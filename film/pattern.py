"""Draws the weave of the saree's loose end, a Paithani pallu, 300 x 520 mm at a person's size: colour, and where gold thread lies.
pattern.py [WHO ...]   -> media/models/pallu_WHO.png and pallu_WHO_gold.png
A border with a gold mesh and coconut points on both sides, small mangoes on the silk, and a rich end with a row of large mangoes."""
import math, pathlib, sys
import numpy as np
from PIL import Image, ImageDraw
OUT = pathlib.Path(__file__).resolve().parent.parent / 'media/models'; W, L = 300, 520; EDGE, END = 46, 318                # mm: how wide the border is, where the rich end begins
COLORS = dict(aboli=((212, 99, 69), (92, 15, 37)), mogra=((226, 197, 164), (0, 86, 86))); GOLD = (201, 152, 74)          # silk, border


def mango(h, inside=0.):
    """a koyri standing upright, about h mm high, its tip curled to the right; its heart is at 0, y down. inside: the same shape, that many mm smaller all around"""
    u = np.linspace(0, 1, 70); way = np.radians(98 - 40 * u - 215 * u ** 3.2); step = .84 * h / 69; x, y = np.cumsum(np.cos(way)) * step, np.cumsum(np.sin(way)) * step; r = np.maximum(.305 * h * (1 - u ** 1.25) ** .82 - inside, 0); keep = (r > 0) | (inside == 0); x, y, r, way = x[keep], y[keep], r[keep], way[keep]
    n = np.stack([-np.sin(way), np.cos(way)], 1); c = np.stack([x, y], 1); a = way[0] + np.linspace(np.pi / 2, np.pi * 3 / 2, 40); low = c[0] + r[0] * np.stack([np.cos(a), np.sin(a)], 1); return np.concatenate([low, c - n * r[:, None], (c + n * r[:, None])[::-1]]) * [1, -1]


class Loom:
    def __init__(s, px): s.k = px * 2; s.border = Image.new('L', (W * s.k, L * s.k), 0); s.gold = s.border.copy(); s.g, s.b = ImageDraw.Draw(s.gold), ImageDraw.Draw(s.border)
    def area(s, p, v=255, d=None): (d or s.g).polygon([(float(x) * s.k, float(y) * s.k) for x, y in p], fill=v)
    def box(s, x0, y0, x1, y1, v=255, d=None): (d or s.g).rectangle([x0 * s.k, y0 * s.k, x1 * s.k - 1, y1 * s.k - 1], fill=v)
    def line(s, p, w, v=255): s.g.line([(float(x) * s.k, float(y) * s.k) for x, y in p], fill=v, width=max(1, round(w * s.k)), joint='curve')

    def mesh(s, x0, y0, x1, y1, step, along):
        """a band of small gold diamonds with an open eye. along: 'x' or 'y', the direction the band runs"""
        n, m = max(1, round((y1 - y0) / step)), max(1, round((x1 - x0) / step)); a, b = (x1 - x0) / m, (y1 - y0) / n
        for i in range(m):
            for j in range(n):
                cx, cy = x0 + (i + .5) * a, y0 + (j + .5) * b
                for q, v in ((.49, 255), (.27, 0), (.16, 255)): s.area([(cx - a * q, cy), (cx, cy - b * q), (cx + a * q, cy), (cx, cy + b * q)], v)
        for t in (0, 1): (s.box(x0, (y0, y1)[t] - (t == 0) * 1.6, x1, (y0, y1)[t] + (t == 1) * 1.6) if along == 'x' else s.box((x0, x1)[t] - (t == 0) * 1.6, y0, (x0, x1)[t] + (t == 1) * 1.6, y1))

    def points(s, at, lo, hi, step, high, along, way):
        """a row of coconut points"""
        n = round((hi - lo) / step); step = (hi - lo) / n
        for i in range(n):
            a, b = lo + i * step, lo + (i + 1) * step
            for q, v in ((1, 255), (.52, 0), (.22, 255)): m, h = (a + b) / 2, step * q * .46; p = [(m - h, at), (m, at + way * high * q), (m + h, at)]; s.area(p if along == 'x' else [(y, x) for x, y in p], v)

    def dot(s, x, y, r, v=255): s.g.ellipse([float(q) * s.k for q in (x - r, y - r, x + r, y + r)], fill=v)
    def flower(s, x, y, r):
        for k in range(8): s.dot(x + math.sin(k * math.pi / 4) * r * .68, y + math.cos(k * math.pi / 4) * r * .68, r * .32)
        s.dot(x, y, r * .30)

    def fruit(s, cx, cy, h, flip=1, rich=False):
        shape = lambda inside=0.: mango(h, inside) * [flip, 1] + [cx, cy + .12 * h]; s.area(shape())
        if rich:                                            # rings, a flower in its heart, pearls along the rim
            for i, v in ((.050, 0), (.080, 255), (.100, 0)): s.area(shape(i * h), v)
            s.flower(cx, cy + .10 * h, .15 * h); p = shape(-.045 * h); gone = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            for d in np.arange(0, gone[-1], .075 * h): s.dot(np.interp(d, gone, p[:, 0]), np.interp(d, gone, p[:, 1]), .019 * h)
        else:                                               # filled with threads from side to side
            s.area(shape(.045 * h), 0); m = Image.new('L', s.gold.size, 0); ImageDraw.Draw(m).polygon([(float(x) * s.k, float(y) * s.k) for x, y in shape(.09 * h)], fill=255); y = np.arange(s.gold.size[1]) / s.k; rows = np.where(y % 1.5 < .9, 255, 0).astype(np.uint8)[:, None]; box = m.getbbox(); s.gold.paste(255, box, Image.fromarray(np.minimum(np.asarray(m.crop(box)), rows[box[1]:box[3]])))
        for g, d in ((-1, .50), (0, .55), (1, .50)): s.dot(cx + g * .11 * h, cy + d * h, .036 * h)


def draw(who, px=8):
    """-> colour (RGB) and gold (0 = silk, 255 = gold thread), px pixels per mm"""
    s = Loom(px); s.box(0, 0, EDGE - 10, L, d=s.b); s.box(W - EDGE + 10, 0, W, L, d=s.b); s.box(0, END, W, L, d=s.b)
    for j, y in enumerate(np.arange(24, END - 26, 40)):
        for x in np.linspace(EDGE + 22, W - EDGE - 22, 4)[:4 - j % 2] + (j % 2) * (W - 2 * EDGE - 44) / 6: s.fruit(x, y, 21)
    for flip in (0, 1):                                     # the two borders are the same, mirrored
        side = Loom(px); side.mesh(9, 0, 29, L, 6.7, 'y'); side.points(EDGE - 11, 0, L, 8, 10, 'y', 1); side.box(EDGE - 13, 0, EDGE - 11, L); g = np.asarray(side.gold)[:, :EDGE * side.k]; full = np.asarray(s.gold).copy()
        if flip: full[:END * s.k, -g.shape[1]:] = g[:END * s.k, ::-1]
        else: full[:END * s.k, :g.shape[1]] = g[:END * s.k]
        a = 33 * side.k; full[END * s.k:, slice(-a, None) if flip else slice(0, a)] = g[END * s.k:, :a][:, ::-1] if flip else g[END * s.k:, :a]; s.gold = Image.fromarray(full); s.g = ImageDraw.Draw(s.gold)
    x0, x1 = 36, W - 36; s.points(END, x0, x1, 9, 11, 'x', -1); s.box(x0, END, x1, END + 2); s.mesh(x0, END + 7, x1, END + 27, 6.7, 'x'); s.points(END + 34, x0, x1, 9, 7, 'x', 1)
    for i, x in enumerate(np.linspace(x0 + 30, x1 - 30, 4)): s.fruit(x, END + 80, 66, 1 if i < 2 else -1, True)
    for x in np.linspace(x0 + 30, x1 - 30, 4)[:-1] + (x1 - x0 - 60) / 6: s.flower(x, END + 62, 8); s.flower(x, END + 84, 5); s.flower(x, END + 101, 8)
    for x in (x0 + 5, x1 - 5): s.flower(x, END + 62, 4); s.flower(x, END + 82, 4); s.flower(x, END + 101, 4)
    s.points(END + 127, x0, x1, 9, 7, 'x', -1); s.mesh(x0, END + 133, x1, END + 153, 6.7, 'x')
    for k, y in enumerate((160, 165, 170, 177, 184)): s.box(0 if k > 2 else x0, END + y, W if k > 2 else x1, END + y + (2.4 if k != 1 else 1.2))
    s.gold.paste(0, (0, (L - 12) * s.k, W * s.k, L * s.k)); size = (W * px, L * px); gold = np.asarray(s.gold.resize(size, Image.BOX), np.float32) / 255; edge = np.asarray(s.border.resize(size, Image.BOX), np.float32)[..., None] / 255
    y, x = np.mgrid[:size[1], :size[0]] / px; r = np.random.default_rng(3); warp, weft = (np.interp(np.arange(n), np.arange(n), r.normal(size=n)) for n in size); cloth = 1 + .018 * warp[None, :] + .022 * weft[:, None]          # no two threads are quite alike
    silk, border = (np.array(c, np.float32) for c in COLORS[who]); base = silk * (1 - edge) + border * edge; lines = .90 + .10 * np.cos(2 * np.pi * y / .7); c = (base * (1 - gold[..., None]) + np.array(GOLD, np.float32) * (gold * lines)[..., None]) * cloth[..., None]
    return Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)), Image.fromarray((gold * 255).astype(np.uint8))


if __name__ == '__main__':
    for who in sys.argv[1:] or COLORS:
        for image, name in zip(draw(who), (f'pallu_{who}.png', f'pallu_{who}_gold.png')): image.save(OUT / name)
        print(who, 'ok')
