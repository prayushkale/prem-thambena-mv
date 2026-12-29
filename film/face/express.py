"""What a face does, in plain numbers: where she looks, how far each eye is shut, how much she smiles or sings.
weights() turns that into the strength of every shape that face.py built into her, gaze() turns a point she looks at into eye angles.
Every number may also be a whole dance of numbers, one per picture. L and R are her own left and right."""
import numpy as np
STEPS = (0, .25, .5, .75, 1)                                # the lids were built shut this far, each without and with a squint
FAR = (28., 22., 16.)                                       # degrees: the eyes turn this far sideways, down and up. Beyond that the head has to turn
SUNG = ('aa', 'oh', 'ee')
MOUTH = dict(X={}, A={}, B=dict(ee=.55), C=dict(aa=.40, ee=.25), D=dict(aa=1.), E=dict(oh=.75, aa=.15), F=dict(oh=1.), G=dict(ee=.30), H=dict(aa=.35, ee=.20))          # nine Preston-Blair / Rhubarb-style mouth viseme shapes (A-H, X)


def mouth(letter):
    """the shapes for one mouth letter; None is a closed mouth"""
    return dict(MOUTH[letter or 'X'])


def weights(yaw=0, pitch=0, blinkR=0, blinkL=0, squintR=0, squintL=0, browR=0, browL=0, smile=0, aa=0, oh=0, ee=0):
    """name of the shape -> its strength. yaw is here only so that a look can be passed on whole: it moves no skin"""
    out = dict(smile=smile, aa=aa, oh=oh, ee=ee)
    for s, b, q, brow in (('R', blinkR, squintR, browR), ('L', blinkL, squintL, browL)):
        q = np.minimum(q + .62 * np.asarray(smile, float), 1); b = b + (1 - np.maximum(b, 0)) * (np.maximum(-np.asarray(pitch, float), 0) * .0168 - np.maximum(pitch, 0) * .0064)          # a smile lifts the lower lids; the upper lids follow the look
        out.update({f'{s}_squint': q, f'{s}_blink': b, f'{s}_brow': brow}); x = np.asarray(b, float) * 4
        for j, at in enumerate(STEPS):
            h = np.maximum(0, 1 - np.abs(np.maximum(x, 0) - j)) + np.minimum(x, 0) * {0: -1, 1: 1}.get(j, 0)                                     # below 0: opened wider than at rest
            for k, z in ((0, 1 - q), (1, q)):
                if (j, k) != (0, 0): out[f'{s}_b{int(at * 100)}_s{k}'] = h * z
    return out


def gaze(head, eyes, target):
    """(F, 3, 3) turn of her head, (F, 3) the middle between her eyes, (F, 3) the point -> (F, 2) degrees to her left and up. At rest she faces +z with y up"""
    d = np.einsum('fji,fj->fi', head, target - eyes); a = np.degrees(np.stack([np.arctan2(d[:, 0], d[:, 2]), np.arctan2(d[:, 1], np.hypot(d[:, 0], d[:, 2]))], 1)); return np.stack([np.clip(a[:, 0], -FAR[0], FAR[0]), np.clip(a[:, 1], -FAR[1], FAR[2])], 1)


def eye(yaw, pitch):
    """(F, 3, 3) turn of an eye bone: its x points out of the face, y up, z to her right"""
    a, b = np.radians(yaw), np.radians(pitch); ca, sa, cb, sb, o = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.zeros_like(a); return np.stack([np.stack([ca * cb, -ca * sb, sa], -1), np.stack([sb, cb, o], -1), np.stack([-sa * cb, sa * sb, ca], -1)], -2)
