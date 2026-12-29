"""The cloth of the loudspeaker on floor 'speaker': how far it stands up from rest at each film picture. No Blender here."""
import math, pathlib, sys
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parent / 'dance')]
import song, speaker

HIGHEST = 6.0                                               # millimetres
QUICK = 2.2                                                 # pictures in which a kick falls to about a third
LAST_THROW = 29.9                                           # the big one that throws both out of the picture; it is in speaker's PATH, not in THROWS
KICKS = sorted({song.picture_of(speaker.BAR, 1 + m) for throws in speaker.THROWS.values() for a, b, _ in throws for m in (a, b)} | {song.picture_of(speaker.BAR, 1 + LAST_THROW)})


def push(picture):
    """millimetres the middle of the cloth stands above rest: a sharp kick, then it dies away. Two kicks close together don't add up"""
    since = [picture - k for k in KICKS if 0 <= picture - k <= 5 * QUICK]
    return HIGHEST * math.exp(-min(since) / QUICK) if since else 0.0
