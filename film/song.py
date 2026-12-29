"""The song's clock. Bars and beats count from 1. Everything in the film takes its timing from here."""
FPS = 24
PICTURES = 5048                     # 210.35 seconds
START, BAR = .403, 2.0219           # seconds: beat 1 of bar 1, and the length of a bar
BEAT = BAR / 4


def time_of(bar, beat=1.0):
    """seconds from the start of the song"""
    return START + (bar - 1) * BAR + (beat - 1) * BEAT


def picture_of(bar, beat=1.0):
    """the film picture nearest to this beat"""
    return round(time_of(bar, beat) * FPS)


def beat_at(picture, bar=1):
    """beats since beat 1 of this bar, at this film picture"""
    return (picture / FPS - time_of(bar)) / BEAT
