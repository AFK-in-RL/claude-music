"""Pitch names, scales (Western modes and Japanese scales), chord symbols and voicing helpers."""
import re

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

SCALES = {
    # Western
    "major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10], "harmonic_minor": [0, 2, 3, 5, 7, 8, 11],
    "melodic_minor": [0, 2, 3, 5, 7, 9, 11], "dorian": [0, 2, 3, 5, 7, 9, 10], "phrygian": [0, 1, 3, 5, 7, 8, 10],
    "lydian": [0, 2, 4, 6, 7, 9, 11], "mixolydian": [0, 2, 4, 5, 7, 9, 10], "locrian": [0, 1, 3, 5, 6, 8, 10],
    "major_pentatonic": [0, 2, 4, 7, 9], "minor_pentatonic": [0, 3, 5, 7, 10], "blues": [0, 3, 5, 6, 7, 10],
    "whole_tone": [0, 2, 4, 6, 8, 10], "diminished_hw": [0, 1, 3, 4, 6, 7, 9, 10], "chromatic": list(range(12)),
    # Japanese (tonic = the scale's final / main note)
    "in": [0, 1, 5, 7, 8],          # miyako-bushi / in scale (e.g. E F A B C)
    "yo": [0, 2, 5, 7, 9],          # yo scale (min'yo-style anhemitonic, e.g. D E G A B)
    "minyo": [0, 3, 5, 7, 10],      # min'yo tetrachord scale as heard in Sugii's Tairyo-bushi (G Bb C D F)
    "ritsu": [0, 2, 5, 7, 9, 10],   # ritsu (gagaku) incl. passing 7th degree
    "ryukyu": [0, 4, 5, 7, 11],     # Okinawan scale (C E F G B)
    "hirajoshi": [0, 2, 3, 7, 8],   # koto tuning scale (common Western naming)
    "iwato": [0, 1, 5, 6, 10],
}

# chord-quality suffix -> intervals from root (first match wins; longest suffixes first)
_QUAL = [
    ("maj13", [0, 4, 7, 11, 14, 21]), ("maj9", [0, 4, 7, 11, 14]), ("maj7#11", [0, 4, 7, 11, 18]), ("maj7", [0, 4, 7, 11]),
    ("m7b5", [0, 3, 6, 10]), ("mmaj7", [0, 3, 7, 11]), ("m11", [0, 3, 7, 10, 14, 17]), ("m9", [0, 3, 7, 10, 14]),
    ("m7", [0, 3, 7, 10]), ("m6", [0, 3, 7, 9]), ("madd9", [0, 3, 7, 14]), ("m", [0, 3, 7]),
    ("dim7", [0, 3, 6, 9]), ("dim", [0, 3, 6]), ("aug7", [0, 4, 8, 10]), ("aug", [0, 4, 8]), ("+", [0, 4, 8]),
    ("7sus4", [0, 5, 7, 10]), ("sus4", [0, 5, 7]), ("sus2", [0, 2, 7]),
    ("13", [0, 4, 7, 10, 14, 21]), ("11", [0, 4, 7, 10, 14, 17]), ("9", [0, 4, 7, 10, 14]),
    ("7#9", [0, 4, 7, 10, 15]), ("7b9", [0, 4, 7, 10, 13]), ("7#11", [0, 4, 7, 10, 18]), ("7b13", [0, 4, 7, 10, 20]),
    ("7", [0, 4, 7, 10]), ("6/9", [0, 4, 7, 9, 14]), ("6", [0, 4, 7, 9]), ("add9", [0, 4, 7, 14]), ("5", [0, 7]), ("", [0, 4, 7]),
]
_QUAL_SORTED = sorted(_QUAL, key=lambda q: -len(q[0]))


def pc_of(name):
    """'C', 'F#', 'Bb', 'Ebb' -> pitch class."""
    m = re.fullmatch(r"([A-Ga-g])([#b]*)", name)
    if not m:
        raise ValueError(f"bad note name {name!r}")
    return (_PC[m.group(1).upper()] + m.group(2).count("#") - m.group(2).count("b")) % 12


def midi(p):
    """'C4' -> 60 (scientific pitch, C4 = middle C); ints pass through."""
    if isinstance(p, int):
        return p
    m = re.fullmatch(r"([A-Ga-g][#b]*)(-?\d+)", p.strip())
    if not m:
        raise ValueError(f"bad pitch {p!r}")
    return pc_of(m.group(1)) + 12 * (int(m.group(2)) + 1)


def name(n, flats=False):
    names = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"] if flats else NAMES
    return f"{names[n % 12]}{n // 12 - 1}"


def scale_pcs(tonic, scale):
    t = pc_of(tonic) if isinstance(tonic, str) else tonic
    return [(t + i) % 12 for i in SCALES[scale]]


def scale_notes(tonic, scale, lo, hi):
    """All MIDI notes of the scale in [lo, hi] (pitches as names or ints)."""
    pcs = set(scale_pcs(tonic, scale))
    return [n for n in range(midi(lo), midi(hi) + 1) if n % 12 in pcs]


def parse_chord(sym):
    """'Cmaj7', 'F#m7b5', 'Bb7#9', 'D/F#', 'G7sus4' -> (root_pc, intervals, bass_pc or None)."""
    sym = sym.strip()
    bass = None
    if "/" in sym and not sym.endswith("6/9"):
        sym, b = sym.rsplit("/", 1)
        bass = pc_of(b)
    m = re.fullmatch(r"([A-G][#b]?)(.*)", sym)
    if not m:
        raise ValueError(f"bad chord {sym!r}")
    root, q = pc_of(m.group(1)), m.group(2)
    for suf, iv in _QUAL_SORTED:
        if q == suf:
            return root, iv, bass
    raise ValueError(f"unknown chord quality {q!r} in {sym!r}")


def chord_pcs(sym):
    r, iv, b = parse_chord(sym)
    pcs = [(r + i) % 12 for i in iv]
    if b is not None and b not in pcs:
        pcs.append(b)
    return pcs


def majmin(sym):
    """Reduce to root + maj/min/other for comparison with chord recognisers ('N' for no chord)."""
    if sym in (None, "N"):
        return None
    r, iv, _ = parse_chord(sym)
    q = "min" if 3 in iv and 4 not in iv and 6 not in iv else ("maj" if 4 in iv and 8 not in iv else "other")
    return r, q


def voice(sym, lo="E3", hi="A4", n=None, prev=None, root_position=False):
    """Close voicing of a chord symbol within [lo, hi]; with `prev` (list of MIDI notes) choose the inversion that
    moves the voices least (smooth voice leading). n limits the number of voices (drops the 5th first, then
    extensions above the 9th)."""
    r, iv, _ = parse_chord(sym)
    ivs = list(iv)
    if n is not None:
        while len(ivs) > n:
            drop = 7 if 7 in ivs and len(ivs) > 3 else max(ivs)
            ivs.remove(drop)
    pcs = [(r + i) % 12 for i in ivs]
    lo, hi = midi(lo), midi(hi)
    cands = []
    for base in range(lo, lo + 12):
        if base % 12 not in pcs:
            continue
        if root_position and base % 12 != r:
            continue
        v, last = [base], base
        for pc in pcs[pcs.index(base % 12) + 1:] + pcs[:pcs.index(base % 12)]:
            nxt = last + ((pc - last) % 12 or 12)
            v.append(nxt); last = nxt
        if v[-1] <= hi:
            cands.append(v)
    if not cands:
        raise ValueError(f"cannot voice {sym} within {name(lo)}..{name(hi)}")
    if prev:
        return min(cands, key=lambda v: sum(min(abs(a - b) for b in prev) for a in v) + 0.1 * abs(sum(v) / len(v) - sum(prev) / len(prev)))
    return cands[len(cands) // 2]


def bass_note(sym, lo="E1", hi="E3", near=None):
    r, iv, b = parse_chord(sym)
    pc = r if b is None else b
    cands = [n for n in range(midi(lo), midi(hi) + 1) if n % 12 == pc]
    if near is not None:
        return min(cands, key=lambda n: abs(n - near))
    return cands[0]
