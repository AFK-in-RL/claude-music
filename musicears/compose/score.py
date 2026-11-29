"""Score model for composing: tempo/meter/key maps, sections, intended harmony, parts with notes, controller curves
and pitch bends. Time is in beats where one beat is a quarter note.

Note text ('line'): whitespace-separated tokens
  C5:1          pitch : duration in beats (decimals or fractions such as 1/3)
  r:2           rest
  C4+E4+G4:2    simultaneous notes
  modifiers after another ':' (combinable, e.g. C5:1:>.):
    >  accent      ^  marcato     .  staccato    -  tenuto      ~  tie into the next note of the same pitch
    v90 velocity   s-2 scoop from 2 semitones below   f-3 fall 3 semitones at the end (monophonic parts only)
  |             bar line: checked to fall exactly on a bar boundary of the meter map (catches duration slips)
"""
from fractions import Fraction
from dataclasses import dataclass, field
import re, unicodedata
import numpy as np
from . import theory as th
from .instruments import get as get_instrument

DYN = {"ppp": 20, "pp": 33, "p": 48, "mp": 62, "mf": 76, "f": 90, "ff": 104, "fff": 118}


@dataclass
class Note:
    beat: float
    dur: float
    pitch: int
    vel: int
    sound: float = 0.95          # fraction of dur that actually sounds
    scoop: float = 0.0           # semitones: start bent by this much and glide to pitch
    fall: float = 0.0            # semitones: glide away at the end
    lyric: str | None = None     # syllable sung on this note ('singer' parts); '-' holds the previous one


def _units(t):
    """Characters of a lyric, a small kana (ya, yu, yo, small vowels; not the small tsu, a mora of its own)
    joined to the kana before it: one Japanese mora, or one Chinese character, per unit."""
    out = []
    for ch in t:
        name = unicodedata.name(ch, "")
        if out and "LETTER SMALL" in name and ("HIRAGANA" in name or "KATAKANA" in name) and not name.endswith("SMALL TU"):
            out[-1] += ch
        else:
            out.append(ch)
    return out


@dataclass
class Part:
    name: str
    instrument: object
    role: str = "harmony"        # melody, counter, harmony, pad, bass, drums, perc, fx
    pan: float = 0.0
    reverb: float = 0.25
    level: float | None = None   # LU relative to the melody (None = role default)
    vel: int = 76                # default velocity ('mf')
    notes: list = field(default_factory=list)
    cc: list = field(default_factory=list)       # (beat, controller, value)
    programs: list = field(default_factory=list) # (beat, instrument) patch changes, e.g. arco -> pizzicato
    swing: float | None = None   # eighth-note swing ratio for this part (0.5 straight, 0.67 triplet swing)
    humanize_ms: float = 6.0
    humanize_vel: float = 4.0
    mix_with: str | None = None  # share this other part's mix gain, solved on both together (a passage split off
                                 # to its own part, e.g. a legato trio, leaves the balance as it was)
    language: str = "Mandarin"   # 'singer' parts: language of the lyrics (musicears.sing)
    voice: str = "zh"            # 'singer' parts: timbre prompt (musicears.sing.VOICES) or VOICEVOX style id
    sung_pitch: str = "teacher"  # Japanese (VOICEVOX): "teacher" (a natural curve) or "exact" (score pitch with
                                 # quick glides and programmed vibrato: the sound of an untuned VOCALOID part)
    texts: list = field(default_factory=list)   # 'singer' parts: (beat, written line) from Part.lyrics(written=)
    takes: dict = field(default_factory=dict)  # 'singer' parts: {phrase number: take}; the synthesis is random
                                 # but seeded per phrase, take 0 by default; another take is another rendition
                                 # (phrases are numbered from 0 as dev/check_singing.py lists them)
    legato: float | None = None  # seconds a note overlaps the next one it is connected to (one-note parts):
                                 # None = automatic (render.AUTO_LEGATO_S, notes of a beat or longer only, so
                                 # short notes stay tongued); 0 = off; a value = every connected note
    score: object = None

    # ---- writing
    def add(self, beat, dur, pitch, vel=None, sound=0.95, scoop=0.0, fall=0.0):
        if isinstance(pitch, (int, np.integer)):
            p = int(pitch)
        elif self.instrument.drums and pitch in self.instrument.drum_map:
            p = self.instrument.drum_key(pitch)
        else:
            p = th.midi(pitch)
        self.notes.append(Note(float(beat), float(dur), p, int(vel if vel is not None else self.vel), sound, scoop, fall))
        return self

    def line(self, beat0, text, vel=None, transpose=0):
        """Write a note text starting at beat0; returns the beat after the last token."""
        b = Fraction(beat0).limit_denominator(960)
        start = b
        base = vel if vel is not None else self.vel
        pending_tie = {}
        for tok in text.split():
            if tok == "|":
                if self.score is not None:
                    self.score.check_barline(float(b), f"{self.name}: bar line after {float(b - start):g} beats of '{text[:40]}...'")
                continue
            parts = tok.split(":")
            if len(parts) < 2:
                raise ValueError(f"{self.name}: token {tok!r} needs pitch:duration")
            ps, ds, mods = parts[0], parts[1], "".join(parts[2:])
            d = Fraction(ds).limit_denominator(960)
            if ps.lower() == "r":
                b += d
                continue
            v, sound, scoop, fall, tie = base, 0.95, 0.0, 0.0, False
            for m in re.findall(r"v\d+|s-?\d+(?:\.\d+)?|f-?\d+(?:\.\d+)?|[>^.\-~]", mods):
                if m == ">": v += 14
                elif m == "^": v += 20; sound = 0.75
                elif m == ".": sound = 0.45
                elif m == "-": sound = 1.0
                elif m == "~": tie = True
                elif m[0] == "v": v = int(m[1:])
                elif m[0] == "s": scoop = float(m[1:])
                elif m[0] == "f": fall = float(m[1:])
            for p in ps.split("+"):
                if self.instrument.drums and p in self.instrument.drum_map:
                    pm = self.instrument.drum_key(p)
                else:
                    pm = th.midi(p) + transpose
                if pm in pending_tie:               # continue a tied note
                    n = pending_tie.pop(pm)
                    n.dur += float(d); n.sound = sound
                    if tie:
                        pending_tie[pm] = n
                    continue
                n = Note(float(b), float(d), pm, int(max(1, min(127, v))), sound, scoop, fall)
                self.notes.append(n)
                if tie:
                    pending_tie[pm] = n
            b += d
        if pending_tie:
            raise ValueError(f"{self.name}: tie '~' at the end of a line has nothing to tie to")
        return float(b)

    def dyn(self, beat0, beat1, level0, level1=None, step=0.125):
        """Expression (CC11) ramp from level0 to level1 ('pp'..'ff' or 0-127) between beat0 and beat1."""
        l0 = DYN.get(level0, level0); l1 = DYN.get(level1, level1) if level1 is not None else l0
        n = max(1, int(round((beat1 - beat0) / step)))
        for i in range(n + 1):
            x = i / n
            self.cc.append((beat0 + x * (beat1 - beat0), 11, int(round(l0 + (l1 - l0) * x))))
        return self

    def patch(self, beat, instrument):
        """Switch sound at a beat (e.g. strings arco -> pizzicato)."""
        self.programs.append((float(beat), get_instrument(instrument)))
        return self

    def lyrics(self, beat0, text, written=None):
        """Put syllables on this part's notes from beat0 on, in order: one per note, '-' to hold the previous
        syllable on to the next note (a melisma). Space-separated; Chinese may be written without spaces (one
        character per note), Japanese kana too (one mora per note: a small kana joins the one before it).
        written: the line as it is normally written (Japanese with its kanji), kept for checking the sung
        words against a transcript. Returns the beat after the last note given a syllable."""
        toks = text.split()
        if self.language != "English":         # characters and kana: one per note, spaces or not
            toks = [c for t in toks for c in ([t] if t.isascii() else _units(t))]
        ns = sorted((n for n in self.notes if n.beat >= beat0 - 1e-9), key=lambda n: n.beat)
        if len(toks) > len(ns):
            raise ValueError(f"{self.name}: {len(toks)} syllables but only {len(ns)} notes from beat {beat0:g}")
        for n, t in zip(ns, toks):
            n.lyric = t
        if written and toks:
            self.texts.append((float(ns[0].beat), written))   # at the line's first sung note
        return ns[len(toks) - 1].beat + ns[len(toks) - 1].dur if toks else beat0

    @property
    def end(self):
        return max((n.beat + n.dur for n in self.notes), default=0.0)


class Score:
    def __init__(self, title, bpm=120, meter=(4, 4), key="C major", seed=0):
        self.title = title
        self.tempo_pts = [(0.0, float(bpm), False)]   # (beat, bpm, ramp from previous point)
        self.meter_pts = [(0.0, tuple(meter))]
        self.key_pts = [(0.0, key)]
        self.sections = []                            # (name, beat)
        self.harmony = []                             # (beat, symbol, dur) intended chords
        self.parts = {}
        self.seed = seed
        self.swing = None                             # global eighth-note swing ratio
        self.reverb_rt60 = 1.8                        # seconds: room 1.0-1.5, hall 1.8-2.2, large church/square 2.5-3

    # ---- maps
    def tempo(self, beat, bpm, ramp=False):
        self.tempo_pts.append((float(beat), float(bpm), ramp)); self.tempo_pts.sort(key=lambda x: x[0]); return self

    def meter(self, beat, num, den):
        self.meter_pts.append((float(beat), (num, den))); self.meter_pts.sort(key=lambda x: x[0]); return self

    def key(self, beat, key):
        self.key_pts.append((float(beat), key)); self.key_pts.sort(key=lambda x: x[0]); return self

    def section(self, name, beat):
        self.sections.append((name, float(beat))); self.sections.sort(key=lambda x: x[1]); return self

    def bar(self, n):
        """Beat at which bar n (1-based) starts, following the meter map."""
        b, bar = 0.0, 1
        pts = self.meter_pts + [(float("inf"), None)]
        for (mb, (num, den)), (nb, _) in zip(pts[:-1], pts[1:]):
            blen = num * 4.0 / den
            while bar < n and b + blen <= nb + 1e-9:
                b += blen; bar += 1
            if bar == n:
                return b
        raise ValueError(f"bar {n} beyond meter map")

    def bar_len(self, beat):
        m = [p for p in self.meter_pts if p[0] <= beat + 1e-9][-1][1]
        return m[0] * 4.0 / m[1]

    def check_barline(self, beat, where):
        b, i = 0.0, 0
        while b < beat - 1e-6:
            b += self.bar_len(b)
        if abs(b - beat) > 1e-6:
            raise ValueError(f"{where}: bar line at beat {beat:g} is not on a bar boundary (nearest {b:g})")

    def chords(self, beat0, seq):
        """seq: 'Cmaj7:4 Am7:2 D7:2' (symbol:beats) -> recorded as intended harmony; returns [(beat, sym, dur)]."""
        b, out = float(beat0), []
        for tok in seq.split():
            if tok == "|":
                self.check_barline(b, f"chords at beat {b:g}"); continue
            s, d = tok.rsplit(":", 1)
            d = float(Fraction(d))
            out.append((b, s, d)); self.harmony.append((b, s, d)); b += d
        return out

    def part(self, name, instrument, **kw):
        p = Part(name, get_instrument(instrument), score=self, **kw)
        self.parts[name] = p
        return p

    # ---- time
    def sec(self, beat):
        """Seconds at a beat, integrating the tempo map (linear-in-beat tempo ramps where ramp=True)."""
        pts = self.tempo_pts
        t = 0.0
        for i, (b0, bpm0, _) in enumerate(pts):
            b1, bpm1, ramp = pts[i + 1] if i + 1 < len(pts) else (float("inf"), bpm0, False)
            seg_end = min(beat, b1)
            if seg_end <= b0:
                break
            if ramp and i + 1 < len(pts):
                # bpm varies linearly from bpm0 to bpm1 over [b0, b1]; dt = 60/bpm db
                k = (bpm1 - bpm0) / (b1 - b0)
                if abs(k) < 1e-12:
                    t += (seg_end - b0) * 60 / bpm0
                else:
                    t += 60 / k * np.log((bpm0 + k * (seg_end - b0)) / bpm0)
            else:
                t += (seg_end - b0) * 60 / bpm0
            if beat <= b1:
                break
        return t

    @property
    def end(self):
        return max((p.end for p in self.parts.values()), default=0.0)

    def harmony_at(self, beat):
        for b, s, d in self.harmony:
            if b - 1e-9 <= beat < b + d - 1e-9:
                return s
        return None
