"""Static checks on a Score before rendering. Returns (level, message) with level 'error', 'warn' or 'info'.
Errors are physically impossible things (a one-note instrument playing chords); warnings are likely mistakes
(out of the practical range, parallel fifths/octaves between independent lines, many non-chord tones on strong
beats, muddy low chords); info lines are statistics for judgement."""
import numpy as np
from . import theory as th

STRONG_LINES = ("melody", "counter", "bass")


def _spell(p, score, beat):
    from .melody import spell
    try:
        return spell(p, score, beat)
    except ValueError:                 # a key name the scale table does not know: plain sharps
        return th.name(p)


def _bar_pos(score, beat):
    b = 0.0
    while True:
        L = score.bar_len(b)
        if b + L > beat + 1e-9:
            return beat - b, L
        b += L


def check(score):
    out = []
    for p in score.parts.values():
        if not p.notes:
            out.append(("warn", f"{p.name}: no notes")); continue
        if p.instrument.drums:
            continue
        lo, hi = p.instrument.lo, p.instrument.hi
        bad = [n for n in p.notes if n.pitch < lo or n.pitch > hi]
        if bad:
            ex = ", ".join(f"{th.name(n.pitch)}@{n.beat:g}" for n in bad[:5])
            out.append(("warn", f"{p.name} ({p.instrument.name}): {len(bad)} notes outside practical range "
                                f"{th.name(lo)}-{th.name(hi)}: {ex}"))
        if p.instrument.name == "singer":
            bare = [n for n in p.notes if not n.lyric]
            if bare:
                out.append(("error", f"{p.name}: {len(bare)} notes have no lyric (Part.lyrics), first at beat {bare[0].beat:g}"))
            if p.language == "Japanese":
                from musicears.voicevox import bad_lyric
                wrong = [(n, bad_lyric(n.lyric)) for n in p.notes if n.lyric and bad_lyric(n.lyric)]
                if wrong:
                    out.append(("error", f"{p.name}: {len(wrong)} lyrics VOICEVOX cannot sing, first at beat "
                                         f"{wrong[0][0].beat:g}: {wrong[0][1]}"))
        if p.instrument.mono:
            ns = sorted(p.notes, key=lambda n: n.beat)
            over = [(a, b) for a, b in zip(ns[:-1], ns[1:]) if b.beat < a.beat + a.dur * a.sound - 0.02]
            if over:
                out.append(("error", f"{p.name} ({p.instrument.name}) is a one-note instrument but has {len(over)} "
                                     f"overlapping notes, first at beat {over[0][1].beat:g}"))
    out += _parallels(score)
    out += _harmony(score)
    out += _mud(score)
    from .melody import critique
    for p in score.parts.values():
        if p.role == "melody" and p.notes and not p.instrument.drums:
            out += critique(p, score)
    return out


def _onsets(p):
    d = {}
    for n in p.notes:
        k = round(n.beat * 48) / 48
        d[k] = max(d.get(k, -1), n.pitch) if p.role != "bass" else min(d.get(k, 999), n.pitch)
    return d


def _parallels(score):
    lines = [p for p in score.parts.values() if p.notes and not p.instrument.drums and (p.role in STRONG_LINES or p.instrument.mono)]
    out = []
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            a, b = _onsets(lines[i]), _onsets(lines[j])
            common = sorted(set(a) & set(b))
            if len(common) < 4:
                continue
            ivs = [(a[t] - b[t]) % 12 for t in common]
            if np.mean([iv == 0 for iv in ivs]) > 0.8:      # an intended octave/unison doubling, not two lines
                continue
            hits = []
            for t0, t1 in zip(common[:-1], common[1:]):
                i0, i1 = (a[t0] - b[t0]) % 12, (a[t1] - b[t1]) % 12
                ma, mb = a[t1] - a[t0], b[t1] - b[t0]
                if i0 == i1 and i0 in (0, 7) and ma != 0 and np.sign(ma) == np.sign(mb):
                    hits.append(f"{'octaves' if i0 == 0 else 'fifths'}@{t1:g}")
            if hits:
                out.append(("warn", f"parallel {lines[i].name}/{lines[j].name}: {len(hits)} ({', '.join(hits[:4])})"))
    return out


def _harmony(score):
    if not score.harmony:
        return [("info", "no intended harmony recorded (Score.chords): harmony checks skipped")]
    out = []
    for p in score.parts.values():
        if p.role not in ("melody", "counter") or not p.notes:
            continue
        strong, nct = 0, []
        for n in p.notes:
            pos, L = _bar_pos(score, n.beat)
            if n.dur < 0.5 or not (abs(pos) < 1e-6 or abs(pos - L / 2) < 1e-6):
                continue
            sym = score.harmony_at(n.beat)
            if sym is None:
                continue
            strong += 1
            if n.pitch % 12 not in th.chord_pcs(sym):
                nct.append(f"{_spell(n.pitch, score, n.beat)} over {sym}@{n.beat:g}")
        if strong:
            share = len(nct) / strong
            lvl = "warn" if share > 0.35 else "info"
            out.append((lvl, f"{p.name}: {len(nct)}/{strong} strong-beat notes are not chord tones ({share:.0%})"
                             + (f": {', '.join(nct[:4])}" if nct else "")))
    return out


def _mud(score):
    low = {}
    for p in score.parts.values():
        if p.instrument.drums or p.role in ("melody", "counter"):
            continue
        for n in p.notes:
            if n.pitch < 52:
                low.setdefault(round(n.beat * 4) / 4, set()).add(n.pitch)
    bad = [t for t, ps in low.items() if any(0 < abs(x - y) < 7 for x in ps for y in ps)]
    if bad:
        return [("warn", f"close intervals (under a fifth) below E3 at {len(bad)} onsets, first beats "
                         f"{', '.join(f'{t:g}' for t in sorted(bad)[:5])}: likely muddy")]
    return []
