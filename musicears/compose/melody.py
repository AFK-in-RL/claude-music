"""Melody tools for composing: motifs as note lists, diatonic transformations, note text with automatic bar
lines, and a melody critique (used by check.py on melody parts).

A motif is a list of (pitch, beats): pitch a MIDI number, or None for a rest.
  parse("D5:1 E5:.5 r:.5 F5:2")        -> motif (bar lines and modifiers ignored; chords keep the top note)
  to_text(motif, score, beat0)         -> note text with bar lines from the score's meter map, notes that cross a
                                          bar line split and tied (~); feed it to Part.line(beat0, ...)
  key_at(score, beat)                  -> (tonic pitch class, scale name)
  shift(motif, steps, score, beat)     -> move by scale steps in the key at `beat` (a sequence step, not a
                                          chromatic transposition; notes outside the scale keep their offset)
  invert(motif, axis, score, beat)     -> mirror by scale steps around the axis pitch
  retrograde(motif); augment(motif, factor) (factor 0.5 = diminution)
  sequence(motif, steps, score, beat)  -> the motif repeated, copy k shifted by steps[k] scale steps
  harmonize(motif, score, beat0, voices) -> voices under a tune in its rhythm, in thirds and sixths, moving
                                          with it (2nd/3rd trumpets, a horn section)
  chord_tone_below(motif, score, beat0)  -> 2nd part of an arpeggiated figure (parallel chord tones)
  held_windows(motif, beat0)           -> spans where the tune holds a long note: room for an answer
  critique(part, score)                -> [(level, message)] statistics and suggestions for a melody
"""
from fractions import Fraction
import re
from . import theory as th

_FLAT_MAJOR = {"F", "Bb", "Eb", "Ab", "Db", "Gb", "Cb"}
_FLAT_MINOR = {"D", "G", "C", "F", "Bb", "Eb", "Ab"}


def parse(text):
    """Note text -> motif. Ties (modifier ~) join a note with the next note of the same pitch."""
    out, tied = [], False
    for tok in text.split():
        if tok == "|":
            continue
        parts = tok.split(":")
        ps, ds, mods = parts[0], parts[1], "".join(parts[2:])
        d = float(Fraction(ds))
        if ps.lower() == "r":
            out.append((None, d)); tied = False
            continue
        p = max(th.midi(q) for q in ps.split("+"))
        if tied and out and out[-1][0] == p:
            out[-1] = (p, out[-1][1] + d)
        else:
            out.append((p, d))
        tied = "~" in mods
    return out


def key_at(score, beat):
    k = [s for b, s in score.key_pts if b <= beat + 1e-9][-1]
    tonic, _, scale = k.partition(" ")
    scale = scale.strip().replace(" ", "_") or "major"
    if scale not in th.SCALES:
        raise ValueError(f"key {k!r}: unknown scale {scale!r} (known: {', '.join(th.SCALES)})")
    return th.pc_of(tonic), scale


def _flats(score, beat):
    """Flat or sharp spelling for the key at `beat`: the major key signature (up to 7 sharps or flats) whose scale
    contains every note of this scale with the fewest accidentals decides (G min'yo G Bb C D F fits F major:
    flats; E minor fits G major: sharps). Scales no signature contains (harmonic minor, blues) fall back to
    the tonic: flat tonics and the usual flat minor keys."""
    k = [s for b, s in score.key_pts if b <= beat + 1e-9][-1]
    tonic, _, scale = k.partition(" ")
    scale = scale.strip().replace(" ", "_") or "major"
    t = th.pc_of(tonic)
    pcs = {(t + i) % 12 for i in th.SCALES.get(scale, th.SCALES["major"])}
    best = None
    for n in range(-7, 8):                         # n sharps (negative: flats); tonic of that major key
        maj = {(7 * n + i) % 12 for i in th.SCALES["major"]}
        if pcs <= maj and (best is None or abs(n) < abs(best)):
            best = n
    if best is not None and best != 0:
        return best < 0
    return "b" in tonic[1:] or (tonic in _FLAT_MAJOR and scale == "major") or \
        (tonic in _FLAT_MINOR and scale in ("minor", "harmonic_minor", "melodic_minor", "dorian"))


def spell(p, score, beat=0.0):
    """Note name in the key at `beat`: scale notes with the key signature's accidentals. A note outside the scale:
    in a flat key a flat (Eb in G min'yo), except the leading tone a semitone below the tonic (C# in D minor);
    otherwise a raised degree (sharp) when only the note a semitone below is in the scale, a lowered one when
    only the note above is, and when both are, the borrowed degrees b2, b3, b6, b7 as flats (Eb in C major) and
    the rest as sharps (F# in C major)."""
    t, name = key_at(score, beat)
    pcs = {(t + i) % 12 for i in th.SCALES[name]}
    flats = _flats(score, beat)
    if p % 12 in pcs:
        return th.name(p, flats=flats)
    if flats:                           # flat keys: chromatic notes as flats (Eb in G min'yo), the leading tone sharp
        return th.name(p, flats=(p - t) % 12 != 11)
    below, above = (p - 1) % 12 in pcs, (p + 1) % 12 in pcs
    if below and above:                 # both readings possible: borrowed b2 b3 b6 b7 as flats, #4 and others sharp
        return th.name(p, flats=(p - t) % 12 in (1, 3, 8, 10))
    return th.name(p, flats=not below)


def _deg(p, tonic, sc):
    """MIDI pitch -> (diatonic index, chromatic offset above that scale note)."""
    rel = p - tonic
    octv, r = divmod(rel, 12)
    i = max(j for j, s in enumerate(sc) if s <= r)
    return octv * len(sc) + i, r - sc[i]


def _pitch(D, off, tonic, sc):
    octv, i = divmod(D, len(sc))
    return tonic + 12 * octv + sc[i] + off


def shift(motif, steps, score, beat=0.0):
    t, name = key_at(score, beat); sc = th.SCALES[name]
    out = []
    for p, d in motif:
        if p is None:
            out.append((None, d)); continue
        D, off = _deg(p, t, sc)
        out.append((_pitch(D + steps, off, t, sc), d))
    return out


def invert(motif, axis, score, beat=0.0):
    t, name = key_at(score, beat); sc = th.SCALES[name]
    A, _ = _deg(th.midi(axis), t, sc)
    out = []
    for p, d in motif:
        if p is None:
            out.append((None, d)); continue
        D, off = _deg(p, t, sc)
        out.append((_pitch(2 * A - D, off, t, sc), d))
    return out


def retrograde(motif):
    return list(reversed(motif))


def augment(motif, factor):
    return [(p, d * factor) for p, d in motif]


def sequence(motif, steps, score, beat=0.0):
    out = []
    for s in steps:
        out += shift(motif, s, score, beat)
    return out


def fit_harmony(motif, score, beat0=0.0):
    """Align scale steps with chromatic chords: a note that is an alteration of a tone of the chord sounding at it
    (same letter name, a semitone apart, e.g. C against the C# of A7 in D minor, or B against the Bb of Gm) is
    changed to the chord's version. Other non-chord tones (passing notes, appoggiaturas) are left alone.
    Uses the score's intended harmony (Score.chords). Returns (motif, [(beat, old, new)])."""
    out, changes, b = [], [], float(beat0)
    for p, d in motif:
        if p is not None:
            h = score.harmony_at(b)
            if h:
                tones = set(th.chord_pcs(h))
                if p % 12 not in tones:
                    for c in ((p + 1) % 12, (p - 1) % 12):
                        alt = p + (1 if c == (p + 1) % 12 else -1)
                        if c in tones and spell(alt, score, b)[0] == spell(p, score, b)[0]:
                            changes.append((b, spell(p, score, b), spell(alt, score, b)))
                            p = alt
                            break
        out.append((p, d)); b += d
    return out, changes


# cost of each interval under the voice above: thirds, then sixths, then fourths and fifths; never a tritone
_BELOW = {3: 0.0, 4: 0.0, 8: 1.0, 9: 1.0, 5: 2.0, 7: 2.5}
_HOLD = 1.5        # a voice that holds its note while the voice above moves
_FILL = 1.0        # a lower voice doubling a chord tone already sounding while another is missing
_NON_CHORD = 2.5   # a non-chord tone on a beat or a long note
_STACKED = 1.5     # extra when the voice above is itself a non-chord tone there


def _sounding(motif, beat0):
    spans, b = [], float(beat0)
    for p, d in motif:
        spans.append((b, b + d, p)); b += d
    return lambda t: next((p for a, e, p in spans if a <= t + 1e-9 < e), None)


def harmonize(motif, score, beat0=0.0, voices=1, lo=0, scale=None):
    """Voices under a tune in its rhythm (block harmony, as 2nd and 3rd trumpets or a horn section play a march
    tune): voice k sits a third (else a sixth, fourth or fifth) under voice k-1. Candidates are the chord tones
    of the score's harmony and the scale third below; a choice costs its interval (_BELOW), a non-chord tone on
    a beat or long note (_NON_CHORD), 0.3 per semitone of movement, holding while the voice above moves (_HOLD:
    without it the second voice sits on one note while the tune climbs through a chord) and, for the lower
    voices, doubling a chord tone while another is missing (_FILL). scale: pitch classes for the scale thirds
    (default: the key at each note); lo: lowest pitch to use (below it a voice doubles the one above).
    Returns a list of `voices` motifs."""
    above = [_sounding(motif, beat0)]
    lines, upper = [], motif
    for v in range(voices):
        out, b, prev, prev_up = [], float(beat0), None, None
        for p, d in upper:
            if p is None:
                out.append((None, d)); b += d; prev_up = None; continue
            if scale is None:
                t, name = key_at(score, b)
                sc = {(t + i) % 12 for i in th.SCALES[name]}
            else:
                sc = set(scale)
            h = score.harmony_at(b)
            pcs = set(th.chord_pcs(h)) if h else set()
            strong = abs(b - round(b)) < 1e-6 or d >= 1
            taken = {f(b) % 12 for f in above if f(b) is not None}
            cand = {q for q in range(p - 9, p - 2) if q % 12 in pcs and p - q in _BELOW}
            cand |= {q for q in (p - 3, p - 4) if q % 12 in sc}
            cand = sorted(q for q in cand if q >= lo)
            if not cand:
                out.append((p, d)); prev, prev_up = p, p; b += d; continue

            def cost(q):
                c = _BELOW.get(p - q, 3.0)
                if strong and q % 12 not in pcs:
                    # worse still when the voice above is already off the chord: two stacked dissonances on a
                    # beat (C5 over A4 on a Bb chord) instead of one anchored by a chord tone
                    c += _NON_CHORD + (_STACKED if p % 12 not in pcs else 0.0)
                if prev is not None:
                    c += 0.3 * abs(q - prev)
                    if q == prev and prev_up is not None and p != prev_up:
                        c += _HOLD
                if v > 0 and strong and q % 12 in taken and pcs - taken:
                    c += _FILL
                return c
            q = min(cand, key=cost)
            out.append((q, d)); prev, prev_up = q, p; b += d
        lines.append(out); above.append(_sounding(out, beat0)); upper = out
    return lines


def chord_tone_below(motif, score, beat0=0.0):
    """The 2nd part of an arpeggiated figure (a fanfare): under each note the chord tone directly below it (3 to
    6 semitones), so the two parts climb and fall together. For a tune, harmonize() is the better choice; for
    arpeggios it makes the lower part hold one note while the upper one climbs."""
    out, b = [], float(beat0)
    for p, d in motif:
        if p is None:
            out.append((None, d))
        else:
            h = score.harmony_at(b)
            pcs = set(th.chord_pcs(h)) if h else set()
            cand = [q for q in range(p - 6, p - 2) if q % 12 in pcs]
            out.append((max(cand) if cand else p - 4, d))
        b += d
    return out


def held_windows(motif, beat0=0.0, min_hold=3.0, min_len=2.0):
    """Where a tune holds one note for min_hold beats or more: (start, end) spans, from the first whole beat after
    the note has sounded (a beat later, so it is heard first) to its end, at least min_len beats long. This is
    where another section can answer (call and response) without covering the tune."""
    out, b = [], float(beat0)
    for p, d in motif:
        if p is not None and d >= min_hold:
            w0 = float(int(b) + 1 + (1 if b != int(b) else 0))
            w1 = float(int(b + d))
            if w1 - w0 >= min_len:
                out.append((w0, w1))
        b += d
    return out


def _dur_text(d):
    f = Fraction(d).limit_denominator(96)
    if f.denominator in (1, 2, 4, 8, 16):
        s = f"{float(f):g}"
        return s[1:] if s.startswith("0.") else s
    return f"{f.numerator}/{f.denominator}"


def to_text(motif, score, beat0=0.0):
    """Note text for Part.line(beat0, text): bar lines where the score's meter puts them; notes crossing a bar
    line are split and tied. Pitch names follow the key (flats in flat keys)."""
    b = Fraction(beat0).limit_denominator(960)
    bar = Fraction(0)
    while bar + Fraction(score.bar_len(float(bar))).limit_denominator(960) <= b:
        bar += Fraction(score.bar_len(float(bar))).limit_denominator(960)
    nxt = bar + Fraction(score.bar_len(float(bar))).limit_denominator(960)
    toks = []
    for p, d in motif:
        d = Fraction(d).limit_denominator(960)
        while d > 0:
            take = min(d, nxt - b)
            more = d - take > 0
            if p is None:
                toks.append(f"r:{_dur_text(take)}")
            else:
                toks.append(f"{spell(p, score, float(b))}:{_dur_text(take)}" + (":~" if more else ""))
            b += take; d -= take
            if b >= nxt:
                toks.append("|")
                nxt = b + Fraction(score.bar_len(float(b))).limit_denominator(960)
    if toks and toks[-1] == "|":
        toks.pop()
    return " ".join(toks)


# ---------------------------------------------------------------- critique

def _line(part):
    """The part's top line: one note per onset (highest of simultaneous notes), sorted by time."""
    by = {}
    for n in part.notes:
        k = round(n.beat, 4)
        if k not in by or n.pitch > by[k].pitch:
            by[k] = n
    return [by[k] for k in sorted(by)]


PHRASE_REST = 0.5          # a rest of at least this many beats ends a phrase (a sung line)
SAME_START_SHARE = 0.75    # warn when this share of a section's phrases start the same way


def phrase_variety(part, score):
    """Do a section's lines all start alike? Per section with 6 or more phrases: the share of phrases that start
    at the same place in the bar with the same first two durations, and the pitch span all of them stay in.
    Verses where 22 of 24 lines started on the half beat after a rest with three eighths, each line rising a
    few steps and falling inside A4-G5, were heard as "the tune in the middle hardly changes"."""
    ns = _line(part)
    if not ns or not score.sections:
        return []
    meters = {m for _, m in score.meter_pts}
    bar_len = (lambda m: m[0] * 4 / m[1])(next(iter(meters))) if len(meters) == 1 else None
    phrases, cur = [], [ns[0]]
    for a, b in zip(ns, ns[1:]):
        if b.beat - (a.beat + a.dur) >= PHRASE_REST - 1e-9:
            phrases.append(cur); cur = []
        cur.append(b)
    phrases.append(cur)
    secs = sorted(score.sections, key=lambda x: x[1]) + [("end", float("inf"))]
    out = []
    for (sname, s0), (_, s1) in zip(secs, secs[1:]):
        ph = [p for p in phrases if s0 - 1e-9 <= p[0].beat < s1 - 1e-9 and len(p) >= 3]
        if len(ph) < 6:
            continue
        sig = lambda p: (round(p[0].beat % bar_len, 3) if bar_len else None, tuple(round(n.dur, 3) for n in p[:2]))
        counts = {}
        for p in ph:
            counts[sig(p)] = counts.get(sig(p), 0) + 1
        top, k = max(counts.items(), key=lambda kv: kv[1])
        lo, hi = min(n.pitch for p in ph for n in p), max(n.pitch for p in ph for n in p)
        where = f"beat {top[0] + 1:g}" if top[0] is not None else "the same place"
        msg = (f"{part.name}, {sname}: {k} of {len(ph)} phrases start the same way ({where}, then "
               f"{' '.join(f'{d:g}' for d in top[1])}); all inside {spell(lo, score, s0)}-{spell(hi, score, s0)}")
        if k / len(ph) >= SAME_START_SHARE:
            out.append(("warn", msg + ": the lines sound alike. Vary how they start (on the beat with a long note, "
                                      "after a beat's rest, from a pickup) and give pairs of lines their own role: "
                                      "a statement, its sequence higher, a contrasting pair, a climb"))
        else:
            out.append(("info", msg))
    return out


def critique(part, score):
    """Statistics and suggestions for a melody line, from common melody-writing guidance: range, steps against
    leaps, recovery after large leaps (step back the other way), a single high point, repeated notes, rhythm
    variety, recurring figures (what makes a tune memorable) and where phrases end. Info lines are numbers to
    judge; warnings flag a likely weakness, not an error."""
    ns = _line(part)
    out = []
    if len(ns) < 8:
        return out
    name = part.name
    ps = [n.pitch for n in ns]
    iv = [b - a for a, b in zip(ps, ps[1:])]
    nm = lambda p: spell(p, score, ns[0].beat)
    span = max(ps) - min(ps)
    steps = sum(1 for i in iv if 0 < abs(i) <= 2) / len(iv)
    leaps = sum(1 for i in iv if abs(i) >= 5) / len(iv)
    rep = sum(1 for i in iv if i == 0) / len(iv)
    out.append(("info", f"{name} melody: {len(ns)} notes, range {nm(min(ps))}-{nm(max(ps))} ({span} semitones), "
                        f"steps {steps:.0%}, leaps of a 4th or more {leaps:.0%}, repeated notes {rep:.0%}"))
    if span > 19:
        out.append(("warn", f"{name}: range {span} semitones, wider than an octave and a fifth: hard to sing, "
                            f"and it loses a clear register"))
    if span < 5:
        out.append(("warn", f"{name}: range only {span} semitones: the line hardly moves"))
    if steps < 0.3 and len(iv) >= 12:
        out.append(("warn", f"{name}: only {steps:.0%} of moves are steps: an angular line; most memorable "
                            f"melodies move mainly by step and use leaps as events"))
    # large leaps (a fifth or more) and whether the next move turns back (by step or small skip)
    big = [k for k, i in enumerate(iv) if abs(i) >= 7 and k + 1 < len(iv)]
    if big:
        back = [k for k in big if iv[k + 1] * iv[k] < 0 and abs(iv[k + 1]) <= 4]
        msg = f"{name}: {len(big)} leaps of a fifth or more, {len(back)} followed by a move back the other way"
        if len(big) >= 2 and len(back) < len(big) / 2:
            out.append(("warn", msg + ": after a large leap the line usually turns back by step, which makes the "
                                      "leap sound intended; unrecovered leaps: "
                        + ", ".join(f"{nm(ps[k])}->{nm(ps[k + 1])}@{ns[k + 1].beat:g}" for k in big if k not in back)[:200]))
        else:
            out.append(("info", msg))
    # high point
    top = max(ps)
    at = [n.beat for n in ns if n.pitch == top]
    groups = 1 + sum(1 for a, b in zip(at, at[1:]) if b - a > 4)
    total = max(n.beat + n.dur for n in ns) - ns[0].beat
    pos = (at[0] - ns[0].beat) / total if total > 0 else 0
    out.append(("info", f"{name}: highest note {nm(top)} reached in {groups} place(s), first at "
                        f"{pos:.0%} of the line"))
    if groups >= 3:
        out.append(("warn", f"{name}: the highest note {nm(top)} comes back in {groups} places: one peak, placed "
                            f"late (around two thirds of the way), gives the line an arc"))
    # repeated notes
    run, best = 1, 1
    for i in iv:
        run = run + 1 if i == 0 else 1; best = max(best, run)
    if best >= 6:
        out.append(("warn", f"{name}: {best} repeated notes in a row: fine for a chant or a rhythmic hook, "
                            f"otherwise the line stalls"))
    # rhythm variety
    durs = {round(n.dur, 3) for n in ns}
    if len(durs) == 1 and len(ns) >= 16:
        out.append(("warn", f"{name}: every note lasts {ns[0].dur:g} beats: vary the rhythm (long notes at "
                            f"phrase ends, shorter ones as pickups)"))
    # recurring figures: the same 4-note shape (intervals and rhythm) at two or more places
    shapes = {}
    for k in range(len(ns) - 3):
        key = (tuple(iv[k:k + 3]), tuple(round(n.dur, 3) for n in ns[k:k + 4]))
        shapes.setdefault(key, []).append(ns[k].beat)
    rec = {k: v for k, v in shapes.items() if len(v) >= 2 and v[-1] - v[0] >= 2}
    # also transposed repeats (rhythm and contour directions equal)
    contour = {}
    for k in range(len(ns) - 3):
        key = (tuple((i > 0) - (i < 0) for i in iv[k:k + 3]), tuple(round(n.dur, 3) for n in ns[k:k + 4]))
        contour.setdefault(key, []).append(ns[k].beat)
    rec_c = {k: v for k, v in contour.items() if len(v) >= 2 and v[-1] - v[0] >= 2}
    out.append(("info", f"{name}: {len(rec)} 4-note figures recur exactly, {len(rec_c)} recur in shape and rhythm "
                        f"(possibly at another pitch)"))
    if not rec_c and len(ns) >= 24:
        out.append(("warn", f"{name}: no 4-note figure comes back, even at another pitch: a melody without "
                            f"recurring figures is hard to remember; repeat or sequence a motif"))
    # phrase ends: notes followed by a rest of a beat or more, long notes (>= 2 beats), and the last note
    t, scale = key_at(score, ns[-1].beat)
    stable = {(t + th.SCALES[scale][i]) % 12 for i in (0, 2, 4) if i < len(th.SCALES[scale])}
    ends = [k for k in range(len(ns)) if k == len(ns) - 1 or ns[k].dur >= 2
            or ns[k + 1].beat - (ns[k].beat + ns[k].dur) >= 1]
    on_stable = [k for k in ends if ps[k] % 12 in stable]
    last_ok = ps[-1] % 12 == t
    out.append(("info", f"{name}: {len(ends)} phrase ends (long notes or before rests), {len(on_stable)} on scale "
                        f"degrees 1, 3 or 5; the last note {nm(ps[-1])} is "
                        + ("the tonic" if last_ok else f"not the tonic ({spell(t + 60, score, ns[-1].beat)[:-1]})")))
    return out + phrase_variety(part, score)
