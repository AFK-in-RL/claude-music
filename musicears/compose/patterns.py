"""Reusable accompaniment, bass and drum patterns. Each writes into a Part from a chord list as returned by
Score.chords() ([(beat, symbol, beats), ...]) and voices chords with smooth voice leading.

  comp(part, chords, style, lo, hi, vel, voices)   styles: block pad arp arp_updown alberti waltz offbeat oompah strum
                                                   charleston stabs; part may be a list of one-note parts (divisi)
  bass(part, chords, style, lo, hi, vel, rng)      styles: root root5 march waltz walking octaves pedal
  groove(part, beat0, bars, style, vel, meter)     styles: rock pop8 pop16 four_on_floor swing brush bossa march waltz trap
  fill(part, beat0, beats, kind, vel)              kinds: toms snare crash
  taiko(part, beat0, bars, style, vel)             styles: matsuri (festival don-don-kara-ka), dodon (accents)
  parade_step(part, beat0, beats, vel, cymbals)    the march step: bass drum (and clash cymbals) every beat
  roll_into(part, score, target, beats, swell)     snare roll and a cymbal swell peaking on `target`
  fanfare_figure(chords, lo, hi, start)            arpeggio trumpet figure (motif); clip_chords(chords, b0, b1)
"""
import numpy as np
from . import theory as th


def _voiced(chords, lo, hi, voices, root_position=False):
    prev, out = None, []
    for b, sym, d in chords:
        v = th.voice(sym, lo, hi, n=voices, prev=prev, root_position=root_position and prev is None)
        out.append((b, sym, d, v)); prev = v
    return out


DIVISI_STYLES = ("pad", "block", "waltz", "offbeat", "oompah", "charleston", "stabs")


def comp(part, chords, style="block", lo="E3", hi="A4", vel=None, voices=None):
    """part: one Part, or a list of one-note parts (brass or wind divisi, e.g. [horn 1, horn 2, horn 3]). With a
    list each chord is voiced in len(parts) voices and the top voice goes to the first part, so no part plays two
    notes at once and the voices never cross; a chord with fewer notes than parts doubles its root below."""
    if isinstance(part, (list, tuple)):
        parts = list(part)
        if style not in DIVISI_STYLES:
            raise ValueError(f"comp style {style!r} cannot be divided between parts (divisi styles: {', '.join(DIVISI_STYLES)})")
        vel = vel or parts[0].vel
        for b, sym, d, v in _voiced(chords, lo, hi, len(parts)):
            v = sorted(v)
            while len(v) < len(parts):
                r = th.parse_chord(sym)[0]
                v.insert(0, max(q for q in range(v[0] - 12, v[0]) if q % 12 == r))
            for p, n in zip(parts, sorted(v, reverse=True)):
                _comp_chord(p, style, b, d, [n], vel)
        return
    vel = vel or part.vel
    for b, sym, d, v in _voiced(chords, lo, hi, voices):
        _comp_chord(part, style, b, d, v, vel)


def _comp_chord(part, style, b, d, v, vel):
    """One chord v (MIDI notes) lasting d beats from beat b in the given comp style."""
    if style == "pad":
        for n in v: part.add(b, d, n, vel - 6, sound=1.0)
    elif style == "block":
        for k in np.arange(0, d, 1.0):
            for n in v: part.add(b + k, 0.9, n, vel if k == 0 else vel - 8)
    elif style in ("arp", "arp_updown"):
        seq = v + [v[0] + 12]
        order = list(range(len(seq))) + (list(range(len(seq) - 2, 0, -1)) if style == "arp_updown" else [])
        for i, k in enumerate(np.arange(0, d, 0.5)):
            part.add(b + k, 0.5, seq[order[i % len(order)]], vel - (0 if i % 2 == 0 else 8), sound=0.9)
    elif style == "alberti":
        lo_n, mid, top = v[0], v[len(v) // 2], v[-1]
        for i, k in enumerate(np.arange(0, d, 0.5)):
            part.add(b + k, 0.5, [lo_n, top, mid, top][i % 4], vel - (0 if i % 4 == 0 else 10), sound=0.9)
    elif style == "waltz":          # chords on beats 2 and 3 of each 3-beat bar (bass plays beat 1)
        for k in np.arange(0, d, 3.0):
            for kk in (1, 2):
                if k + kk < d:
                    for n in v: part.add(b + k + kk, 0.8, n, vel - 6)
    elif style == "offbeat":
        for k in np.arange(0.5, d, 1.0):
            for n in v: part.add(b + k, 0.45, n, vel - 4)
    elif style == "oompah":         # chords on beats 2 and 4 (bass/tuba on 1 and 3)
        for k in np.arange(1.0, d, 2.0):
            for n in v: part.add(b + k, 0.6, n, vel - 2)
    elif style == "strum":          # guitar-like: chord spread upward over ~30 ms per beat-pair
        for k in np.arange(0, d, 1.0):
            down = int(k) % 2 == 0
            ns = v if down else v[::-1]
            for i, n in enumerate(ns):
                part.add(b + k + i * 0.03, 0.9 - i * 0.03, n, vel - (0 if down else 12))
    elif style == "charleston":     # jazz comping: beat 1 and the 'and' of 2 in each 4-beat span
        for k in np.arange(0, d, 4.0):
            for off, dur in ((0, 0.5), (1.5, 0.4)):
                if k + off < d:
                    for n in v: part.add(b + k + off, dur, n, vel - (0 if off == 0 else 4))
    elif style == "stabs":          # pop: syncopated eighths (1, 1.5-rest, 2.5, 3.5) per 4 beats
        for k in np.arange(0, d, 4.0):
            for off in (0, 1.5, 2.5, 3.5):
                if k + off < d:
                    for n in v: part.add(b + k + off, 0.35, n, vel - (0 if off == 0 else 6))
    else:
        raise ValueError(f"unknown comp style {style!r}")


def bass(part, chords, style="root", lo="E1", hi="E3", vel=None, rng=None):
    vel = vel or part.vel
    rng = rng or np.random.default_rng(0)
    prev = None
    for i, (b, sym, d) in enumerate(chords):
        r = th.bass_note(sym, lo, hi, near=prev if prev is not None else th.midi("A1") + 12)
        r_pc, iv, _ = th.parse_chord(sym)
        fifth = r + 7 if r + 7 <= th.midi(hi) else r - 5
        if style == "root":
            part.add(b, d * 0.95, r, vel)
        elif style == "root5":
            for k in np.arange(0, d, 2.0):
                part.add(b + k, min(2.0, d - k) * 0.9, r if int(k / 2) % 2 == 0 else fifth, vel - (0 if k == 0 else 6))
        elif style == "waltz":
            for k in np.arange(0, d, 3.0):
                part.add(b + k, 0.9, r if int(k / 3) % 2 == 0 else fifth, vel)
        elif style == "march":          # 2/4 march: a short note on every beat, root and fifth alternating
            for j, k in enumerate(np.arange(0, d, 1.0)):
                part.add(b + k, 0.6, r if j % 2 == 0 else fifth, vel - (0 if j % 2 == 0 else 8))
        elif style == "octaves":
            for j, k in enumerate(np.arange(0, d, 0.5)):
                part.add(b + k, 0.45, r if j % 2 == 0 else r + 12, vel - (0 if j % 2 == 0 else 10))
        elif style == "pedal":
            part.add(b, d * 0.98, prev if prev is not None else r, vel)
            r = prev if prev is not None else r
        elif style == "walking":
            # quarter notes: root, chord tone, passing tone, chromatic approach to the next chord's root
            nxt_sym = chords[i + 1][1] if i + 1 < len(chords) else sym
            nxt = th.bass_note(nxt_sym, lo, hi, near=r)
            tones = sorted({r + x for x in iv if 0 < x < 12} | {r + 12 if r + 12 <= th.midi(hi) else r - 12})
            beats = int(round(d))
            line = [r]
            for k in range(1, beats):
                if k == beats - 1:
                    line.append(nxt + (1 if nxt < line[-1] else -1))     # approach by half step
                else:
                    cand = [t for t in tones if abs(t - line[-1]) <= 7 and t != line[-1]] or tones
                    line.append(int(rng.choice(cand)))
            for k, n in enumerate(line):
                n = min(max(n, th.midi(lo)), th.midi(hi))
                part.add(b + k, 0.95, n, vel - (0 if k == 0 else 6))
        else:
            raise ValueError(f"unknown bass style {style!r}")
        prev = r


GROOVES = {  # per bar of 4 beats unless noted; step 0.5 or 0.25; 'x' hit, 'o' soft hit, '.' rest
    "rock": {"kick": "x...x.x.", "snare": "..x...x.", "hh": "xxxxxxxx"},
    "pop8": {"kick": "x..x..x.", "snare": "..x...x.", "hh": "xoxoxoxo"},
    "pop16": {"kick": "x.....x.x.......", "snare": "....x.......x...", "hh": "xoxoxoxoxoxoxoxo"},
    "four_on_floor": {"kick": "x.x.x.x.", "clap": "..x...x.", "hho": ".x.x.x.x", "hh": "x.x.x.x."},
    "swing": {"ride": "x.xxx.xx", "pedal": "..x...x.", "kick": "o.o.o.o."},   # ride swung by Part.swing
    "brush": {"snare": "xoxoxoxo", "pedal": "..x...x.", "kick": "o.......", "ride": "x.x.x.x."},
    "bossa": {"kick": "x..xx..x", "rim": "x..x..x...x..x..", "hh": "xxxxxxxx"},
    "march": {"snare": "x.xxx.x.x.xxx.x.", "kick": "x...x...", "crash": "x......."},
    "trap": {"kick": "x.......x.x.....", "snare": "........x.......", "hh": "xxxxxxxxxxxxxxxx"},
}
GROOVES_3 = {"waltz": {"kick": "x.....", "snare": "..x.x.", "hh": "x.x.x."}}


def groove(part, beat0, bars, style, vel=None, meter=4):
    vel = vel or part.vel
    pat = (GROOVES_3 if meter == 3 else GROOVES)[style]
    for bar in range(bars):
        for drum, s in pat.items():
            step = meter / len(s)
            for i, c in enumerate(s):
                if c in "xo":
                    part.add(beat0 + bar * meter + i * step, min(step, 0.25), drum, vel if c == "x" else vel - 22)


def fill(part, beat0, beats=1.0, kind="toms", vel=None):
    vel = vel or part.vel
    if kind == "toms":
        drums = ["tom1", "tom1", "tom2", "tom2", "tom3", "tom3", "floor", "floor"]
    elif kind == "snare":
        drums = ["snare"] * 8
    elif kind == "crash":
        part.add(beat0, 1.0, "crash", vel + 10); part.add(beat0, 0.5, "kick", vel + 5); return
    else:
        raise ValueError(kind)
    n = int(beats * 4)
    for i in range(n):
        part.add(beat0 + i * 0.25, 0.25, drums[int(i / n * len(drums))], vel - 10 + int(20 * i / n))


def taiko(part, beat0, bars, style="matsuri", vel=None, don="C3", ka="G4"):
    """Taiko on the GM Taiko Drum program (a pitched part): 'don' = drum head (low), 'ka' = rim (high, short)."""
    vel = vel or part.vel
    pats = {"matsuri": [("don", 0, 1), ("don", 0.75, 0), ("ka", 1.5, 0), ("don", 2, 1), ("ka", 2.5, 0), ("don", 3, 1), ("ka", 3.5, 0)],
            "dodon": [("don", 0, 1), ("don", 0.5, 1), ("don", 2, 1), ("ka", 3, 0), ("ka", 3.5, 0)]}[style]
    for bar in range(bars):
        for kind, off, acc in pats:
            part.add(beat0 + bar * 4 + off, 0.5 if kind == "don" else 0.2, don if kind == "don" else ka,
                     vel + (10 if acc else -6) if kind == "don" else vel - 18)


# ---------------------------------------------------------------- marches and fanfares

# suspended-cymbal swells on the orchestra kit: seconds from the start of the note to the peak of the crescendo
# (envelopes measured with dev/probe_rolls.py)
SWELL_PEAK_S = {"cymbal_swell": 1.5, "cymbal_swell_long": 3.75}


def parade_step(part, beat0, beats, vel=96, cymbals=None, every=True, drop=12, drum="bass_drum", cymbal="cymbals"):
    """The march step: the bass drum on every beat, `drop` velocity weaker on the off-steps (strong-weak, as in
    2/4); clash cymbals with it at velocity `cymbals`, on every beat or (every=False) on the strong steps only.
    Names are the orchestra kit's; pass drum="kick", cymbal="crash" for a drum kit."""
    for k in range(int(beats)):
        w = 0 if k % 2 == 0 else drop
        part.add(beat0 + k, 1, drum, vel=vel - w)
        if cymbals and (every or k % 2 == 0):
            part.add(beat0 + k, 1, cymbal, vel=cymbals - w)


def _beat_before(score, target, seconds):
    """The beat that lies `seconds` before `target` on the score's tempo map."""
    t = score.sec(target) - seconds
    lo, hi = 0.0, float(target)
    if t <= 0:
        return 0.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if score.sec(mid) < t else (lo, mid)
    return (lo + hi) / 2


def roll_into(part, score, target, beats, swell="cymbal_swell", vel=100, swell_vel=112):
    """A snare roll (orchestra kit "snare_roll") for `beats` ending on `target`, and a suspended-cymbal swell
    started so its peak lands on `target` (SWELL_PEAK_S seconds, converted with the tempo map). Shape the roll
    with part.dyn over the same span; keep rolls on a part of their own so that dyn does not touch other
    drums. swell=None for the roll alone."""
    part.add(target - beats, beats, "snare_roll", vel=vel)
    if swell:
        start = _beat_before(score, target, SWELL_PEAK_S[swell])
        part.add(start, target - start, swell, vel=swell_vel)


def clip_chords(chords, b0, b1):
    """A chord list (Score.chords) cut to the span [b0, b1)."""
    out = []
    for b, sym, d in chords:
        a, e = max(b, b0), min(b + d, b1)
        if e > a:
            out.append((a, sym, e - a))
    return out


def fanfare_figure(chords, lo, hi, start):
    """A trumpet figure as a motif [(pitch, beats)] covering the chords without gaps: per half note a dotted
    eighth, a sixteenth and a quarter through three successive chord tones within [lo, hi] (MIDI), climbing on
    one half note and falling on the next; each figure starts near where the last one ended but never on that
    same note. Best as an answer in the tune's long notes (melody.held_windows) rather than under a moving tune.
    A one-beat chord gets the dotted eighth and sixteenth only."""
    out, prev, k = [], th.midi(start) if isinstance(start, str) else start, 0
    lo, hi = th.midi(lo) if isinstance(lo, str) else lo, th.midi(hi) if isinstance(hi, str) else hi
    for b, sym, d in chords:
        t = b
        while t < b + d - 1e-9:
            dur = min(2.0, b + d - t)
            tones = [q for q in range(lo, hi + 1) if q % 12 in th.chord_pcs(sym)]
            if len(tones) < 3:
                raise ValueError(f"fanfare_figure: fewer than three tones of {sym} between {th.name(lo)} and {th.name(hi)}")
            rising = k % 2 == 0
            order = sorted(range(len(tones)), key=lambda j: abs(tones[j] - prev))
            ok = [j for j in order if (j <= len(tones) - 3 if rising else j >= 2) and tones[j] != prev]
            i = ok[0]
            seq = tones[i:i + 3] if rising else tones[i - 2:i + 1][::-1]
            fig = [(seq[0], 0.75), (seq[1], 0.25), (seq[2], dur - 1.0)] if dur > 1 else [(seq[0], 0.75 * dur), (seq[1], 0.25 * dur)]
            out += fig; prev = fig[-1][0]; t += dur; k += 1
    return out
