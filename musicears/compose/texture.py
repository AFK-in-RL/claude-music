"""Texture measures from the score, checked against a listener's judgements (compose/feedback.py).

  near_onsets(score, b0, b1)   independent activity around the tune: notes per beat in other pitched parts
                               within an octave of the tune's top voice, not on a tune onset (1/8 beat)
  inner_holds(score, b0, b1)   static inner parts: per bar, how often a one-note part moving in the tune's
                               rhythm (a 2nd trumpet; not after-beats or block chords) repeats its pitch
                               while the tune moves
The tune is the parts with role="melody" (keep counter-lines on parts of their own: sections.different_lines).

Calibration so far: one brass-band march in three versions, judged by its listener section by section
(2026-11). Small: one section judged busy, four judged thin/static, eleven good.
  near_onsets: the busy strain (continuous trumpet figure, clarinet arpeggios, bass trombone on every beat
    around a low trombone/horn tune) 3.3 per beat; sections judged fine 1.5-2.3 (a thin one 2.2).
  inner_holds: the version judged static ("two identical notes in a row") 0.75-0.8 per bar in its brass strophes,
    an earlier version with the same 2nd-trumpet writing 0.75; the good versions 0 in every section. Counting
    every repeated note instead flagged horn after-beats (5-7 per bar), block chords on every beat and a re-struck
    final chord, which nobody called static: hence the same-rhythm and held-note conditions.
  The busy strain as written had its trumpet figure on a melody-role part, which hides it from near_onsets
  (2.3); sections.different_lines flags exactly that case.
Tried and dropped because they did not separate the judgements: tune-over-accompaniment power, the same within
the tune's register, a Bark-band signal-to-mask ratio, distinct pitch classes at tune onsets, longest
repeated-note run, and the harmony parts' level (lower in the thin version than in the good one for the same
section, but with no threshold that works across sections).
"""
BUSY_NEAR_ONSETS = 3.0      # per beat
STATIC_HOLDS = 0.5          # per bar of 4 beats
_BASS_ROLES = {"bass", "drums", "perc"}


def _notes(p, b0, b1):
    return sorted((n for n in p.notes if b0 <= n.beat < b1), key=lambda n: n.beat)


def _tune_top(score, b0, b1):
    mel = [p for p in score.parts.values() if p.role == "melody" and _notes(p, b0, b1)]
    def top(t):
        ps = [n.pitch for p in mel for n in p.notes if n.beat <= t < n.beat + n.dur]
        return max(ps) if ps else None
    onsets = sorted({n.beat for p in mel for n in _notes(p, b0, b1)})
    return mel, top, onsets


def near_onsets(score, b0, b1, window=12, tol=0.125):
    """Notes per beat in non-melody pitched parts within `window` semitones of the tune's top voice, excluding
    notes that start within `tol` beats of a tune onset (doublings and block harmony move with the tune).
    Returns (per beat, {part: count})."""
    mel, top, onsets = _tune_top(score, b0, b1)
    if not mel or b1 <= b0:
        return 0.0, {}
    import bisect
    count = {}
    for k, p in score.parts.items():
        if p.role == "melody" or p.instrument.drums:
            continue
        for n in _notes(p, b0, b1):
            i = bisect.bisect_left(onsets, n.beat - tol)
            if i < len(onsets) and abs(onsets[i] - n.beat) <= tol:
                continue
            t = top(n.beat)
            if t is not None and abs(n.pitch - t) <= window:
                count[k] = count.get(k, 0) + 1
    return sum(count.values()) / (b1 - b0), count


def inner_holds(score, b0, b1, tol=0.125, same_rhythm=0.8):
    """Per bar (4 beats): times a harmony voice in the tune's rhythm repeats its pitch while the tune's top voice
    changes. A harmony voice in the tune's rhythm: a one-note non-melody part (not bass, perc or drums) whose
    notes start with a tune note and the tune's notes with one of its notes, both at least `same_rhythm` of the
    time (a 2nd trumpet under the tune). After-beats and block chords on every beat repeat chord tones by
    design and are not counted, nor a note struck again after holding it a bar or more (a final chord).
    Returns (per bar, {part: count})."""
    import bisect
    mel, top, onsets = _tune_top(score, b0, b1)
    def on_tune(t):
        i = bisect.bisect_left(onsets, t - tol)
        return i < len(onsets) and abs(onsets[i] - t) <= tol
    if not mel or b1 <= b0:
        return 0.0, {}
    count = {}
    for k, p in score.parts.items():
        if p.role == "melody" or p.role in _BASS_ROLES or p.instrument.drums or not p.instrument.mono:
            continue
        ns = _notes(p, b0, b1)
        if not ns:
            continue
        starts = [n.beat for n in ns]
        mine = sum(on_tune(t) for t in starts) / len(starts)
        theirs = sum(any(abs(t - u) <= tol for u in starts) for t in onsets) / max(1, len(onsets))
        if mine < same_rhythm or theirs < same_rhythm:
            continue
        for a, b in zip(ns, ns[1:]):
            ta, tb = top(a.beat), top(b.beat)
            if (a.pitch == b.pitch and a.dur < 4 and ta is not None and tb is not None and ta != tb
                    and on_tune(a.beat) and on_tune(b.beat)):      # a.dur < 4: re-striking a held chord is not standing still
                count[k] = count.get(k, 0) + 1
    return sum(count.values()) / ((b1 - b0) / 4), count
