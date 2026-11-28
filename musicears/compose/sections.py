"""Per-section facts about a built mix, written by build to sections.txt.

For every section of the score (Score.section): the loudness of the mix (BS.1770 integrated, LUFS), the melody
parts sounding, the three loudest other parts (power after the mix gains, dry), a note when two melody-role
parts play different lines at the same time, and the two texture measures of compose/texture.py (activity
around the tune, inner parts standing still) with a note past their thresholds. Whole-piece loudness hides a missing dynamic shape: here a soft
trio, a loudest final strophe and a too-quiet drum-corps opening show up as numbers.

  section_report(score, stems, gains, sr, mixed) -> [row dict]
  format_report(rows) -> text

What it does not measure: whether the tune is audible. A melody-over-accompaniment power ratio was tried and
did not match listening (a brass-band march): a clear high tune measured -3.7 dB against everything else, and
a low tune heard as lost under a continuous trumpet figure, clarinet arpeggios and a bass trombone on every
beat measured -0.9 dB, also within the tune's own register (-2.5 dB clear, +0.9 dB lost). What buried it was
texture, not level. compose.verify's melody recall did not separate them either: that section was the lowest in
every version, the one judged perfect included (57% busy, 52% after the fix). Ask the listener
(compose/feedback.py).

The different-lines note: mix gains are set per part from its role, so a counter-line written on a melody-role
part plays at melody level. One part per musical function (references/styles/orchestral.md).
"""
import itertools
from . import texture
import numpy as np
import pyloudnorm as pyln


def _power(y):
    m = y.mean(axis=1) if y.ndim == 2 else y
    return float(np.mean(m.astype(np.float64) ** 2)) if len(m) else 0.0


def _pc_at(part, t):
    for n in part.notes:
        if n.beat <= t < n.beat + n.dur:
            return n.pitch % 12
    return None


def different_lines(score, names, b0, b1, step=0.25, min_overlap=2.0, min_onsets=4):
    """Pairs of parts that move together (each with at least min_onsets notes starting while the other sounds,
    so a held chord or a long tune note under an answering figure does not count) for at least min_overlap
    beats in [b0, b1), sharing the pitch class less than half of that time: (a, b, overlap beats, agreement)."""
    out = []
    grid = np.arange(b0, b1, step)
    for a, b in itertools.combinations(sorted(names), 2):
        pa_, pb_ = score.parts[a], score.parts[b]
        both = [(pa, pb) for t in grid if (pa := _pc_at(pa_, t)) is not None and (pb := _pc_at(pb_, t)) is not None]
        if len(both) * step < min_overlap:
            continue
        on_a = sum(1 for n in pa_.notes if b0 <= n.beat < b1 and _pc_at(pb_, n.beat) is not None)
        on_b = sum(1 for n in pb_.notes if b0 <= n.beat < b1 and _pc_at(pa_, n.beat) is not None)
        if min(on_a, on_b) < min_onsets:
            continue
        agree = sum(pa == pb for pa, pb in both) / len(both)
        if agree < 0.5:
            out.append((a, b, len(both) * step, agree))
    return out


def section_report(score, stems, gains, sr, mixed):
    """stems: {part: audio as rendered}; gains: {part: mix gain in dB} (mix.mix); mixed: the final mix."""
    secs = sorted(score.sections, key=lambda x: x[1])
    meter = pyln.Meter(sr)
    rows = []
    for i, (name, b0) in enumerate(secs):
        b1 = secs[i + 1][1] if i + 1 < len(secs) else score.end
        if b1 <= b0:
            continue
        t0, t1 = score.sec(b0), score.sec(b1)
        a, e = int(t0 * sr), int(t1 * sr)
        lufs = meter.integrated_loudness(mixed[a:e]) if e - a > int(0.5 * sr) else float("-inf")
        sounding = {k for k, p in score.parts.items() if any(b0 <= n.beat < b1 for n in p.notes)}
        mel = sorted(k for k in sounding if score.parts[k].role == "melody")
        pw = {k: _power(stems[k][a:e]) * 10 ** (gains.get(k, 0.0) / 10) for k in stems if k not in mel}
        loudest = [k for k, v in sorted(pw.items(), key=lambda kv: -kv[1]) if v > 0][:3]
        near, near_by = texture.near_onsets(score, b0, b1)
        holds, holds_by = texture.inner_holds(score, b0, b1)
        rows.append({"section": name, "start_s": t0, "end_s": t1, "lufs": lufs, "melody": mel,
                     "loudest_others": loudest, "different_lines": different_lines(score, mel, b0, b1),
                     "near_onsets": near, "near_by": near_by, "inner_holds": holds, "holds_by": holds_by})
    return rows


def format_report(rows):
    out = ["sections: mix loudness, melody parts (role melody), loudest other parts (after mix gains)"]
    for r in rows:
        out.append(f"  {r['section']:12s} {r['start_s']:6.1f}-{r['end_s']:6.1f} s  {r['lufs']:6.1f} LUFS  "
                   f"melody: {', '.join(r['melody']) or '-'};  loudest others: {', '.join(r['loudest_others']) or '-'}")
        if r["melody"]:
            out.append(f"      around the tune: {r['near_onsets']:.1f} notes/beat within an octave, not on its onsets; "
                       f"inner parts holding while it moves: {r['inner_holds']:.2f}/bar")
        if r["near_onsets"] >= texture.BUSY_NEAR_ONSETS:
            top = sorted(r["near_by"].items(), key=lambda kv: -kv[1])[:3]
            out.append(f"      note: busy around the tune (a strain judged busy measured 3.3, strains judged fine 1.5-2.3); "
                       f"most: {', '.join(f'{k} {v}' for k, v in top)}")
        if r["inner_holds"] >= texture.STATIC_HOLDS:
            top = sorted(r["holds_by"].items(), key=lambda kv: -kv[1])[:3]
            out.append(f"      note: inner parts stand still while the tune moves (judged static at 0.8/bar); "
                       f"{', '.join(f'{k} {v}' for k, v in top)}; ml.harmonize writes moving voices")
        for a, b, ov, agree in r["different_lines"]:
            out.append(f"      note: {a} and {b} (both role melody) play different lines here ({ov:g} beats together, "
                       f"same pitch class {agree:.0%} of it); a counter-line on a melody part is mixed at melody level")
    return "\n".join(out)
