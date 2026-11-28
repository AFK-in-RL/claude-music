"""The melody of an analysed recording as note text (the composing notation), so a tune can be read bar by bar,
studied with compose.melody.critique and transformed with compose.melody (sequence, invert, re-rhythm ...).

  python -u -m musicears.melody_text <listen dir> [--source voice|top] [--from S] [--to S] [--key "D minor"]
                                     [--meter 4] [--class "Strings" | --class all]

Run it on the folder musicears.listen wrote (core environment). Source: 'voice' = the sung notes from the
vocal stem (voice.json, present when the report found a voice); 'top' = the highest note of one transcription
class at each moment (the class holding most of the overall top line, or --class; --class all mixes classes),
bass and drums excluded. Default: voice if present, else top. --meter overrides the bar length when the downbeat
tracker counted half or double bars (see the report's METER line). Note times are mapped to beats on the
regularised beat grid, onsets and ends quantised to a quarter beat (or a third where the onsets in that beat fit
triplets better), overlaps cut (one note at a time), gaps written as rests, bar lines every N beats from the first
tracked downbeat (N = the most common bar length). The key is the report's estimate unless --key is given.
Writes melody.txt in the listen folder and prints it.
"""
import json, os, sys
from collections import Counter
from fractions import Fraction
import numpy as np
from musicears.listen import regular_beats, key_estimate


def skyline(notes):
    notes = sorted(notes, key=lambda n: (n["onset"], -n["pitch"]))
    line = []
    for n in notes:
        # a note belongs to the top line only if no higher note is sounding when it starts (so a lower
        # accompaniment note under a held melody note is skipped); among onsets within 30 ms the highest wins
        if line and n["onset"] - line[-1]["onset"] < 0.03:
            continue
        if any(m["pitch"] > n["pitch"] and m["onset"] < n["onset"] - 0.03 and m["offset"] > n["onset"] + 0.03
               for m in notes):
            continue
        line.append(n)
    return line


def load_notes(d, source, cls=None, t0=0.0, t1=1e9):
    vp, yp = os.path.join(d, "voice.json"), os.path.join(d, "ymt3.json")
    voice = json.load(open(vp)) if os.path.exists(vp) else None
    if source == "voice" or (source is None and voice and voice.get("notes")):
        if not voice or not voice.get("notes"):
            raise SystemExit(f"{vp}: no sung notes (the report found no sustained voice); use --source top")
        tc = voice.get("tuning_cents") or 0.0
        return [(a, a + du, int(round(p - tc / 100))) for a, du, p in voice["notes"]], "sung notes (vocal stem)"
    notes = [n for n in json.load(open(yp))["notes"] if not n["is_drum"] and n["class"] != "Bass"
             and t0 <= n["onset"] < t1]                 # the class is chosen within the requested stretch
    top = skyline(notes)
    if cls is None:
        # the melody instrument: the class that is on top while another class sounds below it (an intro or
        # outro of accompaniment alone does not count); keeping only that class means a note the transcription
        # missed becomes a rest instead of an accompaniment note filling the gap
        dur = Counter()
        for n in top:
            if any(m["class"] != n["class"] and m["pitch"] < n["pitch"] and m["onset"] < n["offset"]
                   and m["offset"] > n["onset"] for m in notes):
                dur[n["class"]] += n["offset"] - n["onset"]
        if not dur:
            for n in top:
                dur[n["class"]] += n["offset"] - n["onset"]
        cls = dur.most_common(1)[0][0]
    if cls != "all":
        top = skyline([n for n in notes if n["class"] == cls])
    # register: a melody stays in its register, so a top-line note more than an octave below the upper part of
    # the top line around it (80th percentile within 3 s; the median sank into the accompaniment where many
    # melody notes were missing) is accompaniment showing through a gap; it is dropped and becomes a rest
    keep = []
    for n in top:
        near = [m["pitch"] for m in top if m is not n and abs(m["onset"] - n["onset"]) <= 3.0]
        if not near or n["pitch"] >= np.percentile(near, 80) - 12:
            keep.append(n)
    top = keep
    return [(n["onset"], n["offset"], n["pitch"]) for n in top], \
        f"top voice of the transcription class '{cls}'" if cls != "all" else "top transcribed voice (all classes but bass and drums)"


_KEY_NAME = {("C#", "major"): "Db", ("D#", "major"): "Eb", ("G#", "major"): "Ab", ("A#", "major"): "Bb",
             ("A#", "minor"): "Bb", ("D#", "minor"): "Eb"}


def conventional(key):
    """The report names keys with sharps ('D# major'); write them as musicians do ('Eb major')."""
    tonic, _, mode = key.partition(" ")
    return f"{_KEY_NAME.get((tonic, mode), tonic)} {mode}"


def quantise(on_b, grid_of):
    return round(on_b * grid_of) / grid_of


def extract(d, t0=0.0, t1=1e9, source=None, cls=None, meter_opt=None):
    """The melody between t0 and t1 s as quantised events [[onset beat, end beat, midi]] on the regularised
    beat grid, beats counted from the first tracked downbeat. Returns a dict with the events ('notes'), the
    grid ('beat_times'), 'first' (beat index of the first downbeat), 'meter', 'irregular', 'source', and
    'to_beat' (seconds -> beat on the same scale)."""
    bt = json.load(open(os.path.join(d, "beats.json")))
    rb = regular_beats(np.array(bt["beats"]))
    idx = np.arange(len(rb), dtype=float)
    ibi0, ibi1 = rb[1] - rb[0], rb[-1] - rb[-2]

    def to_beat(t):                                   # linear inside the grid, extrapolated outside
        if t < rb[0]:
            return (t - rb[0]) / ibi0
        if t > rb[-1]:
            return len(rb) - 1 + (t - rb[-1]) / ibi1
        return float(np.interp(t, rb, idx))
    downs = [to_beat(x) for x in bt["downbeats"]]
    # bar length as the report counts it: tracked beats between tracked downbeats, most common value
    bpb = np.diff(np.searchsorted(np.array(bt["beats"]), np.array(bt["downbeats"]) - 0.03))
    meter = int(Counter(bpb.tolist()).most_common(1)[0][0]) if len(bpb) else 4
    irregular = int(sum(1 for L in bpb if L != meter))
    if meter_opt:
        meter = meter_opt
    first = round(downs[0]) if downs else 0
    line, src = load_notes(d, source, cls, t0, t1)
    line = [x for x in line if t0 <= x[0] < t1]
    if not line:
        raise SystemExit("no notes in that time range")
    # beats relative to the first downbeat; per beat choose quarter or triplet grid by onset fit
    ons = [to_beat(x[0]) - first for x in line]
    offs = [to_beat(x[1]) - first for x in line]
    grid = {}
    for b in sorted({int(np.floor(o)) for o in ons}):
        inb = [o - b for o in ons if b <= o < b + 1]
        err = {g: sum(abs(x * g - round(x * g)) / g for x in inb) for g in (4, 3)}
        grid[b] = 3 if err[3] < err[4] * 0.6 else 4          # triplets only when clearly better
    q = lambda x: quantise(x, grid.get(int(np.floor(x)), 4))
    ev = []
    for o, f, (_, _, p) in zip(ons, offs, line):
        qo, qf = q(o), q(f)
        if qf <= qo:
            qf = qo + 1 / grid.get(int(np.floor(o)), 4)
        ev.append([qo, qf, p])
    ev.sort()
    clean = []
    for e in ev:                                      # one note at a time: a new onset ends the previous note
        if clean and e[0] <= clean[-1][0] + 1e-9:
            if e[2] > clean[-1][2]:
                clean[-1] = e
            continue
        if clean and clean[-1][1] > e[0]:
            clean[-1][1] = e[0]
        clean.append(e)
    return {"notes": clean, "beat_times": rb, "first": first, "meter": meter, "irregular": irregular,
            "source": src, "to_beat": lambda t: to_beat(t) - first, "downbeat0": bt["downbeats"][0]}


def main():
    a = sys.argv[1:]
    d = a[0]
    opt = lambda k, f=str, dflt=None: f(a[a.index(k) + 1]) if k in a else dflt
    source, t0, t1, key = opt("--source"), opt("--from", float, 0.0), opt("--to", float, 1e9), opt("--key")
    meter_opt, cls = opt("--meter", int), opt("--class")
    x = extract(d, t0, t1, source, cls, meter_opt)
    clean, rb, first, meter, irregular, src = x["notes"], x["beat_times"], x["first"], x["meter"], x["irregular"], x["source"]
    if key is None:
        key = conventional(key_estimate(json.load(open(os.path.join(d, "ymt3.json")))["notes"])[0][0][1])
    start = int(np.floor(clean[0][0] / meter)) * meter         # bar containing the first note (pickups: bar 0)
    motif, b = [], start
    for on, off, p in clean:
        gap = on - b
        if gap > 1e-9:
            if motif and motif[-1][0] is not None and gap <= 0.25 + 1e-9:
                motif[-1] = (motif[-1][0], motif[-1][1] + gap)    # a released-early note, not a rest
            else:
                motif.append((None, gap))
        motif.append((p, off - on)); b = off
    from musicears.compose import Score
    from musicears.compose.melody import to_text
    tonic, _, scale = key.partition(" ")
    sc = Score("melody", bpm=60 / float(np.median(np.diff(rb))), meter=(meter, 4), key=f"{tonic} {scale or 'major'}")
    text = to_text([(p, float(Fraction(du).limit_denominator(12))) for p, du in motif], sc, 0)
    bars = [s.strip() for s in text.split("|")]
    bar0 = start // meter + 1
    out = [f"MELODY of {os.path.abspath(d)}: {src}; key {key}" + (" (estimate)" if "--key" not in a else "")
           + f"; {60 / np.median(np.diff(rb)):.0f} beats per minute; {meter} beats per bar from the first tracked "
             f"downbeat at {x['downbeat0']:.2f} s" + (f" ({irregular} irregular bars in the tracking: bar "
                                                           f"numbers drift there)" if irregular else ""),
           "  durations in beats; quantised to 1/4 beat (1/3 where triplets fit); check doubtful bars in an image"]
    for k, s in enumerate(bars):
        t = rb[min(len(rb) - 1, max(0, first + start + k * meter))] if first + start + k * meter >= 0 else bt["downbeats"][0]
        out.append(f"  bar {bar0 + k:3d} {t:7.2f}s  {s}")
    out.append("TEXT for Part.line (one bar per '|', starting at the bar printed first):")
    out.append("  " + text)
    open(os.path.join(d, "melody.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
