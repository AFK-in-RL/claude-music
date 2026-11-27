"""Performance measurements from beats, transcribed notes and the audio (signal processing, no extra models).

analyse(m, sr, beats, downbeats, notes) -> (dict, report lines)
  tempo        per-beat tempo curve; ritardando/accelerando stretches; rubato (beat-to-beat tempo jitter)
  swing        where offbeat onsets fall inside the beat (0.50 straight, 0.67 triplet swing)
  dynamics     per-beat loudness curve: crescendo/diminuendo stretches; average accent by position in the bar
  velocity     per class: spread of note onset strength (dB) as a proxy for how much the playing varies
  articulation per class: sounding length / time to the next note (staccato < 0.55 < detached < 0.85 < legato)
  drums        most common 16-step pattern per drum (kick, snare, hi-hat, ride) and its syncopation
"""
import numpy as np

KIT = {35: "kick", 36: "kick", 38: "snare", 40: "snare", 37: "snare", 39: "snare", 42: "hihat", 44: "hihat",
       46: "hihat", 51: "ride", 59: "ride", 53: "ride"}


def _phase(t, beats):
    k = np.searchsorted(beats, t, "right") - 1
    if k < 0 or k >= len(beats) - 1:
        return None, None
    ibi = beats[k + 1] - beats[k]
    return (t - beats[k]) / ibi, ibi


def tempo(beats):
    ibi = np.diff(beats)
    med = np.median(ibi)
    ok = (ibi > 0.7 * med) & (ibi < 1.45 * med)              # ignore metrical-level switches
    bpm = 60 / ibi
    t = beats[:-1]
    bpm_s = np.array([np.median(bpm[max(0, i - 1):i + 2]) for i in range(len(bpm))])
    stretches = []
    W = 6
    for i in range(0, len(bpm_s) - W):
        seg = bpm_s[i:i + W + 1]
        if not ok[i:i + W + 1].all():
            continue
        change = (seg[-1] - seg[0]) / seg[0]
        mono = np.all(np.diff(seg) <= 0.5) if change < 0 else np.all(np.diff(seg) >= -0.5)
        if abs(change) > 0.08 and mono:
            kind = "ritardando" if change < 0 else "accelerando"
            if stretches and stretches[-1][0] == kind and t[i] <= stretches[-1][2] + 1e-6:
                stretches[-1] = (kind, stretches[-1][1], t[i + W], stretches[-1][3], seg[-1])
            else:
                stretches.append((kind, t[i], t[i + W], seg[0], seg[-1]))
    trend = np.array([np.median(bpm[max(0, i - 4):i + 5]) for i in range(len(bpm))])
    jitter = float(np.std(np.log(bpm[ok] / trend[ok])) * 100) if ok.sum() > 8 else float("nan")
    return {"bpm_curve": list(zip(t.tolist(), bpm_s.tolist())), "stretches": stretches, "jitter_pct": jitter}


def _peak(vals, lo, hi, sd=0.02):
    grid = np.linspace(lo, hi, int((hi - lo) / 0.0025) + 1)
    dens = np.exp(-0.5 * ((grid[:, None] - vals[None, :]) / sd) ** 2).sum(axis=1)
    return float(grid[np.argmax(dens)])


def swing(notes, beats):
    """Offbeat position measured from the on-beat onsets, not from the tracker's beat times: the tracker places
    beats a few tens of ms off the onsets, which would bias every phase by the same amount."""
    ph = []
    for n in notes:
        p, _ = _phase(n["onset"], beats)
        if p is not None:
            ph.append(p)
    ph = np.array(ph)
    on = np.where(ph > 0.85, ph - 1, ph)
    on = on[(on > -0.15) & (on < 0.15)]
    off = ph[(ph > 0.3) & (ph < 0.85)]
    if len(off) < 12 or len(on) < 12:
        return {"offbeat_phase": float("nan"), "onbeat_phase": float("nan"), "n": int(len(off)), "sixteenths": float("nan")}
    on0 = _peak(on, -0.15, 0.15)
    q = ph[(ph > 0.15) & (ph < 0.35)]
    return {"offbeat_phase": _peak(off, 0.3, 0.85) - on0, "onbeat_phase": on0, "n": int(len(off)),
            "sixteenths": float(len(q) / max(len(ph), 1))}


# Microtiming is not taken from the transcription: it pulls onsets onto the beat grid (tested: a bass rendered
# 25 ms late and a hi-hat pedal rendered 20 ms late were both transcribed on the beat). stem_timing() below
# measures it on separated stems with an audio onset detector instead.


def stem_onsets(y, sr):
    import librosa
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=128)
    return librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=128, units="time", backtrack=False)


def stem_timing(stems, sr, active, ref="drums", window=0.06):
    """Median onset offset (ms, + = later) of each active stem against the reference stem's nearest onset within
    +-window; only onsets that have a reference onset nearby count (so it measures playing together, not rhythm)."""
    if ref not in stems or not active.get(ref):
        return {}
    r = stem_onsets(stems[ref], sr)
    out = {}
    for k, y in stems.items():
        if k == ref or not active.get(k):
            continue
        o = stem_onsets(y, sr)
        if len(o) == 0 or len(r) == 0:
            continue
        idx = np.clip(np.searchsorted(r, o), 1, len(r) - 1)
        near = np.where(np.abs(o - r[idx - 1]) < np.abs(o - r[idx]), r[idx - 1], r[idx])
        d = (o - near)[np.abs(o - near) <= window] * 1000
        if len(d) >= 20:
            out[k] = (float(np.median(d)), float(np.percentile(d, 75) - np.percentile(d, 25)), int(len(d)))
    return out


def dynamics(m, sr, beats, downbeats):
    db = []
    for a, b in zip(beats[:-1], beats[1:]):
        seg = m[int(a * sr):int(b * sr)]
        db.append(10 * np.log10(np.mean(seg ** 2) + 1e-12))
    db = np.array(db)
    sm = np.convolve(db, np.ones(3) / 3, "same")
    t = beats[:-1]
    stretches, W, i = [], 8, 0
    while i < len(sm) - W:
        slope = np.polyfit(np.arange(W + 1), sm[i:i + W + 1], 1)[0]
        if abs(slope) > 0.4 and abs(sm[i + W] - sm[i]) > 4:
            j = i + W
            while j + 1 < len(sm) and np.sign(sm[j + 1] - sm[j]) == np.sign(slope) and abs(sm[j + 1] - sm[j]) < 6:
                j += 1
            stretches.append(("crescendo" if slope > 0 else "diminuendo", t[i], t[j], float(sm[j] - sm[i])))
            i = j + 1
        else:
            i += 1
    pos = {}
    downs = np.asarray(downbeats)
    for k, tb in enumerate(t):
        d = np.searchsorted(downs, tb + 1e-3, "right") - 1
        if d < 0 or d + 1 >= len(downs):
            continue
        idx = int(np.sum((beats >= downs[d] - 1e-3) & (beats < tb - 1e-3)))
        bar = (beats >= downs[d] - 1e-3) & (beats < downs[d + 1] - 1e-3)
        bar_db = np.mean([db[j] for j in np.where(bar[:-1])[0]]) if bar[:-1].any() else db[k]
        pos.setdefault(idx + 1, []).append(db[k] - bar_db)
    accent = {p: float(np.mean(v)) for p, v in pos.items() if len(v) >= 4}
    return {"stretches": stretches, "accent_by_beat": accent, "range_db": float(np.percentile(db, 95) - np.percentile(db, 5))}


def velocity(m, sr, notes):
    import librosa
    hop = 256
    C = librosa.amplitude_to_db(np.abs(librosa.cqt(m, sr=sr, hop_length=hop, fmin=librosa.midi_to_hz(24), n_bins=96)), ref=np.max)
    per = {}
    for n in notes:
        if n["is_drum"] or not 24 <= n["pitch"] < 120:
            continue
        a = int(n["onset"] * sr / hop); k = n["pitch"] - 24
        if a < 3 or a + 4 >= C.shape[1]:
            continue
        per.setdefault(n["class"], []).append(C[k, a:a + 4].max() - C[k, a - 3])
    return {k: (float(np.percentile(v, 90) - np.percentile(v, 10)), len(v)) for k, v in per.items() if len(v) >= 10}


def articulation(notes):
    per = {}
    by = {}
    for n in notes:
        if not n["is_drum"]:
            by.setdefault(n["class"], []).append(n)
    for c, ns in by.items():
        ns = sorted(ns, key=lambda n: (n["onset"], -n["pitch"]))
        tops = []
        for n in ns:                       # keep the top note of each onset cluster (melodic line)
            if tops and abs(n["onset"] - tops[-1]["onset"]) < 0.03:
                continue
            tops.append(n)
        r = [(a["offset"] - a["onset"]) / (b["onset"] - a["onset"]) for a, b in zip(tops[:-1], tops[1:])
             if 0.08 < b["onset"] - a["onset"] < 2.0]
        if len(r) >= 10:
            per[c] = (float(np.median(np.clip(r, 0, 1.5))), len(r))
    return per


def drums(notes, beats, downbeats):
    downs = np.asarray(downbeats)
    pats = {}
    for d in range(len(downs) - 1):
        a, b = downs[d], downs[d + 1]
        nb = int(np.sum((beats >= a - 1e-3) & (beats < b - 1e-3)))
        if nb < 2:
            continue
        steps = nb * 4
        for name in ("kick", "snare", "hihat", "ride"):
            s = ["."] * steps
            for n in notes:
                if n["is_drum"] and KIT.get(n["pitch"]) == name and a - 0.03 <= n["onset"] < b - 0.03:
                    i = int(round((n["onset"] - a) / (b - a) * steps))
                    if 0 <= i < steps:
                        s[i] = "x"
            pats.setdefault(name, []).append("".join(s))
    out = {}
    for name, ps in pats.items():
        ps = [p for p in ps if "x" in p]
        if len(ps) < 4:
            continue
        vals, cnt = np.unique(ps, return_counts=True)
        top = vals[np.argmax(cnt)]
        hits = sum(p.count("x") for p in ps)
        off16 = sum(1 for p in ps for i, c in enumerate(p) if c == "x" and i % 2 == 1)
        out[name] = (str(top), float(cnt.max() / len(ps)), float(off16 / max(hits, 1)))
    return out


def analyse(m, sr, beats, downbeats, notes):
    beats, downbeats = np.asarray(beats), np.asarray(downbeats)
    r = {"tempo": tempo(beats)}
    r["swing"] = swing(notes, beats)
    r["dynamics"] = dynamics(m, sr, beats, downbeats)
    r["velocity"] = velocity(m, sr, notes)
    r["articulation"] = articulation(notes)
    r["drums"] = drums(notes, beats, downbeats)
    L = []
    tp = r["tempo"]
    st = "; ".join(f"{k} {a:.1f}-{b:.1f}s ({x:.0f} -> {y:.0f} BPM)" for k, a, b, x, y in tp["stretches"]) or "none"
    L.append(f"  tempo      beat-to-beat jitter {tp['jitter_pct']:.1f}% (under ~2% = machine-steady, over ~4% = free/rubato); "
             f"tempo stretches: {st}")
    sw = r["swing"]
    if np.isfinite(sw["offbeat_phase"]):
        p = sw["offbeat_phase"]
        feel = "straight" if p < 0.54 else "light swing" if p < 0.6 else "swing (about triplet)" if p < 0.7 else "hard swing / dotted"
        L.append(f"  swing      offbeat onsets peak at {p:.2f} of the beat ({feel}; {sw['n']} onsets); "
                 f"{sw['sixteenths'] * 100:.0f}% of onsets near the 1/4 position (16ths, or the tracker is counting half notes)")
    L.append("  timing     ahead/behind-the-beat playing is not measured (the transcription snaps onsets to the grid; "
             "needs separated stems)")
    dy = r["dynamics"]
    st = "; ".join(f"{k} {a:.1f}-{b:.1f}s ({d:+.0f} dB)" for k, a, b, d in dy["stretches"]) or "none"
    L.append(f"  dynamics   per-beat level range {dy['range_db']:.0f} dB; stretches: {st}; average level by beat in bar: "
             + " ".join(f"{p}:{v:+.1f}" for p, v in sorted(dy["accent_by_beat"].items())))
    if r["velocity"]:
        L.append("  velocity   spread of note onset strength (dB, 10-90%): "
                 + ", ".join(f"{k} {v:.0f}" for k, (v, n) in r["velocity"].items()))
    if r["articulation"]:
        def word(x): return "staccato" if x < 0.55 else "detached" if x < 0.85 else "legato"
        L.append("  articulation sounding/inter-onset ratio: "
                 + ", ".join(f"{k} {v:.2f} {word(v)}" for k, (v, n) in r["articulation"].items()))
    if r["drums"]:
        L.append("  drums      most common bar pattern (16 steps per 4 beats): "
                 + "; ".join(f"{k} {p} ({share * 100:.0f}% of bars, {off * 100:.0f}% of hits on offbeat 16ths)"
                             for k, (p, share, off) in r["drums"].items()))
    return r, L
