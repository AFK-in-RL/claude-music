"""Audio -> plain-text listening report, built from four models. Run with .venv_models.

  python -u -m musicears.listen <audio.wav> [<audio.wav> ...]     -> work/<name>/report.txt

Stages (each cached in work/<name>/; source.json records which audio the cache is for, and a changed input
clears the cache, see check_cache):
  beats.json   Beat This! (final0): beat and downbeat times
  chords.json  lv-chordia (5-model ensemble + HMM): chord segments
  ymt3.json    YourMT3+ (YPTF.MoE+Multi noPS): notes with instrument class (run in a subprocess)
  ast.npz      AST AudioSet tagger: instrument/singing probabilities on 3 s windows, 1 s hop
The report adds derived facts: tempo (least squares over beats), meter, key (Krumhansl-Kessler on note
durations), per-bar loudness, repeated bar ranges, and a bar-by-bar listing of chords and notes.
"""
import glob, hashlib, json, os, shutil, subprocess, sys
import numpy as np, soundfile as sf

from musicears.paths import EXT, WORK
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
KK_MAJ = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
KK_MIN = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
GM_DRUM = {35: "kick", 36: "kick", 37: "rim", 38: "snare", 40: "snare", 39: "clap", 42: "hihat", 44: "hihat-pedal",
           46: "hihat-open", 49: "crash", 57: "crash", 51: "ride", 59: "ride", 41: "tom", 43: "tom", 45: "tom", 47: "tom",
           48: "tom", 50: "tom", 54: "tambourine", 56: "cowbell", 52: "china", 55: "splash", 53: "ride-bell"}


def nn(p):
    return f"{NAMES[p % 12]}{p // 12 - 1}"


def stage_beats(wav, d):
    p = f"{d}/beats.json"
    if not os.path.exists(p):
        from beat_this.inference import File2Beats
        f2b = File2Beats(checkpoint_path=os.path.join(EXT, "beat_this", "final0.ckpt"), device="cuda", dbn=False)
        b, db = f2b(wav)
        json.dump({"beats": [float(x) for x in b], "downbeats": [float(x) for x in db]}, open(p, "w"))
    return json.load(open(p))


def stage_chords(wav, d):
    p = f"{d}/chords.json"
    if not os.path.exists(p):
        from lv_chordia.chord_recognition import chord_recognition
        json.dump(chord_recognition(os.path.abspath(wav)), open(p, "w"))
    return json.load(open(p))


def stage_notes(wav, d):
    p = f"{d}/ymt3.json"
    if not os.path.exists(p):
        r = subprocess.run([sys.executable, "-u", "-m", "musicears.ymt3_transcribe", os.path.abspath(wav), os.path.abspath(p)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("YourMT3+ failed:\n" + r.stderr[-3000:])
    return json.load(open(p))["notes"]


def stage_tags(wav, d):
    p = f"{d}/ast.npz"
    if not os.path.exists(p):
        from musicears.ast_tags import tags
        c, labels, P = tags(wav)
        np.savez(p, centres=c, labels=np.array(labels), probs=P)
    z = np.load(p)
    return z["centres"], list(z["labels"]), z["probs"]


def bar_grid(beats, downs, dur):
    """Bar start times (downbeats); a pickup before the first downbeat is bar 0."""
    downs = list(downs)
    ends = downs[1:] + [dur]
    return downs, ends


def beat_pos(t, beats, bar_start):
    """1-based beat position of time t inside the bar starting at bar_start, to the nearest 1/4 beat."""
    b = np.asarray(beats)
    k = int(np.searchsorted(b, t, "right")) - 1
    if k < 0:
        ibi = b[1] - b[0]; k, frac = 0, (t - b[0]) / ibi
    elif k >= len(b) - 1:
        ibi = b[-1] - b[-2]; frac = (t - b[k]) / ibi
    else:
        frac = (t - b[k]) / (b[k + 1] - b[k])
    k0 = int(np.argmin(np.abs(b - bar_start)))
    return round(((k - k0) + frac) * 4) / 4 + 1


def tempo_summary(beats, win_s=30.0):
    """Tempo that survives a beat tracker switching metrical level (e.g. half notes -> quarter notes).

    Each beat interval is classed by its ratio to the median interval (about 0.5 = tracker on a level twice as
    fast, about 2 = twice as slow). The tempo is fitted only inside runs of median-level intervals, and the
    report lists local tempo per window so a level switch is visible instead of corrupting one global number.
    Returns (seconds per beat at the median level, report lines)."""
    ibi = np.diff(beats)
    med = float(np.median(ibi))
    ratio = ibi / med
    level = np.where(ratio < 0.7, "x2", np.where(ratio > 1.45, "/2", "1"))
    # least squares within each run of median-level intervals, pooled
    slopes, weights, i = [], [], 0
    while i < len(level):
        if level[i] == "1":
            j = i
            while j + 1 < len(level) and level[j + 1] == "1":
                j += 1
            if j - i + 1 >= 8:
                k = np.arange(j - i + 2)
                slopes.append(np.polyfit(k, beats[i:j + 2], 1)[0]); weights.append(j - i + 1)
            i = j + 1
        else:
            i += 1
    spb = float(np.average(slopes, weights=weights)) if slopes else med
    n_other = int((level != "1").sum())
    lines = [f"TEMPO  {60 / spb:.1f} BPM at the beat level the tracker mostly used (fit inside {len(slopes)} steady runs; "
             f"{n_other} of {len(ibi)} intervals are at a different level). If the felt beat is twice as fast: {120 / spb:.1f} BPM. "
             f"(Local values below are rounded to the tracker's 20 ms frames.)"]
    local = []
    for a in np.arange(beats[0], beats[-1], win_s):
        sel = (beats[:-1] >= a) & (beats[:-1] < a + win_s)
        if sel.sum() >= 4:
            m = float(np.median(ibi[sel]))
            tag = "" if 0.7 <= m / med <= 1.45 else ("  <- tracker switched to a faster level" if m < med else "  <- tracker switched to a slower level")
            local.append(f"{a:5.0f}-{min(a + win_s, beats[-1]):5.0f}s {60 / m:6.1f}{tag}")
    lines.append("       local tempo (BPM, median beat interval per 30 s): " + "; ".join(local))
    return spb, lines


def key_estimate(notes):
    h = np.zeros(12)
    for n in notes:
        if not n["is_drum"]:
            h[n["pitch"] % 12] += n["offset"] - n["onset"]
    res = []
    for t in range(12):
        for mode, prof in (("major", KK_MAJ), ("minor", KK_MIN)):
            res.append((np.corrcoef(h, np.roll(prof, t))[0, 1], f"{NAMES[t]} {mode}"))
    return sorted(res, reverse=True)[:4], h


def runs(flags, min_len):
    out, i = [], 0
    while i < len(flags):
        if flags[i]:
            j = i
            while j + 1 < len(flags) and flags[j + 1]:
                j += 1
            if j - i + 1 >= min_len:
                out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def repeats(feat, win=4, thr=0.88):
    """Bars a..b ~ bars a+lag..b+lag where the 4-bar sliding mean of pitch-class cosine similarity >= thr.
    (Single-bar similarity is too noisy: one missed chord note in the transcription drops it a lot.)"""
    F = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-9)
    S = F @ F.T
    n, out = len(F), []
    for lag in range(win, n - win + 1):
        d = np.array([S[i, i + lag] for i in range(n - lag)])
        flag = np.zeros(len(d), bool)
        for i in range(len(d) - win + 1):
            if d[i:i + win].mean() >= thr:
                flag[i:i + win] = True
        out += [(a, b, lag, float(d[a:b + 1].mean())) for a, b in runs(flag, win)]
    return sorted(out, key=lambda r: (-(r[1] - r[0]), -r[3]))


def regular_beats(beats):
    """Put every beat on one metrical level: drop extra beats where the tracker went to a faster level,
    insert evenly spaced beats where it went slower or missed some."""
    med = float(np.median(np.diff(beats)))
    out = [float(beats[0])]
    for b in beats[1:]:
        d = b - out[-1]
        if d < 0.7 * med:
            continue
        n = max(1, int(round(d / med)))
        for k in range(1, n):
            out.append(out[-1] + d / n)
        out.append(float(b))
    return np.array(out)


def melody_line(notes, beats, per_beat=4):
    """Top-voice pitch on a beat-synchronous grid (per_beat slots per beat); -1 where nothing sounds.
    Bass and drums are excluded, so octave doublings collapse to their upper voice."""
    rb = regular_beats(beats)
    t = np.concatenate([np.linspace(rb[i], rb[i + 1], per_beat, endpoint=False) for i in range(len(rb) - 1)])
    on = np.array([n["onset"] for n in notes if not n["is_drum"] and n["class"] != "Bass"])
    off = np.array([n["offset"] for n in notes if not n["is_drum"] and n["class"] != "Bass"])
    p = np.array([n["pitch"] for n in notes if not n["is_drum"] and n["class"] != "Bass"])
    line = np.full(len(t), -1)
    for i, x in enumerate(t):
        s = (on <= x + 0.03) & (off > x)
        if s.any():
            line[i] = p[s].max()
    return t, line


def _window_scores(pcl, W, ev=None):
    """{lag: array over i} of the fraction of counted slots in [i, i+W) whose top-voice pitch class equals the one
    at +lag. Counted slots: sounding on at least one side, and (if ev is given) an event slot -- the top voice
    changes there -- on at least one side, so a long held note counts once instead of once per slot.
    Windows with too few counted slots are NaN."""
    n, out = len(pcl), {}
    ev = np.ones(n, bool) if ev is None else ev
    need = max(3, int(ev.mean() * W / 2))
    for lag in range(W, n - W):
        a, b = pcl[:n - lag], pcl[lag:]
        cnt = ((a >= 0) | (b >= 0)) & (ev[:n - lag] | ev[lag:])
        same = (a == b) & (a >= 0) & cnt
        cs, cb = np.concatenate([[0], np.cumsum(same)]), np.concatenate([[0], np.cumsum(cnt)])
        num, den = cs[W:] - cs[:-W], cb[W:] - cb[:-W]
        out[lag] = np.where(den >= need, num / np.maximum(den, 1), np.nan)
    return out


def _runs_above(scores, thr):
    """(i0, i1, lag) for each maximal run of consecutive window starts with score >= thr at one lag."""
    out = []
    for lag, v in scores.items():
        hit = np.isfinite(v) & (v >= thr)
        i = 0
        while i < len(hit):
            if hit[i]:
                j = i
                while j + 1 < len(hit) and hit[j + 1]:
                    j += 1
                out.append((i, j, lag))
                i = j + 1
            else:
                i += 1
    return out


def melody_repeats(t, line, win_beats=8, per_beat=4, n_null=10, seed=0, events=True):
    """Repeated stretches of the melody line (top voice; same pitch classes, so transposed repeats do not count).

    Two thresholds, both taken from block-shuffled copies of this same melody line (2-beat blocks in random
    order: local motifs and the pitch-class mix survive, long-range repetition does not):
      - a window counts as matching when its score reaches the 99th percentile of shuffled window scores;
      - a repeat is reported only when matching windows continue, at one offset, for longer than the longest such
        run found in any of the n_null shuffled copies. This controls false alarms over the whole piece, not per window.
    Returns (repeats, window threshold, run threshold in beats, median shuffled score),
    repeats = (t_a0, t_a1, t_b0, t_b1, mean score)."""
    W = win_beats * per_beat
    pcl = np.where(line >= 0, line % 12, -1)
    n = len(pcl)
    if n < 4 * W:
        return [], np.nan, np.nan, np.nan
    ev = np.concatenate([[True], pcl[1:] != pcl[:-1]]) if events else np.ones(n, bool)
    rng = np.random.default_rng(seed)
    blk = 2 * per_beat
    shuffled = []
    for _ in range(n_null):
        nb = n // blk
        idx = rng.permutation(nb)
        order = np.concatenate([np.arange(k * blk, (k + 1) * blk) for k in idx] + [np.arange(nb * blk, n)])
        sp = pcl[order]
        sev = np.concatenate([[True], sp[1:] != sp[:-1]]) if events else np.ones(n, bool)
        shuffled.append((sp, sev))
    null_scores = [_window_scores(sp, W, sev) for sp, sev in shuffled]
    allnull = np.concatenate([v[np.isfinite(v)] for ns in null_scores for v in ns.values()])
    thr = float(np.quantile(allnull, 0.99))
    max_null_run = max((j - i + 1 for ns in null_scores for i, j, _ in _runs_above(ns, thr)), default=0)
    obs = _window_scores(pcl, W, ev)
    runs = [(i, j, lag) for i, j, lag in _runs_above(obs, thr) if j - i + 1 > max_null_run]
    runs = [(i, j + W - 1, lag, float(np.nanmean(obs[lag][i:j + 1]))) for i, j, lag in runs]
    runs.sort(key=lambda r: (-(r[1] - r[0]), -r[3]))
    kept = []
    for a0, a1, lag, m in runs:  # drop near-duplicates: neighbouring offsets covering the same stretch
        if not any(abs(lag - l2) <= 2 * per_beat and min(a1, b1) - max(a0, b0) > 0.5 * (a1 - a0) for b0, b1, l2, _ in kept):
            kept.append((a0, a1, lag, m))
    out = [(t[a0], t[min(a1, n - 1)], t[min(a0 + lag, n - 1)], t[min(a1 + lag, n - 1)], m) for a0, a1, lag, m in kept]
    return out, thr, max_null_run / per_beat, float(np.median(allnull))


def merged_melody_repeats(t, line):
    """Union of the two scorings (every slot / top-voice changes only), near-duplicates merged.
    Measured (eval_repeats.py, 2026-11-27): slots alone found A~A' in 75% of 11 synthetic songs' A sections and
    3 of Sugii's 6 known statement pairs; changes alone 56% and 6 of 6; the union 81% and 6 of 6, with 0.7 s of
    other (likely false) repeats per synthetic song. Both choices were made on these same songs (no held-out set)."""
    a, _, _, _ = melody_repeats(t, line, events=False)
    b, _, _, _ = melody_repeats(t, line, events=True)
    allr = [r + ("slots",) for r in a] + [r + ("changes",) for r in b]
    allr.sort(key=lambda r: -(r[1] - r[0]))
    kept = []
    for r in allr:
        a0, a1, b0, b1 = r[:4]
        dup = None
        for k in kept:
            if abs((b0 - a0) - (k[2] - k[0])) <= 1.0 and min(a1, k[1]) - max(a0, k[0]) > 0.5 * (a1 - a0):
                dup = k; break
        if dup is None:
            kept.append(r)
        elif r[5] not in dup[5]:
            kept[kept.index(dup)] = dup[:5] + (dup[5] + "+" + r[5],)
    return kept


def chord_repeats(labels, min_len=4):
    """Exact repeats of the per-bar chord sequence (major/minor level), runs of min_len+ bars."""
    n, out = len(labels), []
    for lag in range(min_len, n - min_len + 1):
        flag = [labels[i] is not None and labels[i] == labels[i + lag] for i in range(n - lag)]
        out += [(a, b, lag) for a, b in runs(flag, min_len)]
    return sorted(out, key=lambda r: -(r[1] - r[0]))


def bar_chord(chords, a, b):
    """Chord covering most of [a, b), reduced to root + maj/min (sevenths folded in)."""
    best, cov = None, 0.0
    for c in chords:
        o = min(b, c["end_time"]) - max(a, c["start_time"])
        if o > cov:
            best, cov = c["chord"], o
    if best in (None, "N", "X"):
        return None
    root, _, q = best.partition(":")
    q = (q or "maj").split("/")[0]
    return f"{root}:{'min' if q.startswith('min') else ('dim' if q.startswith('dim') else 'maj')}"


# everything report() caches in its folder, all derived from the input audio (other files there are left alone)
CACHE_FILES = ("beats.json", "chords.json", "ymt3.json", "ymt3_vocals.json", "voice.json", "ast.npz",
               "instruments.npz", "performance.json", "production.json", "stems.json", "report.txt")
CACHE_GLOBS = ("ast_*.npz", "instruments_*.npz", "clap_*.npz", "stems_*")


def fingerprint(wav):
    h = hashlib.sha1()
    with open(wav, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"bytes": os.path.getsize(wav), "sha1": h.hexdigest()}


def cache_paths(d):
    out = [os.path.join(d, f) for f in CACHE_FILES if os.path.exists(os.path.join(d, f))]
    for g in CACHE_GLOBS:
        out += glob.glob(os.path.join(d, g))
    return sorted(set(out))


def check_cache(wav, d):
    """The stage caches in d belong to one input, recorded in d/source.json (size and SHA-1 of the file). When the
    input has changed since (e.g. a mix rebuilt under the same name), remove them so every stage runs again:
    otherwise the new audio is reported with the old audio's beats, chords and notes. A cache from before
    source.json existed is kept only if all of it is newer than the input file. Returns True if it was stale."""
    src = os.path.join(d, "source.json")
    fp, cached = fingerprint(wav), cache_paths(d)
    if os.path.exists(src):
        stale = json.load(open(src)) != fp
    else:
        stale = bool(cached) and min(os.path.getmtime(p) for p in cached) < os.path.getmtime(wav)
    if stale and cached:
        print(f"{os.path.basename(wav)} differs from the audio analysed in {d}: removing {len(cached)} cached "
              f"results and recomputing", flush=True)
        for p in cached:
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    with open(src + ".tmp", "w") as f:
        json.dump(fp, f)
    os.replace(src + ".tmp", src)
    return stale


def report(wav, out_dir=None):
    name = os.path.splitext(os.path.basename(wav))[0]
    d = out_dir or os.path.join(WORK, name); os.makedirs(d, exist_ok=True)
    check_cache(wav, d)
    x, sr = sf.read(wav, dtype="float32", always_2d=True); y = x.mean(axis=1); dur = len(y) / sr
    bt = stage_beats(wav, d); beats, downs = np.array(bt["beats"]), np.array(bt["downbeats"])
    chords = stage_chords(wav, d)
    notes = stage_notes(wav, d)
    centres, tlabels, P = stage_tags(wav, d)
    L = []
    w = L.append
    w(f"LISTENING REPORT: {os.path.basename(wav)}  ({dur:.1f} s)")
    w("Sources: Beat This! (beats), lv-chordia (chords), YourMT3+ (notes; instrument CLASSES are coarse and often wrong),")
    w("AST/AudioSet (instrument tags; probabilities are low on synthetic audio, compare them relatively). All times in seconds.")
    slope, tempo_lines = tempo_summary(beats)
    w("")
    for line in tempo_lines:
        w(line)
    bpb = np.diff(np.searchsorted(beats, downs))
    vals, cnt = np.unique(bpb, return_counts=True)
    w(f"METER  {int(vals[np.argmax(cnt)])} beats per bar (beats-per-bar counts: {dict(zip(vals.tolist(), cnt.tolist()))}); "
      f"first downbeat {downs[0]:.2f} s, {len(downs)} downbeats")
    top, h = key_estimate(notes)
    w("KEY    " + ", ".join(f"{k} (r={r:.2f})" for r, k in top) + "   [Krumhansl-Kessler, drums excluded]")
    w("       pitch-class weight: " + " ".join(f"{NAMES[i]}:{h[i] / h.sum() * 100:.0f}%" for i in np.argsort(h)[::-1][:8]))
    bar_s, bar_e = bar_grid(beats, downs, dur)
    nb = len(bar_s)
    # instruments overview
    w("\nTRANSCRIBED INSTRUMENT CLASSES (YourMT3+)")
    cls = {}
    for n in notes:
        cls.setdefault(n["class"], []).append(n)
    for c, ns in sorted(cls.items(), key=lambda kv: -len(kv[1])):
        bars_on = sorted({int(np.searchsorted(bar_s, n["onset"], "right")) for n in ns})
        rng = "" if c == "Drums" else f", range {nn(min(n['pitch'] for n in ns))}-{nn(max(n['pitch'] for n in ns))}, median {nn(int(np.median([n['pitch'] for n in ns])))}"
        poly = np.mean([sum(1 for m in ns if abs(m['onset'] - n['onset']) < 0.03) for n in ns])
        w(f"  {c:20s} {len(ns):4d} notes{rng}, mean simultaneous onsets {poly:.1f}, bars {compress(bars_on)}")
    w("\nAUDIO TAGS (AST, mean probability per 4-bar block, top 6 instrument/singing labels)")
    for i in range(0, nb, 4):
        a, b = bar_s[i], bar_e[min(i + 3, nb - 1)]
        sel = (centres >= a) & (centres < b)
        if not sel.any():
            continue
        m = P[sel].mean(axis=0); top6 = np.argsort(m)[::-1][:6]
        w(f"  bars {i + 1:2d}-{min(i + 4, nb):2d} ({a:5.1f}-{b:5.1f}s): " + ", ".join(f"{tlabels[k]} {m[k]:.2f}" for k in top6))
    for line in instruments_section(y, sr, d):
        w(line)
    # per-bar duration-weighted pitch-class histogram of non-drum notes, for repetition
    feat = np.zeros((nb, 12))
    for n in notes:
        if n["is_drum"]:
            continue
        j = int(np.searchsorted(bar_s, n["onset"], "right")) - 1
        if 0 <= j < nb:
            feat[j, n["pitch"] % 12] += min(n["offset"], bar_e[j]) - n["onset"]
    rep = repeats(feat)
    w("\nREPETITION")
    mt, ml = melody_line(notes, beats)
    mrep = merged_melody_repeats(mt, ml)
    w("  by melody line (top voice, bass excluded; pitch classes compared in 8-beat windows). Two scorings: 'slots' "
      "compares every time slot, 'changes' only where the top voice changes (long held notes count once). Each one's "
      "thresholds come from shuffled copies of this melody, so a repeat is reported only if it lasts longer than any "
      "chance match found in 10 shuffles. Misses repeats whose top voice was re-orchestrated or mis-transcribed. "
      "Longest first:")
    for a0, a1, b0, b1, m, src in mrep[:12]:
        w(f"    {a0:6.1f}-{a1:6.1f}s ~ {b0:6.1f}-{b1:6.1f}s  ({a1 - a0:4.1f}s long, offset {b0 - a0:5.1f}s, "
          f"match {m:.0%}, found by {src})")
    if not mrep:
        w("    none found")
    w("  by pitch content (4-bar sliding mean of per-bar pitch-class cosine similarity >= 0.88; longest first):")
    for a, b, lag, m in rep[:8]:
        w(f"    bars {a + 1}-{b + 1} ~ bars {a + 1 + lag}-{b + 1 + lag} (mean {m:.2f})")
    if not rep:
        w("    none found")
    bc = [bar_chord(chords, bar_s[j], bar_e[j]) for j in range(nb)]
    crep = chord_repeats(bc)
    labs = [c for c in bc if c]
    top_share = max(labs.count(c) for c in set(labs)) / len(labs) if labs else 0
    w("  by chord sequence (identical per-bar chords, 4+ bars; longest first):")
    if top_share > 0.5:  # a pop song's tonic alone reaches ~45% (practice p1); Sugii's minyo drone is 55%
        top_lab = max(set(labs), key=labs.count)
        w(f"    WARNING: harmony is mostly static ({top_share:.0%} of bars are {top_lab}), so chord-sequence matches "
          f"below say little about form; trust the pitch-content list instead")
    for a, b, lag in crep[:8]:
        w(f"    bars {a + 1}-{b + 1} = bars {a + 1 + lag}-{b + 1 + lag}")
    if not crep:
        w("    none found")
    # performance and production measurements (signal processing on top of the model outputs)
    from musicears import performance, production
    perf, plines = performance.analyse(y, sr, beats, downs, notes)
    w("\nPERFORMANCE (from beats, transcribed notes and the audio; see listening-guide section on performance)")
    for l in plines:
        w(l)
    prod, qlines = production.analyse(x, sr, notes)
    w("\nPRODUCTION (stereo file measurements)")
    for l in qlines:
        w(l)
    _json = lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o)
    json.dump(perf, open(f"{d}/performance.json", "w"), default=_json)
    json.dump(prod, open(f"{d}/production.json", "w"), default=_json)
    slines, voice = stems_section(wav, d, _json)
    for l in slines:
        w(l)
    # bar listing
    w("\nBARS  (notes as PITCH@beat/duration-in-beats; beats counted from 1 at each downbeat; [..] = simultaneous notes)")
    rms = lambda a, b: 20 * np.log10(np.sqrt(np.mean(y[int(a * sr):int(b * sr)] ** 2)) + 1e-9)
    pick = [n for n in notes if n["onset"] < bar_s[0] - 0.05]
    if pick:
        w(f"  pickup before {bar_s[0]:.2f}s: " + ", ".join(f"{n['class']} {nn(n['pitch'])}@{n['onset']:.2f}s" for n in pick if not n["is_drum"]))
    for j in range(nb):
        a, b = bar_s[j], bar_e[j]
        chs = [c for c in chords if c["end_time"] > a + 0.05 and c["start_time"] < b - 0.05]
        chs_txt = " ".join(f"{c['chord']}@{beat_pos(max(c['start_time'], a), beats, a):g}" for c in chs) or "N"
        w(f"\nbar {j + 1:2d}  {a:6.2f}-{b:6.2f}s  {rms(a, b):5.1f} dB  chords: {chs_txt}")
        words = [(t, x) for t, x in voice["words"] if a - 0.03 <= t < b - 0.03]
        if words:
            w("    Lyrics: " + " ".join(f"{x}@{beat_pos(t, beats, a):g}" for t, x in words))
        inbar = [n for n in notes + voice["notes"] if a - 0.03 <= n["onset"] < b - 0.03]
        by = {}
        for n in inbar:
            by.setdefault(n["class"], []).append(n)
        for c in sorted(by, key=lambda c: (c == "Drums", c != "Voice (stem)", -np.mean([n["pitch"] for n in by[c]]))):
            ns = sorted(by[c], key=lambda n: (n["onset"], n["pitch"]))
            if c == "Drums":
                hits = {}
                for n in ns:
                    hits.setdefault(GM_DRUM.get(n["pitch"], f"drum{n['pitch']}"), []).append(beat_pos(n["onset"], beats, a))
                w(f"    Drums: " + "; ".join(f"{k} " + " ".join(f"{p:g}" for p in v) for k, v in hits.items()))
                continue
            groups, cur = [], [ns[0]]
            for n in ns[1:]:
                if n["onset"] - cur[0]["onset"] < 0.03:
                    cur.append(n)
                else:
                    groups.append(cur); cur = [n]
            groups.append(cur)
            toks = []
            for g in groups:
                pos = beat_pos(g[0]["onset"], beats, a)
                dl = round((np.mean([n["offset"] for n in g]) - g[0]["onset"]) / slope * 4) / 4
                ps = " ".join(nn(n["pitch"]) for n in sorted(g, key=lambda n: n["pitch"]))
                toks.append((f"[{ps}]" if len(g) > 1 else ps) + f"@{pos:g}/{dl:g}")
            w(f"    {c}: " + " ".join(toks))
    txt = "\n".join(L)
    open(f"{d}/report.txt", "w", encoding="utf-8").write(txt)
    return f"{d}/report.txt", len(txt)


def instrument_scores(y, sr, cache):
    """musicears.instrument_probe on 10 s windows (hop 5 s), cached; scores are divided by each class's presence
    threshold, so 1.0 is the boundary."""
    from musicears import instrument_probe as ip
    if not os.path.exists(cache) or "zither" not in np.load(cache).files:
        c, classes, s, thr, how, ex = ip.presence(y, sr)
        np.savez(cache, centres=c, classes=np.array(classes), ratio=s / thr, how=np.array(how), zither=ex["Zither"])
    z = np.load(cache)
    return z["centres"], list(z["classes"]), z["ratio"], str(z["how"]), z["zither"]


def _ratio_list(r, classes, lo=1.0, top=6):
    o = [i for i in np.argsort(r)[::-1] if r[i] >= lo][:top]
    return ", ".join(f"{classes[i]} {r[i]:.1f}x" for i in o)


def instruments_section(y, sr, d):
    from musicears.instrument_probe import ZITHER_KOTO
    c, classes, R, how, zi = instrument_scores(y, sr, f"{d}/instruments.npz")
    on = R >= 1.0
    L = [f"\nINSTRUMENTS (20 classes in 10 s windows, hop 5 s; scorer: {how}. Numbers are score / presence "
         "threshold: 1.0x is the boundary, set for best F1 on labelled real recordings. Measured mean average "
         "precision 0.86 on real recordings, 0.65 on synthetic renders; per-class reliability in the listening guide)"]
    share = on.mean(axis=0)
    L.append("  share of windows above threshold: " + (", ".join(
        f"{classes[i]} {share[i] * 100:.0f}%" for i in np.argsort(share)[::-1] if share[i] > 0) or "none"))
    zs = float(np.mean(zi >= ZITHER_KOTO)) if len(zi) else 0.0
    L.append(f"  zither (AudioSet label; koto is a zither): {zs * 100:.0f}% of windows at >= {ZITHER_KOTO} (max {zi.max():.2f}); "
             "koto recordings were mostly above, Western music above in about 3% of windows")
    for k, t in enumerate(c):
        a = t - 5.0
        if abs(a / 10.0 - round(a / 10.0)) > 1e-6:     # print non-overlapping windows only (0-10, 10-20, ...)
            continue
        near = [i for i in np.argsort(R[k])[::-1] if 0.5 <= R[k, i] < 1.0][:3]
        L.append(f"  {a:5.0f}-{a + 10:4.0f}s  {_ratio_list(R[k], classes) or '-'}"
                 + (f"   (near: {', '.join(f'{classes[i]} {R[k, i]:.1f}x' for i in near)})" if near else ""))
    return L


STEM_ORDER = ["vocals", "drums", "bass", "guitar", "piano", "other"]


def _stem_tags(path, cache, fn):
    if not os.path.exists(cache):
        c, labels, P = fn(path)
        np.savez(cache, centres=c, labels=np.array(labels), probs=P)
    z = np.load(cache)
    return z["centres"], list(z["labels"]), z["probs"]


def stems_section(wav, d, _json):
    """Demucs 6-stem separation, then per stem: level, active share, AST and CLAP tags; singing voice (pitch,
    vibrato, lyrics) when the vocal stem is active; onset timing of each stem against the drums."""
    from musicears import separate as sep, vocals as voc, performance
    from musicears.ast_tags import tags as ast
    # vocals/drums/bass from the 4-stem fine-tuned model (better quality: the 6-stem model put a plucked upright
    # bass into its guitar stem in testing); guitar/piano/other from the 6-stem model
    p4, p6 = sep.separate(wav, d, "htdemucs_ft"), sep.separate(wav, d, "htdemucs_6s")
    paths = {"vocals": p4["vocals"], "drums": p4["drums"], "bass": p4["bass"],
             "guitar": p6["guitar"], "piano": p6["piano"], "other": p6["other"]}
    S = {k: sf.read(p, dtype="float32")[0].mean(axis=1) for k, p in paths.items()}
    n0 = min(len(v) for v in S.values())
    S = {k: v[:n0] for k, v in S.items()}
    sr = 44100
    mix = sum(S.values())
    n = sr; K = len(mix) // n
    mdb = 10 * np.log10(np.mean(mix[:K * n].reshape(K, n) ** 2, axis=1) + 1e-12)
    floor = np.percentile(mdb, 95) - 40
    try:
        from musicears import clap
        clap._load("cuda"); has_clap, clap_why = True, ""
    except Exception as e:
        has_clap, clap_why = False, f"{type(e).__name__}: {e}"
    L = ["\nSTEMS (Demucs separation: vocals/drums/bass from htdemucs_ft, guitar/piano/other from htdemucs_6s. "
         "Per stem: level vs the sum of stems, share of 1 s frames where it is "
         "active, then AST tags, 20-class instrument scores (INSTR: median score/threshold over the active "
         "windows; validated on full mixes, not on stems)" + (" and CLAP zero-shot instrument ranking (weaker than "
         "AST for common instruments; a hint for shamisen and taiko only, see the listening guide)" if has_clap else "") +
         " computed on the stem alone. Separation leaks: low-level material in a stem is often bleed)"]
    if not has_clap:
        L.append(f"  (CLAP instrument ranking unavailable: {clap_why[:160]})")
    active, summary = {}, {}
    for k in STEM_ORDER:
        y = S[k]
        e = 10 * np.log10(np.mean(y[:K * n].reshape(K, n) ** 2, axis=1) + 1e-12)
        act = (e - mdb > -20) & (e > floor)
        share, level = float(act.mean()), float(10 * np.log10(np.mean(y ** 2) / (np.mean(mix ** 2) + 1e-12) + 1e-12))
        active[k] = share >= 0.15
        summary[k] = {"share": share, "level_db": level}
        if share < 0.05:
            L.append(f"  {k:7s} silent or bleed only (level {level:+.0f} dB, active {share * 100:.0f}% of seconds)")
            continue
        c, labels, P = _stem_tags(paths[k], f"{d}/ast_{k}.npz", lambda p: ast(p, win_s=3.0, hop_s=1.5))
        sel = np.isin(np.floor(c).astype(int), np.where(act)[0])
        m = P[sel].mean(axis=0) if sel.any() else P.mean(axis=0)
        top = ", ".join(f"{labels[i]} {m[i]:.2f}" for i in np.argsort(m)[::-1][:3])
        per = []
        for a in range(0, K, 30):
            s2 = sel & (c >= a) & (c < a + 30)
            if s2.sum() >= 5:
                mm = P[s2].mean(axis=0); per.append(f"{a}s {labels[int(np.argmax(mm))]}")
        line = f"  {k:7s} level {level:+.0f} dB, active {share * 100:.0f}% | AST {top} | per 30 s: {'; '.join(per)}"
        summary[k]["ast_top"] = [labels[i] for i in np.argsort(m)[::-1][:3]]
        # 20-class instrument scores on the stem alone (validated on full mixes only), median over active windows
        ic, icl, IR, _, _ = instrument_scores(S[k], sr, f"{d}/instruments_{k}.npz")
        isel = act[np.clip(np.floor(ic).astype(int), 0, K - 1)]
        med = np.median(IR[isel] if isel.any() else IR, axis=0)
        line += f" | INSTR {_ratio_list(med, icl, top=3) or '-'}"
        summary[k]["instruments"] = {icl[i]: float(med[i]) for i in range(len(icl))}
        if has_clap:
            cc, cl, CP = _stem_tags(paths[k], f"{d}/clap_{k}.npz", lambda p: clap.rank(sf.read(p, dtype="float32")[0].mean(axis=1), sr))
            sel_c = np.isin(np.floor(cc).astype(int), np.where(act)[0])
            cm = CP[sel_c].mean(axis=0) if sel_c.any() else CP.mean(axis=0)
            line += " | CLAP " + ", ".join(f"{cl[i]} {cm[i]:.2f}" for i in np.argsort(cm)[::-1][:3])
            summary[k]["clap_top"] = [cl[i] for i in np.argsort(cm)[::-1][:3]]
        L.append(line)
    # singing voice
    va = voc.activity(S["vocals"], mix, sr)
    summary["voice_activity"] = va
    voice = {"notes": [], "words": []}
    if va["share"] >= 0.05:
        vp = f"{d}/voice.json"
        if not os.path.exists(vp) or json.load(open(vp)).get("version") != voc.VERSION:
            t, f0, per = voc.pitch(S["vocals"], sr)
            desc = voc.describe(t, f0)
            # sung notes: onsets/offsets from YourMT3 on the vocal stem, pitch from the contour (vocals.notes_from)
            yp = f"{d}/ymt3_vocals.json"
            if not os.path.exists(yp):
                r = subprocess.run([sys.executable, "-u", "-m", "musicears.ymt3_transcribe",
                                    os.path.abspath(paths["vocals"]), os.path.abspath(yp)], capture_output=True, text=True)
                if r.returncode != 0:
                    raise RuntimeError("YourMT3+ on the vocal stem failed:\n" + r.stderr[-3000:])
            segs = [(n["onset"], n["offset"], n["pitch"]) for n in json.load(open(yp))["notes"] if not n["is_drum"]]
            vn = voc.notes_from(segs, t, f0, keep_unsupported=False)
            clips = voc.voiced_clips(voc.phrases(t, f0), S["vocals"], mix, sr)
            try:
                if voc.LYRICS_MODE == "phrases":
                    ly = voc.lyrics(S["vocals"], sr, clips=clips) if clips else \
                        {"language": "?", "language_prob": 0.0, "segments": [], "mode": "phrases"}
                else:
                    ly = voc.lyrics(S["vocals"], sr)
            except Exception as e:          # lyrics model not installed: report it, do not fail the whole report
                ly = {"language": "?", "language_prob": 0.0, "segments": [], "error": f"{type(e).__name__}: {e}"}
            json.dump({"version": voc.VERSION, "describe": desc, "notes": vn, "tuning_cents": voc.tuning_cents(vn),
                       "clips": clips, "lyrics": ly}, open(vp, "w"), default=_json)
        V = json.load(open(vp))
        ds, ly, vn, tc = V["describe"], V["lyrics"], V["notes"], V["tuning_cents"]
        segs = ", ".join(f"{a:.0f}-{b:.0f}s" for a, b in va["segments"][:8])
        L.append(f"  VOICE    active {va['share'] * 100:.0f}% of seconds ({segs}); pitched frames {ds['voiced_share'] * 100:.0f}%"
                 + (f"; range {ds['range'][0]}-{ds['range'][1]}, median {ds['median_note']}; vibrato on "
                    f"{ds['vibrato_share'] * 100:.0f}% of held notes, {ds['vibrato_rate_hz']:.1f} Hz, +-{ds['vibrato_extent_cents']:.0f} cents"
                    if "range" in ds else ""))
        if vn:
            L.append(f"  MELODY   {len(vn)} sung notes (YourMT3 note boundaries on the vocal stem, pitch from the "
                     f"contour), listed per bar in BARS as 'Voice (stem)'; median tuning {tc:+.0f} cents from A440, "
                     "notes named after removing it")
        # name each sung note after removing the singer's overall tuning offset (old recordings, untuned singers)
        voice["notes"] = [{"onset": a, "offset": a + du, "pitch": int(round(p - tc / 100)), "is_drum": False,
                           "class": "Voice (stem)"} for a, du, p in vn]
        if "error" in ly:
            L.append(f"  LYRICS   not available ({ly['error'][:120]})")
        else:
            txt = ly["segments"]
            voice["words"] = [(w[0], w[2].strip()) for s in txt for w in s["words"]]
            L.append(f"  LYRICS   language {ly['language']} (p={ly['language_prob']:.2f}), decoded "
                     f"{'per sung phrase' if ly.get('mode') == 'phrases' else 'over the whole stem'}; {len(txt)} segments, "
                     "words also listed per bar in BARS (speech recognition on the separated voice: about 1 word in 4 "
                     "is wrong on real songs; repeated lines can be missing; see the listening guide)")
            for s in txt:
                L.append(f"    {s['start']:6.1f}-{s['end']:6.1f}s  {s['text']}"
                         + ("   [very repetitive text: possibly a decoding loop]" if voc.repetitive(s) else ""))
    else:
        L.append(f"  VOICE    no sustained voice (vocal stem active {va['share'] * 100:.0f}% of seconds, "
                 f"median {va['vocal_minus_mix_db']:.0f} dB under the mix)")
    # timing needs >= 20 onsets matched to drum onsets, which already rejects bleed; a quiet but real part (a bass
    # played behind the kick was active in only 8% of seconds in testing) must not be dropped by the 15% gate
    tm = performance.stem_timing(S, sr, {k: summary[k]["share"] >= 0.05 for k in STEM_ORDER})
    summary["stem_timing"] = tm
    if tm:
        L.append("  TIMING   onset offset vs drums from the stems (ms, + = later), spread: "
                 + ", ".join(f"{k} {v[0]:+.0f} ({v[1]:.0f}, {v[2]} onsets)" for k, v in tm.items()))
    json.dump(summary, open(f"{d}/stems.json", "w"), default=_json)
    return L, voice


def compress(xs):
    if not xs:
        return "-"
    out, s, p = [], xs[0], xs[0]
    for v in xs[1:] + [None]:
        if v is not None and v == p + 1:
            p = v; continue
        out.append(f"{s}" if s == p else f"{s}-{p}")
        if v is not None:
            s = p = v
    return ",".join(out)


if __name__ == "__main__":
    args = sys.argv[1:]
    out_dir = None
    if "--out" in args:  # only with a single input file
        i = args.index("--out"); out_dir = os.path.abspath(args[i + 1]); del args[i:i + 2]
        assert len(args) == 1, "--out takes exactly one input file"
    for wav in [os.path.abspath(a) for a in args]:
        path, n = report(wav, out_dir)
        print(f"wrote {path} ({n} chars)")
