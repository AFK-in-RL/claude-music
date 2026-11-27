"""Multi-instrument synthetic songs with full ground truth, for scoring the listening pipeline.

Each song: 24 bars in three 8-bar sections A B A' (A' repeats A's chords and melody on a new
instrument). Random tempo, meter (4/4 or 3/4), key, chords, melody, comp, bass and drums.
Stems are rendered separately (useful later for scoring source separation) and summed.

  python -u gen_songs.py practice 2   -> songs/practice/p0..p1 (key visible; used to build the tools)
  python -u gen_songs.py exam 9       -> songs/exam/e0..e8   (key hidden in songs/exam_key/; open only to score)
"""
import json, os, secrets, sys
import numpy as np, soundfile as sf, tinysoundfont, mido
from musicears import gm
from musicears.paths import ROOT, soundfont

os.chdir(ROOT)  # reads and writes songs/ under the repository root

SR = 44100
SF2 = soundfont()
LEAD, TAIL = 0.5, 2.5
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJOR = [0, 2, 4, 5, 7, 9, 11]
MINOR = [0, 2, 3, 5, 7, 8, 10]
MEL_POOL = [73, 71, 68, 56, 65, 40, 11, 22, 26]
COMP_POOL = [0, 4, 24, 25, 48, 18, 21, 46, 12]
BASS_POOL = [32, 33, 35, 58, 38]
RHY = {4: [[1, 1, 1, 1], [2, 1, 1], [1, 1, 2], [.5, .5, 1, 1, 1], [1, .5, .5, 2], [1.5, .5, 1, 1],
           [.5, .5, .5, .5, 1, 1], [3, 1], [1, 1, .5, .5, 1], [2, 2]],
       3: [[1, 1, 1], [2, 1], [1, 2], [.5, .5, 1, 1], [1.5, .5, 1], [1, .5, .5, 1], [.5, .5, .5, .5, 1]]}


def chord_pcs(root, qual):
    iv = {"maj": [0, 4, 7], "min": [0, 3, 7], "7": [0, 4, 7, 10], "maj7": [0, 4, 7, 11], "min7": [0, 3, 7, 10], "dim": [0, 3, 6]}[qual]
    return [(root + i) % 12 for i in iv]


def progression(rng, tonic, mode):
    """8 chords (one per bar) ending in a cadence; returns list of (root_pc, quality)."""
    sc = MAJOR if mode == "major" else MINOR
    if mode == "major":
        deg = {1: "maj", 2: "min", 3: "min", 4: "maj", 5: "maj", 6: "min"}
        nxt = {1: [4, 5, 6, 2, 3], 2: [5, 4], 3: [6, 4], 4: [5, 1, 2], 5: [1, 6, 4], 6: [2, 4, 5]}
    else:
        deg = {1: "min", 3: "maj", 4: "min", 5: "maj", 6: "maj", 7: "maj"}
        nxt = {1: [4, 6, 7, 3, 5], 3: [6, 4, 7], 4: [5, 1, 7], 5: [1, 6], 6: [7, 4, 5], 7: [3, 1]}
    seq, d = [1], 1
    for _ in range(5):
        d = int(rng.choice(nxt[d])); seq.append(d)
    seq += [5, 1]
    out = []
    for i, d in enumerate(seq):
        q = deg[d]
        if d == 5 and (i == 6 or rng.random() < 0.3):
            q = "7"
        elif q == "maj" and d in (1, 4) and rng.random() < 0.15 and mode == "major":
            q = "maj7"
        elif q == "min" and rng.random() < 0.15:
            q = "min7"
        out.append(((tonic + sc[d - 1]) % 12, q))
    return out


def label(root, qual):
    return f"{NAMES[root]}:{qual}"


def melody_section(rng, chords, tonic, mode, meter):
    sc = MAJOR if mode == "major" else MINOR
    scale = [p for p in range(60, 84) if (p - tonic) % 12 in sc]
    notes, prev = [], int(rng.choice([p for p in scale if 65 <= p <= 74]))
    for b, (root, q) in enumerate(chords):
        pat = [meter] if b == 7 else RHY[meter][int(rng.integers(len(RHY[meter])))]
        t = 0.0
        ct = [p for p in scale if p % 12 in chord_pcs(root, q)] or scale
        for k, d in enumerate(pat):
            if b == 7:
                cand = [p for p in scale if p % 12 == tonic]
                p = min(cand, key=lambda x: abs(x - prev))
            elif t == int(t) and (t == 0 or rng.random() < 0.6):
                p = min(ct, key=lambda x: abs(x - prev) + rng.random() * 3)
            else:
                i = scale.index(min(scale, key=lambda x: abs(x - prev)))
                i = int(np.clip(i + rng.choice([-2, -1, -1, 1, 1, 2]), 0, len(scale) - 1))
                p = scale[i]
            if not (k > 0 and rng.random() < 0.08):  # occasional rest
                notes.append((b * meter + t, d, p))
            prev, t = p, t + d
    return notes


def comp_events(rng, chords, meter, style, bar0):
    ev = []
    for b, (root, q) in enumerate(chords):
        pcs = chord_pcs(root, q)
        r = 48 + (root - 48) % 12
        if r < 52: r += 12
        voi = sorted(r + (pc - root) % 12 for pc in pcs)
        bt = (bar0 + b) * meter
        if style == "block":
            for k in range(meter):
                ev += [(bt + k, 0.9, p, 70) for p in voi]
        elif style == "pad":
            ev += [(bt, meter * 0.98, p, 62) for p in voi]
        elif style == "offbeat":
            for k in range(meter):
                ev += [(bt + k + 0.5, 0.45, p, 68) for p in voi]
        elif style == "waltz":
            for k in (1, 2):
                ev += [(bt + k, 0.85, p, 68) for p in voi]
        elif style == "arp":
            seq = voi + [voi[0] + 12]
            for k in range(meter * 2):
                ev.append((bt + k * 0.5, 0.5, seq[[0, 1, 2, 3, 2, 1, 0, 1][k % 8] % len(seq)], 66))
    return ev


def bass_events(chords, meter, bar0):
    ev = []
    for b, (root, q) in enumerate(chords):
        r = 36 + (root - 36) % 12
        if r > 47: r -= 12
        fifth = r + 7
        bt = (bar0 + b) * meter
        if meter == 4:
            ev += [(bt, 1.9, r, 90), (bt + 2, 1.9, fifth if b % 2 else r, 84)]
        else:
            ev += [(bt, 0.95, r, 90), (bt + 1, 0.9, fifth, 76), (bt + 2, 0.9, fifth, 76)]
    return ev


def drum_events(meter, bars, crash_bars):
    ev = []
    for b in bars:
        bt = b * meter
        if b in crash_bars:
            ev.append((bt, 1.0, 49, 96))
        for k in range(meter * 2):
            ev.append((bt + k * 0.5, 0.2, 42, 60 if k % 2 else 78))
        if meter == 4:
            ev += [(bt, .3, 36, 100), (bt + 2, .3, 36, 92), (bt + 1, .3, 38, 92), (bt + 3, .3, 38, 92)]
        else:
            ev += [(bt, .3, 36, 100), (bt + 1, .3, 38, 70), (bt + 2, .3, 38, 70)]
    return ev


def render(events, programs, sf_bytes, spb, total, drums=False):
    """events: (beat, dur_beats, key, vel); programs: list of (beat, program) changes."""
    syn = tinysoundfont.Synth(samplerate=SR)
    sfid = syn.sfload(sf_bytes, max_voices=128)
    ev = []
    for s, d, k, v in events:
        on = LEAD + s * spb
        ev.append((int(on * SR), 2, k, v)); ev.append((int((on + d * spb) * SR), 0, k, 0))
    for s, p in programs:
        ev.append((int((LEAD + s * spb - 0.03) * SR), 1, p, 0))  # 30 ms early so jittered first notes get the new sound
    ev.sort(key=lambda x: (x[0], x[1]))
    out, pos = np.zeros((total, 2), np.float32), 0
    if drums:
        syn.program_select(0, sfid, 128, 0, True)
    for smp, kind, k, v in ev:
        smp = max(min(smp, total), 0)
        if smp > pos:
            out[pos:smp] = np.frombuffer(syn.generate_simple(smp - pos), dtype=np.float32).reshape(-1, 2); pos = smp
        if kind == 1:
            syn.program_select(0, sfid, 0, k, False)
        elif kind == 2:
            syn.noteon(0, k, v)
        else:
            syn.noteoff(0, k)
    if pos < total:
        out[pos:] = np.frombuffer(syn.generate_simple(total - pos), dtype=np.float32).reshape(-1, 2)
    return out


def jitter(rng, ev, sd_beats):
    return [(max(s + rng.normal(0, sd_beats), 0.0), d, k, int(np.clip(v + rng.normal(0, 5), 30, 127))) for s, d, k, v in ev]


def make_song(rng, sf_bytes):
    meter = 4 if rng.random() < 0.7 else 3
    bpm = float(np.round(rng.uniform(76, 144)))
    spb = 60.0 / bpm
    tonic, mode = int(rng.integers(12)), ("major" if rng.random() < 0.6 else "minor")
    chA, chB = progression(rng, tonic, mode), progression(rng, tonic, mode)
    chords = chA + chB + chA
    melA, melB = melody_section(rng, chA, tonic, mode, meter), melody_section(rng, chB, tonic, mode, meter)
    mel = [(s, d, p, 92) for s, d, p in melA] + [(s + 8 * meter, d, p, 92) for s, d, p in melB] + \
          [(s + 16 * meter, d, p, 92) for s, d, p in melA]
    mi = [int(x) for x in rng.choice(MEL_POOL, 3, replace=False)]
    comp_pool = [c for c in COMP_POOL if gm.family(c) not in {gm.family(m) for m in mi}]
    ci = [int(x) for x in rng.choice(comp_pool, 2, replace=False)]
    comp_prog = [ci[0], ci[1] if rng.random() < 0.5 else ci[0], ci[0]]
    styles = ["block", "pad", "offbeat", "arp"] if meter == 4 else ["waltz", "pad", "arp"]
    cs = [str(rng.choice(styles)) for _ in range(2)]
    comp = comp_events(rng, chA, meter, cs[0], 0) + comp_events(rng, chB, meter, cs[1], 8) + comp_events(rng, chA, meter, cs[0], 16)
    bi = int(rng.choice(BASS_POOL))
    bass = bass_events(chords, meter, 0)
    u = rng.random()
    drum_sec = [True] * 3 if u < 0.6 else ([False] * 3 if u < 0.8 else [False, True, True])
    dbars = [b for b in range(24) if drum_sec[b // 8]]
    drums = drum_events(meter, dbars, {8, 16} & set(dbars) | ({0} if drum_sec[0] else set()))
    total = int((LEAD + 24 * meter * spb + TAIL) * SR)
    sd = 0.008 / spb  # 8 ms timing jitter
    stems = {
        "melody": render(jitter(rng, mel, sd), [(0, mi[0]), (8 * meter, mi[1]), (16 * meter, mi[2])], sf_bytes, spb, total),
        "comp": render(jitter(rng, comp, sd), [(0, comp_prog[0]), (8 * meter, comp_prog[1]), (16 * meter, comp_prog[2])], sf_bytes, spb, total),
        "bass": render(jitter(rng, bass, sd), [(0, bi)], sf_bytes, spb, total),
    }
    if dbars:
        stems["drums"] = render(jitter(rng, drums, sd), [], sf_bytes, spb, total, drums=True)
    # level: melody loudest; gains relative to each stem's active RMS
    target_db = {"melody": 0.0, "comp": -7.0 + rng.normal(0, 1.5), "bass": -5.0 + rng.normal(0, 1.5), "drums": -7.0 + rng.normal(0, 1.5)}
    for k, y in stems.items():
        e = np.sqrt((y ** 2).mean(axis=1)); act = e > e.max() * 0.01
        rms = np.sqrt((y[act] ** 2).mean())
        stems[k] = y / rms * 10 ** (target_db[k] / 20) * 0.08
    mix = sum(stems.values())
    peak = np.abs(mix).max(); scale = 0.89 / peak
    stems = {k: v * scale for k, v in stems.items()}; mix = mix * scale
    sec_names = ["A", "B", "A'"]
    key = {
        "bpm": bpm, "meter": meter, "tonic": NAMES[tonic], "mode": mode, "lead_s": LEAD,
        "bar_starts_s": [LEAD + b * meter * spb for b in range(25)],
        "chords": [label(r, q) for r, q in chords],
        "sections": [{"label": sec_names[i], "bars": [8 * i + 1, 8 * i + 8], "start_s": LEAD + 8 * i * meter * spb,
                      "end_s": LEAD + 8 * (i + 1) * meter * spb,
                      "melody": mi[i], "comp": comp_prog[i], "comp_style": cs[i % 2 if i < 2 else 0],
                      "bass": bi, "drums": drum_sec[i],
                      "names": f"melody {gm.name(mi[i])}, comp {gm.name(comp_prog[i])}, bass {gm.name(bi)}"
                               + (", drums" if drum_sec[i] else "")} for i in range(3)],
        "melody_notes": [[LEAD + s * spb, d * spb, p] for s, d, p, _ in mel],
    }
    return mix, stems, key, (mel, comp, bass, drums, mi, comp_prog, bi, meter, bpm)


def write_midi(path, parts):
    mel, comp, bass, drums, mi, comp_prog, bi, meter, bpm = parts
    mf = mido.MidiFile(type=1, ticks_per_beat=480)
    meta = mido.MidiTrack(); mf.tracks.append(meta)
    meta.append(mido.MetaMessage("set_tempo", tempo=int(60e6 / bpm)))
    meta.append(mido.MetaMessage("time_signature", numerator=meter, denominator=4))
    lead_ticks = int(round(LEAD * bpm / 60 * 480))
    for ch, ev, progs in ((0, mel, [(0, mi[0]), (8 * meter, mi[1]), (16 * meter, mi[2])]),
                          (1, comp, [(0, comp_prog[0]), (8 * meter, comp_prog[1]), (16 * meter, comp_prog[2])]),
                          (2, bass, [(0, bi)]), (9, drums, [])):
        tr = mido.MidiTrack(); mf.tracks.append(tr)
        msgs = [(lead_ticks + int(s * 480) - 1, 0, mido.Message("program_change", channel=ch, program=p)) for s, p in progs]
        for s, d, k, v in ev:
            msgs.append((lead_ticks + int(round(s * 480)), 2, mido.Message("note_on", channel=ch, note=k, velocity=v)))
            msgs.append((lead_ticks + int(round((s + d) * 480)), 1, mido.Message("note_off", channel=ch, note=k, velocity=0)))
        msgs.sort(key=lambda x: (x[0], x[1]))
        now = 0
        for t, _, m in msgs:
            t = max(t, 0); tr.append(m.copy(time=t - now)); now = t
    mf.save(path)


def main():
    kind, n = sys.argv[1], int(sys.argv[2])
    assert kind in ("practice", "exam")
    out_dir = f"songs/{kind}"
    key_dir = out_dir if kind == "practice" else "songs/exam_key"
    os.makedirs(out_dir, exist_ok=True); os.makedirs(key_dir, exist_ok=True)
    rng = np.random.default_rng(secrets.randbits(64))
    sf_bytes = open(SF2, "rb").read()
    for i in range(n):
        name = f"{kind[0]}{i}"
        assert not os.path.exists(f"{out_dir}/{name}.wav"), f"{name} exists; refusing to overwrite"
        mix, stems, key, parts = make_song(rng, sf_bytes)
        assert np.isfinite(mix).all()
        sf.write(f"{out_dir}/{name}.wav", mix, SR, subtype="PCM_16")
        os.makedirs(f"{key_dir}/{name}_stems", exist_ok=True)
        for k, y in stems.items():
            sf.write(f"{key_dir}/{name}_stems/{k}.wav", y, SR, subtype="PCM_16")
        write_midi(f"{key_dir}/{name}.mid", parts)
        with open(f"{key_dir}/{name}.json", "w") as f:
            json.dump(key, f, indent=1)
        print(f"wrote {out_dir}/{name}.wav ({len(mix) / SR:.1f} s)" + ("" if kind == "exam" else f": {key['bpm']:.0f} BPM {key['meter']}/4 {key['tonic']} {key['mode']}"))


if __name__ == "__main__":
    main()
