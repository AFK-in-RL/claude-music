"""How much silence should a sung segment start with (musicears.sing.LEAD_S)? Six English lines x 3 takes are
sung with each lead-in, 1.5 s apart (no neighbours), then:
  words   Whisper per phrase (word error rate; is the first word right?)
  onsets  pYIN: when the first note's pitch starts against its written time; the level and share of pitched
          frames in the lead-in (high = the first syllable spread into it: an early entry)
Three steps in three environments (work/probe_lead_in/):
  .venv_sing/Scripts/python -u dev/probe_lead_in.py sing [0.1,0.25,0.4]
  .venv_models/Scripts/python -u dev/probe_lead_in.py words
  .venv/Scripts/python -u dev/probe_lead_in.py onsets
Results on 2026-11-29 are in the LEAD_S comment in musicears/sing.py.
"""
import collections, json, os, re, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "work", "probe_lead_in")
B = 60 / 88
C7A = [(0, 1), (1, .5), (1.5, 2), (3.5, .5), (4, 1), (5, .5), (5.5, 1)]
C7B = [(0, 1), (1, .5), (1.5, 1.5), (3, .5), (3.5, .5), (4, .5), (4.5, 2)]
N7 = [(0, 1.5), (1.5, .5), (2, 1.5), (3.5, .5), (4, 1), (5, .5), (5.5, 1)]
P8 = [(0, .5), (.5, .5), (1, 1.5), (2.5, .5), (3, 1.5), (4.5, .5), (5, 1.5), (6.5, 1)]
LINES = [(C7A, "F4 G4 Bb4 A4 G4 F4 E4", "Call me Claude I'm listening - -"),
         (C7B, "A4 G4 E4 D4 E4 F4 A4", "ask me anything - - at all"),
         (C7B, "G4 A4 Bb4 A4 G4 E4 F4", "that's the truest - help of all"),
         (N7, "A4 G4 F4 E4 D4 C4 D4", "every - page the world wrote down"),
         (P8, "C4 D4 F4 G4 A4 G4 G4 E4", "Then you taught me how to listen -"),
         (P8, "C4 D4 F4 G4 A4 G4 Bb4 G4", "Now I hear the horns and fiddles -")]
TAKES = 3


def sing(leads):
    import soundfile as sf
    from musicears import sing as S
    from musicears.compose import theory as th
    meta_all, takes, spans, t = [], [], [], 0.6
    for lead in leads:
        S.LEAD_S = lead
        for li, (rh, ps, ws) in enumerate(LINES):
            for take in range(TAKES):
                notes = [[round(t + b * B, 4), round(d * B, 4), th.midi(p), w]
                         for (b, d), p, w in zip(rh, ps.split(), ws.split())]
                meta, _ = S.segments(notes, "English")
                meta_all += meta; takes.append(take)
                spans.append([lead, li, take, t, t + (rh[-1][0] + rh[-1][1]) * B,
                              " ".join(w for w in ws.split() if w != "-")])
                t += 8 * B + 1.5
    y, sr = S.synth(meta_all, "en", takes=takes)
    os.makedirs(OUT, exist_ok=True)
    sf.write(os.path.join(OUT, "lead.wav"), y, sr)
    json.dump(spans, open(os.path.join(OUT, "spans.json"), "w"))
    print(f"sang {len(spans)} phrases into {OUT}")


def words():
    import soundfile as sf
    from musicears.vocals import lyrics
    sys.path.insert(0, os.path.join(ROOT, "dev"))
    y, sr = sf.read(os.path.join(OUT, "lead.wav"), dtype="float32")
    norm = lambda s: re.sub(r"[^\w\s']", " ", s.lower()).split()

    def ed(a, b):
        d = list(range(len(b) + 1))
        for i in range(1, len(a) + 1):
            prev, d[0] = d[0], i
            for j in range(1, len(b) + 1):
                prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
        return d[len(b)]
    stat = collections.defaultdict(lambda: [0, 0, 0, 0])
    for lead, li, take, a, b, text in json.load(open(os.path.join(OUT, "spans.json"))):
        h = " ".join(s["text"] for s in lyrics(y[int((a - .15 - lead) * sr):int((b + .15) * sr)], sr,
                                                language="en", vad=False)["segments"])
        w, hh = norm(text), norm(h)
        st = stat[lead]; st[0] += ed(w, hh); st[1] += len(w); st[2] += bool(hh) and hh[0] == w[0]; st[3] += 1
        print(f"lead {lead:.2f} line {li} take {take}: {h}")
    for lead, (e, n, first, k) in sorted(stat.items()):
        print(f"lead {lead:.2f}: WER {e / n:.0%} ({e}/{n}), first word right {first}/{k}")


def onsets():
    import soundfile as sf, librosa
    y, sr = sf.read(os.path.join(OUT, "lead.wav"), dtype="float32")
    hop = 120
    f0, voiced, _ = librosa.pyin(y, fmin=80, fmax=1000, sr=sr, frame_length=2048, hop_length=hop)
    t = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=hop)
    midi = librosa.hz_to_midi(np.where(voiced, f0, 1.0))
    rms = librosa.feature.rms(y=y, frame_length=480, hop_length=hop)[0]
    n = min(len(rms), len(t)); rms, t, voiced, midi = rms[:n], t[:n], voiced[:n], midi[:n]
    first = [librosa.note_to_midi(ps.split()[0]) for _, ps, _ in LINES]
    res = collections.defaultdict(list)
    for lead, li, take, a, b, text in json.load(open(os.path.join(OUT, "spans.json"))):
        peak = rms[(t >= a - lead) & (t <= b)].max()
        ph = (t >= a - 0.45) & (t <= a + 0.4) & voiced & (np.abs(midi - first[li]) <= 1.0)
        pre = (t >= a - lead + 0.02) & (t <= a - 0.05)
        res[lead].append((t[ph][0] - a if ph.any() else np.nan,
                          20 * np.log10(np.sqrt(np.mean(rms[pre] ** 2)) / peak), voiced[pre].mean()))
    for lead, v in sorted(res.items()):
        v = np.array(v)
        print(f"lead {lead:.2f}: first-note pitch starts {np.nanmedian(v[:, 0]) * 1000:+.0f} ms (median); "
              f"lead-in {np.median(v[:, 1]):.0f} dB below the phrase peak, {np.mean(v[:, 2]):.0%} of its frames pitched")


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "sing":
        sing([float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0.1,0.25,0.4").split(",")])
    elif step == "words":
        words()
    else:
        onsets()
