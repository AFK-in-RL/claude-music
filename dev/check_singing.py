"""Listen back to a sung part: does it sing the written notes, and can its words be understood?

  pitch   pYIN on the part's own stem (the build's stems/<part>.wav: dry, solo); per note the median of the
          voiced frames in its middle 60%; error in cents against the written pitch; share within 50 cents
          (the nearest semitone) and within 100 cents; notes with no voiced frame are counted as missed
  words   Whisper (musicears.vocals.lyrics, in .venv_models) on the same stem, language given; Chinese:
          character error rate of the transcript against the written lyrics (edit distance / length, ignoring
          punctuation and spaces); English: word error rate
Run with the core environment:  python -u dev/check_singing.py <piece.py> [<part name>] [--out DIR]
"""
import json, os, re, runpy, subprocess, sys
import numpy as np, librosa, soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from musicears.paths import models_python
from musicears.compose.build import out_dir


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
    return d[len(b)]


def main():
    a = sys.argv[1:]
    out = a[a.index("--out") + 1] if "--out" in a else None
    a = [x for x in a if x not in ("--out", out)]
    piece, part = a[0], (a[1] if len(a) > 1 else None)
    s = runpy.run_path(os.path.abspath(piece))["score"]()
    part = part or next(k for k, p in s.parts.items() if p.instrument.name == "singer")
    p = s.parts[part]
    wav = os.path.join(out_dir(piece, out), "stems", part + ".wav")
    y, sr = sf.read(wav, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    hop = 256
    f0, voiced, _ = librosa.pyin(y, fmin=80, fmax=1000, sr=sr, frame_length=2048, hop_length=hop)
    times = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=hop)
    errs, missed = [], 0
    for n in sorted(p.notes, key=lambda n: n.beat):
        t0, t1 = s.sec(n.beat), s.sec(n.beat + n.dur)
        m = (times >= t0 + 0.2 * (t1 - t0)) & (times <= t1 - 0.2 * (t1 - t0)) & voiced
        if not m.any():
            missed += 1; continue
        hz = np.median(f0[m])
        errs.append(1200 * np.log2(hz / librosa.midi_to_hz(n.pitch)))
    e = np.abs(np.array(errs))
    print(f"pitch: {len(p.notes)} notes, {missed} with no voiced frame; median |error| {np.median(e):.0f} cents; "
          f"within 50 cents {np.mean(e <= 50):.0%}, within 100 cents {np.mean(e <= 100):.0%} of the sung notes; "
          f"median signed error {np.median(errs):+.0f} cents")
    # words, in the models environment
    written = "".join(n.lyric for n in sorted(p.notes, key=lambda n: n.beat) if n.lyric and n.lyric != "-")
    lang = {"Mandarin": "zh", "English": "en", "Cantonese": "yue"}.get(p.language, None)
    code = ("import json, sys, soundfile as sf; from musicears.vocals import lyrics; "
            "y, sr = sf.read(sys.argv[1], dtype='float32', always_2d=True); "
            "r = lyrics(y.mean(axis=1), sr, language=sys.argv[2]); "
            "print(json.dumps(r, ensure_ascii=False))")
    r = subprocess.run([models_python(), "-u", "-c", code, wav, lang], capture_output=True, text=True, cwd=ROOT,
                       encoding="utf-8", timeout=1800)
    if r.returncode != 0:
        print("words: Whisper failed:", r.stderr[-1500:]); return
    res = json.loads(r.stdout.strip().splitlines()[-1])
    heard = "".join(seg["text"] for seg in res["segments"])
    if lang in ("zh", "yue"):
        clean = lambda t: re.sub(r"[\s\W_]+", "", t)
        w, h = clean(written), clean(heard)
        cer = edit_distance(w, h) / max(len(w), 1)
        print(f"words: written {len(w)} characters, heard {len(h)}; character error rate {cer:.0%}")
    else:
        w, h = written.lower().split(), re.sub(r"[^\w\s']", " ", heard.lower()).split()
        print(f"words: word error rate {edit_distance(w, h) / max(len(w), 1):.0%}")
    print("  written:", written)
    print("  heard:  ", heard)


if __name__ == "__main__":
    main()
