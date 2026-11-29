"""Listen back to a sung part: does it sing the written notes, and can its words be understood?

  pitch   pYIN on the part's own stem (the build's stems/<part>.wav: dry, solo); per note the median of the
          voiced frames in its middle 60%; error in cents against the written pitch; share within 50 cents
          (the nearest semitone) and within 100 cents; notes with no voiced frame are counted as missed
  words   Whisper (musicears.vocals.lyrics, in .venv_models) on the same stem, language given, one sung phrase
          at a time (phrases split as musicears.sing.segments splits them, each cut as its segment: LEAD_S
          either side, up to the middle of the rest to a neighbour): a whole-stem pass drops repeated lines, so every repeated chorus counted as errors. Chinese:
          character error rate against the written lyrics (edit distance / length, ignoring punctuation and
          spaces); English: word error rate; both pooled over the phrases and listed per phrase, numbered as
          Part.takes counts them
Run with the core environment:  python -u dev/check_singing.py <piece.py> [<part name>] [--out DIR]
"""
import json, os, re, runpy, subprocess, sys
import numpy as np, librosa, soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from musicears.paths import models_python
from musicears.compose.build import out_dir
from musicears.sing import groups, LEAD_S   # phrases split as musicears.sing splits them

PAD_S = LEAD_S   # audio kept around each phrase's notes: the whole segment as sung (the model makes sound
                 # from the segment start; cut at the first note, 'I was made' was heard as 'Howls me')
LANG = {"Mandarin": "zh", "English": "en", "Cantonese": "yue", "Japanese": "ja"}


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
    return d[len(b)]


def load(piece, part=None):
    s = runpy.run_path(os.path.abspath(piece))["score"]()
    part = part or next(k for k, p in s.parts.items() if p.instrument.name == "singer")
    return s, part, s.parts[part]


def phrases(s, p):
    """[(start_s, end_s, text)] of the part's phrases (musicears.sing.groups), in the order Part.takes numbers
    them. The text is the written one given to Part.lyrics(..., text=) where there is one (Japanese: the
    lyric with its kanji, as Whisper writes it), otherwise the syllables joined."""
    sep = "" if LANG.get(p.language) in ("zh", "yue", "ja") else " "
    ns = sorted(p.notes, key=lambda n: n.beat)
    notes = [[s.sec(n.beat), s.sec(n.beat + n.dur) - s.sec(n.beat), n.pitch, n.lyric or "", n.beat] for n in ns]
    out = []
    for g in groups(notes):
        a, b = g[0][0], g[-1][0] + g[-1][1]
        texts = [t for b0, t in getattr(p, "texts", []) if g[0][4] - 1e-6 <= b0 <= g[-1][4] + 1e-6]
        words = sep.join(n[3].split("/")[0] for n in g if n[3] and n[3] not in ("-",))   # 'word/PHONEMES'
        out.append((a, b, sep.join(texts) if texts else words))
    return out


def cuts(ph):
    """[start_s, end_s] to transcribe per phrase: PAD_S either side, but never past the midpoint of the rest to
    a neighbouring phrase (with 0.4 s padding and 0.34 s rests, the next line's first word was heard too)."""
    out = []
    for i, (a, b, _) in enumerate(ph):
        lo = a - PAD_S if i == 0 else max(a - PAD_S, (ph[i - 1][1] + a) / 2)
        hi = b + PAD_S if i == len(ph) - 1 else min(b + PAD_S, (b + ph[i + 1][0]) / 2)
        out.append([max(0.0, lo), hi])
    return out


def transcribe(wav, spans, language, tmp):
    """Whisper on each [start_s, end_s] of a wav, separately -> list of texts."""
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(spans, f)
    code = ("import json, sys, soundfile as sf; from musicears.vocals import lyrics; "
            "y, sr = sf.read(sys.argv[1], dtype='float32', always_2d=True); y = y.mean(axis=1); "
            "out = [' '.join(seg['text'] for seg in lyrics(y[max(0, int(a * sr)):int(b * sr)], sr, "
            "language=sys.argv[3], vad=False)['segments']) for a, b in json.load(open(sys.argv[2]))]; "
            "print(json.dumps(out, ensure_ascii=False))")
    r = subprocess.run([models_python(), "-u", "-c", code, wav, tmp, language], capture_output=True, text=True,
                       cwd=ROOT, encoding="utf-8", timeout=3600)
    if r.returncode != 0:
        raise RuntimeError("Whisper failed:\n" + r.stderr[-1500:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def errors(written, heard, language):
    """(edits, length, unit) of a transcript against the written text."""
    if language in ("zh", "yue", "ja"):
        norm, unit = (lambda t: list(re.sub(r"[\s\W_]+", "", t))), "character"
    else:
        norm, unit = (lambda t: re.sub(r"[^\w\s']", " ", t.lower()).split()), "word"
    w = norm(written)
    return edit_distance(w, norm(heard)), len(w), unit


def main():
    a = sys.argv[1:]
    out = a[a.index("--out") + 1] if "--out" in a else None
    a = [x for x in a if x not in ("--out", out)]
    piece = a[0]
    s, part, p = load(piece, a[1] if len(a) > 1 else None)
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
    lang = LANG.get(p.language)
    ph = phrases(s, p)
    try:
        heard = transcribe(wav, cuts(ph), lang,
                           os.path.join(os.path.dirname(wav), part + ".phrases.json"))
    except RuntimeError as ex:
        print("words:", ex); return
    edits = total = 0
    lines = []
    for k, ((a, b, text), h) in enumerate(zip(ph, heard)):
        ed, n, unit = errors(text, h, lang)
        edits += ed; total += n
        lines.append(f"  {k:2d} {a:6.1f} s  {ed / max(n, 1):4.0%}  written: {text}")
        lines.append(f"                     heard:   {h}")
    print(f"words: {len(ph)} phrases, each transcribed on its own; {unit} error rate {edits / max(total, 1):.0%} "
          f"({edits} edits in {total} {unit}s)")
    for line in lines:
        print(line)


if __name__ == "__main__":
    main()
