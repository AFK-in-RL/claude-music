"""Lyrics on real songs: JamendoLyrics (79 songs in English, French, German and Spanish; the recordings carry
non-commercial Creative Commons licences, so this is evaluation only). As in the report, the voice is separated
with htdemucs_ft and Whisper runs on the vocal stem, in two modes: the whole stem with Whisper's speech detector,
and per sung phrase (vocals.phrases on the level-gated pitch contour, bleed phrases removed by
vocals.voiced_clips). Pooled word error rate per language, for three segment filters: none (what the report
uses), dropping repetitive text (vocals.repetitive) and the earlier no-speech-probability rule (both kept to
document why they were rejected).
Run with the models environment:  python -u eval/eval_lyrics_jamendo.py [--limit N]
Resumable (per-song cache in work/eval_jamendo); stops cleanly between songs when work/eval_jamendo.STOP exists.
"""
import argparse, csv, json, os, re, sys, time, unicodedata
import numpy as np, soundfile as sf
from musicears.paths import ROOT
from musicears import separate as sep, vocals as voc

D = os.path.join(ROOT, "ext", "data", "jamendolyrics")
OUT = os.path.join(ROOT, "work", "eval_jamendo")
STOP = os.path.join(ROOT, "work", "eval_jamendo.STOP")
LANG = {"English": "en", "French": "fr", "German": "de", "Spanish": "es"}
MODES = ("whole", "phrases")
VERSION = 2          # bump when pitch gating or phrase cutting changes (cache key)
# segment filters compared (the report keeps every segment and only marks vocals.repetitive ones)
FILTERS = {"raw": lambda s: True, "cr<=2.4": lambda s: not voc.repetitive(s),
           "nsp<0.6": lambda s: s["no_speech_prob"] < 0.6 and s["compression_ratio"] <= 2.4}


def norm_words(s):
    s = unicodedata.normalize("NFKC", s.lower()).replace("’", "'")
    return re.sub(r"[^\w\s']", " ", s).split()


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[len(b)]


def audio_path(fp):
    """mp3/<file> in the dataset repo is a git symlink; checked out without symlink support it is a small text
    file holding the relative target (../subsets/<lang>/mp3/<file>)."""
    p = os.path.join(D, "mp3", fp)
    if os.path.getsize(p) < 1024:
        p = os.path.normpath(os.path.join(D, "mp3", open(p, encoding="utf-8").read().strip()))
    if not os.path.isfile(p) or os.path.getsize(p) < 100_000:
        raise FileNotFoundError(f"audio for {fp} not found (resolved to {p})")
    return p


def song_seed(row, base, seed):
    """Both modes again with a fixed sampling seed, from the cached vocal stem and phrases (run-to-run spread)."""
    d = os.path.join(OUT, os.path.splitext(row["Filepath"])[0])
    res = os.path.join(d, f"lyrics_v{VERSION}_seed{seed}.json")
    if not os.path.exists(res):
        y, sr = sf.read(os.path.join(d, "stems_htdemucs_ft", "vocals.wav"), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        clips = [tuple(c) for c in base["clips"]]
        out = {"whole": voc.lyrics(y, sr, seed=seed), "phrases": voc.lyrics(y, sr, clips=clips, seed=seed) if clips else
               {"language": "?", "language_prob": 0.0, "segments": []}}
        json.dump(out, open(res + ".tmp", "w", encoding="utf-8"), default=float); os.replace(res + ".tmp", res)
    r = json.load(open(res, encoding="utf-8"))
    return {f"{m}_s{seed}": r[m] for m in MODES}


def song(row):
    name = os.path.splitext(row["Filepath"])[0]
    d = os.path.join(OUT, name); os.makedirs(d, exist_ok=True)
    res = os.path.join(d, f"lyrics_v{VERSION}.json")
    if os.path.exists(res):
        return json.load(open(res, encoding="utf-8"))
    t0 = time.time()
    src = audio_path(row["Filepath"])
    voc_wav = sep.separate(src, d, "htdemucs_ft", keep=["vocals"])["vocals"]
    y, sr = sf.read(voc_wav, dtype="float32", always_2d=True); y = y.mean(axis=1)
    m, msr = sf.read(src, dtype="float32", always_2d=True); m = m.mean(axis=1)
    if msr != sr:
        m = voc._resample(m, msr, sr)
    t, f0, _ = voc.pitch(y, sr)
    clips = voc.voiced_clips(voc.phrases(t, f0), y, m, sr)
    out = {"clips": clips, "whole": voc.lyrics(y, sr), "phrases": voc.lyrics(y, sr, clips=clips) if clips else
           {"language": "?", "language_prob": 0.0, "segments": []}, "seconds": time.time() - t0}
    tmp = res + ".tmp"
    json.dump(out, open(tmp, "w", encoding="utf-8"), default=float); os.replace(tmp, res)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="first N songs only (smoke test)")
    ap.add_argument("--seed", type=int, action="append", default=[],
                    help="also decode with this sampling seed (repeatable; measures run-to-run spread)")
    a = ap.parse_args()
    modes = list(MODES) + [f"{m}_s{s}" for s in a.seed for m in MODES]
    rows = list(csv.DictReader(open(os.path.join(D, "JamendoLyrics.csv"), encoding="utf-8")))
    if a.limit:
        rows = rows[:a.limit]
    scores = []
    for i, row in enumerate(rows):
        if os.path.exists(STOP):
            print(f"stop file found, stopping before song {i}"); break
        r = song(row)
        for sd in a.seed:
            r.update(song_seed(row, r, sd))
        ref = norm_words(open(os.path.join(D, "lyrics", os.path.splitext(row["Filepath"])[0] + ".txt"), encoding="utf-8").read())
        s = {"song": row["Filepath"], "lang": row["Language"], "n": len(ref)}
        for m in modes:
            for fn, f in FILTERS.items():
                hyp = norm_words(" ".join(x["text"] for x in r[m]["segments"] if f(x)))
                s[f"{m}/{fn}"] = edit_distance(ref, hyp)
            s[m + "_lang"] = r[m]["language"] == LANG[row["Language"]]
        scores.append(s)
        print(f"[{i + 1}/{len(rows)}] {row['Language']:8s} words {len(ref):4d}  "
              + "  ".join(f"{m} {s[m + '/raw'] / max(len(ref), 1):.2f}" for m in modes)
              + f"  ({r.get('seconds', 0):.0f} s)  {row['Filepath'][:50]}", flush=True)
    variants = [f"{m}/{f}" for m in MODES for f in FILTERS] + [f"{m}/raw" for m in modes[len(MODES):]]
    print("pooled WER (edits / reference words); language id correct whole/phrases")
    print(f"  {'language':9s} {'songs':>5s} " + " ".join(f"{v:>16s}" for v in variants))
    for lg in sorted({s["lang"] for s in scores}) + ["all"]:
        ss = [s for s in scores if lg == "all" or s["lang"] == lg]
        n = sum(s["n"] for s in ss)
        print(f"  {lg:9s} {len(ss):5d} " + " ".join(f"{sum(s[v] for s in ss) / n:16.3f}" for v in variants)
              + "   " + "/".join(str(sum(s[m + '_lang'] for s in ss)) for m in modes))
    per_song = {v: [s[v] / max(s["n"], 1) for s in scores] for v in variants}
    print("  per-song WER median: " + "  ".join(f"{v} {np.median(x):.3f}" for v, x in per_song.items()))
    json.dump(scores, open(os.path.join(OUT, "results.json"), "w"), default=float)


if __name__ == "__main__":
    sys.exit(main())
