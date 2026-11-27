"""Singing-aware voice detection for lyrics. Whisper's speech detector (Silero VAD, trained on speech) may drop
sung stretches, and missing words are the main English error (17% of sung words). Variant, fixed before testing:
silence the vocal stem outside the sung phrases already used elsewhere (vocals.phrases on the gated contour,
bleed removed by vocals.voiced_clips), then decode the whole stem with Whisper's own detector off. Compared with
the cached whole-stem results on JamendoLyrics, per language and for odd / even songs.
Run with the models environment:  python -u eval/eval_lyrics_singvad.py
"""
import csv, json, os, sys
import numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lyrics_jamendo import D, OUT, VERSION, norm_words, edit_distance, STOP
from musicears import vocals as voc


def main():
    rows = list(csv.DictReader(open(os.path.join(D, "JamendoLyrics.csv"), encoding="utf-8")))
    sc = []
    for i, r in enumerate(rows):
        if os.path.exists(STOP):
            print("stop file found"); break
        name = os.path.splitext(r["Filepath"])[0]; d = os.path.join(OUT, name)
        base = json.load(open(os.path.join(d, f"lyrics_v{VERSION}.json"), encoding="utf-8"))
        cache = os.path.join(d, f"singvad_v{VERSION}.json")
        if not os.path.exists(cache):
            y, sr = sf.read(os.path.join(d, "stems_htdemucs_ft", "vocals.wav"), dtype="float32", always_2d=True)
            y = y.mean(axis=1)
            mask = np.zeros(len(y), bool)
            for a, b in base["clips"]:
                mask[int(a * sr):int(b * sr)] = True
            res = voc.lyrics(np.where(mask, y, 0.0).astype(np.float32), sr, vad=False) if mask.any() else \
                {"language": "?", "segments": []}
            json.dump(res, open(cache + ".tmp", "w", encoding="utf-8"), default=float); os.replace(cache + ".tmp", cache)
        sv = json.load(open(cache, encoding="utf-8"))
        ref = norm_words(open(os.path.join(D, "lyrics", name + ".txt"), encoding="utf-8").read())
        e0 = edit_distance(ref, norm_words(" ".join(s["text"] for s in base["whole"]["segments"])))
        e1 = edit_distance(ref, norm_words(" ".join(s["text"] for s in sv["segments"])))
        sc.append({"i": i, "lang": r["Language"], "n": len(ref), "whole": e0, "sing": e1})
        print(f"[{i + 1}/{len(rows)}] {r['Language']:8s} WER speech-VAD {e0 / len(ref):.2f} -> singing-VAD {e1 / len(ref):.2f}  {name[:44]}", flush=True)
    for lg in sorted({s["lang"] for s in sc}) + ["all", "all (odd songs)", "all (even songs)"]:
        ss = [s for s in sc if lg.startswith("all") or s["lang"] == lg]
        ss = [s for s in ss if not ("odd" in lg and s["i"] % 2 == 0) and not ("even" in lg and s["i"] % 2 == 1)]
        n = sum(s["n"] for s in ss)
        print(f"  {lg:17s} songs {len(ss):2d}: pooled WER speech-VAD {sum(s['whole'] for s in ss) / n:.3f} -> singing-VAD "
              f"{sum(s['sing'] for s in ss) / n:.3f}; better in {sum(s['sing'] < s['whole'] for s in ss)}, worse in "
              f"{sum(s['sing'] > s['whole'] for s in ss)}")


if __name__ == "__main__":
    main()
