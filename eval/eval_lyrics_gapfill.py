"""Gap filling for lyrics (deletions were the main English error: whole sung lines missing). Rule, fixed before
testing: decode the whole vocal stem (as the report does); every sung phrase (vocals.phrases on the gated contour,
bleed removed by vocals.voiced_clips) that contains the midpoint of no word of that decode is decoded on its own
(clip mode, same language) and its segments are added. Compared on JamendoLyrics with the cached whole-stem
results; also reported separately for odd- and even-numbered songs (the set already chose whole-stem decoding,
so a gain should hold in both halves).
Run with the models environment:  python -u eval/eval_lyrics_gapfill.py
"""
import csv, json, os, sys, time
import numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lyrics_jamendo import D, OUT, VERSION, norm_words, edit_distance, STOP
from musicears import vocals as voc


def gaps(whole, clips):
    mids = [0.5 * (w[0] + w[1]) for s in whole["segments"] for w in s["words"]]
    return [(a, b) for a, b in clips if not any(a <= m <= b for m in mids)]


def main():
    rows = list(csv.DictReader(open(os.path.join(D, "JamendoLyrics.csv"), encoding="utf-8")))
    scores = []
    for i, r in enumerate(rows):
        if os.path.exists(STOP):
            print("stop file found"); break
        name = os.path.splitext(r["Filepath"])[0]
        d = os.path.join(OUT, name)
        base = json.load(open(os.path.join(d, f"lyrics_v{VERSION}.json"), encoding="utf-8"))
        cache = os.path.join(d, f"gapfill_v{VERSION}.json")
        if not os.path.exists(cache):
            g = gaps(base["whole"], [tuple(c) for c in base["clips"]])
            filled = {"language": base["whole"]["language"], "segments": []}
            if g:
                y, sr = sf.read(os.path.join(d, "stems_htdemucs_ft", "vocals.wav"), dtype="float32", always_2d=True)
                filled = voc.lyrics(y.mean(axis=1), sr, language=base["whole"]["language"], clips=g)
            json.dump({"gaps": g, "filled": filled}, open(cache + ".tmp", "w", encoding="utf-8"), default=float)
            os.replace(cache + ".tmp", cache)
        gf = json.load(open(cache, encoding="utf-8"))
        ref = norm_words(open(os.path.join(D, "lyrics", name + ".txt"), encoding="utf-8").read())
        segs = sorted(base["whole"]["segments"] + gf["filled"]["segments"], key=lambda s: s["start"])
        e_whole = edit_distance(ref, norm_words(" ".join(s["text"] for s in base["whole"]["segments"])))
        e_fill = edit_distance(ref, norm_words(" ".join(s["text"] for s in segs)))
        scores.append({"i": i, "lang": r["Language"], "n": len(ref), "whole": e_whole, "fill": e_fill, "gaps": len(gf["gaps"])})
        print(f"[{i + 1}/{len(rows)}] {r['Language']:8s} gaps {len(gf['gaps']):3d}  WER whole {e_whole / len(ref):.2f} -> "
              f"filled {e_fill / len(ref):.2f}  {name[:44]}", flush=True)
    for lg in sorted({s["lang"] for s in scores}) + ["all", "all (odd songs)", "all (even songs)"]:
        ss = [s for s in scores if lg.startswith("all") or s["lang"] == lg]
        if "odd" in lg:
            ss = [s for s in ss if s["i"] % 2 == 1]
        if "even" in lg:
            ss = [s for s in ss if s["i"] % 2 == 0]
        n = sum(s["n"] for s in ss)
        print(f"  {lg:17s} songs {len(ss):2d}: pooled WER whole {sum(s['whole'] for s in ss) / n:.3f} -> gap-filled "
              f"{sum(s['fill'] for s in ss) / n:.3f}; better in {sum(s['fill'] < s['whole'] for s in ss)}, "
              f"worse in {sum(s['fill'] > s['whole'] for s in ss)}")


if __name__ == "__main__":
    main()
