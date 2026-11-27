"""Singing-voice components on vocadito (40 solo singing clips, 7 languages, CC BY 4.0):
  pitch contour: mir_eval melody metrics against the F0 annotation (also with the reference voicing widened by
                 50 ms, to separate note-edge disagreement from false voice);
  notes:         onset+pitch F-measure (50 ms, 50 cents) against annotator A1, for three methods, with annotator
                 A2 against A1 as the human ceiling;
  lyrics:        word error rate per language for whole-stem and per-phrase decoding, with every segment kept
                 (as the report does) and with segments flagged by vocals.repetitive dropped ("+filter").
                 The Mandarin references are pinyin and the output is characters, so Mandarin is printed for
                 reading, not scored.
Run with the models environment:  python -u eval/eval_vocals.py
"""
import json, os, re, subprocess, sys, unicodedata
import numpy as np, soundfile as sf, mir_eval
from musicears.paths import ROOT
from musicears import vocals as voc

D = os.path.join(ROOT, "ext", "data", "vocadito")
OUT = os.path.join(ROOT, "work", "eval_vocals"); os.makedirs(os.path.join(OUT, "ymt3"), exist_ok=True)
LANG = {"English": "en", "French": "fr", "Spanish": "es", "Tagalog": "tl", "Catalan/Valencian": "ca", "Mandarin": "zh"}
VERSION = 2          # bump when pitch gating or phrase cutting changes (cache key)


def norm_words(s):
    s = unicodedata.normalize("NFKC", s.lower())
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


def ref_notes(tid, a):
    x = np.loadtxt(os.path.join(D, "Annotations", "Notes", f"vocadito_{tid}_notes{a}.csv"), delimiter=",", ndmin=2)
    return np.c_[x[:, 0], x[:, 0] + x[:, 2]], x[:, 1]


def note_f(ref, notes):
    """notes: [(onset, duration, midi float)]"""
    if not len(notes):
        return 0.0
    n = np.array(notes, dtype=float)
    return mir_eval.transcription.precision_recall_f1_overlap(ref[0], ref[1], np.c_[n[:, 0], n[:, 0] + n[:, 1]],
                                                              440 * 2 ** ((n[:, 2] - 69) / 12), offset_ratio=None)[2]


def main():
    meta = {}
    for line in open(os.path.join(D, "vocadito_metadata.csv"), encoding="utf-8").read().splitlines()[1:]:
        tid, singer, pitch, lang = line.split(",", 3)
        meta[int(tid)] = lang.strip()
    todo = [x for tid in sorted(meta) if not os.path.exists(os.path.join(OUT, "ymt3", f"{tid}.json"))
            for x in (os.path.join(D, "Audio", f"vocadito_{tid}.wav"), os.path.join(OUT, "ymt3", f"{tid}.json"))]
    if todo:
        subprocess.run([sys.executable, "-u", "-m", "musicears.ymt3_transcribe", *todo], check=True)
    rows = []
    for tid in sorted(meta):
        wav = os.path.join(D, "Audio", f"vocadito_{tid}.wav")
        y = sr = None
        cache = os.path.join(OUT, f"{tid}_v{VERSION}.json")
        if not os.path.exists(cache):
            y, sr = sf.read(wav, dtype="float32", always_2d=True); y = y.mean(axis=1)
            t, f0, per = voc.pitch(y, sr)
            clips = voc.phrases(t, f0)        # solo recordings: no mix to compare with, so no voiced_clips()
            json.dump({"t": t.tolist(), "f0": np.nan_to_num(f0).tolist(), "notes": voc.describe(t, f0)["notes"],
                       "clips": clips, "whole": voc.lyrics(y, sr), "phrases": voc.lyrics(y, sr, clips=clips)},
                      open(cache, "w"), default=float)
        r = json.load(open(cache, encoding="utf-8"))
        t, f0 = np.array(r["t"]), np.array(r["f0"])
        # pitch
        ref = np.loadtxt(os.path.join(D, "Annotations", "F0", f"vocadito_{tid}_f0.csv"), delimiter=",")
        m = mir_eval.melody.evaluate(ref[:, 0], ref[:, 1], t, f0)
        rv = np.interp(t, ref[:, 0], (ref[:, 1] > 0).astype(float)) > 0.5
        wide = np.convolve(rv, np.ones(11), "same") > 0
        fa50 = ((f0 > 0) & ~wide).sum() / max((~wide).sum(), 1)
        # notes
        a1, a2 = ref_notes(tid, "A1"), ref_notes(tid, "A2")
        ym = [(n["onset"], n["offset"], n["pitch"]) for n in json.load(open(os.path.join(OUT, "ymt3", f"{tid}.json")))["notes"]
              if not n["is_drum"]]
        nf = {"contour": note_f(a1, r["notes"]), "ymt3": note_f(a1, [(a, b - a, p) for a, b, p in ym]),
              "ymt3+contour": note_f(a1, voc.notes_from(ym, t, f0)),
              "ymt3+contour, supported only": note_f(a1, voc.notes_from(ym, t, f0, keep_unsupported=False)),
              "A2": note_f(a1, [(a, b - a, 69 + 12 * np.log2(h / 440)) for (a, b), h in zip(*a2)])}
        # lyrics
        lang = meta[tid]
        ref_txt = open(os.path.join(D, "Annotations", "Lyrics", f"vocadito_{tid}_lyrics.txt"), encoding="utf-8").read()
        if lang == "Mandarin":
            # the file holds pinyin, a line of dashes, then the characters: score characters (CER) on the latter
            units = lambda s: re.findall("[" + chr(0x4E00) + "-" + chr(0x9FFF) + "]", s)   # CJK unified ideographs
            a = units(re.split(r"\n-{3,}\s*\n", ref_txt, maxsplit=1)[1])
            assert a, f"clip {tid}: no characters found in the reference"
        else:
            units = norm_words
            a = units(ref_txt)
        ly = {}
        modes = (("whole", r["whole"]), ("phrases", r["phrases"]))
        for name, L in modes:
            for filt in (False, True):
                segs = [s for s in L["segments"] if not filt or not voc.repetitive(s)]
                b = units(" ".join(s["text"] for s in segs))
                ly[name + ("+filter" if filt else "")] = (edit_distance(a, b), len(a))
            ly[name + "_lang"] = L["language"] == LANG.get(lang)
        if lang == "Mandarin":
            for name, L in modes:
                print(f"  Mandarin clip {tid} {name}: CER {ly[name][0] / ly[name][1]:.3f}  "
                      f"{' '.join(s['text'] for s in L['segments'])}")
        rows.append({"id": tid, "lang": lang, "rpa": m["Raw Pitch Accuracy"], "rca": m["Raw Chroma Accuracy"],
                     "vr": m["Voicing Recall"], "vfa": m["Voicing False Alarm"], "vfa50": fa50,
                     "oa": m["Overall Accuracy"], "note_f": nf, "lyrics": ly,
                     "tuning": voc.tuning_cents(voc.notes_from(ym, t, f0))})
    med = lambda k: np.median([x[k] for x in rows])
    print(f"vocadito, {len(rows)} clips (medians): raw pitch accuracy {med('rpa'):.3f}, chroma {med('rca'):.3f}, "
          f"voicing recall {med('vr'):.3f}, voicing false alarm {med('vfa'):.3f} ({med('vfa50'):.3f} with the "
          f"reference voicing widened by 50 ms), overall {med('oa'):.3f}")
    for k in rows[0]["note_f"]:
        print(f"  note F vs annotator A1, {k:28s} median {np.median([x['note_f'][k] for x in rows]):.3f}")
    print("  lyrics, pooled WER (edits / reference words) per language; language id correct")
    variants = ["whole", "whole+filter", "phrases", "phrases+filter"]
    print(f"    {'language':18s} {'n':>3s} " + " ".join(f"{v:>14s}" for v in variants) + "   lang id whole/phrases")
    groups = sorted({x["lang"] for x in rows if x["lang"] != "Mandarin"})
    for lg in groups + ["all scored", "all but la-la", "Mandarin"]:
        if lg == "Mandarin":
            print("    (Mandarin below: character error rate, not pooled with the word error rates above)")
            rs = [x for x in rows if x["lang"] == "Mandarin"]
        else:
            rs = [x for x in rows if x["lang"] != "Mandarin" and (lg in ("all scored", "all but la-la") or x["lang"] == lg)
                  and not (lg == "all but la-la" and x["lang"] == "none")]
        w = [sum(x["lyrics"][v][0] for x in rs) / sum(x["lyrics"][v][1] for x in rs) for v in variants]
        print(f"    {lg:18s} {len(rs):3d} " + " ".join(f"{e:14.3f}" for e in w)
              + f"   {sum(x['lyrics']['whole_lang'] for x in rs)}/{sum(x['lyrics']['phrases_lang'] for x in rs)}")
    json.dump(rows, open(os.path.join(OUT, "results.json"), "w"), default=float)


if __name__ == "__main__":
    main()
