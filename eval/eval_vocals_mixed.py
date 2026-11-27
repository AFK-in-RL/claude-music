"""Sung pitch and notes after separation: the 40 vocadito solo clips mixed over instrumental accompaniment
(BabySlakh mixes, no vocals; clip k uses track k mod 20 from its start) at two vocal-to-accompaniment levels fixed
before testing, 0 dB and -6 dB (RMS of the voiced part of the vocal against the accompaniment over the same
span). Then the report's own pipeline: htdemucs_ft vocal stem -> vocals.pitch -> YourMT3 on the vocal stem ->
vocals.notes_from(keep_unsupported=False); scored like eval_vocals.py (raw pitch accuracy against the F0
annotation, note F against annotator A1). Key and tempo of voice and accompaniment do not match: this measures
robustness to accompaniment and separation, not musical fit.
Run with the models environment:  python -u eval/eval_vocals_mixed.py
"""
import glob, json, os, subprocess, sys
import numpy as np, soundfile as sf, mir_eval
from musicears.paths import ROOT
from musicears import separate as sep, vocals as voc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_vocals import D, ref_notes, note_f

ACC = sorted(glob.glob(os.path.join(ROOT, "ext", "data", "babyslakh", "babyslakh_16k", "Track*", "mix.wav")))
OUT = os.path.join(ROOT, "work", "eval_vocals_mixed")
LEVELS = (0, -6)


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2) + 1e-20))


def main():
    rows = []
    for tid in range(1, 41):
        v, sr = sf.read(os.path.join(D, "Audio", f"vocadito_{tid}.wav"), dtype="float32", always_2d=True); v = v.mean(axis=1)
        a, asr = sf.read(ACC[(tid - 1) % len(ACC)], dtype="float32", always_2d=True); a = a.mean(axis=1)
        a = voc._resample(a, asr, sr)
        if len(a) < len(v):
            a = np.tile(a, int(np.ceil(len(v) / len(a))))
        a = a[:len(v)]
        ref = np.loadtxt(os.path.join(D, "Annotations", "F0", f"vocadito_{tid}_f0.csv"), delimiter=",")
        voiced = np.interp(np.arange(len(v)) / sr, ref[:, 0], (ref[:, 1] > 0).astype(float)) > 0.5
        for lvl in LEVELS:
            d = os.path.join(OUT, f"{tid}_{lvl:+d}dB"); os.makedirs(d, exist_ok=True)
            res = os.path.join(d, "result.json")
            if not os.path.exists(res):
                g = rms(v[voiced]) / rms(a[voiced]) / 10 ** (lvl / 20)       # accompaniment gain for the target level
                mix = v + a * g
                mix = mix / (np.abs(mix).max() + 1e-9) * 0.9
                wav = os.path.join(d, "mix.wav"); sf.write(wav, mix, sr, subtype="FLOAT")
                stem = sep.separate(wav, d, "htdemucs_ft", keep=["vocals"])["vocals"]
                y, ssr = sf.read(stem, dtype="float32", always_2d=True); y = y.mean(axis=1)
                t, f0, _ = voc.pitch(y, ssr)
                yj = os.path.join(d, "ymt3_vocals.json")
                if not os.path.exists(yj):
                    subprocess.run([sys.executable, "-u", "-m", "musicears.ymt3_transcribe", stem, yj], check=True,
                                   capture_output=True)
                segs = [(n["onset"], n["offset"], n["pitch"]) for n in json.load(open(yj))["notes"] if not n["is_drum"]]
                notes = voc.notes_from(segs, t, f0, keep_unsupported=False)
                m = mir_eval.melody.evaluate(ref[:, 0], ref[:, 1], t, np.nan_to_num(f0))
                json.dump({"rpa": m["Raw Pitch Accuracy"], "vr": m["Voicing Recall"], "vfa": m["Voicing False Alarm"],
                           "note_f": note_f(ref_notes(tid, "A1"), notes)}, open(res, "w"))
            r = json.load(open(res)); r.update(id=tid, level=lvl); rows.append(r)
        print(f"clip {tid}: " + "  ".join(f"{x['level']:+d} dB rpa {x['rpa']:.2f} note F {x['note_f']:.2f}"
                                          for x in rows if x["id"] == tid), flush=True)
    for lvl in LEVELS:
        rs = [x for x in rows if x["level"] == lvl]
        print(f"vocal {lvl:+d} dB vs accompaniment, {len(rs)} clips (medians): raw pitch accuracy "
              f"{np.median([x['rpa'] for x in rs]):.3f}, voicing recall {np.median([x['vr'] for x in rs]):.3f}, "
              f"false alarm {np.median([x['vfa'] for x in rs]):.3f}, note F {np.median([x['note_f'] for x in rs]):.3f}")
    print("solo (eval_vocals.py): raw pitch accuracy 0.980, note F 0.637")


if __name__ == "__main__":
    main()
