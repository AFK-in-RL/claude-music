"""Instrument tags and transcribed notes for one passage of an analysed recording.

  python -u -m musicears.segment <audio> <listen dir> <t0> <t1>

<listen dir> is the --out folder of musicears.listen for the same audio (its ymt3.json is reused). AST runs on
3-second windows (0.5 s hop) inside [t0, t1]; the slice is saved in the listen dir as seg_<t0>_<t1>.wav.
"""
import json, os, sys
import numpy as np, soundfile as sf
from musicears.ast_tags import tags

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
WATCH = ["Violin, fiddle", "Cello", "Trumpet", "Trombone", "Saxophone", "Clarinet", "Flute", "Guitar",
         "Steel guitar, slide guitar", "Piano", "Singing", "Male singing", "Female singing", "Choir"]


def main():
    audio, ldir, t0, t1 = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
    x, sr = sf.read(audio, dtype="float32", always_2d=True)
    seg = os.path.join(ldir, f"seg_{t0:.1f}_{t1:.1f}.wav")
    os.makedirs(ldir, exist_ok=True)
    sf.write(seg, x[int(t0 * sr):int(t1 * sr)], sr)
    c, labels, P = tags(seg, win_s=min(3.0, t1 - t0), hop_s=0.5)
    m = P.mean(axis=0); top = np.argsort(m)[::-1][:10]
    print(f"AST {t0}-{t1}s top: " + ", ".join(f"{labels[i]} {m[i]:.3f}" for i in top))
    print("  watched labels: " + ", ".join(f"{l} {m[labels.index(l)]:.3f}" for l in WATCH if l in labels))
    yp = os.path.join(ldir, "ymt3.json")
    if os.path.exists(yp):
        for n in json.load(open(yp))["notes"]:
            if t0 <= n["onset"] < t1 and not n["is_drum"]:
                print(f"  {n['onset']:7.2f}s {n['class']:15s} {NAMES[n['pitch'] % 12]}{n['pitch'] // 12 - 1} "
                      f"dur {n['offset'] - n['onset']:.2f}")


if __name__ == "__main__":
    main()
