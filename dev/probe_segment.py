"""AST tags and YourMT3+ notes for one time segment of an analysed file.  usage: probe_segment.py <wav> <name> <t0> <t1>"""
import json, os, sys
import numpy as np, soundfile as sf
from musicears.ast_tags import tags
from musicears.paths import ROOT

wav, name, t0, t1 = os.path.abspath(sys.argv[1]), sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
os.chdir(ROOT)  # reads and writes work/<name>/ under the repository root
x, sr = sf.read(wav, dtype="float32", always_2d=True)
seg = f"work/{name}/seg_{t0:.1f}_{t1:.1f}.wav"
sf.write(seg, x[int(t0 * sr):int(t1 * sr)], sr)
c, labels, P = tags(seg, win_s=min(3.0, t1 - t0), hop_s=0.5)
m = P.mean(axis=0); top = np.argsort(m)[::-1][:10]
print(f"AST on {t0}-{t1}s: " + ", ".join(f"{labels[i]} {m[i]:.3f}" for i in top))
ref = ["Steel guitar, slide guitar", "Violin, fiddle", "Trombone", "Guitar", "Singing", "Saxophone", "Clarinet", "Ukulele"]
print("  selected labels: " + ", ".join(f"{l} {m[labels.index(l)]:.3f}" for l in ref if l in labels))
N = json.load(open(f"work/{name}/ymt3.json"))["notes"]
names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
for n in N:
    if t0 <= n["onset"] < t1 and not n["is_drum"]:
        print(f"  {n['onset']:7.2f}s {n['class']:15s} {names[n['pitch'] % 12]}{n['pitch'] // 12 - 1} dur {n['offset'] - n['onset']:.2f}")
