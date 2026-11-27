"""Third pitch opinion for a sampled SF2 / SFZ library entry: render each key alone and take torchcrepe's median
pitch over the note (models environment; tinysoundfont is imported from the core environment's site-packages is
not needed: SF2 entries are rendered here with the core env beforehand, see --wav).
Usage (models environment):  python -u dev/check_pitch_crepe.py <wav with one note per second> <first key> <last key>
"""
import sys
import numpy as np, soundfile as sf
from musicears import vocals as voc

wav, k0, k1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
y, sr = sf.read(wav, dtype="float32", always_2d=True); y = y.mean(axis=1)
t, f0, per = voc.pitch(y, sr)
out = []
for i, k in enumerate(range(k0, k1 + 1)):
    m = (t >= i + 0.05) & (t < i + 0.55) & np.isfinite(f0)
    if m.sum() < 5:
        out.append((k, None)); continue
    out.append((k, round(float(69 + 12 * np.log2(np.median(f0[m]) / 440) - k), 1)))
print("key: sounding minus key (semitones), torchcrepe:", out)
