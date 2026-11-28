"""Render held notes on the VPO orchestral kit's roll, swell and bass drum keys and print the RMS
envelope (dB per 0.5 s): which are steady while held and when the crescendo rolls peak (compose/library.py,
orchestra kit). Run with the core environment:  python -u dev/probe_rolls.py
"""
import os, tempfile
import numpy as np, mido
from musicears.paths import SOUNDS, WORK
from musicears.compose import sfz
from musicears.compose.render import SR
KIT = os.path.join(SOUNDS, "vpo/Virtual-Playing-Orchestra3/Percussion/bassdrum-snare-cymbals.sfz")
for key, name in ((52, "snare roll SSO"), (57, "snare roll VSCO"), (60, "cymbal roll a"), (62, "cymbal roll b"),
                  (65, "sus swell short"), (67, "sus swell median"), (69, "sus swell long"), (38, "bass drum VSCO"), (36, "bass drum SSO")):
    for vel in (70, 120):
        d = os.path.join(WORK, "sfz_tmp"); os.makedirs(d, exist_ok=True)
        fd, m = tempfile.mkstemp(suffix=".mid", dir=d); os.close(fd)
        sfz._midi([(0.0, mido.Message("note_on", note=key, velocity=vel)), (6.0, mido.Message("note_off", note=key))], 8.0, m)
        y = sfz._render(KIT, m, 8 * SR).mean(axis=1)
        os.remove(m); os.remove(m[:-4] + ".wav")
        h = SR // 2
        env = [20 * np.log10(np.sqrt(np.mean(y[i:i + h] ** 2)) + 1e-9) for i in range(0, 8 * SR, h)]
        print(f"{name:17s} v{vel:3d} " + " ".join(f"{e:5.0f}" for e in env))
