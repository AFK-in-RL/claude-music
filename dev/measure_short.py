"""For each VPO entry of compose.library with a staccato counterpart (same file name with 'staccato' for
'sustain'): how long the staccato sample sounds (note held 1.5 s; time until the 10 ms RMS envelope falls 30 dB
below its peak), median over 3 keys in the middle of the range. Notes no longer than this can use the staccato
patch without being cut short. Prints the 'short' options for library.py.
Run with the core environment:  python -u dev/measure_short.py
"""
import os, tempfile
import numpy as np, mido
from musicears.paths import SOUNDS, WORK
from musicears.compose.instruments import REGISTRY
from musicears.compose.library import BEST
from musicears.compose import sfz
from musicears.compose.render import SR


def length_s(path, key):
    d = os.path.join(WORK, "sfz_tmp"); os.makedirs(d, exist_ok=True)
    fd, m = tempfile.mkstemp(suffix=".mid", dir=d); os.close(fd)
    sfz._midi([(0.0, mido.Message("note_on", note=key, velocity=100)), (1.5, mido.Message("note_off", note=key))], 3.0, m)
    y = sfz._render(path, m, 3 * SR).mean(axis=1)
    os.remove(m); os.remove(m[:-4] + ".wav")
    n = int(0.01 * SR); e = np.sqrt(np.convolve(y ** 2, np.ones(n) / n, "same"))
    ip = int(np.argmax(e))
    return (ip + int(np.argmax(e[ip:] < e.max() * 10 ** (-30 / 20)))) / SR


for name, e in BEST.items():
    if e[0] != "sfz" or "sustain" not in e[1] or "VPO" not in repr(e) and "Virtual-Playing" not in e[1]:
        continue
    st = e[1].replace("sustain", "staccato")
    if not os.path.exists(os.path.join(SOUNDS, st)):
        continue
    inst = REGISTRY[name]
    mid = (inst.lo + min(inst.hi, (e[2] if len(e) > 2 else {}).get("hi", 127))) // 2
    L = np.median([length_s(os.path.join(SOUNDS, st), k) for k in (mid - 5, mid, mid + 5)])
    print(f'    "{name}": "short": ("{st}", {L:.2f}),')
