"""Calibrate CC1 for the 'perf' sound set: for every performance patch, the level of a held note (velocity 100,
mid-range key, amp_veltrack 100 as the sound set loads it) at CC1 0, 16, ..., 127, in dB relative to the sustain
patch it replaces at the same velocity. compose/sfz.py turns a written dynamic (CC11 value c, which the gain
path plays at 40 log10(c/127) dB) into the CC1 that gives that level, so a piece keeps the loudness shape it had
with the sustain patches and gains the attack and the brass timbre change. Prints library.PERF_CC1_LEVELS.
Run with the core environment:  python -u dev/perf_cc1_map.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from probe_perf import note
from musicears.paths import WORK
from musicears.compose import sfz
from musicears.compose.library import BEST, source
from musicears.compose.instruments import REGISTRY
from musicears.compose.render import SR
import tempfile

CC = (0, 16, 32, 48, 64, 80, 96, 112, 127)


def level(path, msgs, rewrite=None):
    d = os.path.join(WORK, "sfz_tmp"); os.makedirs(d, exist_ok=True)
    fd, m = tempfile.mkstemp(suffix=".mid", dir=d); os.close(fd)
    try:
        sfz._midi(msgs, 2.4, m)
        y = sfz._render(path, m, int(2.4 * SR), rewrite).mean(axis=1)
    finally:
        for p in (m, m[:-4] + ".wav"):
            if os.path.exists(p):
                os.remove(p)
    seg = y[int(0.5 * SR):int(1.5 * SR)]
    return 20 * np.log10(np.sqrt(np.mean(seg.astype(np.float64) ** 2)) + 1e-12)


def main():
    out = {}
    for name in BEST:
        src = source(name, "perf")
        if not src or src.get("expression") != "cc1" or os.path.basename(src["path"]) in out:
            continue
        inst = REGISTRY[name]
        key = (max(inst.lo, src["lo"]) + min(inst.hi, src["hi"])) // 2
        ref = level(source(name, "best")["path"], note(key, 100, 1.6))
        lv = [round(float(level(src["path"], note(key, 100, 1.6, cc1=c), src.get("rewrite")) - ref), 1) for c in CC]
        out[os.path.basename(src["path"])] = lv
        print(f"{name:18s} {os.path.basename(src['path']):32s} " + " ".join(f"{c}:{l:+.1f}" for c, l in zip(CC, lv)))
    print(f"PERF_CC1_POINTS = {CC}")
    print("PERF_CC1_LEVELS = {")
    for k, v in out.items():
        print(f'    "{k}": {v},')
    print("}")


if __name__ == "__main__":
    main()
