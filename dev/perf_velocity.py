"""For every performance (PERF) patch that the 'perf' sound set uses: the attack time (ms from note start to -6 dB
of the note's peak, CC1 100, a key in the middle of the instrument's range) at velocities 30-127, and the lowest
velocity whose attack is within max(FAST_MS, SLACK x the attack at velocity 127): the patch then speaks about as
fast as it can (bowed string sections and choir never get below 130-220 ms, so an absolute target would push
them all to 127). Notes below it speak late; library.PERF_FAST_VEL holds the result (velocities below it are
raised to it, those above are left alone, so the written dynamics keep their effect).
Run with the core environment:  python -u dev/perf_velocity.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_perf import render, note, attack_ms
from musicears.compose.library import BEST, source
from musicears.compose.instruments import REGISTRY

FAST_MS = 100
SLACK = 1.3
VELS = (30, 40, 50, 56, 60, 64, 68, 72, 80, 90, 100, 110, 127)


def main():
    seen = {}
    for name in BEST:
        src = source(name, "perf")
        if not src or src.get("expression") != "cc1" or src["path"] in seen:
            continue
        inst = REGISTRY[name]
        key = (max(inst.lo, src["lo"]) + min(inst.hi, src["hi"])) // 2
        att = {v: attack_ms(render(src["path"], note(key, v, 1.0, cc1=100), 2.0)) for v in VELS}
        fast = next(v for v in VELS if att[v] <= max(FAST_MS, SLACK * att[127]))
        seen[src["path"]] = fast
        print(f"{name:18s} {os.path.basename(src['path']):32s} fast from vel {fast:3d}   " +
              " ".join(f"{v}:{att[v]:.0f}" for v in VELS))
    print("PERF_FAST_VEL = {")
    for p, v in seen.items():
        print(f'    "{os.path.basename(p)}": {v},')
    print("}")


if __name__ == "__main__":
    main()
