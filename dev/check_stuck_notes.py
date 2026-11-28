"""Stuck voices in sfizz_render with delay_random regions (see compose/sfz.py, prepared).

1. The case found in a piece: bass trombone Bb2 F3 Bb2 F3 (0.285 s notes, 0.5 s apart) at 48-50 s, then one
   note at 100 s. Through the original SFZ the second F3 keeps sounding until the late note; through prepared() it stops.
2. Every library SFZ that uses delay_random: 120 short notes alternating between two keys in the middle of the
   instrument's range, a 20 s rest, one more note. Level in the rest, original vs prepared copy.
Exits non-zero if a prepared copy still sounds in the rest (or the original no longer reproduces case 1, which
would mean the check itself has stopped testing anything).
Run with the core environment:  python -u dev/check_stuck_notes.py
"""
import os, sys, subprocess, tempfile
import numpy as np, mido, soundfile as sf
from musicears.paths import WORK
from musicears.compose import sfz
from musicears.compose.library import BEST, source
from musicears.compose.instruments import REGISTRY
from musicears.compose.render import SR

D = os.path.join(WORK, "sfz_tmp")


def render(sfz_file, notes, total):
    msgs = []
    for t0, t1, k, v in notes:
        msgs += [(t0, mido.Message("note_on", note=k, velocity=v)), (t1, mido.Message("note_off", note=k, velocity=0))]
    os.makedirs(D, exist_ok=True)
    fd, mid = tempfile.mkstemp(suffix=".mid", dir=D); os.close(fd)
    out = mid[:-4] + ".wav"
    try:
        sfz._midi(msgs, total, mid)
        subprocess.run([sfz.sfizz_exe(), "--sfz", sfz_file, "--midi", mid, "--wav", out, "-s", str(SR), "--use-eot"],
                       capture_output=True, timeout=900, check=True)
        return sf.read(out, dtype="float32", always_2d=True)[0].mean(axis=1)
    finally:
        for p in (mid, out):
            if os.path.exists(p):
                os.remove(p)


def level(y, t0, t1):
    seg = y[int(t0 * SR):int(t1 * SR)]
    return 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-12)


def main():
    bad = 0
    tbn = source("bass trombone")["path"]
    case = [(48.006, 48.291, 46, 97), (48.498, 48.783, 53, 90), (49.000, 49.285, 46, 93), (49.498, 49.783, 53, 86),
            (100.0, 100.57, 43, 121)]
    # exact times matter: the same notes shifted 47 s earlier do not hang (the bug depends on where the notes
    # fall in sfizz's processing), so the case is kept at the times it occurred in the piece
    orig, prep = (level(render(p, case, 103.0), 60, 90) for p in (tbn, sfz.prepared(tbn)))
    print(f"case 1, bass trombone: level in the rest {orig:6.1f} dB original, {prep:6.1f} dB prepared")
    if orig < -60:
        print("  the original no longer hangs: case 1 does not reproduce the bug any more"); bad += 1
    if prep > -60:
        print("  STUCK through the prepared copy"); bad += 1
    seen = set()
    for name, e in BEST.items():
        src = source(name)
        if not src or src["kind"] != "sfz" or REGISTRY[name].drums:
            continue
        for path in [src["path"]] + ([src["short"][0]] if src.get("short") else []):
            if path in seen or b"delay_random" not in open(path, "rb").read():
                continue
            seen.add(path)
            inst = REGISTRY[name]
            mid = (max(inst.lo, src["lo"]) + min(inst.hi, src["hi"])) // 2
            notes = [(1.0 + 0.25 * i, 1.0 + 0.25 * i + 0.14, mid + (0 if i % 2 else 7), 70 + (i * 37) % 50) for i in range(120)]
            end = notes[-1][1]
            notes.append((end + 20, end + 20.4, mid, 90))
            lo_o, lo_p = (level(render(p, notes, end + 23), end + 4, end + 19) for p in (path, sfz.prepared(path)))
            flag = "STUCK" if lo_p > -60 else ("original hangs, fixed" if lo_o > -60 else "")
            bad += lo_p > -60
            print(f"{name:18s} {os.path.basename(path):40s} rest: original {lo_o:6.1f} dB, prepared {lo_p:6.1f} dB  {flag}")
    print("problems:", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
