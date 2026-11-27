"""Calibrate lead_ms of compose.library entries against the listening model: render a 16-note test melody (quarter
notes at 100 BPM, around the middle of the range, velocity 90) from the library with no lead and from the
General MIDI SoundFont, transcribe both with YourMT3 (models environment), match notes by exact pitch and the
nearest onset within 300 ms, and take the median onset delay of each. lead_ms = library delay - SoundFont delay
(the SoundFont renders are the timing the verify checks were validated on).
Run with the core environment:  python -u dev/calibrate_lead.py [name ...]
"""
import json, os, subprocess, sys
import numpy as np, soundfile as sf
from musicears.paths import WORK, models_python
from musicears.compose import Score
from musicears.compose.instruments import REGISTRY
from musicears.compose.library import BEST, source
from musicears.compose import library
from musicears.compose.render import render_sources

D = os.path.join(WORK, "calibrate_lead"); os.makedirs(D, exist_ok=True)
STEPS = [0, 2, 4, 5, 7, 5, 4, 2, 0, -1, -3, -5, -3, -1, 0, 2]


def melody(name):
    inst, src = REGISTRY[name], source(name)
    mid = (max(inst.lo, src["lo"]) + min(inst.hi, src["hi"])) // 2
    s = Score(f"cal {name}", bpm=100, meter=(4, 4), key="C major", seed=1)
    p = s.part("x", name)
    for i, d in enumerate(STEPS):
        p.add(i + 1, 1, mid + d, vel=90, sound=0.9)       # first note on beat 1, so nothing is cut at time 0
    return s, [(s.sec(i + 1), mid + d) for i, d in enumerate(STEPS)]


def delay(notes, ref):
    est = [(n["onset"], n["pitch"]) for n in notes if not n["is_drum"]]
    dif = []
    for t, p in ref:
        c = [e for e in est if e[1] == p and abs(e[0] - t) < 0.3]
        if c:
            dif.append(min(c, key=lambda e: abs(e[0] - t))[0] - t)
    return (1000 * float(np.median(dif)) if dif else float("nan")), len(dif)


def main():
    names = sys.argv[1:] or [n for n in BEST if not REGISTRY[n].drums and n not in ("timpani", "taiko")]
    saved = {n: dict(BEST[n][2]) if len(BEST[n]) > 2 else None for n in names}
    pairs, refs = [], {}
    for n in names:
        s, ref = melody(n)
        refs[n] = ref
        for sk in ("lib", "gm"):
            if sk == "lib" and saved[n] is not None and "lead_ms" in saved[n]:   # render without compensation
                e = BEST[n]; opts = {k: v for k, v in e[2].items() if k != "lead_ms"}; library.BEST[n] = (e[0], e[1], opts)
            stems, sr, used = render_sources(s, "best" if sk == "lib" else "GeneralUser-GS.sf2")
            if sk == "lib" and saved[n] is not None:
                library.BEST[n] = (BEST[n][0], BEST[n][1], saved[n])
            w = os.path.join(D, f"{n.replace(' ', '_')}_{sk}.wav")
            sf.write(w, stems["x"], sr)
            pairs.append((w, w[:-4] + ".json"))
    lst = os.path.join(D, "list.txt")
    open(lst, "w", encoding="utf-8").write("".join(f"{a}\t{b}\n" for a, b in pairs))
    subprocess.run([models_python(), "-u", "-m", "musicears.ymt3_transcribe", "--list", lst], check=True,
                   capture_output=True)
    out = {}
    for n in names:
        res = {}
        for sk in ("lib", "gm"):
            notes = json.load(open(os.path.join(D, f"{n.replace(' ', '_')}_{sk}.json")))["notes"]
            res[sk] = delay(notes, refs[n])
        lead = res["lib"][0] - res["gm"][0]
        enough = min(res["lib"][1], res["gm"][1]) >= 8           # at least half the notes matched on both sides
        out[n] = round(lead) if enough and np.isfinite(lead) else None
        print(f"{n:18s} transcribed onset delay: library {res['lib'][0]:6.0f} ms ({res['lib'][1]}/16 notes), "
              f"SoundFont {res['gm'][0]:6.0f} ms ({res['gm'][1]}/16)  -> "
              + (f"lead {lead:+5.0f} ms" if out[n] is not None else "not calibrated (too few notes matched)"), flush=True)
    json.dump(out, open(os.path.join(D, "lead_ms.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
