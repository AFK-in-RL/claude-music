"""Realism of single parts, without the mix: each part's own rendered stem (stems/<part>.wav of the builds made by
eval_sound_sets.py) is scored with INSTRUMENTS (10 s windows, hop 5 s; windows where the stem is within 20 dB of
its own average level), General MIDI build against sampled build of the same score. In a mix the scores move by
about +-0.3x with the other parts alone (an unchanged General MIDI synth lead went 1.4x -> 1.1x), so stems are
the cleaner comparison. Also prints the top INSTRUMENTS class of each stem, to show what a part is mistaken for.
Run with the models environment:  python -u eval/eval_sound_sets_stems.py
"""
import glob, json, os, runpy
import numpy as np, soundfile as sf
from musicears.paths import ROOT
from musicears import instrument_probe as ip
from musicears.compose.verify import HEARD_AS

OUT = os.path.join(ROOT, "work", "selftest")


def stem_scores(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True); y = y.mean(axis=1)
    c, classes, s, thr, how, _ = ip.presence(y, sr)
    db = lambda x: 10 * np.log10(np.mean(np.asarray(x, np.float64) ** 2) + 1e-12)
    act = np.array([db(y[int((t - 5) * sr):int((t + 5) * sr)]) > db(y) - 20 for t in c])
    return (s / thr)[act] if act.any() else (s / thr)


def main():
    pieces = [os.path.join(ROOT, "examples", "night_ferry.py")] + sorted(glob.glob(os.path.join(ROOT, "eval", "pieces", "*.py")))
    rows = []
    for piece in pieces:
        name = os.path.splitext(os.path.basename(piece))[0]
        sc = runpy.run_path(piece)["score"]()
        for part, p in sc.parts.items():
            cls = HEARD_AS.get(p.instrument.name)
            if cls is None:
                continue
            res = {}
            for sk in ("gm", "best"):
                st = os.path.join(OUT, f"{name}_{sk}", "stems", f"{part}.wav")
                if not os.path.exists(st):
                    break
                R = stem_scores(st)
                j = ip.CLASSES.index(cls)
                med = np.median(R, axis=0)
                top = ip.CLASSES[int(np.argmax(med))]
                res[sk] = (float(np.median(R[:, j])), float(np.mean(R[:, j] >= 1.0)), top, float(med.max()))
            if len(res) == 2:
                src = open(os.path.join(OUT, f"{name}_best", "mix.txt"), encoding="utf-8").read()
                lib = next((l.split("| ")[1].strip() for l in src.splitlines() if l.strip().startswith(part + " ")), "?")
                rows.append((name, part, p.instrument.name, cls, res, lib))
                g, b = res["gm"], res["best"]
                print(f"{name:18s} {part:10s} as {cls:12s} GM {g[0]:4.1f}x ({g[1]:4.0%}, top {g[2]} {g[3]:.1f}x)  ->  "
                      f"sampled {b[0]:4.1f}x ({b[1]:4.0%}, top {b[2]} {b[3]:.1f}x)   [{lib[:60]}]", flush=True)
    same = [r for r in rows if r[5].startswith("GeneralUser")]
    diff = [r for r in rows if not r[5].startswith("GeneralUser")]
    for lab, rs in (("parts whose sound changed", diff), ("parts on the SoundFont in both builds (control)", same)):
        if rs:
            print(f"{lab}: {len(rs)}; median score GM {np.median([r[4]['gm'][0] for r in rs]):.2f}x -> sampled "
                  f"{np.median([r[4]['best'][0] for r in rs]):.2f}x; higher in {sum(r[4]['best'][0] > r[4]['gm'][0] for r in rs)}, "
                  f"lower in {sum(r[4]['best'][0] < r[4]['gm'][0] for r in rs)}")


if __name__ == "__main__":
    main()
