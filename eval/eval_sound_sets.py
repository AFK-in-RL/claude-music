"""Does the sampled 'best' sound set sound more like the intended instruments than the General MIDI SoundFont?
Each piece (examples/night_ferry.py and eval/pieces/*.py) is built with both sound sets and verified by
listening (compose.verify: beats, bar starts, harmony, pitch profile, melody; plus INSTRUMENTS recognition of
each part over the windows it plays). For Japanese parts the CLAP rank of the correct name on the part's own
stem is added. Recognition by the listening models is a proxy for realism, not a judgement of beauty.
Run with the core environment (verify calls the models environment):  python -u eval/eval_sound_sets.py [--only NAME]
"""
import glob, json, os, subprocess, sys
import numpy as np
from musicears.paths import ROOT, models_python
from musicears.compose.build import build
from musicears.compose.verify import verify

OUT = os.path.join(ROOT, "work", "selftest")
SETS = {"gm": "GeneralUser-GS.sf2", "best": "best"}
CLAP_LABEL = {"shamisen": "shamisen", "taiko": "taiko drums", "koto": "koto", "shakuhachi": "shakuhachi"}


def clap_rank(stem_wav, label):
    code = ("import sys, numpy as np, soundfile as sf; from musicears import clap\n"
            "y, sr = sf.read(sys.argv[1], dtype='float32', always_2d=True); y = y.mean(axis=1)\n"
            "_, labs, P = clap.rank(y, sr); p = P.mean(axis=0); o = list(np.argsort(p)[::-1])\n"
            "print(o.index(labs.index(sys.argv[2])) + 1, labs[o[0]])\n")
    r = subprocess.run([models_python(), "-u", "-c", code, stem_wav, label], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-1500:])
    rank, top = r.stdout.strip().splitlines()[-1].split(" ", 1)
    return int(rank), top


def main():
    pieces = [os.path.join(ROOT, "examples", "night_ferry.py")] + sorted(glob.glob(os.path.join(ROOT, "eval", "pieces", "*.py")))
    if "--only" in sys.argv:
        pieces = [p for p in pieces if sys.argv[sys.argv.index("--only") + 1] in os.path.basename(p)]
    rows = {}
    for piece in pieces:
        name = os.path.splitext(os.path.basename(piece))[0]
        for sk, sound in SETS.items():
            out = os.path.join(OUT, f"{name}_{sk}")
            res_p = os.path.join(out, "verify.json")
            if not os.path.exists(res_p):
                build(piece, sound, out=out)
                verify(piece, out)
            r = json.load(open(res_p))
            sc = __import__("runpy").run_path(piece)["score"]()
            r["clap"] = {}
            for part, p in sc.parts.items():
                lab = CLAP_LABEL.get(p.instrument.name)
                if lab and os.path.exists(os.path.join(out, "stems", f"{part}.wav")):
                    r["clap"][part] = clap_rank(os.path.join(out, "stems", f"{part}.wav"), lab)
            rows[(name, sk)] = r
            print(f"{name} [{sk}] checks: " + ", ".join(f"{k} {v:.2f}" for k, v in r["checks"].items())
                  + " | heard (mix): " + "; ".join(f"{k}={v[0]} {v[1]:.0%} ({v[2]:.1f}x)" for k, v in r["instruments"].items())
                  + (" | CLAP rank: " + ", ".join(f"{k} {v[0]} (top {v[1]})" for k, v in r["clap"].items()) if r["clap"] else ""),
                  flush=True)
    print("\nrecognition share per part (share of its windows at >= 1x), General MIDI -> sampled:")
    gm_all, best_all = [], []
    for (name, sk), r in rows.items():
        if sk != "gm" or (name, "best") not in rows:
            continue
        b = rows[(name, "best")]
        for part, v in r["instruments"].items():
            if part in b["instruments"]:
                gm_all.append(v[1]); best_all.append(b["instruments"][part][1])
                print(f"  {name:18s} {part:10s} {v[0]:18s} {v[1]:4.0%} ({v[2]:.1f}x) -> {b['instruments'][part][1]:4.0%} ({b['instruments'][part][2]:.1f}x)")
    if gm_all:
        print(f"mean over parts: General MIDI {np.mean(gm_all):.0%}, sampled {np.mean(best_all):.0%} ({len(gm_all)} parts)")
    json.dump({f"{k[0]}|{k[1]}": v for k, v in rows.items()}, open(os.path.join(OUT, "sound_sets.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
