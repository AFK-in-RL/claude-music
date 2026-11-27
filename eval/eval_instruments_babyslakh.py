"""Instrument presence out of the training domain: BabySlakh (20 synthetic multi-track songs rendered with
sampled instruments; not used to train AST or the probes, which saw AudioSet and OpenMIC). 10 s windows, hop 5 s,
as in the report. Truth per window from the stems: a stem is present when its level is within 20 dB of the sum of
all stems and above -60 dBFS. Stems map to the 20 OpenMIC classes by General MIDI program; a program that could
fairly be called one of several classes (viola, string sections, brass sections, oboe for clarinet, ...) makes
the window "don't care" for those classes instead of a negative. Classes with fewer than 10 positive windows are
not scored (cymbals are never scored: whether a kit plays cymbals in a window is not in the metadata).
Note: YourMT3 was trained on Slakh (these 20 songs are in its training split), so it is not evaluated here.
Run with the models environment:  python -u eval/eval_instruments_babyslakh.py
"""
import glob, os
import numpy as np, soundfile as sf, yaml
from musicears.paths import ROOT
from musicears import instrument_probe as ip

D = os.path.join(ROOT, "ext", "data", "babyslakh", "babyslakh_16k")
OUT = os.path.join(ROOT, "work", "eval_babyslakh"); os.makedirs(OUT, exist_ok=True)


def gm_class(prog):
    """(class or None, set of don't-care classes) for a 0-based General MIDI program."""
    P = {**{p: "piano" for p in range(0, 6)}, **{p: "mallet_percussion" for p in (9, 11, 12, 13)},
         **{p: "organ" for p in range(16, 21)}, 21: "accordion", 23: "accordion",
         **{p: "guitar" for p in range(24, 32)}, **{p: "bass" for p in range(32, 40)}, 43: "bass",
         40: "violin", 110: "violin", 42: "cello", 56: "trumpet", 59: "trumpet", 57: "trombone",
         **{p: "saxophone" for p in range(64, 68)}, 71: "clarinet", 72: "flute", 73: "flute",
         **{p: "synthesizer" for p in range(80, 96)}, 105: "banjo"}
    A = {6: {"piano"}, 7: {"piano"}, 8: {"mallet_percussion"}, 10: {"mallet_percussion"}, 14: {"mallet_percussion"},
         15: {"mallet_percussion"}, 108: {"mallet_percussion"}, 22: {"accordion"}, 41: {"violin", "cello"},
         44: {"violin", "cello"}, 45: {"violin", "cello", "bass"}, **{p: {"violin", "cello"} for p in range(48, 52)},
         **{p: {"voice"} for p in range(52, 55)}, 58: {"trombone"}, **{p: {"trumpet", "trombone"} for p in (60, 61)},
         62: {"synthesizer", "trumpet", "trombone"}, 63: {"synthesizer", "trumpet", "trombone"},
         **{p: {"clarinet"} for p in (68, 69, 70)}, **{p: {"flute"} for p in (74, 75, 76, 77, 78, 79)},
         **{p: {"synthesizer"} for p in range(96, 104)}, 104: {"guitar"}, 106: {"banjo"},
         **{p: {"drums"} for p in range(112, 120)}}
    return P.get(prog), A.get(prog, set())


def db(x):
    return 10 * np.log10(np.mean(np.asarray(x, np.float64) ** 2) + 1e-12)


def main():
    win, hop = 10.0, 5.0
    probes = {"all": dict(np.load(ip.probe_path(False))), "open": dict(np.load(ip.probe_path(True)))}
    T = {c: [] for c in ip.CLASSES}
    S = {k: {c: [] for c in ip.CLASSES} for k in ("map", "probe-all", "mean", "probe-open")}
    for tdir in sorted(glob.glob(os.path.join(D, "Track*"))):
        meta = yaml.safe_load(open(os.path.join(tdir, "metadata.yaml")))
        stems = {}
        for sid, st in meta["stems"].items():
            p = os.path.join(tdir, "stems", f"{sid}.wav")
            if os.path.exists(p):
                y, sr = sf.read(p, dtype="float32", always_2d=True)
                stems[sid] = (y.mean(axis=1), "drums" if st["is_drum"] else gm_class(st["program_num"])[0],
                              set() if st["is_drum"] else gm_class(st["program_num"])[1] | ({"cymbals"}))
        total = sum(v[0] for v in stems.values())
        cache = os.path.join(OUT, os.path.basename(tdir) + ".npz")
        if not os.path.exists(cache):
            from musicears.ast_tags import embed
            y16 = ip._to16k(total, sr)
            starts = list(range(0, max(len(y16) - int(win * 16000), 0) + 1, int(hop * 16000)))
            e, g, names = embed([y16[s:s + int(win * 16000)] for s in starts])
            np.savez(cache, starts=np.array(starts), emb=e, logits=g, names=np.array(names))
        z = np.load(cache)
        names = list(z["names"])
        sc = {"map": ip.map_scores(z["logits"], names), "probe-all": ip.apply_probe(probes["all"], z["emb"]),
              "probe-open": ip.apply_probe(probes["open"], z["emb"])}
        sc["mean"] = (sc["map"] + sc["probe-all"]) / 2      # the report's scorer (instrument_probe.score)
        for i, s in enumerate(z["starts"]):
            a, b = int(s / 16000 * sr), int((s / 16000 + win) * sr)
            ref = db(total[a:b])
            pos, dc = set(), {"cymbals"}
            for y, cls, amb in stems.values():
                lv = db(y[a:b])
                if lv > ref - 20 and lv > -60:
                    if cls:
                        pos.add(cls)
                    dc |= amb
            for j, c in enumerate(ip.CLASSES):
                if c in dc and c not in pos:
                    continue
                T[c].append(c in pos)
                for k in S:
                    S[k][c].append(sc[k][i, j])
    def ap(y, s):
        o = np.argsort(-np.array(s)); y = np.array(y)[o]
        return float((np.cumsum(y) / np.arange(1, len(y) + 1) * y).sum() / max(y.sum(), 1))
    print(f"{'instrument':18s} {'pos/windows':>12s} " + " ".join(f"{k:>11s}" for k in S) + "   (average precision)")
    res = {k: [] for k in S}
    for c in ip.CLASSES:
        y = np.array(T[c])
        if y.sum() < 10 or (~y).sum() < 10:
            continue
        aps = {k: ap(y, S[k][c]) for k in S}
        for k in S:
            res[k].append(aps[k])
        print(f"{c:18s} {int(y.sum()):5d}/{len(y):<6d} " + " ".join(f"{aps[k]:11.3f}" for k in S)
              + f"   (chance {y.mean():.2f})")
    print("mean AP over scored classes: " + ", ".join(f"{k} {np.mean(v):.3f}" for k, v in res.items()))


if __name__ == "__main__":
    main()
