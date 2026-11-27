"""Can the report find a double bass in classical music? The INSTRUMENTS 'bass' class cannot (MusicNet AP 0.03,
chance). Candidates measured here, per 10 s window (hop 5 s) of every MusicNet recording that has a cello or a
double bass (cello is the hard negative: low strings without double bass):
  mix-probe   INSTRUMENTS 'bass' score / threshold on the mix (the report's INSTRUMENTS line)
  stem-level  level of the htdemucs_ft bass stem relative to the mix (dB)
  stem-probe  INSTRUMENTS 'bass' score / threshold on the bass stem alone (the STEMS line's INSTR)
Truth: double bass present when its notes sound >= 1 s in the window, absent when none do (others not scored).
Average precision of each score for presence, and for comparison the share of positive windows (chance).
Run with the models environment:  python -u eval/eval_double_bass.py
Resumable (per-recording cache in work/eval_double_bass); stops between recordings when work/eval_double_bass.STOP exists.
"""
import csv, glob, os, sys
import numpy as np, soundfile as sf
from musicears.paths import ROOT
from musicears import separate as sep, instrument_probe as ip

D = os.path.join(ROOT, "ext", "data", "musicnet", "musicnet")
OUT = os.path.join(ROOT, "work", "eval_double_bass"); os.makedirs(OUT, exist_ok=True)
STOP = os.path.join(ROOT, "work", "eval_double_bass.STOP")
WIN, HOP = 10.0, 5.0
CELLO, BASS = 42, 43            # 0-based General MIDI programs (MusicNet stores 1-based)


def labels(path, sr):
    out = {}
    for r in csv.DictReader(open(path)):
        out.setdefault(int(r["instrument"]) - 1, []).append((int(r["start_time"]) / sr, int(r["end_time"]) / sr))
    return out


def sounding(notes, t0, t1):
    iv = sorted((max(a, t0), min(b, t1)) for a, b in notes if b > t0 and a < t1)
    tot, cur = 0.0, None
    for a, b in iv:
        if cur is None or a > cur[1]:
            tot += (cur[1] - cur[0]) if cur else 0.0; cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    return tot + ((cur[1] - cur[0]) if cur else 0.0)


def ap(y, s):
    o = np.argsort(-s); y = y[o]
    return float((np.cumsum(y) / np.arange(1, len(y) + 1) * y).sum() / max(y.sum(), 1))


def main():
    wavs = sorted(glob.glob(os.path.join(D, "*_data", "*.wav")))
    sel = []
    for w in wavs:
        lab = labels(w.replace("_data", "_labels").replace(".wav", ".csv"), sf.info(w).samplerate)
        if CELLO in lab or BASS in lab:
            sel.append((w, lab))
    print(f"{len(sel)} recordings with cello or double bass ({sum(BASS in l for _, l in sel)} with double bass)", flush=True)
    if "--limit" in sys.argv:                         # smoke test: the first N recordings that have a double bass, and N without
        k = int(sys.argv[sys.argv.index("--limit") + 1])
        sel = [s for s in sel if BASS in s[1]][:k] + [s for s in sel if BASS not in s[1]][:k]
    probe = dict(np.load(ip.probe_path(False)))
    T, S = [], {"mix-probe": [], "stem-level": [], "stem-probe": []}
    for n, (w, lab) in enumerate(sel):
        if os.path.exists(STOP):
            print(f"stop file found before recording {n}"); break
        rid = os.path.splitext(os.path.basename(w))[0]
        cache = os.path.join(OUT, rid + ".npz")
        if not os.path.exists(cache):
            from musicears.ast_tags import embed
            d = os.path.join(OUT, rid)
            stem = sep.separate(w, d, "htdemucs_ft", keep=["bass"])["bass"]
            x, sr = sf.read(w, dtype="float32", always_2d=True); x = x.mean(axis=1)
            b, bsr = sf.read(stem, dtype="float32", always_2d=True); b = b.mean(axis=1)
            if bsr != sr:
                from musicears.vocals import _resample
                b = _resample(b, bsr, sr)
            n_ = min(len(x), len(b)); x, b = x[:n_], b[:n_]
            starts = list(range(0, max(n_ - int(WIN * sr), 0) + 1, int(HOP * sr)))
            lev = np.array([10 * np.log10(np.mean(b[s:s + int(WIN * sr)] ** 2) + 1e-12)
                            - 10 * np.log10(np.mean(x[s:s + int(WIN * sr)] ** 2) + 1e-12) for s in starts])
            em, gm, names = embed([ip._to16k(x[s:s + int(WIN * sr)], sr) for s in starts])
            eb, gb, _ = embed([ip._to16k(b[s:s + int(WIN * sr)], sr) for s in starts])
            np.savez(cache + ".tmp.npz", starts=np.array(starts) / sr, lev=lev, em=em, gm=gm, eb=eb, gb=gb, names=np.array(names))
            os.replace(cache + ".tmp.npz", cache)
            os.remove(stem)                                   # the per-window numbers are all that is kept
        z = np.load(cache); names = list(z["names"]); j = ip.CLASSES.index("bass")
        mixp = ((ip.map_scores(z["gm"], names) + ip.apply_probe(probe, z["em"])) / 2 / probe["thr_mean"])[:, j]
        stemp = ((ip.map_scores(z["gb"], names) + ip.apply_probe(probe, z["eb"])) / 2 / probe["thr_mean"])[:, j]
        for k, t0 in enumerate(z["starts"]):
            d_ = sounding(lab.get(BASS, []), t0, t0 + WIN)
            if 0 < d_ < 1.0:
                continue
            T.append(d_ >= 1.0)
            S["mix-probe"].append(mixp[k]); S["stem-level"].append(z["lev"][k]); S["stem-probe"].append(stemp[k])
        print(f"  [{n + 1}/{len(sel)}] {rid}: {len(z['starts'])} windows", flush=True)
    y = np.array(T)
    print(f"{len(y)} windows, double bass present in {y.mean():.1%} (chance AP)")
    for k, s in S.items():
        s = np.array(s)
        print(f"  {k:10s} AP {ap(y, s):.3f}; median when present {np.median(s[y]):.2f}, when absent {np.median(s[~y]):.2f}")


if __name__ == "__main__":
    main()
