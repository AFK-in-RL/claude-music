"""Instrument presence on real classical recordings: MusicNet (330 recordings, about 34 hours; note-level
instrument labels aligned to the audio). Neither AST nor the instrument probe was trained on MusicNet, so all
recordings are out-of-sample for them (YourMT3 was trained on MusicNet and is not evaluated here).
10 s windows, hop 5 s, as in the report. Truth per window and instrument: present when its notes sound for at
least 1 s in total inside the window, absent when none of its notes do, otherwise not scored. Instruments map
to the 20 OpenMIC classes by General MIDI program as in eval_instruments_babyslakh (viola, horn, oboe, bassoon
and harpsichord make the window "don't care" for the classes they could be mistaken for).
Prints average precision per class with enough positives and negatives, and for classes that never occur in
this music (voice, guitar, drums, ...) the share of windows scoring above the presence threshold (false alarms).
Run with the models environment:  python -u eval/eval_instruments_musicnet.py [--limit N]
Resumable (per-recording cache in work/eval_musicnet); stops between recordings when work/eval_musicnet.STOP exists.
"""
import argparse, csv, glob, os, sys
import numpy as np, soundfile as sf
from musicears.paths import ROOT
from musicears import instrument_probe as ip
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_instruments_babyslakh import gm_class

D = os.path.join(ROOT, "ext", "data", "musicnet", "musicnet")
OUT = os.path.join(ROOT, "work", "eval_musicnet"); os.makedirs(OUT, exist_ok=True)
STOP = os.path.join(ROOT, "work", "eval_musicnet.STOP")
WIN, HOP = 10.0, 5.0


def labels(path, sr):
    """{0-based GM program: [(start_s, end_s)]}"""
    out = {}
    for r in csv.DictReader(open(path)):
        out.setdefault(int(r["instrument"]) - 1, []).append((int(r["start_time"]) / sr, int(r["end_time"]) / sr))
    return out


def ap(y, s):
    o = np.argsort(-s); y = y[o]
    return float((np.cumsum(y) / np.arange(1, len(y) + 1) * y).sum() / max(y.sum(), 1))


def main():
    a_ = argparse.ArgumentParser()
    a_.add_argument("--limit", type=int, default=0, help="first N recordings only (smoke test)")
    a = a_.parse_args()
    wavs = sorted(glob.glob(os.path.join(D, "*_data", "*.wav")))
    if a.limit:
        wavs = wavs[:a.limit]
    probe = dict(np.load(ip.probe_path(False)))
    T = {c: [] for c in ip.CLASSES}
    S = {k: {c: [] for c in ip.CLASSES} for k in ("map", "probe-all", "mean")}
    R = {c: [] for c in ip.CLASSES}           # score / threshold of the report's scorer, for false-alarm rates
    progs = {}
    for n, wav in enumerate(wavs):
        if os.path.exists(STOP):
            print(f"stop file found, stopping before recording {n}"); break
        rid = os.path.splitext(os.path.basename(wav))[0]
        info = sf.info(wav)
        lab = labels(wav.replace("_data", "_labels").replace(".wav", ".csv"), info.samplerate)
        for p in lab:
            progs[p] = progs.get(p, 0) + 1
        cache = os.path.join(OUT, rid + ".npz")
        if not os.path.exists(cache):
            from musicears.ast_tags import embed
            y, sr = sf.read(wav, dtype="float32", always_2d=True)
            y16 = ip._to16k(y.mean(axis=1), sr)
            starts = list(range(0, max(len(y16) - int(WIN * 16000), 0) + 1, int(HOP * 16000)))
            e, g, names = embed([y16[s:s + int(WIN * 16000)] for s in starts])
            np.savez(cache + ".tmp.npz", starts=np.array(starts), emb=e, logits=g, names=np.array(names))
            os.replace(cache + ".tmp.npz", cache)
            print(f"  [{n + 1}/{len(wavs)}] {rid}: {len(starts)} windows", flush=True)
        z = np.load(cache)
        names = list(z["names"])
        m = ip.map_scores(z["logits"], names); pr = ip.apply_probe(probe, z["emb"])
        sc = {"map": m, "probe-all": pr, "mean": (m + pr) / 2}
        ratio = sc["mean"] / probe["thr_mean"]
        for i, s in enumerate(z["starts"]):
            t0, t1 = s / 16000, s / 16000 + WIN
            dur, dc = {}, set()
            for p, notes in lab.items():
                cls, amb = gm_class(p)
                # total sounding time of this program inside the window (overlapping notes merged)
                iv = sorted((max(a0, t0), min(a1, t1)) for a0, a1 in notes if a1 > t0 and a0 < t1)
                tot, cur = 0.0, None
                for a0, a1 in iv:
                    if cur is None or a0 > cur[1]:
                        if cur:
                            tot += cur[1] - cur[0]
                        cur = [a0, a1]
                    else:
                        cur[1] = max(cur[1], a1)
                if cur:
                    tot += cur[1] - cur[0]
                if tot > 0:
                    dc |= amb
                    if cls:
                        dur[cls] = max(dur.get(cls, 0.0), tot)
            for j, c in enumerate(ip.CLASSES):
                d = dur.get(c, 0.0)
                if (0 < d < 1.0) or (c in dc and d == 0):
                    continue
                T[c].append(d >= 1.0)
                R[c].append(ratio[i, j])
                for k in S:
                    S[k][c].append(sc[k][i, j])
    print(f"{len(wavs)} recordings; instruments by number of recordings (0-based GM program): {dict(sorted(progs.items()))}")
    print(f"{'instrument':18s} {'pos/windows':>13s} " + " ".join(f"{k:>10s}" for k in S) + "   (average precision)")
    res = {k: [] for k in S}
    for c in ip.CLASSES:
        y = np.array(T[c])
        if y.sum() >= 10 and (~y).sum() >= 10:
            aps = {k: ap(y, np.array(S[k][c])) for k in S}
            for k in S:
                res[k].append(aps[k])
            rr = np.array(R[c])
            print(f"{c:18s} {int(y.sum()):6d}/{len(y):<6d} " + " ".join(f"{aps[k]:10.3f}" for k in S)
                  + f"   (chance {y.mean():.2f}); share of windows at >=1x / 2x / 3x the threshold: when present "
                    + "/".join(f"{np.mean(rr[y] >= x):.2f}" for x in (1, 2, 3)) + ", when absent "
                    + "/".join(f"{np.mean(rr[~y] >= x):.2f}" for x in (1, 2, 3)))
    print("mean AP over scored classes: " + ", ".join(f"{k} {np.mean(v):.3f}" for k, v in res.items()))
    never = [c for c in ip.CLASSES if len(T[c]) and not np.any(T[c])]
    print("classes never present in these recordings, share of windows above threshold (false alarms): "
          + ", ".join(f"{c} {np.mean(np.array(R[c]) >= 1):.3f}" for c in never))


if __name__ == "__main__":
    main()
