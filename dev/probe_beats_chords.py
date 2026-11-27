"""Run Beat This! and lv-chordia on practice songs and score them against the keys (development only)."""
import json, os, sys
import numpy as np

from musicears.paths import ROOT, EXT

os.chdir(ROOT)  # reads songs/, writes work/ under the repository root
PC ={n: i for i, n in enumerate(["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"])}
PC.update({"Db": 1, "Eb": 3, "Gb": 6, "Ab": 8, "Bb": 10, "Cb": 11, "Fb": 4})


def majmin(lab):
    if lab in ("N", "X"):
        return None
    root, _, q = lab.partition(":")
    q = q.split("/")[0] or "maj"
    if q.startswith("min") or q == "m" or q.startswith("hdim"):
        q = "min"
    elif q.startswith("dim"):
        q = "dim"
    elif q.startswith(("sus", "aug")):
        q = q[:3]
    else:
        q = "maj"
    return PC[root], q


def fmeasure(est, ref, tol=0.07):
    est, ref = list(est), list(ref)
    used, hit = set(), 0
    for r in ref:
        c = [i for i, e in enumerate(est) if abs(e - r) <= tol and i not in used]
        if c:
            used.add(min(c, key=lambda i: abs(est[i] - r))); hit += 1
    p, rc = hit / max(len(est), 1), hit / max(len(ref), 1)
    return 2 * p * rc / (p + rc) if p + rc else 0.0


def main():
    import torch
    from beat_this.inference import File2Beats
    from lv_chordia.chord_recognition import chord_recognition
    f2b = File2Beats(checkpoint_path=os.path.join(EXT, "beat_this", "final0.ckpt"), device="cuda", dbn=False)
    for song in sys.argv[1:]:
        K = json.load(open(f"songs/practice/{song}.json"))
        wav = f"songs/practice/{song}.wav"
        beats, downs = f2b(wav)
        spb = 60 / K["bpm"]
        true_beats = [K["lead_s"] + k * spb for k in range(24 * K["meter"])]
        true_downs = K["bar_starts_s"][:-1]
        bpb = np.round(np.diff(np.searchsorted(beats, downs)))
        slope = np.polyfit(np.arange(len(beats)), beats, 1)[0]  # least squares over all beats (frame-quantisation free)
        print(f"{song}: truth {K['bpm']:.0f} BPM {K['meter']}/4 | Beat This!: median-IBI {60 / np.median(np.diff(beats)):.1f} BPM, "
              f"fit {60 / slope:.1f} BPM, "
              f"beats per bar {np.median(bpb):.0f} (bars seen with: {dict(zip(*np.unique(bpb, return_counts=True)))}), "
              f"beat F {fmeasure(beats, true_beats):.2f}, downbeat F {fmeasure(downs, true_downs):.2f}")
        ch = chord_recognition(os.path.abspath(wav))
        bars = np.array(K["bar_starts_s"]); ts = np.arange(bars[0], bars[-1], 0.05)
        tru = [majmin(K["chords"][min(int(np.searchsorted(bars, t, "right")) - 1, 23)]) for t in ts]
        est = []
        for t in ts:
            seg = next((c for c in ch if c["start_time"] <= t < c["end_time"]), None)
            est.append(majmin(seg["chord"]) if seg else None)
        acc = np.mean([a == b for a, b in zip(tru, est)])
        root = np.mean([a is not None and b is not None and a[0] == b[0] for a, b in zip(tru, est)])
        print(f"   lv-chordia: {len(ch)} segments, majmin accuracy {acc:.2f}, root accuracy {root:.2f}")
        labs = [c["chord"] for c in ch]
        print("   first segments:", ", ".join(f"{c['start_time']:.1f}:{c['chord']}" for c in ch[:10]))
        print("   truth bars 1-8 :", ", ".join(K["chords"][:8]))
        os.makedirs(f"work/{song}", exist_ok=True)
        json.dump({"beats": [float(b) for b in beats], "downbeats": [float(d) for d in downs]}, open(f"work/{song}/beats.json", "w"))
        json.dump(ch, open(f"work/{song}/chords.json", "w"))


if __name__ == "__main__":
    main()
