"""Evaluate melody-line repeat detection: synthetic songs (A ~ A' known) and Sugii (4 known melody statements).

For each variant (events=True: score only where the top voice changes; events=False: every slot):
  synthetic: share of section A covered by a reported repeat at the true A->A' offset (+-1 beat), and seconds
             of other reported repeats (offsets that are not A->A'; mostly false, some may be genuine motif echoes)
  Sugii:     which of the 6 statement pairs are found (a reported repeat at the pair's offset +-1 s covering at least
             half of the 12.8 s statement on both sides)
"""
import glob, json, os
import numpy as np
from musicears.listen import melody_line, melody_repeats, merged_melody_repeats
from musicears.paths import ROOT

os.chdir(ROOT)  # reads songs/ and work/ under the repository root
# The Sugii check needs work/tairyo_bushi (the user's own recording, not distributed); it is skipped when absent.


def union_repeats(t, line, events=None):
    """same return shape as melody_repeats, for the merged report variant"""
    r = merged_melody_repeats(t, line)
    return [x[:5] for x in r], np.nan, np.nan, np.nan

STMT, SLEN = [34.8, 60.0, 144.3, 169.7], 12.8


def load(name):
    d = f"work/{name}"
    return json.load(open(f"{d}/ymt3.json"))["notes"], np.array(json.load(open(f"{d}/beats.json"))["beats"])


def cover(segs, a, b):
    """length of [a,b) covered by the union of segs"""
    xs = sorted((max(s, a), min(e, b)) for s, e in segs if e > a and s < b)
    tot, cur = 0.0, a
    for s, e in xs:
        s = max(s, cur)
        if e > s:
            tot += e - s; cur = e
    return tot


songs = [("p0", "songs/practice/p0.json"), ("p1", "songs/practice/p1.json")] + \
        [(os.path.basename(k)[:-5], k) for k in sorted(glob.glob("songs/exam_key/e*.json"))]
for events in (False, True, "union"):
    print(f"\n=== events={events} ===")
    detect = union_repeats if events == "union" else melody_repeats
    covs, others = [], []
    for name, kp in songs:
        if not os.path.exists(f"work/{name}/ymt3.json"):
            continue
        K = json.load(open(kp)); N, B = load(name)
        t, line = melody_line(N, B)
        reps, thr, run, med = detect(t, line, events=events)
        A, A2 = K["sections"][0], K["sections"][2]
        off, spb = A2["start_s"] - A["start_s"], 60 / K["bpm"]
        good = [(a0, a1) for a0, a1, b0, b1, m in reps if abs((b0 - a0) - off) <= spb]
        other = sum(a1 - a0 for a0, a1, b0, b1, m in reps if abs((b0 - a0) - off) > spb)
        c = cover(good, A["start_s"], A["end_s"]) / (A["end_s"] - A["start_s"])
        covs.append(c); others.append(other)
        print(f"  {name}: A~A' covered {c:4.0%}; other repeats {other:5.1f}s  (window thr {thr:.2f}, run > {run:.1f} beats)")
    print(f"  mean A~A' coverage {np.mean(covs):.0%} over {len(covs)} songs; other-repeat seconds per song {np.mean(others):.1f}")
    if not os.path.exists("work/tairyo_bushi/ymt3.json"):
        continue
    N, B = load("tairyo_bushi")
    t, line = melody_line(N, B)
    reps, thr, run, med = detect(t, line, events=events)
    found = []
    for i in range(4):
        for j in range(i + 1, 4):
            off = STMT[j] - STMT[i]
            segs_a = [(a0, a1) for a0, a1, b0, b1, m in reps if abs((b0 - a0) - off) <= 1.0]
            segs_b = [(b0, b1) for a0, a1, b0, b1, m in reps if abs((b0 - a0) - off) <= 1.0]
            ok = cover(segs_a, STMT[i], STMT[i] + SLEN) >= SLEN / 2 and cover(segs_b, STMT[j], STMT[j] + SLEN) >= SLEN / 2
            found.append(f"{STMT[i]}~{STMT[j]}:{'FOUND' if ok else 'miss'}")
    print(f"  Sugii (thr {thr:.2f}, run > {run:.1f} beats, {len(reps)} repeats reported): " + ", ".join(found))
