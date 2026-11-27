"""Score answer sheets (answers/<song>.json) against the keys. Usage: python -u score_exam.py <song> [<song> ...]

Answer sheet fields (times in seconds of the audio file):
  condition      "text" | "image" | "both"   (what the answerer was allowed to look at)
  bpm, meter     beats per minute, beats per bar
  key            e.g. "G major", "F# minor"
  chords         [[start_s, "G:maj"], ...]  qualities maj min 7 maj7 min7 dim, or "N"
  sections       [{"start_s", "end_s", "label", "melody": GM name, "instruments": [GM names or "Drums"]}]
  melody_window  [[onset_s, "G4"], ...]   every melody note with onset in [20, 30) s
"""
import json, os, sys
import numpy as np
from musicears import gm
from musicears.paths import ROOT

os.chdir(ROOT)  # reads songs/ and answers/ under the repository root

PC = {n: i for i, n in enumerate(["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"])}
PC.update({"Db": 1, "Eb": 3, "Gb": 6, "Ab": 8, "Bb": 10, "Cb": 11, "Fb": 4, "E#": 5, "B#": 0})
WIN = (20.0, 30.0)
TOL = 0.10


def prog(n):
    if n == "Drums":
        return gm.DRUMS
    if n not in gm.NAMES:
        raise SystemExit(f"unknown instrument name in answer sheet: {n!r} (use exact GM names)")
    return gm.NAMES.index(n)


def chord_majmin(lab):
    if lab == "N":
        return None
    root, q = lab.split(":")
    q = {"maj": "maj", "7": "maj", "maj7": "maj", "min": "min", "min7": "min", "dim": "dim"}[q]
    return PC[root], q


def note_midi(s):
    return PC[s[:-1]] + 12 * (int(s[-1]) + 1)


def key_score(mine, tonic, mode):
    mt, mm = mine.split()
    mt, t = PC[mt], PC[tonic]
    if mm == mode:
        if mt == t: return 1.0
        if (mt - t) % 12 in (5, 7): return 0.5
    else:
        rel = (t + 9) % 12 if mode == "major" else (t + 3) % 12
        if mt == rel: return 0.3
        if mt == t: return 0.2
    return 0.0


def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def set_f1(a, b):
    if not a and not b: return 1.0
    i = len(a & b)
    return f1(i / len(a) if a else 0, i / len(b) if b else 0)


def score(song):
    kpath = f"songs/practice/{song}.json" if song.startswith("p") else f"songs/exam_key/{song}.json"
    K = json.load(open(kpath)); A = json.load(open(f"answers/{song}.json"))
    r = {"condition": A["condition"]}
    r["tempo"] = float(abs(A["bpm"] / K["bpm"] - 1) <= 0.04)
    r["meter"] = float(A["meter"] == K["meter"])
    r["key"] = key_score(A["key"], K["tonic"], K["mode"])
    bars = np.array(K["bar_starts_s"])
    ts = np.arange(bars[0], bars[-1], 0.05)
    tch = [chord_majmin(K["chords"][min(int(np.searchsorted(bars, t, "right")) - 1, 23)]) for t in ts]
    starts = np.array([c[0] for c in A["chords"]])
    mch = [chord_majmin(A["chords"][int(np.searchsorted(starts, t, "right")) - 1][1]) if t >= starts[0] else None for t in ts]
    r["chord_majmin"] = float(np.mean([a == b for a, b in zip(tch, mch)]))
    r["chord_root"] = float(np.mean([a is not None and b is not None and a[0] == b[0] for a, b in zip(tch, mch)]))
    mel_ex, mel_fam, inst_ex, inst_fam, labels = [], [], [], [], []
    for S in K["sections"]:
        truth_set = {S["melody"], S["comp"], S["bass"]} | ({gm.DRUMS} if S["drums"] else set())
        for t in np.arange(S["start_s"] + 0.125, S["end_s"], 0.25):
            sec = next((s for s in A["sections"] if s["start_s"] <= t < s["end_s"]), None)
            if sec is None:
                mel_ex.append(0); mel_fam.append(0); inst_ex.append(0); inst_fam.append(0); continue
            mp = prog(sec["melody"]); mine_set = {prog(n) for n in sec["instruments"]} | {mp}
            mel_ex.append(mp == S["melody"]); mel_fam.append(gm.family(mp) == gm.family(S["melody"]))
            inst_ex.append(set_f1(mine_set, truth_set))
            inst_fam.append(set_f1({gm.family(p) for p in mine_set}, {gm.family(p) for p in truth_set}))
        mid = (S["start_s"] + S["end_s"]) / 2
        sec = next((s for s in A["sections"] if s["start_s"] <= mid < s["end_s"]), None)
        labels.append(sec["label"].replace("'", "").strip() if sec else None)
    r["melody_instr"] = float(np.mean(mel_ex)); r["melody_family"] = float(np.mean(mel_fam))
    r["instr_set_f1"] = float(np.mean(inst_ex)); r["family_set_f1"] = float(np.mean(inst_fam))
    r["form"] = float(None not in labels and labels[0] == labels[2] and labels[1] != labels[0])
    truth = [(t, p) for t, d, p in K["melody_notes"] if WIN[0] <= t < WIN[1]]
    mine = [(t, note_midi(n)) for t, n in A["melody_window"]]
    for kind in ("exact", "octave_ok"):
        pairs = sorted((abs(a[0] - b[0]), i, j) for i, a in enumerate(truth) for j, b in enumerate(mine)
                       if abs(a[0] - b[0]) <= TOL and (a[1] == b[1] if kind == "exact" else (a[1] - b[1]) % 12 == 0))
        ut, um = set(), set()
        for _, i, j in pairs:
            if i not in ut and j not in um: ut.add(i); um.add(j)
        r[f"melody_notes_{kind}"] = f1(len(ut) / max(len(mine), 1), len(ut) / max(len(truth), 1))
    return r, K


def main():
    rows = []
    for song in sys.argv[1:]:
        r, K = score(song)
        rows.append(r)
        print(f"\n{song} [{r['condition']}]  truth: {K['bpm']:.0f} BPM {K['meter']}/4, {K['tonic']} {K['mode']}")
        for S in K["sections"]:
            print(f"   {S['label']:2s} {S['start_s']:6.2f}-{S['end_s']:6.2f}s  {S['names']}")
        print("   " + "  ".join(f"{k}={v:.2f}" for k, v in r.items() if k != "condition"))
    by = {}
    for r in rows:
        by.setdefault(r["condition"], []).append(r)
    print("\nmean by condition:")
    keys = [k for k in rows[0] if k != "condition"]
    print("   " + " ".join(f"{k[:13]:>13s}" for k in ["condition (n)"] + keys))
    for c, rs in by.items():
        print("   " + f"{c + f' ({len(rs)})':>13s}" + " ".join(f"{np.mean([x[k] for x in rs]):13.2f}" for k in keys))


if __name__ == "__main__":
    main()
