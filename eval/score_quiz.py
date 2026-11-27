"""Score the by-eye transcriptions (quiz/my_q*.txt) against the hidden key (quiz/answers.json)."""
import json, os
from musicears.paths import ROOT

os.chdir(ROOT)  # reads quiz/ under the repository root

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
TOL = 0.10  # onset tolerance in seconds (an eighth note at 100 BPM is 0.30 s)
STYLE = {"q0": "A mel spectrogram, whole clip", "q1": "B semitone lanes, whole clip", "q2": "C semitone lanes, 4 zoomed windows"}


def name2midi(s):
    return NAMES.index(s[:-1]) + 12 * (int(s[-1]) + 1)


def midi2name(m):
    return f"{NAMES[m % 12]}{m // 12 - 1}"


def read_mine(path):
    out = []
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#"):  # '#' also appears in note names, so only whole-line comments
            t, n = line.split()
            out.append((float(t), name2midi(n)))
    return out


def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


key = json.load(open("quiz/answers.json"))
for q, ans in key.items():
    spb = 60.0 / ans["bpm"]
    truth = [(ans["lead_s"] + n["beat"] * spb, n["midi"]) for n in ans["notes"]]
    mine = read_mine(f"quiz/my_{q}.txt")
    # greedy onset matching, closest pairs first
    pairs = sorted((abs(tt - tm), i, j) for i, (tt, _) in enumerate(truth) for j, (tm, _) in enumerate(mine) if abs(tt - tm) <= TOL)
    used_t, used_m, match = set(), set(), {}
    for _, i, j in pairs:
        if i not in used_t and j not in used_m:
            used_t.add(i); used_m.add(j); match[i] = j
    exact = sum(truth[i][1] == mine[j][1] for i, j in match.items())
    octave = sum(truth[i][1] != mine[j][1] and (truth[i][1] - mine[j][1]) % 12 == 0 for i, j in match.items())
    semi = sum(abs(truth[i][1] - mine[j][1]) == 1 for i, j in match.items())
    on_f1 = f1(len(match) / len(mine), len(match) / len(truth))
    note_f1 = f1(exact / len(mine), exact / len(truth))
    print(f"\n{q} [{STYLE[q]}]  true key {NAMES[ans['tonic']]} {ans['mode']}, {len(truth)} notes; I wrote {len(mine)}")
    print(f"  onsets found: {len(match)}/{len(truth)}  (onset F1 {on_f1:.2f})")
    print(f"  of matched onsets: exact pitch {exact}/{len(match)}, octave errors {octave}, off by one semitone {semi}")
    print(f"  NOTE F1 (onset within {TOL*1000:.0f} ms AND exact pitch): {note_f1:.2f}")
    rows = []
    for i, (tt, mt) in enumerate(truth):
        if i in match:
            tm, mm = mine[match[i]]
            if mm != mt:
                rows.append(f"    {tt:5.2f}s true {midi2name(mt):4s} mine {midi2name(mm):4s} ({mm - mt:+d})")
        else:
            rows.append(f"    {tt:5.2f}s true {midi2name(mt):4s} MISSED")
    for j, (tm, mm) in enumerate(mine):
        if j not in used_m:
            rows.append(f"    {tm:5.2f}s            mine {midi2name(mm):4s} EXTRA (no true onset within {TOL}s)")
    print("  errors:" if rows else "  errors: none")
    print("\n".join(rows))
