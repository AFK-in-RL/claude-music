"""Compare a YourMT3+ transcription with a practice song's key: per-section classes and melody recall."""
import json, os, sys
from musicears import gm
from musicears.paths import ROOT

os.chdir(ROOT)  # reads songs/ and work/ under the repository root

song = sys.argv[1]
K = json.load(open(f"songs/practice/{song}.json"))
N = json.load(open(f"work/{song}/ymt3.json"))["notes"]
for S in K["sections"]:
    a, b = S["start_s"], S["end_s"]
    cls = {}
    for n in N:
        if a <= n["onset"] < b:
            cls[n["class"]] = cls.get(n["class"], 0) + 1
    truth = [(t, p) for t, d, p in K["melody_notes"] if a <= t < b]
    # which transcribed class captured each true melody note (onset within 50 ms, same pitch)?
    got = {}
    for t, p in truth:
        hit = [n["class"] for n in N if not n["is_drum"] and n["pitch"] == p and abs(n["onset"] - t) <= 0.05]
        got[hit[0] if hit else "MISSED"] = got.get(hit[0] if hit else "MISSED", 0) + 1
    print(f"{S['label']:2s} {a:5.1f}-{b:5.1f}s truth: {S['names']}")
    print(f"     transcribed classes: {cls}")
    print(f"     true melody notes ({len(truth)}) found as: {got}")
