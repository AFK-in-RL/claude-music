"""Scorer self-test on a practice song: an oracle sheet must score 1.0; a corrupted sheet must lose exactly where corrupted."""
import json, os, subprocess, sys
from musicears import gm
from musicears.paths import ROOT

os.chdir(ROOT)  # reads songs/, writes answers/ under the repository root
SCORER = os.path.join(ROOT, "eval", "score_exam.py")

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
K = json.load(open("songs/practice/p0.json"))
os.makedirs("answers", exist_ok=True)
oracle = {
    "condition": "oracle", "bpm": K["bpm"], "meter": K["meter"], "key": f"{K['tonic']} {K['mode']}",
    "chords": [[K["bar_starts_s"][i], c] for i, c in enumerate(K["chords"])],
    "sections": [{"start_s": S["start_s"], "end_s": S["end_s"], "label": S["label"], "melody": gm.name(S["melody"]),
                  "instruments": [gm.name(S["comp"]), gm.name(S["bass"])] + (["Drums"] if S["drums"] else [])} for S in K["sections"]],
    "melody_window": [[t, f"{NAMES[p % 12]}{p // 12 - 1}"] for t, d, p in K["melody_notes"] if 20 <= t < 30],
}
bad = json.loads(json.dumps(oracle)); bad["condition"] = "corrupted"
bad["bpm"] *= 2                                   # tempo wrong
bad["chords"] = bad["chords"][::2]                # every other bar's chord missing -> held over from previous bar
bad["sections"][1]["melody"] = "Flute"            # B-section melody instrument wrong
bad["sections"][2]["label"] = "C"                 # form wrong
bad["melody_window"] = [[t, n[:-1] + str(int(n[-1]) + 1)] for t, n in bad["melody_window"]]  # all notes an octave up
json.dump(oracle, open("answers/p0.json", "w"))
out = subprocess.run([sys.executable, "-u", SCORER, "p0"], capture_output=True, text=True)
print(out.stdout[-1200:], out.stderr[-2000:])
json.dump(bad, open("answers/p0.json", "w"))
out = subprocess.run([sys.executable, "-u", SCORER, "p0"], capture_output=True, text=True)
print(out.stdout[-1200:], out.stderr[-2000:])
os.remove("answers/p0.json")
