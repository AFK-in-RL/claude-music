"""Development probe: AST instrument tags per practice-song section vs the key."""
import json, os, sys
import numpy as np
from musicears.ast_tags import tags
from musicears.paths import ROOT

os.chdir(ROOT)  # reads songs/ under the repository root

for song in sys.argv[1:]:
    K = json.load(open(f"songs/practice/{song}.json"))
    c, labels, P = tags(f"songs/practice/{song}.wav")
    for S in K["sections"]:
        sel = (c >= S["start_s"]) & (c < S["end_s"])
        mean = P[sel].mean(axis=0)
        top = np.argsort(mean)[::-1][:10]
        print(f"{song} {S['label']:2s} truth: {S['names']}")
        print("      AST: " + ", ".join(f"{labels[i]} {mean[i]:.2f}" for i in top))
