"""Development probe: per-stem activity by section and AST tags on each stem (separation output check).
usage: probe_stems.py <work dir> [<practice key json>]"""
import json, os, sys
import numpy as np, soundfile as sf
from musicears.ast_tags import tags
from musicears.vocals import activity

d = os.path.abspath(sys.argv[1])
key = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else None
sd = os.path.join(d, "stems_htdemucs_6s")
stems = {os.path.splitext(f)[0]: sf.read(os.path.join(sd, f), dtype="float32")[0].mean(axis=1) for f in os.listdir(sd) if f.endswith(".wav")}
sr = 44100
mix = sum(stems.values())
spans = [(s["label"], s["start_s"], s["end_s"]) for s in key["sections"]] if key else [("all", 0, len(mix) / sr)]
if key:
    for s in key["sections"]:
        print(f"truth {s['label']}: {s['names']}")
for name, y in stems.items():
    lv = []
    for lab, a, b in spans:
        seg = y[int(a * sr):int(b * sr)]
        lv.append(f"{lab} {10 * np.log10(np.mean(seg ** 2) / (np.mean(mix[int(a * sr):int(b * sr)] ** 2) + 1e-12) + 1e-12):+6.1f} dB")
    p = os.path.join(sd, f"{name}.wav")
    c, labels, P = tags(p, win_s=3.0, hop_s=1.5)
    top = []
    for lab, a, b in spans:
        sel = (c >= a) & (c < b)
        m = P[sel].mean(axis=0) if sel.any() else P.mean(axis=0)
        top.append(f"{lab}: " + ", ".join(f"{labels[i]} {m[i]:.2f}" for i in np.argsort(m)[::-1][:3]))
    print(f"{name:7s} level vs mix: {'; '.join(lv)}")
    print(f"        AST: {' | '.join(top)}")
v = activity(stems["vocals"], mix, sr)
print(f"vocal activity: {v['share'] * 100:.0f}% of seconds, median vocal-minus-mix {v['vocal_minus_mix_db']:.1f} dB, segments {v['segments'][:6]}")
