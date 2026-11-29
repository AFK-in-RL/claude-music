"""How far the voice stands over everything else, per section: BS.1770 loudness of the lead (the melody-role
parts, or the named part) against the sum of all other stems, each with its mix gain from mix.txt (dry: the
reverb is not included). For songs: a listener of this project called +0.5 to +1.4 LU in the choruses "a
little quiet"; the default target is +3 LU or more in every sung section (a style profile may set another).

Run with the core environment:  python -u dev/vocal_balance.py <piece.py> [<part name>] [--out DIR]
"""
import os, re, runpy, sys
import numpy as np, soundfile as sf, pyloudnorm as pyln

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from musicears.compose.build import out_dir

TARGET_LU = 3.0


def gains(mix_txt):
    out = {}
    for line in open(mix_txt, encoding="utf-8"):
        m = re.match(r"\s+(\S.*?)\s+role\s+\S+\s+target.*?gain\s+([+-][\d.]+) dB", line)
        if m:
            out[m.group(1).strip()] = float(m.group(2))
    return out


def main():
    a = sys.argv[1:]
    out = a[a.index("--out") + 1] if "--out" in a else None
    a = [x for x in a if x not in ("--out", out)]
    piece = a[0]
    s = runpy.run_path(os.path.abspath(piece))["score"]()
    lead = [a[1]] if len(a) > 1 else [k for k, p in s.parts.items() if p.role == "melody"]
    d = out_dir(piece, out)
    g = gains(os.path.join(d, "mix.txt"))
    stems, sr = {}, None
    for k, db in g.items():
        y, sr = sf.read(os.path.join(d, "stems", k + ".wav"), dtype="float32", always_2d=True)
        stems[k] = y.mean(axis=1) * 10 ** (db / 20)
    n = max(len(v) for v in stems.values())
    pad = lambda y: np.pad(y, (0, n - len(y)))
    voice = sum(pad(v) for k, v in stems.items() if k in lead)
    rest = sum(pad(v) for k, v in stems.items() if k not in lead)
    secs = s.sections + [("end", max(p.end for p in s.parts.values()))]
    meter = pyln.Meter(sr)
    print(f"lead: {', '.join(lead)}; target {TARGET_LU:+.1f} LU or more where it sounds")
    print(f"  {'section':14s} {'lead LUFS':>9s} {'rest LUFS':>9s} {'lead - rest':>11s}")
    low = []
    for (name, b0), (_, b1) in zip(secs, secs[1:]):
        i, j = int(s.sec(b0) * sr), int(s.sec(b1) * sr)
        if j - i < sr:
            continue
        lv, lr = meter.integrated_loudness(voice[i:j]), meter.integrated_loudness(rest[i:j])
        sung = any(b0 - 1e-9 <= n.beat < b1 - 1e-9 for k in lead for n in s.parts[k].notes)
        if not sung or not np.isfinite(lv):      # only a held note or its release from the section before
            print(f"  {name:14s} {'-':>9s} {lr:9.1f} {'(no lead)':>11s}")
            continue
        print(f"  {name:14s} {lv:9.1f} {lr:9.1f} {lv - lr:+11.1f}")
        if lv - lr < TARGET_LU:
            low.append(name)
    print("under target: " + (", ".join(low) if low else "none"))


if __name__ == "__main__":
    main()
