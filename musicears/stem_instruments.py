"""INSTRUMENTS scores of single-instrument audio files (models environment), used by compose.verify to ask "does
this rendered part sound like its instrument?" without the rest of the mix (in a mix, scores moved by about
+-0.3x with the other parts alone).

  python -u -m musicears.stem_instruments <out.json> <wav> [<wav> ...]

Writes {wav: {"windows": n, "median": {class: score/threshold}, "share": {class: share of windows >= 1x}}} over
each file's active 10 s windows (within 20 dB of the file's own average level).
"""
import json, sys
import numpy as np, soundfile as sf
from musicears import instrument_probe as ip


def score_file(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True); y = y.mean(axis=1)
    c, classes, s, thr, how, _ = ip.presence(y, sr)
    db = lambda x: 10 * np.log10(np.mean(np.asarray(x, np.float64) ** 2) + 1e-12)
    act = np.array([db(y[int(max(0, t - 5) * sr):int((t + 5) * sr)]) > db(y) - 20 for t in c])
    R = (s / thr)[act] if act.any() else s / thr
    return {"windows": int(len(R)), "median": dict(zip(classes, np.median(R, axis=0).round(3).tolist())),
            "share": dict(zip(classes, np.mean(R >= 1.0, axis=0).round(3).tolist()))}


if __name__ == "__main__":
    out, wavs = sys.argv[1], sys.argv[2:]
    res = {w: score_file(w) for w in wavs}
    json.dump(res, open(out + ".tmp", "w"))
    import os
    os.replace(out + ".tmp", out)
