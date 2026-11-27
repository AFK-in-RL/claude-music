"""Zero-shot CLAP (musicears.clap) on the OpenMIC-2018 test split, the same 20 instruments and metric as
eval_instruments_openmic.py (average precision per class on the labelled pairs, positive = relevance >= 0.5).
Score of a class = cosine between the clip's audio embedding and the text "the sound of <name>" (clap.TEMPLATE,
fixed before this test); a second template is printed for reference only, not used to choose.
Run with the models environment:  python -u eval/eval_clap_openmic.py
"""
import os
import numpy as np, soundfile as sf
from musicears.paths import ROOT
from musicears import clap, instrument_probe as ip
from musicears.vocals import _resample

OUT = os.path.join(ROOT, "work", "eval_clap"); os.makedirs(OUT, exist_ok=True)
NAMES = {"mallet_percussion": "mallet percussion", "voice": "singing voice"}     # natural phrases for the text side


def ap(y, s):
    o = np.argsort(-s); y = y[o]
    return float((np.cumsum(y) / np.arange(1, len(y) + 1) * y).sum() / max(y.sum(), 1))


def main():
    keys = ip.split_keys("test")
    cache = os.path.join(OUT, "openmic_test_audio.npz")
    if os.path.exists(cache):
        z = np.load(cache); assert list(z["keys"]) == keys; A = z["emb"]
    else:
        A = []
        for i in range(0, len(keys), 64):
            clips = []
            for k in keys[i:i + 64]:
                x, sr = sf.read(os.path.join(ip.OPENMIC, "audio", k[:3], k + ".ogg"), dtype="float32", always_2d=True)
                clips.append(_resample(x.mean(axis=1), sr, 48000))
            A.append(clap.embed_audio(clips))
            print(f"  CLAP audio {min(i + 64, len(keys))}/{len(keys)}", flush=True)
        A = np.concatenate(A)
        np.savez(cache + ".tmp.npz", keys=np.array(keys), emb=A); os.replace(cache + ".tmp.npz", cache)
    Y, M = ip.openmic_labels(keys)
    E, G, names = ip.openmic_features(keys, "test")
    labels = [NAMES.get(c, c) for c in ip.CLASSES]
    res = {}
    for tname, tmpl in (("clap", clap.TEMPLATE), ("clap, 'This is a sound of {}.' (reference only)", "This is a sound of {}.")):
        S = A @ clap.embed_text(labels, tmpl).T
        res[tname] = [ap(Y[M[:, j], j], S[M[:, j], j]) for j in range(20)]
    res["map (AudioSet labels)"] = [ap(Y[M[:, j], j], ip.map_scores(G, names)[M[:, j], j]) for j in range(20)]
    print(f"{'instrument':18s} " + " ".join(f"{k[:22]:>22s}" for k in res))
    for j, c in enumerate(ip.CLASSES):
        print(f"{c:18s} " + " ".join(f"{v[j]:22.3f}" for v in res.values()))
    print("mean AP: " + ", ".join(f"{k} {np.mean(v):.3f}" for k, v in res.items()))


if __name__ == "__main__":
    main()
