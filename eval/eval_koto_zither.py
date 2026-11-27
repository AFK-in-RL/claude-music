"""Can AudioSet's "Zither" label stand in for koto (a long zither)? On the clips from gen_japanese_clips.py: Zither
probability of the 12 koto clips against the 39 others (rank AUC, and where each clip ranks); on the OpenMIC
test split (no koto; cached AST logits): how often Zither exceeds the threshold that keeps 11 of 12 koto clips.
Run with the models environment:  python -u eval/eval_koto_zither.py
"""
import json, os
import numpy as np, soundfile as sf
from musicears.paths import ROOT
from musicears import instrument_probe as ip
from musicears.ast_tags import embed

D = os.path.join(ROOT, "work", "eval_japanese")


def main():
    labels = json.load(open(os.path.join(D, "labels.json")))
    names = sorted(labels)
    clips = []
    for n in names:
        y, sr = sf.read(os.path.join(D, "clips", n + ".wav"), dtype="float32")
        clips.append(ip._to16k(y if y.ndim == 1 else y.mean(axis=1), sr))
    _, G, lab = embed(clips)
    zi = lab.index("Zither")
    z = 1 / (1 + np.exp(-G[:, zi]))
    koto = np.array([labels[n]["label"] == "koto" for n in names])
    pos, neg = z[koto], z[~koto]
    auc = float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))
    print(f"Zither probability: koto clips median {np.median(pos):.3f} (min {pos.min():.3f}), other clips median "
          f"{np.median(neg):.3f} (max {neg.max():.3f}); rank AUC koto vs others {auc:.3f}")
    for n in np.array(names)[np.argsort(-z)][:16]:
        print(f"   {z[names.index(n)]:.3f}  {labels[n]['label']:15s} {labels[n]['source']}")
    thr = float(np.sort(pos)[1])               # keeps 11 of 12 koto clips
    keys = ip.split_keys("test")
    E, Gt, labt = ip.openmic_features(keys, "test")
    zt = 1 / (1 + np.exp(-Gt[:, labt.index("Zither")]))
    print(f"threshold {thr:.3f} (11/12 koto clips above): other test clips above {np.mean(neg >= thr):.0%}; "
          f"OpenMIC test clips above {np.mean(zt >= thr):.1%} of {len(zt)}")
    for t in (0.02, 0.05, 0.08, 0.12, 0.2):
        print(f"  Zither >= {t:.2f}: koto clips {int((pos >= t).sum())}/{len(pos)}, other test clips "
              f"{int((neg >= t).sum())}/{len(neg)}, OpenMIC test {np.mean(zt >= t):.1%}")


if __name__ == "__main__":
    main()
