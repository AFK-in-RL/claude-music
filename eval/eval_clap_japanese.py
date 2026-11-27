"""Open-vocabulary instrument naming on the clips from gen_japanese_clips.py: for each clip, the rank CLAP gives
the correct label among the 51 labels of musicears.clap.INSTRUMENTS (which include shamisen, koto, shakuhachi,
shinobue, taiko), next to AST's top AudioSet labels (AudioSet has no Japanese instrument labels).
Small, partly synthetic test: read it as indicative.
Run with the models environment:  python -u eval/eval_clap_japanese.py
"""
import json, os
import numpy as np, soundfile as sf
from musicears.paths import ROOT
from musicears import clap
from musicears.ast_tags import tags

D = os.path.join(ROOT, "work", "eval_japanese")


def main():
    labels = json.load(open(os.path.join(D, "labels.json")))
    groups = {}
    for name, info in sorted(labels.items()):
        wav = os.path.join(D, "clips", name + ".wav")
        y, sr = sf.read(wav, dtype="float32")
        _, labs, P = clap.rank(y, sr, win_s=10.0, hop_s=10.0)
        p = P.mean(axis=0)
        order = list(np.argsort(p)[::-1])
        rank = order.index(labs.index(info["label"])) + 1
        _, al, AP = tags(wav, win_s=10.0, hop_s=10.0)
        a = AP.mean(axis=0)
        ast_top = ", ".join(f"{al[i]} {a[i]:.2f}" for i in np.argsort(a)[::-1][:3])
        key = (info["label"], info["source"])
        groups.setdefault(key, []).append(rank)
        print(f"{name:28s} truth {info['label']:15s} CLAP rank {rank:2d} (top: {labs[order[0]]} {p[order[0]]:.2f}, "
              f"{labs[order[1]]} {p[order[1]]:.2f}) | AST: {ast_top}", flush=True)
    print("\nper instrument and source: CLAP rank of the correct label among 51 (1 = named correctly)")
    for (lab, src), r in sorted(groups.items()):
        print(f"  {lab:15s} {src:32s} ranks {r}  top-1 {sum(x == 1 for x in r)}/{len(r)}, top-3 {sum(x <= 3 for x in r)}/{len(r)}")
    allr = [x for r in groups.values() for x in r]
    jp = [x for (lab, _), r in groups.items() if lab in ("shamisen", "koto", "shakuhachi", "taiko drums") for x in r]
    print(f"all clips: top-1 {sum(x == 1 for x in allr)}/{len(allr)}, top-3 {sum(x <= 3 for x in allr)}/{len(allr)}; "
          f"Japanese instruments: top-1 {sum(x == 1 for x in jp)}/{len(jp)}, top-3 {sum(x <= 3 for x in jp)}/{len(jp)}")


if __name__ == "__main__":
    main()
