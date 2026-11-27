"""Break JamendoLyrics word errors (cached whole-stem results of eval_lyrics_jamendo.py) into deletions (sung words
missing from the output), insertions (output words nobody sang) and substitutions, per language, and list the
worst songs with the reference and output length. Answers why English is worse than German.
Run with the models environment:  python -u eval/analyse_lyrics_errors.py
"""
import csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lyrics_jamendo import D, OUT, VERSION, norm_words


def ops(a, b):
    """Levenshtein alignment counts (substitutions, deletions, insertions) turning reference a into output b."""
    n, m = len(a), len(b)
    d = np.zeros((n + 1, m + 1), int); d[:, 0] = np.arange(n + 1); d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    i, j, s, de, ins = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            s += a[i - 1] != b[j - 1]; i -= 1; j -= 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            de += 1; i -= 1
        else:
            ins += 1; j -= 1
    return s, de, ins


def main():
    rows = list(csv.DictReader(open(os.path.join(D, "JamendoLyrics.csv"), encoding="utf-8")))
    per = []
    for r in rows:
        name = os.path.splitext(r["Filepath"])[0]
        res = json.load(open(os.path.join(OUT, name, f"lyrics_v{VERSION}.json"), encoding="utf-8"))
        ref = norm_words(open(os.path.join(D, "lyrics", name + ".txt"), encoding="utf-8").read())
        hyp = norm_words(" ".join(x["text"] for x in res["whole"]["segments"]))
        s, de, ins = ops(ref, hyp)
        per.append({"song": name, "lang": r["Language"], "n": len(ref), "out": len(hyp), "sub": s, "del": de, "ins": ins,
                    "flags": "".join(f for f, k in (("P", "Polyphonic"), ("O", "LyricOverlap"), ("N", "NonLexical")) if r[k] == "true")})
    print("pooled per language: substitutions / deletions / insertions as a share of reference words")
    for lg in sorted({p["lang"] for p in per}):
        ps = [p for p in per if p["lang"] == lg]; n = sum(p["n"] for p in ps)
        print(f"  {lg:8s} WER {sum(p['sub'] + p['del'] + p['ins'] for p in ps) / n:.3f} = sub {sum(p['sub'] for p in ps) / n:.3f}"
              f" + del {sum(p['del'] for p in ps) / n:.3f} + ins {sum(p['ins'] for p in ps) / n:.3f}; "
              f"songs with WER > 0.5: {sum((p['sub'] + p['del'] + p['ins']) / p['n'] > 0.5 for p in ps)}/{len(ps)}")
    print("worst 12 songs (flags: P polyphonic vocals, O overlapping lyrics, N non-lexical singing):")
    for p in sorted(per, key=lambda p: -(p["sub"] + p["del"] + p["ins"]) / p["n"])[:12]:
        w = (p["sub"] + p["del"] + p["ins"]) / p["n"]
        print(f"  {w:.2f} {p['lang']:8s} ref {p['n']:4d} words, output {p['out']:4d} | sub {p['sub']:3d} del {p['del']:3d} "
              f"ins {p['ins']:3d} {p['flags']:3s} {p['song'][:48]}")
    for f, lab in (("P", "polyphonic"), ("O", "overlapping lyrics"), ("N", "non-lexical")):
        ps = [p for p in per if f in p["flags"]]; qs = [p for p in per if f not in p["flags"]]
        if ps:
            print(f"  {lab}: {len(ps)} songs WER {sum(p['sub'] + p['del'] + p['ins'] for p in ps) / sum(p['n'] for p in ps):.3f}"
                  f" vs others {sum(p['sub'] + p['del'] + p['ins'] for p in qs) / sum(p['n'] for p in qs):.3f}")


if __name__ == "__main__":
    main()
