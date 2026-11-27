"""Instrument presence on real recordings: OpenMIC-2018 (20 instruments, 10 s clips from the Free Music Archive,
crowd-sourced labels; official split01: 14,915 training and 5,085 test clips). Predictors:
  map         the AudioSet labels the report prints, mapped by hand to the 20 classes (max sigmoid probability)
  probe-all   per-class logistic regression on AST's pooled embedding (musicears.instrument_probe), trained on
              the whole training split, regularisation chosen by cross-validation on the training split
  probe-open  the same, trained only on training clips licensed CC BY, CC0 or public domain
  ymt3        presence of a YourMT3 transcription class, mapped to the 20 classes (only classes it can name)
Metrics on the labelled (clip, instrument) pairs of the test split, positive = relevance >= 0.5 (the dataset's
convention): average precision per class (ranking, threshold-free) and F1 at the threshold that maximises F1 on
the training split (no test labels are used to set it).
Run with the models environment:  python -u eval/eval_instruments_openmic.py [--ymt3]
"""
import argparse, json, os, subprocess, sys
import numpy as np
from musicears.paths import ROOT
from musicears import instrument_probe as ip

OUT = os.path.join(ROOT, "work", "eval_openmic"); os.makedirs(OUT, exist_ok=True)
YMT3_MAP = {"piano": ["Acoustic Piano", "Electric Piano"], "organ": ["Organ"], "guitar": ["Guitar (clean)", "Guitar (distortion)"],
            "bass": ["Bass"], "synthesizer": ["Synth Lead", "Synth Pad"], "voice": ["Singing Voice"], "drums": ["Drums"],
            "mallet_percussion": ["Chromatic Percussion"], "violin": ["Strings"], "cello": ["Strings"],
            "trumpet": ["Brass"], "trombone": ["Brass"], "saxophone": ["Reed"], "clarinet": ["Reed"], "flute": ["Pipe"]}


def ap(y, s):
    o = np.argsort(-s); y = y[o]
    prec = np.cumsum(y) / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def f1(y, p):
    tp = (y & p).sum(); return float(2 * tp / max(y.sum() + p.sum(), 1))


def best_threshold(y, s):
    cand = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
    return float(cand[int(np.argmax([f1(y, s >= c) for c in cand]))])


def main():
    a_ = argparse.ArgumentParser()
    a_.add_argument("--ymt3", action="store_true", help="also transcribe the test clips with YourMT3 (about an hour)")
    a = a_.parse_args()
    tr, te = ip.split_keys("train"), ip.split_keys("test")
    Etr, Gtr, names = ip.openmic_features(tr, "train")
    Ete, Gte, _ = ip.openmic_features(te, "test")
    Ytr, Mtr = ip.openmic_labels(tr); Yte, Mte = ip.openmic_labels(te)
    lic = ip.licences()
    open_tr = np.array([ip.open_licence(lic.get(k)) for k in tr])
    print(f"train {len(tr)} clips ({open_tr.sum()} with open licences), test {len(te)} clips")
    missing = [l for v in ip.AST_MAP.values() for l in v if l not in names]
    assert not missing, f"AudioSet labels not found: {missing}"
    preds = {"map": (ip.map_scores(Gtr, names), ip.map_scores(Gte, names))}
    thr = [round(ip.best_threshold(Ytr[Mtr[:, j], j], preds["map"][0][Mtr[:, j], j]), 4) for j in range(20)]
    assert thr == ip.MAP_THRESHOLDS, f"instrument_probe.MAP_THRESHOLDS are stale; recomputed: {thr}"
    for pname, sel in (("probe-all", np.ones(len(tr), bool)), ("probe-open", open_tr)):
        probe = ip.train_probe(Etr[sel], Ytr[sel], Mtr[sel])
        for j, c in enumerate(ip.CLASSES):
            print(f"  {pname} {c}: {int(Mtr[sel, j].sum())} labelled training clips, "
                  f"{int((Ytr[sel, j] & Mtr[sel, j]).sum())} positive, C={probe['C'][j]:.0e}")
        preds[pname] = (ip.apply_probe(probe, Etr), ip.apply_probe(probe, Ete))
        if pname == "probe-all":         # the report's scorer when a probe is installed
            preds["mean(map,probe-all)"] = ((preds["map"][0] + preds[pname][0]) / 2, (preds["map"][1] + preds[pname][1]) / 2)
    if a.ymt3:
        ydir = os.path.join(OUT, "ymt3")
        todo = [k for k in te if not os.path.exists(os.path.join(ydir, k + ".json"))]
        if todo:
            lst = os.path.join(OUT, "ymt3_list.txt")
            with open(lst, "w", encoding="utf-8") as f:
                for k in todo:
                    f.write(os.path.join(ip.OPENMIC, "audio", k[:3], k + ".ogg") + "\t" + os.path.join(ydir, k + ".json") + "\n")
            subprocess.run([sys.executable, "-u", "-m", "musicears.ymt3_transcribe", "--list", lst], check=True)
        Pte = np.zeros((len(te), 20))
        for i, k in enumerate(te):
            cl = {n["class"] for n in json.load(open(os.path.join(ydir, k + ".json")))["notes"]}
            for j, c in enumerate(ip.CLASSES):
                Pte[i, j] = float(any(x in cl for x in YMT3_MAP.get(c, [])))
        preds["ymt3"] = (None, Pte)
    rows = {}
    print(f"\n{'instrument':18s} {'test pos/labelled':>17s} " + " ".join(f"{p:>21s}" for p in preds))
    print(f"{'':18s} {'':17s} " + " ".join(f"{'AP':>10s} {'F1':>10s}" for p in preds))
    for j, c in enumerate(ip.CLASSES):
        m = Mte[:, j]
        cells = []
        for p, (ptr, pte) in preds.items():
            if p == "ymt3":
                cells.append((np.nan, f1(Yte[m, j], pte[m, j] > 0.5) if c in YMT3_MAP else np.nan))
            else:
                th = best_threshold(Ytr[Mtr[:, j], j], ptr[Mtr[:, j], j])
                cells.append((ap(Yte[m, j], pte[m, j]), f1(Yte[m, j], pte[m, j] >= th)))
        rows[c] = cells
        print(f"{c:18s} {int(Yte[m, j].sum()):8d}/{int(m.sum()):<8d} " + " ".join(f"{x:10.3f} {y:10.3f}" for x, y in cells))
    for k, p in enumerate(preds):
        aps = [rows[c][k][0] for c in ip.CLASSES]; fs = [rows[c][k][1] for c in ip.CLASSES]
        print(f"  {p:11s} mean AP {np.nanmean(aps) if np.isfinite(aps).any() else float('nan'):.3f}, mean F1 {np.nanmean(fs):.3f}"
              + (f" (over the {int(np.sum(np.isfinite(fs)))} classes it can name)" if p == "ymt3" else ""))
    json.dump({c: [[float(x), float(y)] for x, y in v] for c, v in rows.items()}, open(os.path.join(OUT, "results.json"), "w"))


if __name__ == "__main__":
    main()
