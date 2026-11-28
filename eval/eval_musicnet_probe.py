"""Can a probe on AST embeddings learn the orchestral instruments the 20 OpenMIC classes lack (viola, double bass,
oboe, bassoon, horn, harpsichord) from MusicNet, and does it generalise to pieces it has not heard?

  embed    AST pooled embeddings of every MusicNet window (10 s, 5 s hop, as the listening report), saved per
           recording to work/eval_musicnet/emb/<id>.npz (resumable; work/eval_musicnet/STOP stops it)
  cv       per-instrument logistic regression, 5-fold cross-validation grouped by composition (every movement of
           a piece, and so its performers and recording, on the same side), class weights balanced. Per
           instrument: average precision and the best-F1 threshold on the held-out folds; and for the instruments
           the current scorer knows, its average precision on the same windows.
  train    fit the probe for viola, horn, oboe, bassoon, flute on all windows; thresholds from the grouped CV
           (ext/probes/musicnet_orch.npz: kept local, like the OpenMIC probe)
  stems D  apply it to the stems of a build (renders with known instruments): share of windows over threshold
Run with the models environment:  python -u eval/eval_musicnet_probe.py embed | cv | train | stems DIR
"""
import csv, json, os, sys, time
import numpy as np, soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from musicears.paths import EXT, WORK

MN = os.path.join(EXT, "data", "musicnet")
OUT = os.path.join(WORK, "eval_musicnet")
EMB = os.path.join(OUT, "emb")
INSTR = {1: "piano", 7: "harpsichord", 41: "violin", 42: "viola", 43: "cello", 44: "double bass", 61: "horn",
         69: "oboe", 71: "bassoon", 72: "clarinet", 74: "flute"}
CURRENT = {"piano": "piano", "violin": "violin", "cello": "cello", "double bass": "bass", "clarinet": "clarinet",
           "flute": "flute"}


def recordings():
    for split in ("test", "train"):
        d = os.path.join(MN, "musicnet", f"{split}_data")
        for f in sorted(os.listdir(d)):
            if f.endswith(".wav"):
                yield f[:-4], os.path.join(d, f), os.path.join(MN, "musicnet", f"{split}_labels", f[:-4] + ".csv")


def embed():
    from musicears import instrument_probe as ip
    from musicears.ast_tags import embed as ast_embed
    os.makedirs(EMB, exist_ok=True)
    t0 = time.time()
    for rid, wav, lab in recordings():
        if os.path.exists(os.path.join(OUT, "STOP")):
            print("STOP file found: stopping", flush=True); break
        dest = os.path.join(EMB, rid + ".npz")
        if os.path.exists(dest):
            continue
        y, sr = sf.read(wav, dtype="float32", always_2d=True)
        y16 = ip._to16k(y.mean(axis=1), sr)
        w, h = 160000, 80000
        starts = list(range(0, max(len(y16) - w, 0) + 1, h))
        e, g, names = ast_embed([y16[s:s + w] for s in starts])
        cur, thr, _ = ip.score(e, g, names)
        notes = [(int(r["start_time"]) / 44100.0, int(r["end_time"]) / 44100.0, int(r["instrument"]))
                 for r in csv.DictReader(open(lab))]
        Y = np.zeros((len(starts), len(INSTR)), bool)
        codes = list(INSTR)
        for i, s in enumerate(starts):
            a, b = s / 16000, (s + w) / 16000
            for st, en, ins in notes:
                if st < b and en > a and ins in INSTR:
                    Y[i, codes.index(ins)] = True
        tmp = dest + ".tmp.npz"
        np.savez(tmp, emb=e.astype(np.float32), Y=Y, current=(cur / thr).astype(np.float32), classes=np.array(ip.CLASSES))
        os.replace(tmp, dest)
        print(f"{rid} {len(starts):4d} windows ({time.time() - t0:.0f} s)", flush=True)


def ap(y, s):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s)) if y.any() else float("nan")


def cv():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    meta = {r["id"]: r for r in csv.DictReader(open(os.path.join(MN, "musicnet_metadata.csv")))}
    E, Y, C, G = [], [], [], []
    classes = None
    for rid, _, _ in recordings():
        z = np.load(os.path.join(EMB, rid + ".npz"))
        E.append(z["emb"]); Y.append(z["Y"]); C.append(z["current"]); classes = list(z["classes"])
        m = meta[rid]
        G += [f"{m['composer']}|{m['composition']}"] * len(z["emb"])
    E, Y, C, G = np.concatenate(E), np.concatenate(Y), np.concatenate(C), np.array(G)
    mu, sd = E.mean(0), E.std(0) + 1e-6
    X = (E - mu) / sd
    print(f"{len(X)} windows, {len(set(G))} compositions; 5-fold CV grouped by composition")
    print(f"  {'instrument':12s} {'windows':>7s} {'pieces':>6s} {'probe AP':>8s} {'F1':>5s} {'current AP':>10s}")
    for j, name in enumerate(INSTR.values()):
        y = Y[:, j]
        pieces = len(set(G[y]))
        if pieces < 3:
            print(f"  {name:12s} {y.sum():7d} {pieces:6d}   too few pieces to hold any out"); continue
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=5).split(X, y, G):
            if not y[tr].any():
                oof[te] = 0.0; continue
            clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)
            clf.fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
        cand = np.quantile(oof, np.linspace(0.01, 0.99, 99))
        f1 = max(2 * (y & (oof >= c)).sum() / max(y.sum() + (oof >= c).sum(), 1) for c in cand)
        cur = f"{ap(y, C[:, classes.index(CURRENT[name])]):10.2f}" if name in CURRENT else f"{'-':>10s}"
        print(f"  {name:12s} {y.sum():7d} {pieces:6d} {ap(y, oof):8.2f} {f1:5.2f} {cur}")


if __name__ == "__main__" and sys.argv[1] in ("embed", "cv"):
    {"embed": embed, "cv": cv}[sys.argv[1]]()


NEW = ["viola", "horn", "oboe", "bassoon", "flute"]


def train():
    """Fit the probe for NEW on every MusicNet window and save it with best-F1 thresholds from the grouped CV."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    meta = {r["id"]: r for r in csv.DictReader(open(os.path.join(MN, "musicnet_metadata.csv")))}
    E, Y, G = [], [], []
    for rid, _, _ in recordings():
        z = np.load(os.path.join(EMB, rid + ".npz"))
        E.append(z["emb"]); Y.append(z["Y"]); G += [f"{meta[rid]['composer']}|{meta[rid]['composition']}"] * len(z["emb"])
    E, Y, G = np.concatenate(E), np.concatenate(Y), np.array(G)
    mu, sd = E.mean(0), E.std(0) + 1e-6
    X = (E - mu) / sd
    names = list(INSTR.values())
    W, b, thr = [], [], []
    for name in NEW:
        y = Y[:, names.index(name)]
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=5).split(X, y, G):
            clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
        cand = np.quantile(oof, np.linspace(0.01, 0.99, 99))
        thr.append(float(max(cand, key=lambda c: 2 * (y & (oof >= c)).sum() / max(y.sum() + (oof >= c).sum(), 1))))
        clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit(X, y)
        W.append(clf.coef_[0]); b.append(clf.intercept_[0])
    path = os.path.join(EXT, "probes", "musicnet_orch.npz")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, classes=np.array(NEW), mean=mu, std=sd, W=np.array(W), b=np.array(b), thr=np.array(thr))
    print("wrote", path, dict(zip(NEW, np.round(thr, 3))))


def stems(d):
    """Apply the saved probe to every .wav in d (e.g. a build's stems/): share of 10 s windows over threshold."""
    from musicears import instrument_probe as ip
    from musicears.ast_tags import embed as ast_embed
    z = np.load(os.path.join(EXT, "probes", "musicnet_orch.npz"))
    print(f"  {'stem':22s} " + " ".join(f"{c:>8s}" for c in z["classes"]))
    for f in sorted(os.listdir(d)):
        if not f.endswith(".wav"):
            continue
        y, sr = sf.read(os.path.join(d, f), dtype="float32", always_2d=True)
        y16 = ip._to16k(y.mean(axis=1), sr)
        starts = list(range(0, max(len(y16) - 160000, 0) + 1, 80000))
        segs = [y16[s:s + 160000] for s in starts]
        segs = [s for s in segs if np.sqrt(np.mean(s ** 2)) > 1e-3]          # windows where the stem plays
        if not segs:
            continue
        e, _, _ = ast_embed(segs)
        p = 1 / (1 + np.exp(-(((e - z["mean"]) / z["std"]) @ z["W"].T + z["b"])))
        print(f"  {f[:-4]:22s} " + " ".join(f"{np.mean(p[:, k] >= z['thr'][k]):8.0%}" for k in range(len(z["classes"]))))


if __name__ == "__main__" and sys.argv[1] in ("train", "stems"):
    train() if sys.argv[1] == "train" else stems(sys.argv[2])
