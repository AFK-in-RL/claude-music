"""Presence of 20 instruments (the OpenMIC-2018 classes) in 10 s windows, from AST (AudioSet) features.

Two scorers with the same output, so the report reads the same either way:
  probe  per-class logistic regression on AST's pooled embedding, trained locally from OpenMIC-2018 with
             python -u -m musicears.instrument_probe train [--open-only]
         The weights are written to ext/probes/ and are not redistributed: most OpenMIC audio carries
         non-commercial Creative Commons licences. --open-only trains on the clips licensed CC BY, CC0 or
         public domain (about 1,070 training clips; weaker, see below).
  map    the AudioSet label probabilities mapped by hand to the 20 classes (used when no probe is installed).

Measured on the OpenMIC test split (eval/eval_instruments_openmic.py), mean average precision over the classes:
probe 0.867, probe --open-only 0.823, map 0.825 (bass: 0.82 / 0.69 / 0.46).

  presence(y, sr, win_s=10, hop_s=5) -> (centres_s, CLASSES, probs[windows x 20], scorer name)
"""
import csv, json, os, sys
import numpy as np
from musicears.paths import EXT, ROOT

CLASSES = ["accordion", "banjo", "bass", "cello", "clarinet", "cymbals", "drums", "flute", "guitar",
           "mallet_percussion", "mandolin", "organ", "piano", "saxophone", "synthesizer", "trombone", "trumpet",
           "ukulele", "violin", "voice"]
AST_MAP = {"accordion": ["Accordion"], "banjo": ["Banjo"], "bass": ["Bass guitar", "Double bass"], "cello": ["Cello"],
           "clarinet": ["Clarinet"], "cymbals": ["Cymbal", "Hi-hat"],
           "drums": ["Drum kit", "Drum", "Snare drum", "Bass drum", "Drum machine"], "flute": ["Flute"],
           "guitar": ["Guitar", "Electric guitar", "Acoustic guitar", "Steel guitar, slide guitar"],
           "mallet_percussion": ["Marimba, xylophone", "Glockenspiel", "Vibraphone", "Mallet percussion"],
           "mandolin": ["Mandolin"], "organ": ["Organ", "Electronic organ", "Hammond organ"],
           "piano": ["Piano", "Electric piano"], "saxophone": ["Saxophone"], "synthesizer": ["Synthesizer"],
           "trombone": ["Trombone"], "trumpet": ["Trumpet"], "ukulele": ["Ukulele"], "violin": ["Violin, fiddle"],
           "voice": ["Singing", "Male singing", "Female singing", "Choir", "Child singing"]}
PROBE_DIR = os.path.join(EXT, "probes")
OPENMIC = os.path.join(ROOT, "ext", "data", "openmic", "openmic-2018")


def probe_path(open_only=False):
    return os.path.join(PROBE_DIR, "openmic20_open.npz" if open_only else "openmic20_all.npz")


def train_probe(E, Y, M):
    """Per-class logistic regression on standardised embeddings. The regularisation strength is chosen per class
    by 5-fold cross-validation on the training clips (scoring = average precision): with sklearn's default C=1
    the 768-dimensional probe overfitted and lost to the hand mapping (mean AP 0.78 vs 0.83)."""
    from sklearn.linear_model import LogisticRegressionCV
    mu, sd = E.mean(0), E.std(0) + 1e-6
    X = (E - mu) / sd
    W, b, C = np.zeros((Y.shape[1], E.shape[1])), np.zeros(Y.shape[1]), np.zeros(Y.shape[1])
    for j in range(Y.shape[1]):
        m = M[:, j]
        clf = LogisticRegressionCV(Cs=np.logspace(-5, 1, 13), cv=5, scoring="average_precision", max_iter=3000,
                                   class_weight="balanced", n_jobs=8).fit(X[m], Y[m, j])
        W[j], b[j], C[j] = clf.coef_[0], clf.intercept_[0], clf.C_[0]
    return {"mean": mu, "std": sd, "W": W, "b": b, "C": C}


def apply_probe(p, E):
    return 1 / (1 + np.exp(-(((E - p["mean"]) / p["std"]) @ p["W"].T + p["b"])))


def map_scores(logits, names):
    idx = {c: [names.index(l) for l in AST_MAP[c]] for c in CLASSES}
    s = 1 / (1 + np.exp(-logits))
    return np.stack([s[:, idx[c]].max(1) for c in CLASSES], 1)


def f1(y, p):
    tp = (y & p).sum()
    return float(2 * tp / max(y.sum() + p.sum(), 1))


def best_threshold(y, s):
    """Score threshold maximising F1 (searched over 197 quantiles of the scores)."""
    cand = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
    return float(cand[int(np.argmax([f1(y, s >= c) for c in cand]))])


# F1-optimal thresholds of map_scores on the OpenMIC training split (labelled pairs, relevance >= 0.5), from
# map_thresholds(); eval/eval_instruments_openmic.py recomputes and checks them.
MAP_THRESHOLDS = [0.0211, 0.0034, 0.0058, 0.0105, 0.0124, 0.001, 0.0071, 0.0045, 0.0132, 0.0146, 0.0113, 0.0435,
                  0.009, 0.0153, 0.0014, 0.0104, 0.0071, 0.0044, 0.0085, 0.0053]


def load_probe(prefer="all"):
    for kind in [prefer] + [k for k in ("all", "open") if k != prefer]:
        p = probe_path(kind == "open")
        if os.path.exists(p):
            z = dict(np.load(p, allow_pickle=False))
            assert list(z["classes"]) == CLASSES, f"{p}: unexpected classes"
            return z, os.path.basename(p)
    return None, None


def score(emb, logits, names, prefer="all"):
    """20-class scores from AST outputs and per-class presence thresholds. With a probe installed: the mean of the
    probe and the AudioSet mapping (on real recordings the probe alone was best, mean AP 0.867 vs 0.860 for the
    mean; on synthetic renders the mapping alone was best, 0.656 vs 0.652; the mean was within 0.01 of the best on
    both, the rule fixed before testing it). Without one: the AudioSet mapping. prefer='map' forces the mapping.
    Returns (scores [n x 20], thresholds [20], description)."""
    m = map_scores(logits, names)
    z, name = (None, None) if prefer == "map" else load_probe(prefer)
    if z is None:
        return m, np.array(MAP_THRESHOLDS), "AudioSet labels mapped to the 20 classes (no probe installed)"
    return (m + apply_probe(z, emb)) / 2, z["thr_mean"], f"mean of the OpenMIC probe ({name}) and the AudioSet mapping"


def _to16k(x, sr):
    """The resampler the probe's training features were made with (torchaudio), used at inference too."""
    import torch, torchaudio
    return torchaudio.functional.resample(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), sr, 16000).numpy()


def presence(y, sr, win_s=10.0, hop_s=5.0, prefer="all", extra=("Zither",)):
    """-> (window centres s, CLASSES, scores [windows x 20], thresholds [20], description,
    {AudioSet label: sigmoid probability per window} for the extra labels)."""
    from musicears.ast_tags import embed
    y16 = _to16k(y, sr)
    w, h = int(win_s * 16000), int(hop_s * 16000)
    starts = list(range(0, max(len(y16) - w, 0) + 1, h))
    e, g, names = embed([y16[s:s + w] for s in starts])
    p, thr, how = score(e, g, names, prefer)
    ex = {l: 1 / (1 + np.exp(-g[:, names.index(l)])) for l in extra}
    return np.array([(s + w / 2) / 16000 for s in starts]), CLASSES, p, thr, how, ex


# koto is a long zither and AudioSet has a Zither label (eval/eval_koto_zither.py): Zither >= 0.08 held for 8 of 12
# koto clips (9 from real recordings), 0 of 39 other clips (shamisen, guitar, harp, sitar, ...) and 2.7% of OpenMIC
# test clips (Western music); single windows are weak evidence, the share of windows matters
ZITHER_KOTO = 0.08


# ---- OpenMIC data, shared by training and eval/eval_instruments_openmic.py ----

def split_keys(name):
    return [r[0] for r in csv.reader(open(os.path.join(OPENMIC, "partitions", f"split01_{name}.csv")))]


def openmic_features(keys, name):
    """AST pooled embeddings and AudioSet logits of OpenMIC clips, cached in ext/probes/cache."""
    d = os.path.join(PROBE_DIR, "cache"); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"openmic_ast_{name}.npz")
    if os.path.exists(p):
        z = np.load(p, allow_pickle=False)
        assert list(z["keys"]) == keys, f"{p} holds other clips; delete it to recompute"
        return z["emb"], z["logits"], list(z["names"])
    import soundfile as sf
    from musicears.ast_tags import embed
    E, G = [], []
    for i in range(0, len(keys), 256):
        clips = []
        for k in keys[i:i + 256]:
            x, sr = sf.read(os.path.join(OPENMIC, "audio", k[:3], k + ".ogg"), dtype="float32", always_2d=True)
            clips.append(_to16k(x.mean(axis=1), sr))
        e, g, names = embed(clips)
        E.append(e); G.append(g)
        print(f"  AST {name}: {min(i + 256, len(keys))}/{len(keys)}", flush=True)
    E, G = np.concatenate(E), np.concatenate(G)
    np.savez(p + ".tmp.npz", keys=np.array(keys), emb=E, logits=G, names=np.array(names))
    os.replace(p + ".tmp.npz", p)
    return E, G, names


def openmic_labels(keys):
    z = np.load(os.path.join(OPENMIC, "openmic-2018.npz"), allow_pickle=True)
    idx = {k: i for i, k in enumerate(z["sample_key"])}
    ii = [idx[k] for k in keys]
    return z["Y_true"][ii] >= 0.5, z["Y_mask"][ii]


def open_licence(title):
    """CC BY (any version), CC0 or public domain: allows commercial use and derivatives."""
    t = (title or "").lower()
    if "public domain" in t or "cc0" in t:
        return True
    return "attribution" in t and not any(x in t for x in ("noncommercial", "non-commercial", "noderiv", "no deriv",
                                                           "sharealike", "share alike"))


def licences():
    return {r["sample_key"]: r["license_title"] for r in
            csv.DictReader(open(os.path.join(OPENMIC, "openmic-2018-metadata.csv"), encoding="utf-8"))}


def train(open_only=False):
    keys = split_keys("train")
    E, G, names = openmic_features(keys, "train")
    Y, M = openmic_labels(keys)
    sel = np.ones(len(keys), bool)
    if open_only:
        lic = licences()
        sel = np.array([open_licence(lic.get(k)) for k in keys])
    probe = train_probe(E[sel], Y[sel], M[sel])
    # presence thresholds for the mean score, F1-optimal on the same training clips
    s = (map_scores(G[sel], names) + apply_probe(probe, E[sel])) / 2
    thr = np.array([best_threshold(Y[sel][M[sel][:, j], j], s[M[sel][:, j], j]) for j in range(len(CLASSES))])
    os.makedirs(PROBE_DIR, exist_ok=True)
    p = probe_path(open_only)
    np.savez(p + ".tmp.npz", **probe, thr_mean=thr, classes=np.array(CLASSES), n_train=np.array(int(sel.sum())))
    os.replace(p + ".tmp.npz", p)
    print(f"trained on {int(sel.sum())} OpenMIC training clips -> {p}; per-class C: "
          + " ".join(f"{c}={x:.0e}" for c, x in zip(CLASSES, probe["C"])))
    return probe


def map_thresholds():
    keys = split_keys("train")
    E, G, names = openmic_features(keys, "train")
    Y, M = openmic_labels(keys)
    s = map_scores(G, names)
    return [round(best_threshold(Y[M[:, j], j], s[M[:, j], j]), 4) for j in range(len(CLASSES))]


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "train":
        train(open_only="--open-only" in sys.argv[2:])
    elif len(sys.argv) >= 2 and sys.argv[1] == "map-thresholds":
        print(map_thresholds())
    else:
        print(__doc__)
