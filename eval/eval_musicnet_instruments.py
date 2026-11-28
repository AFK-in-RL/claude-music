"""Instrument recognition on real recordings: musicears.instrument_probe (the INSTRUMENTS scores of the listening
report) on every MusicNet recording (330 recordings, 34 h of classical chamber and solo music, every note labelled
with its instrument), standard 10 s windows with a 5 s hop.

Ground truth per window: the instruments with a note sounding in it. MusicNet instrument -> probe class:
  piano -> piano, violin and viola -> violin (the probe's classes have no viola), cello -> cello,
  double bass -> bass, clarinet -> clarinet, flute -> flute. Harpsichord, horn, oboe and bassoon have no class:
  their windows can only produce false alarms (e.g. a horn heard as a trombone), which are reported.
Scores are divided by each class's presence threshold, as in the report: >= 1 'possible', >= 2 'clear'.

Neither model saw MusicNet: the probe is trained on OpenMIC, the AudioSet mapping uses AST (AudioSet).
Resumable: one JSON line per recording in work/eval_musicnet/windows.jsonl; create work/eval_musicnet/STOP to
stop after the current recording.
Run with the models environment:  python -u eval/eval_musicnet_instruments.py [--summary]
"""
import csv, json, os, sys, time
import numpy as np, soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from musicears.paths import EXT, WORK

MN = os.path.join(EXT, "data", "musicnet")
OUT = os.path.join(WORK, "eval_musicnet")
MAP = {1: "piano", 41: "violin", 42: "violin", 43: "cello", 44: "bass", 72: "clarinet", 74: "flute"}
UNMAPPED = {7: "harpsichord", 61: "horn", 69: "oboe", 71: "bassoon"}
EVAL = ["piano", "violin", "cello", "bass", "clarinet", "flute"]


def recordings():
    for split in ("test", "train"):
        d = os.path.join(MN, "musicnet", f"{split}_data")
        for f in sorted(os.listdir(d)):
            if f.endswith(".wav"):
                rid = f[:-4]
                yield rid, os.path.join(d, f), os.path.join(MN, "musicnet", f"{split}_labels", rid + ".csv"), split


def labels(path):
    out = []
    for r in csv.DictReader(open(path)):
        out.append((int(r["start_time"]) / 44100.0, int(r["end_time"]) / 44100.0, int(r["instrument"])))
    return out


def run():
    from musicears import instrument_probe as ip
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "windows.jsonl")
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    meta = {r["id"]: r for r in csv.DictReader(open(os.path.join(MN, "musicnet_metadata.csv")))}
    t0, n = time.time(), 0
    for rid, wav, lab, split in recordings():
        if os.path.exists(os.path.join(OUT, "STOP")):
            print("STOP file found: stopping", flush=True); break
        if rid in done:
            continue
        y, sr = sf.read(wav, dtype="float32", always_2d=True)
        c, classes, s, thr, how, ex = ip.presence(y.mean(axis=1), sr)
        notes = labels(lab)
        wins = []
        for ci, row in zip(c, s / thr):
            a, b = ci - 5.0, ci + 5.0
            present = sorted({ins for st, en, ins in notes if st < b and en > a})
            wins.append({"t": round(float(ci), 2), "instr": present, "ratio": [round(float(x), 3) for x in row]})
        rec = {"id": rid, "split": split, "ensemble": meta.get(rid, {}).get("ensemble", ""), "classes": list(classes),
               "how": how, "windows": wins}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        n += 1
        print(f"{rid} {rec['ensemble']:24s} {len(wins):4d} windows  ({n} done this run, {time.time() - t0:.0f} s)", flush=True)


def summary():
    recs = [json.loads(l) for l in open(os.path.join(OUT, "windows.jsonl"))]
    classes = recs[0]["classes"]
    rows = []
    for r in recs:
        for w in r["windows"]:
            truth = {MAP[i] for i in w["instr"] if i in MAP}
            rows.append((truth, set(w["instr"]), np.array(w["ratio"]), r["ensemble"]))
    print(f"{len(recs)} recordings, {len(rows)} windows (10 s, 5 s hop)")
    for thr in (1.0, 2.0):
        print(f"\nper class at ratio >= {thr:g}  (positives = windows where the instrument plays)")
        print(f"  {'class':10s} {'positives':>9s} {'precision':>9s} {'recall':>7s} {'F1':>6s}")
        for c in EVAL:
            j = classes.index(c)
            y = np.array([c in t for t, _, _, _ in rows]); p = np.array([r[j] >= thr for _, _, r, _ in rows])
            tp = (y & p).sum(); prec = tp / max(p.sum(), 1); rec = tp / max(y.sum(), 1)
            print(f"  {c:10s} {y.sum():9d} {prec:9.2f} {rec:7.2f} {2 * prec * rec / max(prec + rec, 1e-9):6.2f}")
        fa = []
        for c in classes:
            if c in EVAL:
                continue
            j = classes.index(c)
            rate = np.mean([r[j] >= thr for _, _, r, _ in rows])
            if rate >= 0.01:
                fa.append(f"{c} {rate:.0%}")
        print("  false alarms (classes absent from MusicNet), share of windows: " + (", ".join(fa) or "none >= 1%"))
        for code, name in UNMAPPED.items():
            ws = [r for t, raw, r, _ in rows if code in raw]
            if ws:
                heard = sorted(((np.mean([w[classes.index(c)] >= thr for w in ws]), c) for c in classes if c not in EVAL), reverse=True)[:3]
                print(f"  windows with {name:11s} ({len(ws):5d}): most often also heard " + ", ".join(f"{c} {v:.0%}" for v, c in heard))
    # instrument-set F1 per window (evaluated classes only), as in the synthetic exam
    f1s = []
    for t, _, r, _ in rows:
        p = {c for c in EVAL if r[classes.index(c)] >= 1.0}
        if t or p:
            f1s.append(2 * len(t & p) / (len(t) + len(p)))
    print(f"\ninstrument-set F1 per window (the six evaluated classes, ratio >= 1): mean {np.mean(f1s):.2f}")
    by = {}
    for t, _, r, ens in rows:
        p = {c for c in EVAL if r[classes.index(c)] >= 1.0}
        if t or p:
            by.setdefault(ens, []).append(2 * len(t & p) / (len(t) + len(p)))
    for ens, v in sorted(by.items(), key=lambda kv: -len(kv[1]))[:10]:
        print(f"  {ens:28s} {len(v):5d} windows  F1 {np.mean(v):.2f}")


if __name__ == "__main__":
    summary() if "--summary" in sys.argv else run()
