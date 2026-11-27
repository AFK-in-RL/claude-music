"""Close the loop: listen to the rendered mix with the analysis models and compare what was heard with what the
score intended.

  python -u -m musicears.compose.verify <piece.py>      [--out DIR]   (after build; runs musicears.listen in .venv_models)

Checks (thresholds are what a listener-model pipeline achieved on clean synthetic music, see docs):
  beats      beat-time F-measure (70 ms) against the score's beats, at the tracker's best metrical level
  downbeats  bar-start F-measure (70 ms)
  harmony    share of time the recognised chord matches the intended chord (root + major/minor)
  pitch      correlation of intended and transcribed duration-weighted pitch-class profiles
  melody     onset (80 ms) + exact-pitch F-measure of the melody parts against the transcription, per section
"""
import json, os, re, runpy, subprocess, sys
import numpy as np
from ..paths import models_python
from . import theory as th
from .render import events, SR

PASS = {"beats": 0.90, "downbeats": 0.80, "harmony": 0.70, "pitch": 0.80, "melody": 0.60}


def fmeasure(est, ref, tol):
    est, ref = np.sort(np.asarray(est)), np.sort(np.asarray(ref))
    used, hit = np.zeros(len(est), bool), 0
    for r in ref:
        i = np.searchsorted(est, r)
        cand = [j for j in (i - 1, i) if 0 <= j < len(est) and not used[j] and abs(est[j] - r) <= tol]
        if cand:
            j = min(cand, key=lambda j: abs(est[j] - r)); used[j] = True; hit += 1
    p, rc = hit / max(len(est), 1), hit / max(len(ref), 1)
    return 2 * p * rc / (p + rc) if p + rc else 0.0


def _majmin_label(lab):
    if lab in ("N", "X", None):
        return None
    root, _, q = lab.partition(":")
    q = (q or "maj").split("/")[0]
    return th.pc_of(root), ("min" if q.startswith("min") else "maj" if not q.startswith(("dim", "aug", "sus")) else "other")


def verify(piece_path, out=None):
    from .build import out_dir
    sc = runpy.run_path(os.path.abspath(piece_path))["score"]()
    out = out_dir(piece_path, out)
    mixwav, ldir = os.path.join(out, "mix.wav"), os.path.join(out, "listen")
    if not os.path.exists(mixwav):
        raise SystemExit(f"{mixwav} missing: run musicears.compose.build first")
    r = subprocess.run([models_python(), "-u", "-m", "musicears.listen", mixwav, "--out", ldir], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("listen failed:\n" + r.stderr[-3000:])
    bt = json.load(open(os.path.join(ldir, "beats.json")))
    chords = json.load(open(os.path.join(ldir, "chords.json")))
    notes = json.load(open(os.path.join(ldir, "ymt3.json")))["notes"]
    res, lines = {}, [f"VERIFY {sc.title}: what the listening models heard vs the score"]
    # beats and downbeats
    end_b = sc.end
    ref_beats = [sc.sec(b) for b in np.arange(0, np.floor(end_b) + 1e-9, 1.0)]
    est = np.array(bt["beats"])
    levels = {"as tracked": est, "every other tracked beat x2": np.sort(np.concatenate([est, (est[:-1] + est[1:]) / 2]))}
    fb = {k: fmeasure(v, ref_beats, 0.07) for k, v in levels.items()}
    best = max(fb, key=fb.get); res["beats"] = fb[best]
    lines.append(f"  beats      F {fb[best]:.2f} ({best}; tracker found {len(est)} beats, score has {len(ref_beats)})")
    bars, b = [], 0.0
    while b < end_b - 1e-9:
        bars.append(sc.sec(b)); b += sc.bar_len(b)
    res["downbeats"] = fmeasure(bt["downbeats"], bars, 0.07)
    lines.append(f"  downbeats  F {res['downbeats']:.2f} (score has {len(bars)} bars)")
    # harmony
    if sc.harmony:
        t0, t1 = sc.sec(sc.harmony[0][0]), sc.sec(sc.harmony[-1][0] + sc.harmony[-1][2])
        ts = np.arange(t0, t1, 0.05)
        hb = [(sc.sec(b), sc.sec(b + d), th.majmin(s), s) for b, s, d in sc.harmony]
        ok, wrong = [], {}
        for t in ts:
            want = next((h for h in hb if h[0] <= t < h[1]), None)
            got = next((c for c in chords if c["start_time"] <= t < c["end_time"]), None)
            g = _majmin_label(got["chord"]) if got else None
            good = want is not None and want[2] == g
            ok.append(good)
            if not good and want is not None:
                key = (want[3], got["chord"] if got else "N"); wrong[key] = wrong.get(key, 0) + 0.05
        res["harmony"] = float(np.mean(ok))
        top = sorted(wrong.items(), key=lambda kv: -kv[1])[:4]
        lines.append(f"  harmony    {res['harmony']:.0%} of the time the recognised chord matches (root + maj/min)"
                     + ("; most time lost on: " + ", ".join(f"{w} heard as {g} ({s:.1f}s)" for (w, g), s in top) if top else ""))
    # pitch-class profile
    want_pc, got_pc = np.zeros(12), np.zeros(12)
    for p in sc.parts.values():
        if p.instrument.drums:
            continue
        for n in p.notes:
            want_pc[n.pitch % 12] += sc.sec(n.beat + n.dur * n.sound) - sc.sec(n.beat)
    for n in notes:
        if not n["is_drum"]:
            got_pc[n["pitch"] % 12] += n["offset"] - n["onset"]
    res["pitch"] = float(np.corrcoef(want_pc, got_pc)[0, 1])
    lines.append(f"  pitch      profile correlation {res['pitch']:.2f}")
    # melody audibility per section
    on = np.array([n["onset"] for n in notes if not n["is_drum"]]); pit = np.array([n["pitch"] for n in notes if not n["is_drum"]])
    mel = []
    for p in sc.parts.values():
        if p.role == "melody":
            ev, _ = events(sc, p)
            mel += [(smp / SR, a) for smp, _, kind, a, b in ev if kind == "on"]
    if mel:
        secs = sc.sections or [("all", 0.0)]
        bounds = [sc.sec(b) for _, b in secs] + [1e9]
        f_all, per = [], []
        for (nm, _), a, z in zip(secs, bounds[:-1], bounds[1:]):
            ref = [(t, p) for t, p in mel if a <= t < z]
            if not ref:
                continue
            sel = (on >= a - 0.1) & (on < z + 0.1)
            hit = 0
            used = set()
            for t, p in ref:
                c = [i for i in np.where(sel & (np.abs(on - t) <= 0.08) & (pit == p))[0] if i not in used]
                if c:
                    used.add(c[0]); hit += 1
            rec = hit / len(ref); prec = hit / max(sel.sum(), 1)
            per.append(f"{nm} recall {rec:.0%}"); f_all.append(rec)
        res["melody"] = float(np.mean(f_all))
        lines.append(f"  melody     share of melody notes found in the transcription (onset 80 ms, exact pitch): "
                     + ", ".join(per))
    # instrument tags next to the intended instruments (no score: AST is unreliable on synthetic sounds)
    z = np.load(os.path.join(ldir, "ast.npz"))
    m = z["probs"].mean(axis=0); top = np.argsort(m)[::-1][:6]
    lines.append("  instruments intended: " + ", ".join(f"{p.name}={p.instrument.name}" for p in sc.parts.values()))
    lines.append("              heard (AST, whole piece): " + ", ".join(f"{z['labels'][i]} {m[i]:.2f}" for i in top))
    verdict = [f"{k} {'ok' if v >= PASS[k] else 'LOW'}" for k, v in res.items()]
    lines.append("  verdict: " + ", ".join(verdict))
    txt = "\n".join(lines)
    open(os.path.join(out, "verify.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    o = a[a.index("--out") + 1] if "--out" in a else None
    verify([x for x in a if x != "--out" and x != o][0], o)
