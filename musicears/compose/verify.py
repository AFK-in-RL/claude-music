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

PASS = {"beats": 0.90, "downbeats": 0.80, "harmony": 0.70, "pitch": 0.80, "melody": 0.60}

# registry instrument -> the INSTRUMENTS class (musicears.instrument_probe) a listener should report for it
HEARD_AS = {**{k: "piano" for k in ("piano", "bright piano", "electric piano", "rhodes", "wurlitzer")},
            **{k: "organ" for k in ("organ", "rock organ", "church organ")}, "accordion": "accordion",
            **{k: "mallet_percussion" for k in ("glockenspiel", "vibraphone", "marimba", "xylophone")},
            **{k: "guitar" for k in ("nylon guitar", "steel guitar", "jazz guitar", "clean guitar", "muted guitar",
                                     "overdrive guitar", "distortion guitar")},
            **{k: "bass" for k in ("upright bass", "electric bass", "picked bass", "fretless bass", "slap bass",
                                   "contrabass", "basses")},
            **{k: "violin" for k in ("violin", "violins", "violins 2")}, **{k: "cello" for k in ("cello", "cellos")},
            **{k: "trumpet" for k in ("trumpet", "muted trumpet")}, "trombone": "trombone",
            **{k: "saxophone" for k in ("soprano sax", "alto sax", "tenor sax", "baritone sax")},
            "clarinet": "clarinet", "flute": "flute", "piccolo": "flute", "banjo": "banjo",
            **{k: "synthesizer" for k in ("square lead", "saw lead", "warm pad", "poly pad", "halo pad", "sweep pad",
                                          "synth strings", "synth brass", "synth bass", "synth bass 2")},
            **{k: "voice" for k in ("choir", "voice oohs")},
            **{k: "drums" for k in ("drums", "room kit", "power kit", "electronic kit", "808 kit", "jazz kit", "brush kit")}}


def instruments_heard(sc, out, ldir):
    """Per part with a HEARD_AS class: over the 10 s windows where the part plays (its stem, saved before the mix
    gain, within 20 dB of the stem's own average level), the share of windows whose INSTRUMENTS score reaches
    the presence threshold, and the median score / threshold. Returns ({part: (class, share, median, windows)},
    lines)."""
    import soundfile as sf
    p = os.path.join(ldir, "instruments.npz")
    if not os.path.exists(p):
        return {}, ["  instruments: no INSTRUMENTS scores (listen report without the instrument section)"]
    z = np.load(p); c, classes, R = z["centres"], list(z["classes"]), z["ratio"]
    sr = sf.info(os.path.join(out, "mix.wav")).samplerate
    db = lambda x: 10 * np.log10(np.mean(np.asarray(x, np.float64) ** 2) + 1e-12)
    res, lines = {}, []
    for name, part in sc.parts.items():
        cls = HEARD_AS.get(part.instrument.name)
        stem = os.path.join(out, "stems", f"{name}.wav")
        if cls is None or not os.path.exists(stem):
            continue
        y, _ = sf.read(stem, dtype="float32", always_2d=True); y = y.mean(axis=1)
        sel = []
        for k, t in enumerate(c):
            a, b = int((t - 5) * sr), int((t + 5) * sr)
            sel.append(db(y[a:b]) > db(y) - 20 and db(y[a:b]) > -70)
        sel = np.array(sel)
        if not sel.any():
            continue
        r = R[sel, classes.index(cls)]
        res[name] = (cls, float(np.mean(r >= 1.0)), float(np.median(r)), int(sel.sum()))
    if res:
        lines.append("  instruments heard (INSTRUMENTS score / threshold over the windows each part plays; >= 2x "
                     "clear, 1-2x possible; winds are weak on synthetic sounds): "
                     + "; ".join(f"{k}={cls} {sh:.0%} of {n} windows, median {med:.1f}x" for k, (cls, sh, med, n) in res.items()))
    return res, lines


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
    from .render import events, SR       # imported here so HEARD_AS can be used without the rendering stack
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
    heard, hl = instruments_heard(sc, out, ldir)
    lines += hl
    res_inst = heard
    verdict = [f"{k} {'ok' if v >= PASS[k] else 'LOW'}" for k, v in res.items()]
    lines.append("  verdict: " + ", ".join(verdict))
    txt = "\n".join(lines)
    open(os.path.join(out, "verify.txt"), "w", encoding="utf-8").write(txt + "\n")
    json.dump({"checks": res, "instruments": res_inst}, open(os.path.join(out, "verify.json"), "w"))
    print(txt)
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    o = a[a.index("--out") + 1] if "--out" in a else None
    verify([x for x in a if x != "--out" and x != o][0], o)
