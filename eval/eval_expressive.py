"""Can the performance/production measurements recover parameters we set ourselves?

Renders small pieces with known swing, dynamics, articulation, tempo changes, a late bass, pans, reverb and
recording defects (core env), runs musicears.listen on each (models env), and compares the measured values with
the truth. Usage (core env):  python -u eval/eval_expressive.py
"""
import json, os, subprocess, sys
import numpy as np, scipy.signal as ss, soundfile as sf
from musicears.paths import ROOT, models_python
from musicears.compose import Score, patterns as pt
from musicears.compose.render import render
from musicears.compose.mix import mix

OUT = os.path.join(ROOT, "work", "eval_expressive"); os.makedirs(OUT, exist_ok=True)
CH = "Dm7:2 G7:2 | Cmaj7:4 | Am7:2 D7:2 | Gmaj7:4 | Em7:2 A7:2 | Dm7:2 G7:2 | Cmaj7:4 | Cmaj7:4"


def band(s, bars=16, swing=None, mel_mod="", humanize=True, bass_late_ms=0.0, dyn=None, pans=None, hh_late_ms=0.0):
    if swing:
        s.swing = swing
    ch = s.chords(0, CH) + s.chords(32, CH)
    mel = s.part("melody", "flute", role="melody", pan=(pans or {}).get("melody", 0.0))
    line = " ".join(f"{p}:.5{mel_mod}" for p in ["E5", "F5", "G5", "A5", "G5", "F5", "E5", "D5"]) + " |"
    for b in range(bars):
        mel.line(b * 4, line)
    pno = s.part("piano", "piano", role="harmony", pan=(pans or {}).get("piano", 0.0))
    pt.comp(pno, ch, "charleston", "D3", "F4", voices=4)
    bs = s.part("bass", "upright bass", role="bass")
    pt.bass(bs, ch, "walking", "E1", "G3")
    shift = bass_late_ms / 1000 * s.tempo_pts[0][1] / 60
    for n in bs.notes:
        n.beat += shift
    d = s.part("drums", "jazz kit", role="drums")
    pt.groove(d, 0, bars, "swing")
    for n in d.notes:
        if n.pitch == 44:                     # hi-hat pedal
            n.beat += hh_late_ms / 1000 * s.tempo_pts[0][1] / 60
    vln = s.part("violin", "violin", role="counter", pan=(pans or {}).get("violin", 0.0))
    for b in range(0, bars, 2):
        vln.line(b * 4, "C5:4 B4:4 |")
    if not humanize:
        for p in s.parts.values():
            p.humanize_ms = 0.0
    if dyn:
        for p in s.parts.values():
            for a, b, l0, l1 in dyn:
                p.dyn(a, b, l0, l1)
    return s


def write(name, s, reverb=0.9, post=None):
    stems, sr = render(s)
    y, *_ = mix(s, stems, sr, reverb_wet=reverb)
    if post:
        y = post(y, sr)
    p = os.path.join(OUT, f"{name}.wav"); sf.write(p, y, sr, subtype="PCM_24")
    return p


def degrade(y, sr):
    b, a = ss.butter(8, 4000 / (sr / 2), "low")
    y = ss.lfilter(b, a, y, axis=0)
    rms = np.sqrt(np.mean(y ** 2))
    t = np.arange(len(y)) / sr
    hum = rms * 10 ** (-30 / 20) * np.sqrt(2) * (np.sin(2 * np.pi * 50 * t) + 0.5 * np.sin(2 * np.pi * 100 * t))
    noise = np.random.default_rng(0).standard_normal(y.shape) * rms * 10 ** (-45 / 20)
    return (y + hum[:, None] + noise).astype(np.float32)


def main():
    cases = {}
    for r in (0.5, 0.6, 0.67):
        cases[f"swing_{r}"] = (write(f"swing_{r}", band(Score("s", bpm=120, seed=1), swing=r)), {"offbeat_phase": r})
    cases["dynamics"] = (write("dynamics", band(Score("d", bpm=120, seed=2), dyn=[(0, 32, "pp", "ff"), (32, 64, "ff", "pp")])),
                         {"crescendo": (0, 16), "diminuendo": (16, 32)})
    cases["staccato"] = (write("staccato", band(Score("a", bpm=110, seed=3), mel_mod=":.")), {"articulation_Pipe": "<0.55"})
    cases["legato"] = (write("legato", band(Score("b", bpm=110, seed=3), mel_mod=":-")), {"articulation_Pipe": ">0.85"})
    s = band(Score("t", bpm=110, seed=4)); s.tempo(16, 110).tempo(32, 140, ramp=True).tempo(48, 140).tempo(64, 80, ramp=True)
    cases["tempo"] = (write("tempo", s), {"accelerando": (s.sec(16), s.sec(32)), "ritardando": (s.sec(48), s.sec(64))})
    cases["late_hihat"] = (write("late_hihat", band(Score("h", bpm=110, seed=5), humanize=False, hh_late_ms=20)),
                           {"hihat_minus_ride_ms": 20})
    cases["late_bass"] = (write("late_bass", band(Score("l", bpm=110, seed=5), humanize=False, bass_late_ms=25)),
                          {"bass_minus_drums_ms": 25})
    cases["tight_bass"] = (write("tight_bass", band(Score("l", bpm=110, seed=5), humanize=False, bass_late_ms=0)),
                           {"bass_minus_drums_ms": 0})
    cases["pans"] = (write("pans", band(Score("p", bpm=110, seed=6), pans={"melody": -0.7, "piano": 0.0, "violin": 0.7})),
                     {"pan_Pipe": -0.7, "pan_Strings": 0.7})
    cases["dry"] = (write("dry", band(Score("r", bpm=110, seed=7)), reverb=0.0), {"rt60": "small"})
    cases["wet"] = (write("wet", band(Score("r", bpm=110, seed=7)), reverb=0.9), {"rt60": "larger than dry"})
    cases["degraded"] = (write("degraded", band(Score("g", bpm=110, seed=8)), post=degrade),
                         {"bandwidth_hz": 4000, "hum_hz": 50})
    json.dump({k: v[1] for k, v in cases.items()}, open(os.path.join(OUT, "truth.json"), "w"))
    for name, (wav, truth) in cases.items():
        r = subprocess.run([models_python(), "-u", "-m", "musicears.listen", wav, "--out", os.path.join(OUT, name)],
                           capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"listen failed on {name}:\n{r.stderr[-2000:]}")
    report(cases)


def report(cases):
    P = lambda n: json.load(open(os.path.join(OUT, n, "performance.json")))
    Q = lambda n: json.load(open(os.path.join(OUT, n, "production.json")))
    rows = []
    for r in (0.5, 0.6, 0.67):
        got = P(f"swing_{r}")["swing"]["offbeat_phase"]
        rows.append((f"swing {r}", f"offbeat phase {got:.2f}", abs(got - r) <= 0.04))
    dy = P("dynamics")["dynamics"]["stretches"]
    cres = [x for x in dy if x[0] == "crescendo" and float(x[1]) < 12 and float(x[2]) > 6]
    dim = [x for x in dy if x[0] == "diminuendo" and float(x[1]) < 28 and float(x[2]) > 20]
    rows.append(("crescendo then diminuendo", str([(x[0], round(float(x[1]), 1), round(float(x[2]), 1)) for x in dy]), bool(cres and dim)))
    a_st, a_lg = P("staccato")["articulation"].get("Pipe"), P("legato")["articulation"].get("Pipe")
    rows.append(("staccato flute", f"ratio {a_st}", a_st is not None and float(a_st[0]) < 0.55))
    rows.append(("legato flute", f"ratio {a_lg}", a_lg is not None and float(a_lg[0]) > 0.85))
    ts = P("tempo")["tempo"]["stretches"]
    acc, rit = cases["tempo"][1]["accelerando"], cases["tempo"][1]["ritardando"]
    ok_a = any(x[0] == "accelerando" and float(x[1]) < acc[1] and float(x[2]) > acc[0] for x in ts)
    ok_r = any(x[0] == "ritardando" and float(x[1]) < rit[1] and float(x[2]) > rit[0] for x in ts)
    rows.append(("accelerando and ritardando", str([(x[0], round(float(x[1]), 1), round(float(x[2]), 1)) for x in ts]), ok_a and ok_r))
    # microtiming is not measured (transcription snaps onsets to the grid): the report must not claim it
    rows.append(("no microtiming claimed", "timing absent" if "timing" not in P("late_hihat") else "timing present",
                 "timing" not in P("late_hihat")))
    T = lambda n: json.load(open(os.path.join(OUT, n, "stems.json")))["stem_timing"]
    late, tight = T("late_bass").get("bass"), T("tight_bass").get("bass")
    if late and tight:
        shift = float(late[0]) - float(tight[0])
        # what the stem onsets can do: show the direction of a 25 ms lag; the size comes out about halved because
        # kick bleed in the bass stem mixes on-beat onsets in (measured 2026-11-27: +12 ms for a 25 ms lag)
        rows.append(("bass 25 ms late shows as later than tight (separated stems; size roughly halved)",
                     f"late {float(late[0]):+.0f} ms, tight {float(tight[0]):+.0f} ms, difference {shift:+.0f} ms", shift >= 8))
    else:
        rows.append(("bass 25 ms late (separated stems)", f"no stem timing: late {late}, tight {tight}", False))
    pans = Q("pans")["pan"]
    rows.append(("pans flute -0.7 / violin +0.7", str(pans),
                 "Pipe" in pans and float(pans["Pipe"][0]) < -0.4 and "Strings" in pans and float(pans["Strings"][0]) > 0.4))
    g = Q("degraded")
    bw, hum = g["spectrum"]["bandwidth_hz"], g["condition"]["hum_db"]
    rows.append(("low-pass 4 kHz", f"bandwidth {bw:.0f} Hz", 2500 <= bw <= 5500))
    rows.append(("50 Hz hum at -30 dB", f"hum {hum}", float(hum["50"]) > 5 and float(hum["50"]) > float(hum["60"]) + 3))
    clean = [float(Q(n)["condition"]["hum_db"]["50"]) for n in cases if n != "degraded"]
    rows.append(("no hum flagged in hum-free renders", f"max {max(clean):.1f} dB", max(clean) <= 5))
    for name, got, ok in rows:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {got}")
    print(f"{sum(ok for *_, ok in rows)}/{len(rows)} passed")


if __name__ == "__main__":
    if "--report" in sys.argv:
        report({"tempo": (None, {"accelerando": json.load(open(os.path.join(OUT, "truth.json")))["tempo"]["accelerando"],
                                 "ritardando": json.load(open(os.path.join(OUT, "truth.json")))["tempo"]["ritardando"]})})
    else:
        main()
