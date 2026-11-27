"""Blind listening quiz: random melodies rendered to audio, answer key hidden in quiz/answers.json.

The seed comes from the OS so the notes cannot be re-derived from this source. Nothing about the
notes is printed; only scoring (score_quiz.py) reveals them.
"""
import json, os, secrets
import numpy as np, soundfile as sf, tinysoundfont
from musicears.paths import ROOT, soundfont

os.chdir(ROOT)  # reads and writes quiz/ under the repository root

SR = 44100
BPM = 100.0
SPB = 60.0 / BPM
LEAD = 1.0          # seconds of silence before the first beat
BEATS = 32          # 8 bars of 4/4
SF2 = soundfont()
N_QUIZ = 3
MAJOR = [0, 2, 4, 5, 7, 9, 11]
MINOR = [0, 2, 3, 5, 7, 8, 10]


def melody(rng):
    tonic = int(rng.integers(0, 12))
    mode = "major" if rng.random() < 0.5 else "minor"
    steps = MAJOR if mode == "major" else MINOR
    # all scale pitches in MIDI 57..81
    pitches = [p for p in range(57, 82) if (p - tonic) % 12 in steps]
    idx = int(np.argmin([abs(p - 69) for p in pitches]))
    notes, t = [], 0.0
    while t < BEATS:
        d = float(rng.choice([0.5, 1.0, 1.5, 2.0], p=[0.35, 0.40, 0.10, 0.15]))
        d = min(d, BEATS - t)
        if rng.random() < 0.08 and notes:   # rest
            t += d
            continue
        jump = int(rng.choice([-4, -3, -2, -1, 1, 2, 3, 4], p=[.04, .06, .15, .25, .25, .15, .06, .04]))
        idx = int(np.clip(idx + jump, 0, len(pitches) - 1))
        notes.append({"beat": t, "dur": d, "midi": pitches[idx]})
        t += d
    return {"tonic": tonic, "mode": mode, "bpm": BPM, "lead_s": LEAD, "notes": notes}


def render(mel, sf_bytes, rng):
    syn = tinysoundfont.Synth(samplerate=SR)
    sfid = syn.sfload(sf_bytes, max_voices=64)
    syn.program_select(0, sfid, 0, 0, False)  # acoustic grand piano
    ev = []
    for n in mel["notes"]:
        s = LEAD + n["beat"] * SPB
        e = s + n["dur"] * SPB * 0.92
        ev.append((int(s * SR), 1, n["midi"], int(np.clip(rng.normal(92, 6), 60, 120))))
        ev.append((int(e * SR), 0, n["midi"], 0))
    ev.sort(key=lambda x: (x[0], x[1]))
    total = int((LEAD + BEATS * SPB + 1.5) * SR)
    out = np.zeros((total, 2), np.float32)
    pos = 0
    for smp, on, k, v in ev:
        if smp > pos:
            out[pos:smp] = np.frombuffer(syn.generate_simple(smp - pos), dtype=np.float32).reshape(-1, 2)
            pos = smp
        syn.noteon(0, k, v) if on else syn.noteoff(0, k)
    out[pos:] = np.frombuffer(syn.generate_simple(total - pos), dtype=np.float32).reshape(-1, 2)
    return out / np.abs(out).max() * 0.7


def main():
    os.makedirs("quiz", exist_ok=True)
    assert not os.path.exists("quiz/answers.json"), "quiz already generated; delete quiz/ to regenerate"
    rng = np.random.default_rng(secrets.randbits(64))
    sf_bytes = open(SF2, "rb").read()
    key = {}
    for q in range(N_QUIZ):
        mel = melody(rng)
        sf.write(f"quiz/q{q}.wav", render(mel, sf_bytes, rng), SR, subtype="PCM_16")
        key[f"q{q}"] = mel
    with open("quiz/answers.json", "w") as f:
        json.dump(key, f)
    print(f"wrote {N_QUIZ} quiz wavs and the hidden answer key")


if __name__ == "__main__":
    main()
