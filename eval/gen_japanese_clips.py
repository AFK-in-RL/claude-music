"""10 s test clips for open-vocabulary instrument naming (eval_clap_japanese.py): Japanese instruments from the
installed sample libraries (koto recordings, the yukishami shamisen SoundFont, taiko hits) and from General MIDI
(GeneralUser GS), plus non-Japanese instruments that sound similar (banjo, guitar, harp, sitar, piano, flute,
violin, timpani). Three phrases per rendered instrument. Writes work/eval_japanese/clips/*.wav and labels.json.
Run with the core environment:  python -u eval/gen_japanese_clips.py
"""
import dataclasses, glob, json, os
import numpy as np, soundfile as sf
from musicears.paths import ROOT, SOUNDS
from musicears.compose import Score
from musicears.compose.instruments import REGISTRY
from musicears.compose.render import render

OUT = os.path.join(ROOT, "work", "eval_japanese", "clips"); os.makedirs(OUT, exist_ok=True)
SR = 44100
MELODIES = ["D4:.5 E4:.5 G4:.5 A4:.5 B4:1 A4:1 | G4:.5 A4:.5 B4:.5 D5:.5 B4:1 A4:1 | G4:1 E4:.5 D4:.5 E4:1 G4:1 | A4:.5 G4:.5 E4:1 D4:2",
            "A4:1 G4:.5 E4:.5 D4:1 E4:1 | G4:.5 A4:.5 D5:1 B4:.5 A4:.5 G4:1 | E4:1 G4:1 A4:.5 B4:.5 A4:1 | G4:.5 E4:.5 D4:1 D4:2",
            "D5:.5 C5:.5 A4:1 G4:1 F4:1 | D4:.5 F4:.5 G4:.5 A4:.5 C5:2 | A4:1 G4:.5 F4:.5 D4:1 F4:1 | G4:1 A4:1 D4:2"]
DRUMS = ["C3:1 C3:.5 C3:.5 G2:1 C3:1 | C3:.5 C3:.5 G2:1 C3:1 C3:1 | G2:1 C3:.5 C3:.5 G2:.5 G2:.5 C3:1 | C3:1 G2:1 C3:2",
         "G2:.5 G2:.5 C3:1 C3:.5 C3:.5 G2:1 | C3:1 C3:1 G2:.5 C3:.5 C3:1 | C3:.5 G2:.5 C3:1 C3:1 G2:1 | G2:1 C3:1 C3:2",
         "C3:1 G2:1 C3:1 G2:1 | C3:.5 C3:.5 C3:1 G2:1 G2:1 | C3:1 C3:.5 G2:.5 C3:1 C3:1 | G2:.5 C3:.5 C3:1 C3:2"]
# clip label -> (registry instrument, phrases); the label is the text CLAP must rank first
GM = {"shamisen": ("shamisen", MELODIES), "koto": ("koto", MELODIES), "shakuhachi": ("shakuhachi", MELODIES),
      "taiko drums": ("taiko", DRUMS), "banjo": ("banjo", MELODIES), "acoustic guitar": ("nylon guitar", MELODIES),
      "harp": ("harp", MELODIES), "sitar": ("sitar", MELODIES), "piano": ("piano", MELODIES),
      "flute": ("flute", MELODIES), "violin": ("violin", MELODIES), "timpani": ("timpani", DRUMS)}


def render_line(inst, text, sound, title):
    s = Score(title, bpm=96, meter=(4, 4), key="D minor", seed=1)
    s.part("x", inst).line(0, text)
    stems, sr = render(s, sound)
    y = stems["x"].mean(axis=1)[:int(10 * sr)]
    return y / (np.abs(y).max() + 1e-9) * 0.5, sr


def main():
    labels = {}
    for label, (inst, phrases) in GM.items():
        assert inst in REGISTRY, inst
        for k, ph in enumerate(phrases):
            name = f"gm_{label.replace(' ', '_')}_{k}"
            y, sr = render_line(inst, ph, "GeneralUser-GS.sf2", name)
            sf.write(os.path.join(OUT, name + ".wav"), y, sr); labels[name] = {"label": label, "source": "General MIDI (GeneralUser GS)"}
    yuki = dataclasses.replace(REGISTRY["shamisen"], program=0, bank=0)       # 'ys mono' preset
    for k, ph in enumerate(MELODIES):
        name = f"lib_shamisen_{k}"
        y, sr = render_line(yuki, ph, "shamisen/yukishami20v1.sf2", name)
        sf.write(os.path.join(OUT, name + ".wav"), y, sr); labels[name] = {"label": "shamisen", "source": "yukishami SoundFont"}
    for f in sorted(glob.glob(os.path.join(SOUNDS, "koto_wav", "koto", "*.wav"))):
        x, sr = sf.read(f, dtype="float32", always_2d=True); x = x.mean(axis=1)
        for k, t0 in enumerate((5.0, 25.0, 45.0)):
            seg = x[int(t0 * sr):int((t0 + 10) * sr)]
            if len(seg) < 10 * sr or np.abs(seg).max() < 1e-3:
                continue
            name = f"lib_koto_{os.path.splitext(os.path.basename(f))[0]}_{k}"
            sf.write(os.path.join(OUT, name + ".wav"), seg / np.abs(seg).max() * 0.5, sr)
            labels[name] = {"label": "koto", "source": "koto recording (koto_wav)"}
    hits = sorted(glob.glob(os.path.join(SOUNDS, "taiko", "**", "*.flac"), recursive=True))
    rng = np.random.default_rng(0)
    for k in range(3):                               # hits on an eighth-note grid at 96 BPM, 10 s
        y = np.zeros(int(10.5 * SR), np.float32)
        for step in range(int(10 / (60 / 96 / 2))):
            if rng.random() < 0.55:
                h, sr = sf.read(hits[rng.integers(len(hits))], dtype="float32", always_2d=True)
                h = h.mean(axis=1) if sr == SR else None
                if h is None:
                    raise RuntimeError(f"taiko sample rate {sr}, expected {SR}")
                a = int(step * 60 / 96 / 2 * SR); y[a:a + len(h)] += h[:len(y) - a]
        y = y[:10 * SR]
        name = f"lib_taiko_{k}"
        sf.write(os.path.join(OUT, name + ".wav"), y / np.abs(y).max() * 0.5, SR)
        labels[name] = {"label": "taiko drums", "source": "taiko samples (SCC Taiko Drums)"}
    json.dump(labels, open(os.path.join(OUT, "..", "labels.json"), "w"), indent=1)
    print(f"{len(labels)} clips in {OUT}")


if __name__ == "__main__":
    main()
