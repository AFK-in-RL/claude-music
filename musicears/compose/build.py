"""Build a piece: run its Python score file, check, export MIDI, render stems, mix, write audio.

  python -u -m musicears.compose.build <piece.py> [--sound FILE.sf2] [--force]

The piece file defines `def score() -> Score`. Outputs go to work/compose/<file stem>/:
  score.mid, check.txt, stems/<part>.wav (16-bit), mix.wav (24-bit), mix.mp3, mix.txt (gains and loudness).
Errors from the static checks stop the build unless --force is given.
"""
import os, re, runpy, sys
import numpy as np, soundfile as sf
from ..paths import WORK
from .check import check
from .export import write_midi
from .render import render
from .mix import mix, write_mp3


def build(piece_path, sound="GeneralUser-GS.sf2", force=False):
    piece_path = os.path.abspath(piece_path)
    sc = runpy.run_path(piece_path)["score"]()
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(os.path.basename(piece_path))[0])
    out = os.path.join(WORK, "compose", stem); os.makedirs(os.path.join(out, "stems"), exist_ok=True)
    issues = check(sc)
    lines = [f"{lvl.upper():5s} {msg}" for lvl, msg in issues]
    open(os.path.join(out, "check.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    for l in lines:
        print(" ", l)
    if any(lvl == "error" for lvl, _ in issues) and not force:
        raise SystemExit("static check errors: fix the score (or --force)")
    write_midi(sc, os.path.join(out, "score.mid"))
    stems, sr = render(sc, sound)
    for k, y in stems.items():
        sf.write(os.path.join(out, "stems", f"{k}.wav"), y, sr, subtype="PCM_16")
    y, gains, report, lufs = mix(sc, stems, sr)
    sf.write(os.path.join(out, "mix.wav"), y, sr, subtype="PCM_24")
    write_mp3(os.path.join(out, "mix.mp3"), y, sr)
    rep = [f"{sc.title}: {len(y) / sr:.1f} s, integrated {lufs:.1f} LUFS, peak -1.0 dBFS"]
    rep += [f"  {k:16s} role {role:8s} target {t:+5.1f} LU vs melody, gain {g:+6.1f} dB" for k, role, t, g in report]
    open(os.path.join(out, "mix.txt"), "w", encoding="utf-8").write("\n".join(rep) + "\n")
    print("\n".join(rep))
    print(f"wrote {out}")
    return out, sc


if __name__ == "__main__":
    args = sys.argv[1:]
    snd = "GeneralUser-GS.sf2"
    if "--sound" in args:
        i = args.index("--sound"); snd = args[i + 1]; del args[i:i + 2]
    force = "--force" in args
    build([a for a in args if a != "--force"][0], snd, force)
