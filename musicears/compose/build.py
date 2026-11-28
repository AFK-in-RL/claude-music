"""Build a piece: run its Python score file, check, export MIDI, render stems, mix, write audio.

  python -u -m musicears.compose.build <piece.py> [--sound best|perf|FILE.sf2] [--force] [--out DIR]

The piece file defines `def score() -> Score`. Outputs go next to it, in <piece stem>.out/ (or --out DIR):
  score.mid, check.txt, stems/<part>.wav (16-bit), mix.wav (24-bit), mix.mp3, mix.txt (gains, loudness and the
  sound source of every part), sections.txt (per section: mix loudness, melody parts, loudest other parts and
  texture notes; see sections.py).
--sound perf (the default) plays each instrument from the sampled libraries in compose/library.py where they
are installed and suitable, with the orchestral performance patches (velocity sets the attack, dynamics go to
the instrument; library.source), otherwise from the General MIDI SoundFont; --sound best uses the sustain +
staccato patches instead (softer attacks, the harmony read more clearly by the listening models);
--sound FILE.sf2 uses that SoundFont for every part. Errors from the static checks stop the build unless --force is given.
"""
import os, re, runpy, sys
import numpy as np, soundfile as sf
from .check import check
from .export import write_midi
from .render import render_sources
from .mix import mix, write_mp3
from .sections import section_report, format_report


def out_dir(piece_path, out=None):
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(os.path.basename(piece_path))[0])
    return os.path.abspath(out) if out else os.path.join(os.path.dirname(os.path.abspath(piece_path)), stem + ".out")


# the default sound set: perf since 2026-11-28 (the listener of a brass-band march preferred it to best:
# the band sounded stronger); listeners differ, so best stays one flag away
DEFAULT_SOUND = "perf"


def build(piece_path, sound=DEFAULT_SOUND, force=False, out=None):
    piece_path = os.path.abspath(piece_path)
    sc = runpy.run_path(piece_path)["score"]()
    out = out_dir(piece_path, out); os.makedirs(os.path.join(out, "stems"), exist_ok=True)
    issues = check(sc)
    lines = [f"{lvl.upper():5s} {msg}" for lvl, msg in issues]
    open(os.path.join(out, "check.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    for l in lines:
        print(" ", l)
    if any(lvl == "error" for lvl, _ in issues) and not force:
        raise SystemExit("static check errors: fix the score (or --force)")
    write_midi(sc, os.path.join(out, "score.mid"))
    stems, sr, used = render_sources(sc, sound)
    for k, y in stems.items():
        sf.write(os.path.join(out, "stems", f"{k}.wav"), y, sr, subtype="PCM_16")
    y, gains, report, lufs = mix(sc, stems, sr)
    sf.write(os.path.join(out, "mix.wav"), y, sr, subtype="PCM_24")
    write_mp3(os.path.join(out, "mix.mp3"), y, sr)
    rep = [f"{sc.title}: {len(y) / sr:.1f} s, integrated {lufs:.1f} LUFS, peak -1.0 dBFS"]
    rep += [f"  {k:16s} role {role:8s} target {t:+5.1f} LU vs melody, gain {g:+6.1f} dB | {used[k]}" if t == t else
            f"  {k:16s} role {role:8s} gain of {sc.parts[k].mix_with}, gain {g:+6.1f} dB | {used[k]}"
            for k, role, t, g in report]
    open(os.path.join(out, "mix.txt"), "w", encoding="utf-8").write("\n".join(rep) + "\n")
    print("\n".join(rep))
    if sc.sections:
        sec = format_report(section_report(sc, stems, gains, sr, y))
        open(os.path.join(out, "sections.txt"), "w", encoding="utf-8").write(sec + "\n")
        print(sec)
    print(f"wrote {out}")
    return out, sc


if __name__ == "__main__":
    args = sys.argv[1:]
    opts = {}
    for flag in ("--sound", "--out"):
        if flag in args:
            i = args.index(flag); opts[flag] = args[i + 1]; del args[i:i + 2]
    force = "--force" in args
    build([a for a in args if a != "--force"][0], opts.get("--sound", DEFAULT_SOUND), force, opts.get("--out"))
