"""Virtual Playing Orchestra 'PERF' patches against the sustain + staccato setup now in compose/library.py.

PERF patches (by their authors' notes) combine the sustain and staccato samples: key velocity shortens the
attack, the mod wheel (CC1) raises the level (brass: also crossfades soft and loud recordings). Measured here,
per instrument, at a mid-range key:
  cc1 sweep     level (dB RMS 0.3-1.5 s) and spectral centroid of a held note at CC1 20 / 50 / 80 / 110 / 127
  attack        ms from note start to -6 dB of the note's peak, for velocity 40 / 80 / 120 (CC1 100)
  eighth/long   level of a 0.25 s note against a 1.5 s note (same velocity), PERF vs the current setup
                (sustain patch, staccato patch for notes up to library 'short' seconds)
Run with the core environment:  python -u dev/probe_perf.py [instrument ...]
"""
import os, sys, tempfile
import numpy as np, mido
from musicears.paths import SOUNDS, WORK
from musicears.compose import sfz
from musicears.compose.library import source
from musicears.compose.instruments import REGISTRY
from musicears.compose.render import SR

VPO = os.path.join(SOUNDS, "vpo", "Virtual-Playing-Orchestra3")
PERF = {"trumpet": "Brass/trumpet-SOLO-PERF.sfz", "trumpets": "Brass/trumpet-SEC-PERF.sfz",
        "horns": "Brass/french-horn-SEC-PERF.sfz", "trombones": "Brass/trombone-SEC-PERF.sfz",
        "tuba": "Brass/tuba-SOLO-PERF.sfz", "flutes": "Woodwinds/flute-SEC-PERF.sfz",
        "clarinets": "Woodwinds/clarinet-SEC-PERF.sfz", "violins": "Strings/1st-violin-SEC-PERF.sfz",
        "cellos": "Strings/cello-SEC-PERF.sfz"}


def render(path, msgs, total_s):
    d = os.path.join(WORK, "sfz_tmp"); os.makedirs(d, exist_ok=True)
    fd, m = tempfile.mkstemp(suffix=".mid", dir=d); os.close(fd)
    try:
        sfz._midi(msgs, total_s, m)
        return sfz._render(path, m, int(total_s * SR)).mean(axis=1)
    finally:
        for p in (m, m[:-4] + ".wav"):
            if os.path.exists(p):
                os.remove(p)


def note(key, vel, dur, cc1=None, t0=0.1):
    msgs = [] if cc1 is None else [(0.0, mido.Message("control_change", control=1, value=cc1))]
    return msgs + [(t0, mido.Message("note_on", note=key, velocity=vel)), (t0 + dur, mido.Message("note_off", note=key))]


def db(y):
    return 20 * np.log10(np.sqrt(np.mean(y.astype(np.float64) ** 2)) + 1e-12)


def centroid(y):
    S = np.abs(np.fft.rfft(y * np.hanning(len(y)))); f = np.fft.rfftfreq(len(y), 1 / SR)
    return float((S * f).sum() / (S.sum() + 1e-12))


def attack_ms(y, t0=0.1):
    n = int(0.005 * SR)
    env = np.sqrt(np.convolve(y.astype(np.float64) ** 2, np.ones(n) / n, "same"))
    i0 = int(t0 * SR); pk = env[i0:].max()
    return (np.argmax(env[i0:] >= pk * 10 ** (-6 / 20))) / SR * 1000


def main():
    names = sys.argv[1:] or list(PERF)
    for name in names:
        perf = os.path.join(VPO, PERF[name])
        inst = REGISTRY[name]; key = (inst.lo + inst.hi) // 2
        print(f"== {name} (key {key})")
        row = []
        for c in (20, 50, 80, 110, 127):
            y = render(perf, note(key, 90, 1.6, cc1=c), 2.5)
            seg = y[int(0.4 * SR):int(1.6 * SR)]
            row.append(f"cc{c}: {db(seg):6.1f} dB {centroid(seg):5.0f} Hz")
        print("  PERF cc1 sweep   " + " | ".join(row))
        row = []
        for v in (40, 80, 120):
            y = render(perf, note(key, v, 1.0, cc1=100), 2.0)
            row.append(f"vel {v}: {attack_ms(y):4.0f} ms")
        src = source(name)
        yc = render(src["path"], note(key, 90, 1.0), 2.0)
        print("  PERF attack      " + " | ".join(row) + f"   (current sustain patch, vel 90: {attack_ms(yc):4.0f} ms)")
        ye = render(perf, note(key, 100, 0.25, cc1=100), 1.5); yl = render(perf, note(key, 100, 1.5, cc1=100), 2.5)
        short_path = src["short"][0] if src.get("short") and 0.25 <= src["short"][1] + 1e-9 else src["path"]
        ce = render(short_path, note(key, 100, 0.25), 1.5); cl = render(src["path"], note(key, 100, 1.5), 2.5)
        pk = lambda y: 20 * np.log10(np.abs(y).max() + 1e-12)
        print(f"  eighth vs long   PERF {pk(ye) - pk(yl):+5.1f} dB peak   current {pk(ce) - pk(cl):+5.1f} dB peak"
              f"   (current eighth from {'staccato' if short_path != src['path'] else 'sustain'})")


if __name__ == "__main__":
    main()
