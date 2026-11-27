"""Attack delay of each library entry against the General MIDI SoundFont: time from note-on until the note's
envelope (10 ms RMS) first reaches -12 dB of its peak, median over 5 keys in the middle of the range, velocity 100.
Sampled sustain patches often start late (slow bow or breath attack, or silence at the start of the sample);
the build can start such notes early by the measured difference.
Run with the core environment:  python -u dev/check_latency.py [name ...]
"""
import os, sys, tempfile
import numpy as np, mido, tinysoundfont
from musicears.compose.instruments import REGISTRY
from musicears.compose.library import BEST, source
from musicears.compose import sfz
from musicears.compose.render import SR
from musicears.paths import soundfont, WORK


def onset_ms(y, thr_db=-12.0):
    n = int(0.01 * SR)
    e = np.sqrt(np.convolve(y ** 2, np.ones(n) / n, "same"))
    if e.max() <= 0:
        return np.nan
    i = np.argmax(e >= e.max() * 10 ** (thr_db / 20))
    return 1000 * i / SR


def main():
    names = sys.argv[1:] or list(BEST)
    gm = open(soundfont(), "rb").read()
    for name in names:
        inst, src = REGISTRY[name], source(name)
        if src is None:
            continue
        mid_k = (max(inst.lo, src["lo"]) + min(inst.hi, src["hi"])) // 2
        keys = sorted(set(inst.drum_map.values()))[:5] if inst.drums else [mid_k - 7, mid_k - 3, mid_k, mid_k + 3, mid_k + 7]
        lib, ref = [], []
        for k in keys:
            if src["kind"] == "sfz":
                d = os.path.join(WORK, "sfz_tmp"); os.makedirs(d, exist_ok=True)
                fd, m = tempfile.mkstemp(suffix=".mid", dir=d); os.close(fd)
                sfz._midi([(0.0, mido.Message("note_on", note=k + src["transpose"], velocity=100)),
                           (1.0, mido.Message("note_off", note=k + src["transpose"], velocity=0))], 1.5, m)
                y = sfz._render(src["path"], m, int(1.5 * SR)).mean(axis=1)
                os.remove(m); os.remove(m[:-4] + ".wav")
            else:
                syn = tinysoundfont.Synth(samplerate=SR); sid = syn.sfload(open(src["path"], "rb").read())
                syn.program_select(0, sid, src["bank"], src["program"], False); syn.noteon(0, k, 100)
                y = np.frombuffer(syn.generate_simple(int(1.5 * SR)), np.float32).reshape(-1, 2).mean(axis=1)
            lib.append(onset_ms(y))
            syn = tinysoundfont.Synth(samplerate=SR); sid = syn.sfload(gm)
            syn.program_select(0, sid, inst.bank, inst.program, inst.drums); syn.noteon(0, k, 100)
            ref.append(onset_ms(np.frombuffer(syn.generate_simple(int(1.5 * SR)), np.float32).reshape(-1, 2).mean(axis=1)))
        print(f"{name:18s} library {np.nanmedian(lib):6.0f} ms   General MIDI {np.nanmedian(ref):6.0f} ms   "
              f"difference {np.nanmedian(lib) - np.nanmedian(ref):+6.0f} ms   (per key {[round(x) for x in lib]})", flush=True)


if __name__ == "__main__":
    main()
