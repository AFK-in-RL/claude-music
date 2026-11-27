"""Second, independent pitch check for library entries: render the same keys from the SFZ and from the General
MIDI SoundFont (same instrument), take each note's time-averaged constant-Q spectrum (semitone bins) and find
the shift in semitones that best aligns the two (cross-correlation over -30..30). A consistent nonzero shift
means the library maps keys at a transposed (written) pitch.
Run with the core environment:  python -u dev/check_transpose.py <name> [keys ...]
"""
import os, sys, tempfile
import numpy as np, librosa, mido, tinysoundfont
from musicears.compose.instruments import REGISTRY
from musicears.compose.library import source
from musicears.compose import sfz
from musicears.compose.render import SR
from musicears.paths import soundfont, WORK


def cqt_profile(seg):
    C = np.abs(librosa.cqt(seg, sr=SR, fmin=librosa.note_to_hz("C0"), n_bins=108, bins_per_octave=12, hop_length=512))
    p = np.log1p(C.mean(axis=1) * 100)
    return p - p.mean()


def main():
    name = sys.argv[1]
    inst = REGISTRY[name]
    keys = [int(k) for k in sys.argv[2:]] or list(range(inst.lo, inst.hi + 1, 3))
    src = source(name)
    msgs = []
    for i, k in enumerate(keys):
        msgs += [(i * 1.0, mido.Message("note_on", note=k + src["transpose"], velocity=100)), (i * 1.0 + 0.6, mido.Message("note_off", note=k + src["transpose"]))]
    if src["kind"] == "sfz":
        d = os.path.join(WORK, "sfz_tmp"); os.makedirs(d, exist_ok=True)
        fd, mid = tempfile.mkstemp(suffix=".mid", dir=d); os.close(fd)
        sfz._midi(msgs, len(keys) + 1, mid)
        a = sfz._render(src["path"], mid, int((len(keys) + 1) * SR)).mean(axis=1)
        os.remove(mid); os.remove(mid[:-4] + ".wav")
    else:                                     # sampled SoundFont: same note timing through TinySoundFont
        ls = tinysoundfont.Synth(samplerate=SR); lid = ls.sfload(open(src["path"], "rb").read())
        ls.program_select(0, lid, src["bank"], src["program"], False)
        parts = []
        for k in keys:
            ls.noteon(0, k + src["transpose"], 100)
            parts.append(np.frombuffer(ls.generate_simple(int(0.6 * SR)), np.float32).reshape(-1, 2).mean(axis=1))
            ls.noteoff(0, k + src["transpose"])
            parts.append(np.frombuffer(ls.generate_simple(int(0.4 * SR)), np.float32).reshape(-1, 2).mean(axis=1))
        a = np.concatenate(parts + [np.zeros(SR, np.float32)])
    syn = tinysoundfont.Synth(samplerate=SR); sid = syn.sfload(open(soundfont(), "rb").read())
    syn.program_select(0, sid, inst.bank, inst.program, False)
    shifts = []
    for i, k in enumerate(keys):
        syn.noteon(0, k, 100)
        g = np.frombuffer(syn.generate_simple(int(0.6 * SR)), np.float32).reshape(-1, 2).mean(axis=1)
        syn.noteoff(0, k); syn.generate_simple(int(0.4 * SR))
        s = a[int(i * SR):int((i + 0.6) * SR)]
        if np.sqrt(np.mean(s ** 2)) < 1e-5:
            shifts.append((k, None)); continue
        ps, pg = cqt_profile(s), cqt_profile(g)
        best = max(range(-30, 31), key=lambda sh: float(np.dot(np.roll(pg, sh)[30:-30], ps[30:-30])))
        shifts.append((k, best))
    print(f"{name}: shift of the library note against the General MIDI note, per key: {shifts}")
    vals = [s for _, s in shifts if s is not None]
    if vals:
        print(f"  median shift {int(np.median(vals))} semitones ({sum(v == np.median(vals) for v in vals)}/{len(vals)} keys agree)")


if __name__ == "__main__":
    main()
