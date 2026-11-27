"""Check every entry of compose.library.BEST: the file exists, which keys of the instrument's registry range
sound, and (melodic instruments) whether each note sounds at the pitch of its key (pYIN median f0, within half a
semitone; octave errors reported separately). Drum kits: only the keys in the instrument's drum_map.
Run with the core environment:  python -u dev/check_library.py [name ...]
"""
import os, sys
import numpy as np, librosa
from musicears.compose.instruments import REGISTRY
from musicears.compose.library import BEST, source
from musicears.compose import sfz
from musicears.compose.render import SR

UNPITCHED = {"timpani", "taiko", "drums", "room kit", "power kit", "jazz kit", "brush kit"}


def fundamental_present(seg, key):
    """The nominal fundamental of key is in the spectrum: at least 15 dB above the level at f0/2
    (where a note an octave lower would put energy) and within 45 dB of the strongest partial. Instruments with a
    weak fundamental (shamisen) make pitch trackers report octave jumps although the note sounds at its key."""
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))); fr = np.fft.rfftfreq(len(seg), 1 / SR)
    def lev(f):
        m = (fr > f * 2 ** (-0.5 / 12)) & (fr < f * 2 ** (0.5 / 12))
        return 20 * np.log10(spec[m].max() / spec.max() + 1e-9) if m.any() else -200.0
    f0 = 440 * 2 ** ((key - 69) / 12)
    return lev(f0) > -45 and lev(f0) - lev(f0 / 2) >= 15


def probe_sf2(path, bank, program, keys, spacing=1.0):
    import tinysoundfont
    syn = tinysoundfont.Synth(samplerate=SR)
    sid = syn.sfload(open(path, "rb").read())
    syn.program_select(0, sid, bank, program, False)
    out = []
    for k in keys:
        syn.noteon(0, k, 100)
        a = np.frombuffer(syn.generate_simple(int(0.5 * SR)), np.float32).reshape(-1, 2)
        syn.noteoff(0, k)
        b = np.frombuffer(syn.generate_simple(int((spacing - 0.5) * SR)), np.float32).reshape(-1, 2)
        out.append(np.vstack([a, b]).mean(axis=1))
    return out


def main():
    names = sys.argv[1:] or list(BEST)
    bad = 0
    for name in names:
        inst = REGISTRY[name]
        src = source(name)
        if src is None:
            print(f"{name:18s} MISSING {BEST[name][1]}"); bad += 1; continue
        keys = sorted(set(inst.drum_map.values())) if inst.drums else \
            [k for k in range(inst.lo, inst.hi + 1) if src["lo"] <= k <= src["hi"]]
        tr = src["transpose"]
        spacing = 1.0
        if src["kind"] == "sfz":
            r = sfz.probe_keys(src["path"], [k + tr for k in keys], spacing_s=spacing)
            y = {k: r[k + tr] for k in keys}
            segs = None
        else:
            segs = probe_sf2(src["path"], src["bank"], src["program"], keys, spacing)
            y = {k: (20 * np.log10(np.sqrt(np.mean(s ** 2)) + 1e-12), 0.0) for k, s in zip(keys, segs)}
        silent = [k for k in keys if y[k][0] < -70]
        cut = (inst.hi - inst.lo + 1) - len(keys) if not inst.drums else 0
        line = f"{name:18s} {len(keys) - len(silent):3d}/{len(keys)} keys sound" + (f" ({cut} outside the usable range)" if cut else "")
        if silent:
            line += f" (silent: {silent[:12]}{'...' if len(silent) > 12 else ''})"
        if name not in UNPITCHED and not inst.drums:
            # re-render to measure pitch: one note per key, pYIN on each
            if src["kind"] == "sfz":
                import mido, tempfile
                msgs = []
                for i, k in enumerate(keys):
                    msgs += [(i * spacing, mido.Message("note_on", note=k + tr, velocity=100)),
                             (i * spacing + 0.6, mido.Message("note_off", note=k + tr, velocity=0))]
                d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "work", "sfz_tmp"); os.makedirs(d, exist_ok=True)
                fd, mid = tempfile.mkstemp(suffix=".mid", dir=d); os.close(fd)
                sfz._midi(msgs, len(keys) * spacing + 1, mid)
                audio = sfz._render(src["path"], mid, int((len(keys) * spacing + 1) * SR)).mean(axis=1)
                os.remove(mid); os.remove(mid[:-4] + ".wav")
                segs = [audio[int(i * spacing * SR):int((i * spacing + 0.6) * SR)] for i in range(len(keys))]
            wrong, octave, tracker = [], [], []
            for k, s in zip(keys, segs):
                if k in silent:
                    continue
                f0, vf, _ = librosa.pyin(s[:int(0.6 * SR)], fmin=25, fmax=4200, sr=SR, frame_length=4096)
                f0 = f0[vf] if vf.any() else np.array([])
                if len(f0) < 5:
                    continue
                m = 69 + 12 * np.log2(np.median(f0) / 440)
                d_ = m - k
                if abs(d_) > 0.5:
                    if fundamental_present(s[int(0.05 * SR):int(0.55 * SR)], k):
                        tracker.append((k, round(float(d_), 1)))      # f0 trackers jump to strong harmonics
                    else:
                        (octave if abs(abs(d_) - 12) < 0.5 or abs(abs(d_) - 24) < 0.5 else wrong).append((k, round(float(d_), 1)))
            line += f"; wrong pitch: {len(wrong)}" + (f" {wrong[:6]}" if wrong else "")
            line += f"; wrong octave: {len(octave)}" + (f" {octave[:4]}" if octave else "")
            line += f"; tracker disagreed but the nominal fundamental is present: {len(tracker)}"
            bad += bool(wrong) + bool(octave)
        bad += len(silent) > 0.1 * len(keys)
        print(line, flush=True)
    print("problems:", bad)


if __name__ == "__main__":
    main()
