"""Render a part through an SFZ instrument with sfizz_render (sfizz, BSD-2-Clause; ext/sounds/sfizz on Windows,
or sfizz_render on PATH elsewhere).

The part's events (render.events: humanised note times and velocities, pitch bends) are written to a one-track
MIDI file at 1 ms per tick and rendered offline. Dynamics (CC11) are applied afterwards as a gain curve, gain =
(cc/127)^2 (the General MIDI expression curve), because SFZ instruments differ in whether they answer CC11.
Pitch bends must stay within the SFZ default range of +-2 semitones, and SFZ parts cannot change patch; parts
that need either are rendered from the SoundFont instead (see library.py).

  render_part_sfz(score, part, total, sfz_path) -> stereo float32 [total x 2] at render.SR
  probe_keys(sfz_path, keys) -> {key: (rms dB, spectral centroid Hz)}   (one hit per key, for mapping checks)
"""
import os, shutil, subprocess, tempfile
import numpy as np, soundfile as sf, mido
from musicears.paths import SOUNDS, WORK
from .render import events, SR

TICKS_PER_S = 1000            # MIDI ticks per second: tempo 1 beat/s at 1000 ticks per beat


class SfzUnsupported(ValueError):
    """The part needs something the SFZ path does not do (patch changes, bends beyond +-2 semitones)."""


def sfizz_exe():
    p = os.path.join(SOUNDS, "sfizz", "bin", "Release", "sfizz_render.exe")
    if os.name == "nt" and os.path.exists(p):
        return p
    q = shutil.which("sfizz_render") or shutil.which("sfizz-render")
    if q:
        return q
    raise FileNotFoundError("sfizz_render not found: run setup_sounds.py (Windows) or install sfizz")


def _midi(msgs, end_s, path):
    """msgs: [(seconds, mido.Message)] -> one-track MIDI file, 1 tick = 1 ms, ending at end_s."""
    mf = mido.MidiFile(ticks_per_beat=TICKS_PER_S)
    tr = mido.MidiTrack(); mf.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=1_000_000, time=0))
    now = 0
    for t, m in sorted(msgs, key=lambda x: x[0]):
        tick = int(round(t * TICKS_PER_S))
        tr.append(m.copy(time=max(0, tick - now))); now = max(now, tick)
    tr.append(mido.MetaMessage("end_of_track", time=max(0, int(round(end_s * TICKS_PER_S)) - now)))
    mf.save(path)


def prepared(sfz_path):
    """A path sfizz can load. Some libraries (Karoryfer's, made for the ARIA/sforzando players) leave variables
    such as $sample_dir to be defined by the player from an ARIA bank file (<Define name=... value=.../>); sfizz
    does not read those files, finds no samples and renders silence. If such a bank file exists up to three
    folders above the SFZ, write a wrapper next to the SFZ that #defines the variables and #includes it."""
    import glob, re
    d = os.path.dirname(os.path.abspath(sfz_path))
    defines = {}
    for up in range(4):
        base = os.path.abspath(os.path.join(d, *([".."] * up)))
        for bank in glob.glob(os.path.join(base, "*.bank.xml")):
            for k, v in re.findall(r'<Define\s+name="(\$\w+)"\s+value="([^"]*)"', open(bank, encoding="utf-8", errors="replace").read()):
                defines.setdefault(k, v)     # textual substitution into the SFZ: paths stay relative to the SFZ
        if defines:
            break
    if not defines:
        return sfz_path
    wrapper = os.path.join(d, "_musicears_" + os.path.basename(sfz_path))
    text = "".join(f"#define {k} {v}\n" for k, v in defines.items()) + f'#include "{os.path.basename(sfz_path)}"\n'
    if not os.path.exists(wrapper) or open(wrapper, encoding="utf-8").read() != text:
        open(wrapper, "w", encoding="utf-8").write(text)
    return wrapper


def _render(sfz_path, mid, total):
    sfz_path = prepared(sfz_path)
    out = mid[:-4] + ".wav"
    r = subprocess.run([sfizz_exe(), "--sfz", sfz_path, "--midi", mid, "--wav", out, "-s", str(SR), "--use-eot"],
                       capture_output=True, text=True, timeout=1800)
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError(f"sfizz_render failed on {sfz_path}: {(r.stderr or r.stdout)[-800:]}")
    y, sr = sf.read(out, dtype="float32", always_2d=True)
    if sr != SR:
        raise RuntimeError(f"sfizz_render wrote {sr} Hz, expected {SR}")
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    y = y[:total] if len(y) >= total else np.vstack([y, np.zeros((total - len(y), 2), np.float32)])
    return np.ascontiguousarray(y[:, :2])


def render_part_sfz(score, part, total, sfz_path, transpose=0, lo=0, hi=127, silent=(), lead_ms=0):
    """transpose: semitones added to every key sent (a library mapped at written pitch); lo/hi: the library's
    usable sounding range; silent: keys the library does not play (drum kits). Notes outside the range or on a
    silent key raise SfzUnsupported, so the part falls back to the SoundFont. lead_ms: how much later than the
    General MIDI sound this library's notes speak (dev/check_latency.py); the rendered part is advanced by it."""
    if part.programs:
        raise SfzUnsupported(f"{part.name}: patch changes need the SoundFont renderer")
    out_of = sorted({n.pitch for n in part.notes if not lo <= n.pitch <= hi})
    if out_of and not part.instrument.drums:
        raise SfzUnsupported(f"{part.name}: notes {out_of[:6]} outside the library's range {lo}-{hi}")
    mute = sorted({n.pitch for n in part.notes if n.pitch in set(silent)})
    if mute:
        raise SfzUnsupported(f"{part.name}: keys {mute[:6]} are silent in this library")
    ev, bend_range = events(score, part)
    if bend_range > 2:
        raise SfzUnsupported(f"{part.name}: bends of {bend_range} semitones exceed the SFZ default of 2")
    msgs, expr = [], [(0, 127)]
    for smp, _, kind, a, b in ev:
        t = smp / SR
        if kind == "on":
            msgs.append((t, mido.Message("note_on", note=int(a) + transpose, velocity=int(b))))
        elif kind == "off":
            msgs.append((t, mido.Message("note_off", note=int(a) + transpose, velocity=0)))
        elif kind == "bend":
            msgs.append((t, mido.Message("pitchwheel", pitch=int(np.clip(round(a / 2 * 8191), -8192, 8191)))))
        elif kind == "cc":
            if a == 11:
                expr.append((smp, int(b)))
            else:
                msgs.append((t, mido.Message("control_change", control=int(a), value=int(b))))
    d = os.path.join(WORK, "sfz_tmp"); os.makedirs(d, exist_ok=True)
    fd, mid = tempfile.mkstemp(suffix=".mid", dir=d); os.close(fd)
    try:
        _midi(msgs, total / SR, mid)
        y = _render(sfz_path, mid, total)
    finally:
        for p in (mid, mid[:-4] + ".wav"):
            if os.path.exists(p):
                os.remove(p)
    if lead_ms > 0:                        # slow-speaking samples: move the whole part earlier
        L = int(round(lead_ms / 1000 * SR))
        y = np.vstack([y[L:], np.zeros((L, 2), np.float32)])
    # expression as a step curve between CC11 events (dyn() writes dense ramps, so steps are small)
    expr.sort()
    g = np.ones(total, np.float32)
    for (s0, v), (s1, _) in zip(expr, expr[1:] + [(total, None)]):
        g[min(s0, total):min(s1, total)] = (v / 127.0) ** 2
    return y * g[:, None]


def probe_keys(sfz_path, keys, vel=100, spacing_s=1.5):
    """Render one hit per key and measure each: {key: (rms dB, spectral centroid Hz)}; -inf dB = silent key."""
    msgs = []
    for i, k in enumerate(keys):
        msgs += [(i * spacing_s, mido.Message("note_on", note=k, velocity=vel)),
                 (i * spacing_s + 0.5, mido.Message("note_off", note=k, velocity=0))]
    total = int((len(keys) * spacing_s + 1) * SR)
    d = os.path.join(WORK, "sfz_tmp"); os.makedirs(d, exist_ok=True)
    fd, mid = tempfile.mkstemp(suffix=".mid", dir=d); os.close(fd)
    try:
        _midi(msgs, total / SR, mid)
        y = _render(sfz_path, mid, total).mean(axis=1)
    finally:
        for p in (mid, mid[:-4] + ".wav"):
            if os.path.exists(p):
                os.remove(p)
    out = {}
    for i, k in enumerate(keys):
        seg = y[int(i * spacing_s * SR):int((i * spacing_s + 1.2) * SR)]
        rms = np.sqrt(np.mean(seg ** 2))
        if rms < 1e-6:
            out[k] = (-np.inf, 0.0); continue
        spec = np.abs(np.fft.rfft(seg)); fr = np.fft.rfftfreq(len(seg), 1 / SR)
        out[k] = (20 * np.log10(rms), float((spec * fr).sum() / spec.sum()))
    return out
