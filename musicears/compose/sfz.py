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
import os, re, shutil, subprocess, tempfile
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


DELAY_RANDOM = re.compile(rb"\bdelay_random\s*=\s*\S+")


def prepared(sfz_path):
    """A path sfizz loads and renders correctly. When the SFZ needs either fix below, a rewritten copy is written
    next to it as _musicears_<name> (same folder, so relative sample and #include paths still resolve):
    - ARIA bank defines. Some libraries (Karoryfer's, made for the ARIA/sforzando players) leave variables such
      as $sample_dir to be defined by the player from an ARIA bank file (<Define name=... value=.../>); sfizz
      does not read those files, finds no samples and renders silence. If such a bank file exists up to three
      folders above the SFZ, the copy #defines the variables first.
    - delay_random removed. With regions that start after a random delay (Virtual Playing Orchestra uses
      delay_random=0.012 in almost every patch, to imitate a player's timing), sfizz_render leaves some voices
      sounding after their note-off: a bass trombone F3 rang on through a 30 s rest until the part's next
      notes. Four notes reproduce it (dev/check_stuck_notes.py); without the opcode it does not happen. The
      timing randomness is applied anyway by render.events (Part.humanize_ms), so nothing is lost."""
    import glob
    d = os.path.dirname(os.path.abspath(sfz_path))
    defines = {}
    for up in range(4):
        base = os.path.abspath(os.path.join(d, *([".."] * up)))
        for bank in glob.glob(os.path.join(base, "*.bank.xml")):
            for k, v in re.findall(r'<Define\s+name="(\$\w+)"\s+value="([^"]*)"', open(bank, encoding="utf-8", errors="replace").read()):
                defines.setdefault(k, v)     # textual substitution into the SFZ: paths stay relative to the SFZ
        if defines:
            break
    src = open(sfz_path, "rb").read()             # bytes: sample paths keep whatever encoding the library used
    delayed = bool(DELAY_RANDOM.search(src))
    if not defines and not delayed:
        return sfz_path
    body = DELAY_RANDOM.sub(b"", src) if delayed else f'#include "{os.path.basename(sfz_path)}"\n'.encode("utf-8")
    data = "".join(f"#define {k} {v}\n" for k, v in defines.items()).encode("utf-8") + body
    wrapper = os.path.join(d, "_musicears_" + os.path.basename(sfz_path))
    if not os.path.exists(wrapper) or open(wrapper, "rb").read() != data:
        with open(wrapper + ".tmp", "wb") as f:
            f.write(data)
        os.replace(wrapper + ".tmp", wrapper)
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


def render_part_sfz(score, part, total, sfz_path, transpose=0, lo=0, hi=127, silent=(), short=None, keymap=None):
    """transpose: semitones added to every key sent (a library mapped at written pitch); lo/hi: the library's
    usable sounding range; silent: keys the library does not play (drum kits). Notes outside the range or on a
    silent key raise SfzUnsupported, so the part falls back to the SoundFont. short: (staccato SFZ, seconds):
    notes sounding no longer than that are played from the staccato patch (offline articulation switching).
    keymap: {score key: library key} for percussion libraries laid out differently from General MIDI; a key it
    does not list raises SfzUnsupported."""
    if keymap:
        miss = sorted({n.pitch for n in part.notes if n.pitch not in keymap})
        if miss:
            raise SfzUnsupported(f"{part.name}: keys {miss[:6]} have no sound in this library's key map")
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
    # which notes are short: pair each note-on with the next note-off of the same key (events are sorted, and at
    # equal times a note-off comes before a note-on), so the humanised sounding length is known
    is_short = {}
    if short:
        pend = {}
        for i, (smp, _, kind, a, b) in enumerate(ev):
            if kind == "on":
                pend.setdefault(a, []).append(i)
            elif kind == "off" and pend.get(a):
                j = pend[a].pop(0)
                is_short[i] = is_short[j] = (smp - ev[j][0]) / SR <= short[1]
    long_msgs, short_msgs, expr = [], [], [(0, 127)]
    for i, (smp, _, kind, a, b) in enumerate(ev):
        t = smp / SR
        dest = short_msgs if is_short.get(i) else long_msgs
        if kind in ("on", "off") and keymap:
            a = keymap[int(a)]
        if kind == "on":
            dest.append((t, mido.Message("note_on", note=int(a) + transpose, velocity=int(b))))
        elif kind == "off":
            dest.append((t, mido.Message("note_off", note=int(a) + transpose, velocity=0)))
        elif kind == "bend":
            m = mido.Message("pitchwheel", pitch=int(np.clip(round(a / 2 * 8191), -8192, 8191)))
            long_msgs.append((t, m)); short_msgs.append((t, m))
        elif kind == "cc":
            if a == 11:
                expr.append((smp, int(b)))
            else:
                m = mido.Message("control_change", control=int(a), value=int(b))
                long_msgs.append((t, m)); short_msgs.append((t, m))
    y = np.zeros((total, 2), np.float32)
    for path, msgs in ((sfz_path, long_msgs), (short[0] if short else None, short_msgs)):
        if path is None or not any(m.type == "note_on" for _, m in msgs):
            continue
        d = os.path.join(WORK, "sfz_tmp"); os.makedirs(d, exist_ok=True)
        fd, mid = tempfile.mkstemp(suffix=".mid", dir=d); os.close(fd)
        try:
            _midi(msgs, total / SR, mid)
            y += _render(path, mid, total)
        finally:
            for p in (mid, mid[:-4] + ".wav"):
                if os.path.exists(p):
                    os.remove(p)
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
