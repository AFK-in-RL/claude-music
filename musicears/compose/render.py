"""Render each part of a Score to its own stereo stem with a SoundFont (TinySoundFont).

Order of operations per note: swing (beat domain) -> humanize (seeded per part) -> tempo map (seconds).
Controller curves (CC11 expression), patch changes and pitch-bend scoops/falls are rendered sample-accurately
between events; at equal times the order is patch, controller, bend, note-off, note-on (so repeated notes re-strike).
"""
import os, zlib
import numpy as np
import tinysoundfont
from ..paths import soundfont, SOUNDS

SR = 44100
TAIL_S = 3.0


def swing_beat(b, ratio):
    """Move eighth-note offbeats: within each beat, 0..0.5 maps to 0..ratio and 0.5..1 to ratio..1."""
    if ratio is None or abs(ratio - 0.5) < 1e-9:
        return b
    k = np.floor(b + 1e-9); f = b - k
    return k + (f * ratio / 0.5 if f < 0.5 else ratio + (f - 0.5) * (1 - ratio) / 0.5)


def _rng(score, part):
    return np.random.default_rng((score.seed * 1000003 + zlib.crc32(part.name.encode())) & 0xFFFFFFFF)


AUTO_LEGATO_S = 0.1   # longer than the performance patches' attacks at velocities from 60 (26-90 ms)


def events(score, part):
    """Absolute-time event list for one part: (sample, order, kind, a, b)."""
    ratio = part.swing if part.swing is not None else score.swing
    rng = _rng(score, part)
    ev = []
    bend_range = 2
    bends = [n for n in part.notes if n.scoop or n.fall]
    if bends:
        if not part.instrument.mono:
            raise ValueError(f"{part.name}: scoops/falls need a monophonic instrument (pitch bend affects every note)")
        bend_range = int(min(12, max(2, np.ceil(max(max(abs(n.scoop), abs(n.fall)) for n in bends)))))
        ev.append((0, 1, "bendrange", bend_range, 0))
    # legato: in a one-note part a note followed by the next within 1/16 beat of its written end is held into
    # the next one, so the line does not dip while the next note speaks (connected notes of a horn tune dipped
    # a median 9 dB with the sustain patches, 4.9 dB with the performance ones, 2.2 dB held 0.1 s longer).
    # part.legato None (default): AUTO_LEGATO_S, only after notes of a beat or longer (short notes and
    # repeated notes stay detached, as players tongue them); 0: off; a value: every connected note.
    nxt = {}
    overlap = AUTO_LEGATO_S if part.legato is None else part.legato
    if overlap and part.instrument.mono and not part.instrument.drums:
        ordered = sorted(part.notes, key=lambda n: n.beat)
        for a, b in zip(ordered, ordered[1:]):
            if (0 <= b.beat - (a.beat + a.dur) <= 1 / 16 and b.pitch != a.pitch
                    and (part.legato is not None or a.dur >= 1)):
                nxt[id(a)] = b.beat
    for n in part.notes:
        on_b = swing_beat(n.beat, ratio)
        off_b = swing_beat(nxt[id(n)] if id(n) in nxt else n.beat + n.dur * n.sound, ratio)
        jitter = float(np.clip(rng.normal(0, part.humanize_ms / 1000), -2.5 * part.humanize_ms / 1000, 2.5 * part.humanize_ms / 1000))
        t_on = max(0.0, score.sec(on_b) + jitter)
        t_off = max(t_on + 0.01, score.sec(off_b) + jitter + (overlap if id(n) in nxt else 0.0))
        vel = int(np.clip(round(n.vel + rng.normal(0, part.humanize_vel)), 1, 127))
        s_on, s_off = int(t_on * SR), int(t_off * SR)
        if n.scoop:
            glide = min(0.3 * (t_off - t_on), 0.25)
            steps = max(2, int(glide / 0.01))
            for i in range(steps + 1):
                ev.append((s_on + int(i / steps * glide * SR), 2, "bend", n.scoop * (1 - i / steps), 0))
        ev.append((s_on, 4, "on", n.pitch, vel))
        if n.fall:
            glide = min(0.3 * (t_off - t_on), 0.3)
            steps = max(2, int(glide / 0.01))
            t0 = t_off - glide
            for i in range(steps + 1):
                ev.append((int((t0 + i / steps * glide) * SR), 2, "bend", n.fall * i / steps, 0))
        ev.append((s_off, 3, "off", n.pitch, 0))
        if n.fall:
            ev.append((s_off + 1, 2, "bend", 0.0, 0))
    for b, ctl, val in part.cc:
        ev.append((int(score.sec(swing_beat(b, ratio)) * SR), 1, "cc", ctl, int(np.clip(val, 0, 127))))
    for b, inst in part.programs:
        ev.append((max(0, int(score.sec(b) * SR) - 64), 0, "program", inst, 0))
    ev.sort(key=lambda e: (e[0], e[1]))
    return ev, bend_range


def render_part(score, part, total, sf_bytes, preset=None):
    """preset: (bank, program) overriding the instrument's General MIDI preset (a sampled SF2 library)."""
    syn = tinysoundfont.Synth(samplerate=SR)
    sfid = syn.sfload(sf_bytes, max_voices=128)
    inst = part.instrument
    bank, program = preset if preset else (inst.bank, inst.program)
    syn.program_select(0, sfid, bank, program, inst.drums)
    syn.control_change(0, 7, 100)
    syn.control_change(0, 11, 127)
    ev, rng_semi = events(score, part)
    out = np.zeros((total, 2), np.float32)
    pos = 0
    for smp, _, kind, a, b in ev:
        smp = min(max(smp, 0), total)
        if smp > pos:
            out[pos:smp] = np.frombuffer(syn.generate_simple(smp - pos), dtype=np.float32).reshape(-1, 2)
            pos = smp
        if kind == "on":
            syn.noteon(0, a, b)
        elif kind == "off":
            syn.noteoff(0, a)
        elif kind == "cc":
            syn.control_change(0, a, b)
        elif kind == "bend":
            syn.pitchbend(0, int(np.clip(8192 + a / rng_semi * 8192, 0, 16383)))
        elif kind == "bendrange":
            syn.pitchbend_range(0, float(a))
        elif kind == "program":
            syn.program_select(0, sfid, a.bank, a.program, a.drums)
    if pos < total:
        out[pos:] = np.frombuffer(syn.generate_simple(total - pos), dtype=np.float32).reshape(-1, 2)
    return out


def render(score, sound="GeneralUser-GS.sf2"):
    """Render every part; returns ({part name: stereo float32 array}, sample rate)."""
    stems, sr, _ = render_sources(score, sound)
    return stems, sr


def render_sources(score, sound="GeneralUser-GS.sf2"):
    """sound: a SoundFont file under ext/sounds, 'best' (the sampled libraries of compose.library where
    installed, the General MIDI SoundFont otherwise) or 'perf' (as best, with performance patches; library.source). Returns (stems, sample rate, {part: source used})."""
    from . import library, sfz
    gm = "GeneralUser-GS.sf2" if sound in ("best", "perf") else sound
    sf_bytes = open(soundfont(gm), "rb").read()
    total = int((score.sec(score.end) + TAIL_S) * SR)
    stems, used = {}, {}
    for name, p in score.parts.items():
        if not p.notes:
            continue
        src, y = library.source(p.instrument.name, sound), None
        if p.instrument.name == "singer":
            from .singer import render_singer
            y = render_singer(score, p, total)
            used[name] = (f"musicears.voicevox (VOICEVOX style {p.voice}, Japanese; credit 'VOICEVOX:<character>')"
                          if p.language == "Japanese" else f"musicears.sing (SoulX-Singer, voice {p.voice}, {p.language})")
        if y is None and src and src["kind"] == "sfz":
            try:
                y = sfz.render_part_sfz(score, p, total, src["path"], src["transpose"], src["lo"], src["hi"],
                                        src.get("silent", ()), src.get("short"), src.get("keymap"),
                                        src.get("expression", "gain"), src.get("vel_floor"), src.get("rewrite"),
                                        src.get("cc1_curve"))
                used[name] = "sfz " + os.path.relpath(src["path"], SOUNDS)
            except sfz.SfzUnsupported as e:
                used[name] = f"{gm} (instead of {os.path.basename(src['path'])}: {e})"
        elif y is None and src and src["kind"] == "sf2":
            out_of = sorted({n.pitch for n in p.notes if not src["lo"] <= n.pitch <= src["hi"]})
            why = "patch changes" if p.programs else f"notes {out_of[:6]} outside {src['lo']}-{src['hi']}" if out_of else None
            if why:
                used[name] = f"{gm} (instead of {os.path.basename(src['path'])}: {why})"
            else:
                y = render_part(score, p, total, open(src["path"], "rb").read(), preset=(src["bank"], src["program"]))
                used[name] = f"sf2 {os.path.relpath(src['path'], SOUNDS)} bank {src['bank']} program {src['program']}"
        if y is None:
            y = render_part(score, p, total, sf_bytes)
            used.setdefault(name, gm)
        stems[name] = y
    for name, y in stems.items():
        if not np.isfinite(y).all():
            raise RuntimeError(f"{name}: non-finite samples")
        if np.abs(y).max() < 1e-5:
            raise RuntimeError(f"{name}: rendered silence from {used[name]} (wrong program/bank or key range?)")
    return stems, SR, used
