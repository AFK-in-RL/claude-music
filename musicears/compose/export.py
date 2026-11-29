"""Standard MIDI file export (type 1): conductor track with tempo (ramps stepped every 1/8 beat), meter and key;
one track per part with patch changes, CC11 curves, pitch-bend scoops/falls and notes. Swing and humanize are
applied exactly as in rendering, so the MIDI matches the audio.

Every part gets a channel of its own, so its patch, expression (CC11) and bends never act on another part: 15
pitched channels (all but 10) and the drum channel 10 per MIDI port. Parts beyond that, and every drum part after
the first, go to further ports, named by a MIDI-port meta event at the start of their track (the standard way
to address more than 16 channels in one file; DAWs map each port to its own set of channels)."""
import mido
import numpy as np
from .render import events, SR

TPB = 480
_KEYS = {"C": "C", "C#": "C#", "Db": "Db", "D": "D", "D#": "Eb", "Eb": "Eb", "E": "E", "F": "F", "F#": "F#", "Gb": "Gb",
         "G": "G", "G#": "Ab", "Ab": "Ab", "A": "A", "A#": "Bb", "Bb": "Bb", "B": "B"}


def _key_sig(key):
    tonic, mode = key.split()[0], key.split()[1] if len(key.split()) > 1 else "major"
    t = _KEYS.get(tonic, tonic)
    if mode in ("minor", "aeolian", "harmonic_minor", "melodic_minor"):
        return t + "m"
    if mode == "major":
        return t
    return None  # modal / Japanese scales: no standard key signature


def write_midi(score, path):
    mf = mido.MidiFile(type=1, ticks_per_beat=TPB, charset="utf-8")   # titles and track names in any script
    cond = mido.MidiTrack(); mf.tracks.append(cond)
    cond.append(mido.MetaMessage("track_name", name=score.title, time=0))
    msgs = []
    # tempo: constant segments as-is; ramps stepped every 1/8 beat
    pts = score.tempo_pts
    for i, (b, bpm, _) in enumerate(pts):
        nxt = pts[i + 1] if i + 1 < len(pts) else None
        if nxt is not None and nxt[2]:
            for x in np.arange(b, nxt[0], 0.125):
                bpm_x = bpm + (nxt[1] - bpm) * (x - b) / (nxt[0] - b)
                msgs.append((int(round(x * TPB)), mido.MetaMessage("set_tempo", tempo=int(60e6 / bpm_x))))
        else:
            msgs.append((int(round(b * TPB)), mido.MetaMessage("set_tempo", tempo=int(60e6 / bpm))))
    for b, (num, den) in score.meter_pts:
        msgs.append((int(round(b * TPB)), mido.MetaMessage("time_signature", numerator=num, denominator=den)))
    for b, key in score.key_pts:
        ks = _key_sig(key)
        if ks:
            msgs.append((int(round(b * TPB)), mido.MetaMessage("key_signature", key=ks)))
    for b, name in [(b, n) for n, b in score.sections]:
        msgs.append((int(round(b * TPB)), mido.MetaMessage("marker", text=name)))
    _flush(cond, msgs)
    # seconds -> ticks needs the inverse tempo map: tabulate sec(beat) finely and interpolate
    grid = np.arange(0, score.end + 8, 1 / 64)
    secs = np.array([score.sec(b) for b in grid])
    to_tick = lambda smp: int(round(np.interp(smp / SR, secs, grid) * TPB))
    chans = [c for c in range(16) if c != 9]
    n_pitched = n_drums = 0
    for p in score.parts.values():
        if not p.notes:
            continue
        if p.instrument.drums:
            port, ch = n_drums, 9; n_drums += 1
        else:
            port, i = divmod(n_pitched, len(chans)); ch = chans[i]; n_pitched += 1
        if port > 127:
            raise ValueError("more than 128 MIDI ports needed")
        tr = mido.MidiTrack(); mf.tracks.append(tr)
        tr.append(mido.MetaMessage("track_name", name=p.name, time=0))
        tr.append(mido.MetaMessage("midi_port", port=port, time=0))
        msgs = [(0, mido.Message("program_change", channel=ch, program=p.instrument.program))]
        ev, rng_semi = events(score, p)
        for smp, _, kind, a, b in ev:
            t = to_tick(smp)
            if kind == "on":
                msgs.append((t, mido.Message("note_on", channel=ch, note=a, velocity=b)))
            elif kind == "off":
                msgs.append((t, mido.Message("note_off", channel=ch, note=a, velocity=0)))
            elif kind == "cc":
                msgs.append((t, mido.Message("control_change", channel=ch, control=a, value=b)))
            elif kind == "bend":
                msgs.append((t, mido.Message("pitchwheel", channel=ch, pitch=int(np.clip(a / rng_semi * 8191, -8192, 8191)))))
            elif kind == "bendrange":  # RPN 0 = pitch-bend sensitivity
                for c, v in ((101, 0), (100, 0), (6, int(a)), (38, 0)):
                    msgs.append((t, mido.Message("control_change", channel=ch, control=c, value=v)))
            elif kind == "program" and not p.instrument.drums:
                msgs.append((t, mido.Message("program_change", channel=ch, program=a.program)))
        _flush(tr, msgs)
    mf.save(path)


def _flush(track, msgs):
    msgs.sort(key=lambda x: x[0])
    now = 0
    for t, m in msgs:
        track.append(m.copy(time=max(0, t - now))); now = max(now, t)
