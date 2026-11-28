"""Render/export/check tests (CPU only; needs the GeneralUser GS sound font in ext/sounds)."""
import mido
import numpy as np
import pytest
from musicears.compose import Score
from musicears.compose.render import render, SR, TAIL_S, swing_beat
from musicears.compose.export import write_midi
from musicears.compose.check import check


def tiny():
    s = Score("tiny", bpm=120, meter=(4, 4), seed=1)
    s.tempo(8, 60, ramp=True)
    m = s.part("fl", "flute", role="melody")
    m.line(0, "C5:1 D5:1 E5:1 F5:1 | G5:4")
    m.dyn(0, 8, "p", "f")
    d = s.part("dr", "drums", role="drums")
    d.line(0, "kick:1 snare:1 kick:1 snare:1 | kick:4")
    return s


def test_render_length_and_signal():
    s = tiny()
    stems, sr = render(s)
    assert sr == SR and set(stems) == {"fl", "dr"}
    n = len(stems["fl"])
    assert abs(n / SR - (s.sec(8) + TAIL_S)) < 0.01
    for y in stems.values():
        assert np.isfinite(y).all() and np.abs(y).max() > 1e-3


def test_midi_roundtrip(tmp_path):
    s = tiny()
    p = tmp_path / "t.mid"
    write_midi(s, str(p))
    mf = mido.MidiFile(str(p))
    ons = [m for tr in mf.tracks for m in tr if m.type == "note_on" and m.velocity > 0]
    assert len(ons) == 5 + 5
    tempos = [m for m in mf.tracks[0] if m.type == "set_tempo"]
    assert len(tempos) > 10            # the 120 -> 60 ramp is stepped every 1/8 beat
    assert any(m.type == "time_signature" and m.numerator == 4 for m in mf.tracks[0])


def test_midi_many_parts_get_their_own_channels(tmp_path):
    """A massed band: 20 pitched parts and 3 drum parts. Each part's track has its own (port, channel), so the
    CC11 curves of different parts never share a channel."""
    s = Score("band", bpm=120, meter=(4, 4), seed=1)
    for i in range(20):
        p = s.part(f"p{i}", "trumpet"); p.line(0, "C5:1"); p.dyn(0, 1, "p", "f")
    for i in range(3):
        s.part(f"d{i}", "orchestra kit", role="drums").line(0, "bass_drum:1")
    path = tmp_path / "band.mid"
    write_midi(s, str(path))
    seen = set()
    for tr in mido.MidiFile(str(path)).tracks[1:]:
        port = next(m.port for m in tr if m.type == "midi_port")
        chans = {m.channel for m in tr if not m.is_meta}
        assert len(chans) == 1
        key = (port, chans.pop())
        assert key not in seen, key
        seen.add(key)
    assert len(seen) == 23 and sum(1 for _, c in seen if c == 9) == 3


def test_swing_map():
    assert swing_beat(1.5, 2 / 3) == pytest.approx(1 + 2 / 3) and swing_beat(2.0, 2 / 3) == pytest.approx(2.0)
    assert swing_beat(1.25, 2 / 3) == pytest.approx(1 + 1 / 3)


def test_checks_can_fire():
    s = Score("bad")
    f = s.part("fl", "flute", role="melody")
    f.add(0, 2, "C5"); f.add(1, 2, "E5")            # one-note instrument playing two notes at once
    f.add(4, 1, "C3")                               # below the flute's range
    lv = [lvl for lvl, _ in check(s)]
    msgs = " ".join(m for _, m in check(s))
    assert "error" in lv and "overlapping" in msgs and "outside practical range" in msgs
