"""Unit tests for theory and score (no GPU, no sound library needed)."""
import math
import pytest
from musicears.compose import Score, theory as th


def test_pitch_names():
    assert th.midi("C4") == 60 and th.midi("A4") == 69 and th.midi("Bb3") == 58 and th.midi("E#4") == 65
    assert th.name(61) == "C#4" and th.name(70, flats=True) == "Bb4"


def test_chords():
    assert th.parse_chord("F#m7b5") == (6, [0, 3, 6, 10], None)
    assert th.parse_chord("D/F#")[2] == 6
    assert th.parse_chord("C6/9") == (0, [0, 4, 7, 9, 14], None)
    assert sorted(th.chord_pcs("Bb7#9")) == sorted([10, 2, 5, 8, 1])
    assert th.majmin("Am7") == (9, "min") and th.majmin("G7") == (7, "maj") and th.majmin("Bdim") == (11, "other")
    with pytest.raises(ValueError):
        th.parse_chord("Cxyz")


def test_voicing_range_and_leading():
    v = th.voice("Cmaj7", "E3", "A4")
    assert all(th.midi("E3") <= n <= th.midi("A4") for n in v) and sorted(n % 12 for n in v) == [0, 4, 7, 11]
    nxt = th.voice("F", "E3", "A4", prev=[60, 64, 67])        # C E G -> nearest F chord is C F A
    assert sorted(nxt) == [60, 65, 69]


def test_scales():
    assert th.scale_pcs("G", "minyo") == [7, 10, 0, 2, 5]
    assert th.scale_pcs("E", "in") == [4, 5, 9, 11, 0]


def test_tempo_map():
    s = Score("t", bpm=120)
    assert math.isclose(s.sec(4), 2.0)
    s.tempo(4, 60, ramp=True)                    # linear ramp 120 -> 60 bpm over beats 0..4
    # independent check: numerically integrate dt = 60/bpm(b) db (midpoint rule), not the closed form used in sec()
    n = 100000
    numeric = sum(60 / (120 - 15 * (4 * (i + 0.5) / n)) * (4 / n) for i in range(n))
    assert math.isclose(s.sec(4), numeric, rel_tol=1e-7)
    assert math.isclose(s.sec(2), sum(60 / (120 - 15 * (2 * (i + 0.5) / n)) * (2 / n) for i in range(n)), rel_tol=1e-7)
    assert math.isclose(s.sec(6), s.sec(4) + 2.0)  # 60 bpm after the ramp


def test_meter_map_and_barlines():
    s = Score("t", meter=(4, 4)).meter(8, 3, 4)
    assert s.bar(1) == 0 and s.bar(3) == 8 and s.bar(4) == 11
    p = s.part("fl", "flute")
    end = p.line(0, "C5:1 D5:1 E5:1 F5:1 | G5:4 | A5:3")
    assert end == 11
    with pytest.raises(ValueError, match="not on a bar boundary"):
        p.line(0, "C5:1 D5:1 E5:1 | F5:1")


def test_ties_mods_drums_and_harmony():
    s = Score("t")
    p = s.part("v", "violin")
    p.line(0, "C5:1:~ C5:1 D5:1:. E5:1:>")
    assert [(n.pitch, n.dur) for n in p.notes] == [(72, 2.0), (74, 1.0), (76, 1.0)]
    assert p.notes[1].sound < 0.5 and p.notes[2].vel > p.vel
    d = s.part("d", "drums")
    d.line(0, "kick:1 snare:1 kick+hh:1 snare:1")
    assert [n.pitch for n in d.notes] == [36, 38, 36, 42, 38]
    s.chords(0, "C:2 Am7:2 | F:4")
    assert s.harmony_at(2.5) == "Am7" and s.harmony_at(5) == "F"
