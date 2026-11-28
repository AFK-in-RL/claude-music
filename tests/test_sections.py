"""compose.sections: per-section loudness, and the note for melody parts that play different lines (a counter-line
written on a melody-role part gets melody level in the mix). Synthetic stems: no sound libraries needed."""
import numpy as np
from musicears.compose import Score
from musicears.compose.sections import section_report, different_lines, format_report

SR = 22050


def tune_and_figure(figure_moves):
    s = Score("t", bpm=120)
    s.section("A", 0).section("B", 8)
    s.chords(0, "C:4 | C:4 | C:4 | C:4")
    a = s.part("tune", "trumpet", role="melody"); a.line(0, "C5:1 D5:1 E5:1 F5:1 | G5:4 | G5:1 F5:1 E5:1 D5:1 | C5:4")
    b = s.part("second", "trumpet", role="melody")
    if figure_moves:      # a moving counter-line under the moving tune in B
        b.line(8, "E4:.5 G4:.5 C5:.5 G4:.5 E4:.5 G4:.5 C5:.5 G4:.5 | E4:4")
    else:                 # the same tune an octave down: a doubling
        b.line(8, "G4:1 F4:1 E4:1 D4:1 | C4:4")
    return s


def test_different_lines_flags_a_moving_counter_line_not_a_doubling():
    assert different_lines(tune_and_figure(True), ["tune", "second"], 8, 16)
    assert not different_lines(tune_and_figure(False), ["tune", "second"], 8, 16)


def test_section_report_loudness_per_section():
    s = tune_and_figure(False)
    n = int(s.sec(16) * SR) + SR
    t = np.arange(n) / SR
    env = np.where(t < s.sec(8), 0.02, 0.2)                     # A soft, B loud
    stems = {"tune": np.c_[np.sin(2 * np.pi * 440 * t) * env, np.sin(2 * np.pi * 440 * t) * env].astype(np.float32),
             "second": np.c_[np.sin(2 * np.pi * 220 * t) * env, np.sin(2 * np.pi * 220 * t) * env].astype(np.float32)}
    mixed = stems["tune"] + stems["second"]
    rows = section_report(s, stems, {"tune": 0.0, "second": 0.0}, SR, mixed)
    assert [r["section"] for r in rows] == ["A", "B"]
    assert rows[1]["lufs"] - rows[0]["lufs"] > 15                 # 20 dB apart
    assert rows[1]["melody"] == ["second", "tune"] and not rows[1]["different_lines"]
    assert "LUFS" in format_report(rows)


def test_an_answer_over_a_held_tune_note_is_not_flagged():
    """Call and response: the second part plays a figure only while the tune holds G5 (bar 2). They sound
    together with different pitch classes, but the tune does not move there, so it is not a counter-line on a
    melody part (the accepted low-tune strain of a march had exactly this)."""
    s = Score("t", bpm=120)
    s.section("A", 0)
    s.chords(0, "C:4 | C:4")
    s.part("tune", "trumpet", role="melody").line(0, "C5:1 D5:1 E5:1 F5:1 | G5:4")
    s.part("second", "trumpet", role="melody").line(4, "E4:.75 G4:.25 C5:1 G4:.75 E4:.25 C4:1")
    assert not different_lines(s, ["tune", "second"], 0, 8)
    assert different_lines(s, ["tune", "second"], 0, 8, min_onsets=1)     # what the onset rule excludes
