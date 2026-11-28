"""compose.texture: activity around the tune and static inner parts, on small hand-made scores."""
from musicears.compose import Score, texture as tx

TUNE = "C4:2 E4:2 | G4:2 E4:2 | F4:2 D4:2 | C4:4"


def base():
    s = Score("t", bpm=120)
    s.chords(0, "C:4 | C:4 | F:2 G:2 | C:4")
    s.part("tune", "trombone", role="melody").line(0, TUNE)
    return s


def test_near_onsets_counts_independent_notes_around_the_tune():
    """Tune in half notes (onsets every 2 beats). A figure in eighths, its 2nd part and horn after-beats around it:
    25 + 25 + 16 notes off its 7 onsets in 16 beats = 4.1 per beat, busy (the strain judged busy had 3.3);
    one figure alone 1.5; block chords on the tune's onsets 0; a figure two octaves up 0."""
    calm = base()
    calm.part("pad", "strings", role="pad").line(0, "E4+G4:4 | E4+G4:4 | F4+A4:4 | E4+G4:4")   # on tune onsets
    busy = base()
    busy.part("fig", "trumpet", role="counter").line(0, " | ".join(["E4:.5 G4:.5 A4:.5 G4:.5 E4:.5 G4:.5 A4:.5 G4:.5"] * 4))
    busy.part("fig2", "trumpet", role="counter").line(0, " | ".join(["C4:.5 E4:.5 F4:.5 E4:.5 C4:.5 E4:.5 F4:.5 E4:.5"] * 4))
    busy.part("hn", "horn", role="harmony").line(0, " | ".join(["r:.5 G3:.5 r:.5 G3:.5 r:.5 G3:.5 r:.5 G3:.5"] * 4))
    far = base()
    far.part("high", "piccolo", role="counter").line(0, " | ".join(["E6:.5 G6:.5 A6:.5 G6:.5 E6:.5 G6:.5 A6:.5 G6:.5"] * 4))
    assert tx.near_onsets(calm, 0, 16)[0] == 0
    n, by = tx.near_onsets(busy, 0, 16)
    assert by == {"fig": 25, "fig2": 25, "hn": 16} and n == 66 / 16 >= tx.BUSY_NEAR_ONSETS
    assert tx.near_onsets(far, 0, 16)[0] == 0


def test_inner_holds_counts_a_part_standing_still_while_the_tune_moves():
    s = base()
    s.part("tp2", "trumpet", role="harmony").line(0, "G3:2 G3:2 | G3:2 G3:2 | A3:2 B3:2 | G3:4")
    per_bar, by = tx.inner_holds(s, 0, 16)
    assert by == {"tp2": 3} and per_bar == 3 / 4
    moving = base()
    moving.part("tp2", "trumpet", role="harmony").line(0, "A3:2 C4:2 | E4:2 C4:2 | D4:2 B3:2 | G3:4")
    assert tx.inner_holds(moving, 0, 16)[0] == 0


def test_inner_holds_ignores_after_beats_block_chords_and_a_held_final_chord():
    """Repeated chord tones that are not a voice in the tune's rhythm: horn after-beats, block chords on every
    beat under a tune in eighths, and a final chord held a bar and struck again."""
    s = Score("t", bpm=120)
    s.chords(0, "C:4 | C:4")
    s.part("tune", "trumpet", role="melody").line(0, "C5:.5 D5:.5 E5:.5 F5:.5 G5:.5 F5:.5 E5:.5 D5:.5 | C5:4")
    s.part("hn", "horn", role="harmony").line(0, "r:.5 E4:.5 r:.5 E4:.5 r:.5 E4:.5 r:.5 E4:.5 | r:4")
    s.part("blk", "trombone", role="harmony").line(0, "G3:1 G3:1 G3:1 G3:1 | G3:4")
    assert tx.inner_holds(s, 0, 8)[0] == 0
    c = Score("c", bpm=120)
    c.chords(0, "G:4 | G:4 | G:4")
    c.part("tune", "trumpet", role="melody").line(0, "B5:4:~ | B5:4 | G5:1 r:3")
    c.part("tp2", "trumpet", role="harmony").line(0, "D5:4:~ | D5:4 | D5:1 r:3")
    assert tx.inner_holds(c, 0, 12)[0] == 0
