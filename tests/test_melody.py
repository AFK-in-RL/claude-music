"""compose.melody: diatonic transformations, note text with bar lines, critique."""
from musicears.compose import Score, melody as ml
from musicears.compose import theory as th


def sc(key="C major", meter=(4, 4)):
    return Score("t", bpm=100, meter=meter, key=key, seed=1)


def names(m):
    return [None if p is None else th.name(p, flats=True) for p, _ in m]


def test_parse_and_shift_by_scale_steps():
    m = ml.parse("C4:1 D4:1 | E4:2")
    assert m == [(60, 1.0), (62, 1.0), (64, 2.0)]
    assert names(ml.shift(m, 2, sc())) == ["E4", "F4", "G4"]                 # diatonic, not +4 semitones
    assert names(ml.shift(m, -1, sc())) == ["B3", "C4", "D4"]
    assert names(ml.shift(ml.parse("D5:1 F5:1 A5:1"), 1, sc("D minor"))) == ["E5", "G5", "Bb5"]
    assert names(ml.shift(ml.parse("A4:1 C5:1"), 1, sc("A minyo"))) == ["C5", "D5"]   # pentatonic steps


def test_invert_retrograde_augment_sequence():
    m = ml.parse("E4:1 F4:1 G4:2")
    assert names(ml.invert(m, "E4", sc())) == ["E4", "D4", "C4"]
    assert names(ml.retrograde(m)) == ["G4", "F4", "E4"]
    assert [d for _, d in ml.augment(m, 2)] == [2, 2, 4]
    seq = ml.sequence(ml.parse("G4:1 F4:1"), [0, -1, -2], sc())
    assert names(seq) == ["G4", "F4", "F4", "E4", "E4", "D4"]


def test_to_text_bar_lines_and_ties():
    s = sc()
    txt = ml.to_text(ml.parse("C4:3 D4:2 E4:3"), s, 0)
    assert txt == "C4:3 D4:1:~ | D4:1 E4:3"
    p = s.part("x", "flute")
    end = p.line(0, txt)                      # the text is valid for Part.line, including bar checks
    assert end == 8 and [n.dur for n in p.notes] == [3, 2, 3]
    s3 = sc(meter=(3, 4))
    assert ml.to_text(ml.parse("C4:1 r:2 D4:1.5 E4:1/3 F4:2/3 G4:.5"), s3, 0) == "C4:1 r:2 | D4:1.5 E4:1/3 F4:2/3 G4:.5"
    assert ml.to_text(ml.parse("Bb4:4"), sc("F major"), 0) == "Bb4:4"     # flats in flat keys
    assert ml.spell(61, sc("D minor")) == "C#4"                             # raised leading tone, not Db
    assert ml.spell(70, sc("D minor")) == "Bb4" and ml.spell(66, sc("C major")) == "F#4"
    assert ml.spell(63, sc("C major")) == "Eb4"                             # lowered degree (E is in the scale)
    assert ml.spell(70, sc("G minyo")) == "Bb4" and ml.spell(66, sc("E minor")) == "F#4"   # signature decides
    assert ml.spell(61, sc("A major")) == "C#4" and ml.spell(70, sc("Eb major")) == "Bb4"
    assert ml.spell(63, sc("G minyo")) == "Eb4" and ml.spell(66, sc("G minyo")) == "F#4"   # flat key; leading tone
    assert ml.spell(70, sc("G major")) == "Bb4"                                          # borrowed b3 in a sharp key


def test_parse_joins_ties():
    assert ml.parse("C5:.5:~ | C5:4:~ | C5:.5 D5:1") == [(72, 5.0), (74, 1.0)]
    assert ml.parse("C5:1:~ D5:1") == [(72, 1.0), (74, 1.0)]                # a tie to another pitch is ignored


def test_fit_harmony_raises_scale_steps_to_chromatic_chord_tones():
    s = sc("D minor")
    s.chords(0, "A7:4 | Gm:4 | Dm:4")
    m = ml.parse("E5:1 C5:1 A4:1 C5:1 | B4:2 D5:2 | E5:2 F5:2")
    fit, changes = ml.fit_harmony(m, s, 0)
    assert [ml.spell(p, s) for p, _ in fit] == ["E5", "C#5", "A4", "C#5", "Bb4", "D5", "E5", "F5"]   # C->C# over A7, B->Bb over Gm
    assert [(b, o, n) for b, o, n in changes] == [(1.0, "C5", "C#5"), (3.0, "C5", "C#5"), (4.0, "B4", "Bb4")]


def test_critique_flags_weak_lines_and_passes_a_good_one():
    s = sc()
    flat = s.part("flat", "flute", role="melody")
    flat.line(0, " | ".join(["C5:1 C5:1 C5:1 C5:1"] * 8))
    msgs = " ".join(m for _, m in ml.critique(flat, s))
    assert "range only 0" in msgs and "repeated notes in a row" in msgs and "every note lasts 1" in msgs
    good = s.part("good", "flute", role="melody")
    good.line(0, "E5:1 G5:.5 F5:.5 E5:1 D5:1 | C5:2 G4:2 | E5:1 G5:.5 F5:.5 E5:1 D5:1 | E5:4 |"
                 " A5:1 C6:.5 B5:.5 A5:1 G5:1 | F5:2 D5:2 | E5:1 G5:.5 F5:.5 D5:1 B4:1 | C5:4")
    out = ml.critique(good, s)
    assert not [m for lvl, m in out if lvl == "warn"], out
    assert any("the tonic" in m for _, m in out)



def test_harmonize_moves_with_the_tune_in_thirds_and_sixths():
    """The opening of a march tune (F F G Bb | C, then down through Bb major) harmonised in two voices: same
    rhythm, each voice 3-9 semitones under the one above, chord tones on the beats; voice 2 never holds while
    the tune moves (without the hold cost it sits on D4 under F G Bb: 2 holds); voice 3 completes the triad on
    5 of the 11 strong notes (fewer without the fill cost; the trumpets' G3 floor rules out the missing F3 under
    Bb-D); and under the tune's non-chord C5 on the Bb downbeat voice 2 takes a chord tone (F4), not the scale
    third A4 that would stack a second dissonance."""
    s = Score("h", key="Bb major")
    s.chords(0, "Bb:4 | F:4 | Bb:4 | F:2 Bb:2")
    tune = ml.parse("r:.5 F4:1 F4:.5 G4:1 Bb4:1 | C5:4 | C5:1 C5:.5 F5:.5 D5:.5 Bb4:.5 D5:1 | "
                    "C5:1.5 D5:.5 Bb4:.5 A4:.5 Bb4:1")
    v2, v3 = ml.harmonize(tune, s, 0, voices=2, lo=55)
    assert [d for _, d in v2] == [d for _, d in tune] == [d for _, d in v3]
    b, full = 0.0, 0
    for (p, d), (q, _), (r, _) in zip(tune, v2, v3):
        if p is not None:
            assert 3 <= p - q <= 9 and 3 <= q - r <= 9, (b, p, q, r)
            if abs(b - round(b)) < 1e-6 or d >= 1:
                pcs = set(th.chord_pcs(s.harmony_at(b)))
                assert q % 12 in pcs and r % 12 in pcs | {p % 12}, (b, q, r)   # voice 3 may double the tune
                full += len({p % 12, q % 12, r % 12}) == 3
        b += d
    held = sum(1 for (p0, _), (p1, _), (q0, _), (q1, _) in zip(tune, tune[1:], v2, v2[1:])
               if None not in (p0, p1) and p0 != p1 and q0 == q1)
    assert held == 0, v2
    assert full >= 5
    assert v2[[i for i, (p, d) in enumerate(tune) if p == 72][1]][0] == 65     # beat 8: C5 over F4, not A4


def test_held_windows_and_chord_tone_below():
    s = Score("h", key="Bb major")
    s.chords(0, "Bb:4 | F:4 | Bb:4 | F:4")
    tune = ml.parse("r:.5 F4:1 F4:.5 G4:1 Bb4:1 | C5:5 C5:.5 F5:.5 D5:.5 Bb4:.5 | D5:1 C5:3 | Bb4:4")
    # C5 held 4-9: answer from beat 5 (it sounds first) to 9; C5 held 12-15: from 13; Bb4 held 15-19: from 16
    assert ml.held_windows(tune, 0) == [(5.0, 9.0), (13.0, 15.0), (16.0, 19.0)]
    fig = ml.parse("D5:.75 F5:.25 Bb5:1 Bb5:.75 F5:.25 D5:1")
    low = ml.chord_tone_below(fig, s, 0)
    assert [p for p, _ in low] == [th.midi(n) for n in ("Bb4", "D5", "F5", "F5", "D5", "Bb4")]


def test_phrase_variety_flags_lines_that_all_start_alike():
    """Eight lines that all start on the half beat with two eighths are flagged; the same lines given roles
    (a long first note on the beat, a rest of a beat then a leap, a pickup) are not."""
    from musicears.compose import Score
    from musicears.compose.melody import phrase_variety
    alike = Score("t", bpm=120)
    alike.section("Verse", 0)
    v = alike.part("v", "flute", role="melody")
    for k in range(8):
        v.line(8 * k, "r:.5 D5:.5 E5:.5 F#5:1 E5:.5 D5:.5 B4:.5 | A4:.5 B4:.5 D5:.5 C#5:1.5 r:1")
    out = phrase_variety(v, alike)
    assert out and out[0][0] == "warn" and "8 of 8" in out[0][1]
    varied = Score("t", bpm=120)
    varied.section("Verse", 0)
    w = varied.part("v", "flute", role="melody")
    starts = ["D5:1.5 B4:.5 A4:.5 B4:.5 D5:1 | C#5:.5 A4:.5 C#5:.5 E5:.5 C#5:1.5 r:.5",
              "r:1 B4:.5 G5:1.5 F#5:.5 E5:.5 | C#5:1.5 E5:.5 F#5:.5 E5:1 r:.5",
              "r:.5 D5:.5 E5:.5 F#5:1 E5:.5 D5:.5 B4:.5 | A4:.5 B4:.5 D5:.5 C#5:1.5 r:1",
              "B4:.5 E5:.5 G5:1 F#5:1.5 r:.5 | A#4:.5 C#5:.5 E5:.5 F#5:1 E5:1 r:.5"]
    for k in range(8):
        w.line(8 * k, starts[k % 4])
    out = phrase_variety(w, varied)
    assert out and out[0][0] == "info"
