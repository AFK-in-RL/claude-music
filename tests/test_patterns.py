"""Pattern helpers: every style writes notes inside the requested range, on the chord's pitch classes where
applicable, without exceeding the chord span."""
import pytest
from musicears.compose import Score, theory as th
from musicears.compose import patterns as pt


def song():
    s = Score("p")
    return s, s.chords(0, "Cmaj7:4 | Am7:4 | Dm7:2 G7:2 | C:4")


@pytest.mark.parametrize("style", ["block", "pad", "arp", "arp_updown", "alberti", "offbeat", "oompah", "strum", "charleston", "stabs"])
def test_comp_styles(style):
    s, ch = song()
    p = s.part("pno", "piano")
    pt.comp(p, ch, style, "E3", "A4")
    assert p.notes
    for n in p.notes:
        sym = s.harmony_at(n.beat)
        assert n.pitch % 12 in th.chord_pcs(sym), (style, n)
        assert th.midi("E3") <= n.pitch <= th.midi("A4") + 12
        assert n.beat < 16


@pytest.mark.parametrize("style", ["pad", "block", "offbeat", "oompah"])
@pytest.mark.parametrize("n_parts", [2, 3, 4])
def test_comp_divisi(style, n_parts):
    """A chord divided between one-note parts: one note per part per onset, the first part on top (no crossing),
    every note a chord tone; with more parts than chord notes the root is doubled below."""
    s = Score("p")
    ch = s.chords(0, "Bb:4 | F7:4 | Gm:2 Cm:2 | F:4")
    parts = [s.part(f"horn {i}", "horn", role="harmony") for i in range(n_parts)]
    pt.comp(parts, ch, style, "Bb3", "Bb4")
    onsets = {}
    for i, p in enumerate(parts):
        assert p.notes, (style, i)
        beats = [n.beat for n in p.notes]
        assert len(beats) == len(set(beats)), "a one-note part got two notes at once"
        for n in p.notes:
            assert n.pitch % 12 in th.chord_pcs(s.harmony_at(n.beat)), (style, i, n)
            onsets.setdefault(n.beat, {})[i] = n.pitch
    for b, by_part in onsets.items():
        assert len(by_part) == n_parts, (b, by_part)
        ps = [by_part[i] for i in range(n_parts)]
        assert ps == sorted(ps, reverse=True), (b, ps)


def test_comp_divisi_rejects_broken_styles():
    s = Score("p")
    ch = s.chords(0, "C:4")
    with pytest.raises(ValueError):
        pt.comp([s.part("a", "horn"), s.part("b", "horn")], ch, "arp", "C4", "C5")


@pytest.mark.parametrize("style", ["root", "root5", "march", "octaves", "walking", "pedal"])
def test_bass_styles(style):
    s, ch = song()
    p = s.part("b", "upright bass", role="bass")
    pt.bass(p, ch, style)
    assert p.notes and all(th.midi("E1") <= n.pitch <= th.midi("E3") + 12 for n in p.notes)
    if style == "march":                                            # a short note on every beat, root on the chord change
        assert sorted(n.beat for n in p.notes) == list(range(16)) and all(n.dur < 1 for n in p.notes)
        for b, sym, d in ch:
            assert next(n for n in p.notes if n.beat == b).pitch % 12 == th.parse_chord(sym)[0]
    if style == "walking":
        assert len(p.notes) == 16                                   # one note per beat
        downbeats = [n for n in p.notes if n.beat in (0, 4, 8, 10, 12)]
        assert all(n.pitch % 12 == th.parse_chord(s.harmony_at(n.beat))[0] for n in downbeats)


@pytest.mark.parametrize("style", list(pt.GROOVES))
def test_grooves(style):
    s = Score("g")
    d = s.part("d", "drums", role="drums")
    pt.groove(d, 0, 2, style)
    assert d.notes and max(n.beat for n in d.notes) < 8


def test_taiko_and_fill():
    s = Score("t")
    t = s.part("t", "taiko", role="perc")
    pt.taiko(t, 0, 2)
    d = s.part("d", "drums", role="drums")
    pt.fill(d, 3, 1.0, "toms")
    assert len(t.notes) == 14 and len(d.notes) == 4


def test_parade_step_strong_weak_and_cymbals():
    s = Score("p")
    d = s.part("d", "orchestra kit", role="drums")
    pt.parade_step(d, 0, 8, vel=100, cymbals=90, every=False)
    kit = d.instrument
    bd = sorted((n.beat, n.vel) for n in d.notes if n.pitch == kit.drum_key("bass_drum"))
    cy = sorted(n.beat for n in d.notes if n.pitch == kit.drum_key("cymbals"))
    assert [b for b, _ in bd] == list(range(8)) and all(v == (100 if b % 2 == 0 else 88) for b, v in bd)
    assert cy == [0, 2, 4, 6]


@pytest.mark.parametrize("bpm,ramp", [(120, False), (90, False), (120, True)])
def test_roll_into_swell_peaks_on_the_target(bpm, ramp):
    """The swell starts SWELL_PEAK_S seconds before the target on the real tempo map (a ritardando included),
    and the roll ends exactly on the target."""
    s = Score("p", bpm=bpm)
    if ramp:
        s.tempo(16, 80, ramp=True)
    r = s.part("r", "orchestra kit", role="perc")
    pt.roll_into(r, s, 16, 4, swell="cymbal_swell_long")
    roll = next(n for n in r.notes if n.pitch == r.instrument.drum_key("snare_roll"))
    sw = next(n for n in r.notes if n.pitch == r.instrument.drum_key("cymbal_swell_long"))
    assert roll.beat + roll.dur == pytest.approx(16) and sw.beat + sw.dur == pytest.approx(16)
    assert s.sec(16) - s.sec(sw.beat) == pytest.approx(pt.SWELL_PEAK_S["cymbal_swell_long"], abs=1e-3)


def test_fanfare_figure_covers_chords_with_moving_chord_tones():
    s = Score("p", key="Bb major")
    ch = s.chords(0, "Bb:4 | F:3 Gm:1 | Eb:1.5 F7:2.5")
    fig = pt.fanfare_figure(ch, 67, 82, start=74)
    assert sum(d for _, d in fig) == pytest.approx(12)                    # no gaps, also for a 1.5-beat chord
    b, ends = 0.0, []
    for p, d in fig:
        assert 67 <= p <= 82 and p % 12 in th.chord_pcs(s.harmony_at(b)), (b, p)
        b += d
    # a new figure never starts on the note the previous one ended on (the repeated-note joins of the first try)
    starts = [i for i, (_, d) in enumerate(fig) if d in (0.75, 1.125)]
    assert all(fig[i - 1][0] != fig[i][0] for i in starts if i > 0)
    assert pt.clip_chords(ch, 2, 9) == [(2, "Bb", 2), (4, "F", 3), (7, "Gm", 1), (8, "Eb", 1)]
