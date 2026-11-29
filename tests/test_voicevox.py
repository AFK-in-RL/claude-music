"""Japanese lyrics for VOICEVOX and phrase grouping: no engine needed (kana written as escapes)."""
import pytest
from musicears import voicevox as vv
from musicears.sing import groups, SEG_MAX_S
from musicears.compose import Score
from musicears.compose.score import _units

KA, KI, SMALL_YO, N, SMALL_TU, A, O, LONG = "\u304b", "\u304d", "\u3087", "\u3093", "\u3063", "\u3042", "\u304a", "\u30fc"
KANJI_SORA = "\u7a7a"


def test_morae_and_vowels():
    assert _units(KI + SMALL_YO + KA + SMALL_TU + N) == [KI + SMALL_YO, KA, SMALL_TU, N]   # small tsu is a mora
    assert vv.vowel(KA) == A and vv.vowel(KI + SMALL_YO) == O and vv.vowel(N) == N
    with pytest.raises(ValueError):
        vv.vowel(SMALL_TU)
    assert vv.bad_lyric(KI + SMALL_YO) is None and vv.bad_lyric("-") is None and vv.bad_lyric(LONG) is None
    assert "not kana" in vv.bad_lyric(KANJI_SORA) and "not kana" in vv.bad_lyric("ka")
    assert "more than one mora" in vv.bad_lyric(KA + A)


def test_score_frames_rests_and_holds():
    """Notes become frames counted from the phrase start, rounded on absolute times; gaps become rests; a hold
    sings the previous vowel; the score opens and closes with a rest."""
    fps = 93.75
    notes = [[1.0, 0.4, 67, KA], [1.4, 0.4, 69, "-"], [2.0, 0.333, 71, KI + SMALL_YO]]
    sc = vv.score(notes, fps, 1.0 - vv.LEAD_S)["notes"]
    assert sc[0] == {"key": None, "frame_length": round(vv.LEAD_S * fps), "lyric": ""}
    assert [n["lyric"] for n in sc] == ["", KA, A, "", KI + SMALL_YO, ""]
    starts = [sum(n["frame_length"] for n in sc[:i]) for i in range(len(sc))]
    assert starts[4] == round((2.0 - (1.0 - vv.LEAD_S)) * fps)          # no drift from the rounding
    with pytest.raises(ValueError):
        vv.score([[0.5, 0.4, 60, "-"]], fps, 0.0)
    with pytest.raises(ValueError):
        vv.score([[0.5, 0.4, 60, KANJI_SORA]], fps, 0.0)


def test_long_phrase_splits_at_its_longest_rest_never_inside_a_word():
    beat = 0.2
    notes = [[i * beat, beat, 60, "la" if i % 3 else "-"] for i in range(80)]   # 16 s, no rest
    notes = [n for n in notes]
    notes[40][3] = "la"
    for n in notes[41:]:
        n[0] += 0.15                                                         # one short breath before note 41
    g = groups(notes)
    assert len(g) == 2 and g[1][0] is notes[41]                             # split at the breath
    assert all(p[-1][0] + p[-1][1] - p[0][0] <= SEG_MAX_S for p in g)
    flat = [[i * beat, beat, 60, "la" if i % 4 == 0 else "-"] for i in range(80)]   # no rest at all
    for p in groups(flat):
        assert p[0][3] != "-" and p[-1][0] + p[-1][1] - p[0][0] <= SEG_MAX_S


def test_japanese_part_lyrics_and_written_text():
    s = Score("song", bpm=120)
    v = s.part("voice", "singer", role="melody")
    v.language, v.voice = "Japanese", "3009"
    v.line(0, "r:.5 G4:.5 A4:.5 B4:.5 A4:2")
    v.lyrics(0, KI + SMALL_YO + KA + " - " + N, written="x")
    assert [n.lyric for n in v.notes] == [KI + SMALL_YO, KA, "-", N]
    assert v.texts == [(0.5, "x")]                                          # at the first sung note
