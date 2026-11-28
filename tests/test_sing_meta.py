"""musicears.sing.segments: SoulX-Singer metadata from notes (no model, no GPU)."""
import os
import pytest
from musicears import sing

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(sing.SOULX, "soulxsinger")), reason="ext/soulx-singer not cloned")


def test_segments_rests_melisma_and_phrase_split():
    notes = [[1.0, 0.5, 67, "xiang3"], [1.5, 0.5, 69, "-"], [2.0, 1.0, 67, "ni3"],      # melisma on xiang3
             [3.2, 0.5, 65, "de5"],                                                     # 0.2 s rest: same phrase
             [4.0, 1.0, 64, "ren2"]]                                                    # 0.3 s rest: new phrase
    meta, warn = sing.segments(notes, "Mandarin")
    assert len(meta) == 2 and not warn
    a = meta[0]
    assert a["phoneme"].split() == ["<SP>", "zh_xiang3", "zh_xiang3", "zh_ni3", "<SP>", "zh_de5", "<SP>"]
    assert a["note_type"].split() == ["1", "2", "3", "2", "1", "2", "1"]
    assert a["note_pitch"].split() == ["0", "67", "69", "67", "0", "65", "0"]
    durs = [float(x) for x in a["duration"].split()]
    assert durs[0] == pytest.approx(sing.LEAD_S) and durs[4] == pytest.approx(0.2)
    assert a["time"][0] == round((1.0 - sing.LEAD_S) * 1000)
    assert abs(sum(durs) * 1000 - (a["time"][1] - a["time"][0])) < 2   # durations fill it
    assert meta[1]["time"][0] == round((4.0 - sing.LEAD_S) * 1000) and meta[1]["phoneme"].split()[1] == "zh_ren2"


def test_segment_seed_ignores_position_and_varies_with_take():
    """A phrase keeps its rendition wherever it is placed; another take or other notes give another seed."""
    one = [[1.0, 0.5, 67, "xiang3"], [1.5, 1.0, 69, "ni3"]]
    later = [[n[0] + 20.0] + n[1:] for n in one]
    a, b = sing.segments(one, "Mandarin")[0][0], sing.segments(later, "Mandarin")[0][0]
    assert a["time"] != b["time"] and sing.segment_seed(a) == sing.segment_seed(b)
    assert sing.segment_seed(a, 1) != sing.segment_seed(a)
    other = sing.segments([[1.0, 0.5, 67, "xiang3"], [1.5, 1.0, 71, "ni3"]], "Mandarin")[0][0]
    assert sing.segment_seed(other) != sing.segment_seed(a)


def test_english_phonemes_written_out():
    """'word/PHONEMES' sings the given ARPAbet phonemes (no g2p_en needed); unknown phonemes are refused."""
    phones = sing._phone_set()
    assert sing.english_token("reading/R-IY1-D-IH0-NG", phones) == ("en_R-IY1-D-IH0-NG", None)
    with pytest.raises(ValueError):
        sing.english_token("x/ZZ9-AH0", phones)
    meta, _ = sing.segments([[0.5, 0.5, 64, "read/R-IY1-D"], [1.0, 0.5, 65, "-"]], "English")
    assert meta[0]["phoneme"].split() == ["<SP>", "en_R-IY1-D", "en_R-IY1-D", "<SP>"]
    assert meta[0]["note_type"].split() == ["1", "2", "3", "1"]


def test_english_g2p_and_homograph_note():
    """g2p_en from ext/nltk_data (.venv_sing): a word with another stressed vowel in CMUdict ('reading') is
    reported, a reduced form ('the') is not."""
    import importlib.util
    if importlib.util.find_spec("g2p_en") is None:   # not importorskip: importing g2p_en outside sing._g2p
        pytest.skip("g2p_en is in .venv_sing only")  # would make it call nltk.download
    phones = sing._phone_set()
    tok, w = sing.english_token("Claude", phones)
    assert tok == "en_K-L-AO1-D" and w is None
    tok, w = sing.english_token("reading", phones)
    assert tok in ("en_R-EH1-D-IH0-NG", "en_R-IY1-D-IH0-NG") and w and "R-" in w
    assert sing.english_token("the", phones)[1] is None


def test_unknown_tone_falls_back_and_bad_continuation_raises():
    phones = sing._phone_set()
    tok, w = sing.mandarin_token("a2", phones)                 # the phone set has a1 a4 a5, not a2
    assert tok in phones and w
    with pytest.raises(ValueError):
        sing.segments([[0.0, 0.5, 60, "-"]], "Mandarin")


def test_lyrics_on_notes_request_and_check():
    """Part.lyrics puts one syllable per note (Chinese without spaces), '-' holds; the singer request carries
    written times and the lyrics; the check reports notes without a lyric."""
    from musicears.compose import Score
    from musicears.compose.singer import request
    from musicears.compose.check import check
    s = Score("song", bpm=120)
    v = s.part("voice", "singer", role="melody")
    v.line(0, "G4:1 A4:.5 B4:.5 G4:2 | E4:4")
    assert v.lyrics(0, "\u60f3\u6211\u8fd9\u6837\u7684") == 8.0 and [n.lyric for n in v.notes] == ["\u60f3", "\u6211", "\u8fd9", "\u6837", "\u7684"]
    v.lyrics(1, "\u4f60 - ")
    assert [n.lyric for n in v.notes][1:3] == ["\u4f60", "-"]
    req = request(s, v)
    assert req["language"] == "Mandarin" and req["notes"][0] == [0.0, 0.5, 67, "\u60f3"] and req["notes"][4][0] == 2.0
    assert "takes" not in req
    v.takes = {2: 3}
    assert request(s, v)["takes"] == [0, 0, 3]
    v.takes = {}
    v.notes.append(type(v.notes[0])(8.0, 1.0, 64, 76))
    assert any(lvl == "error" and "no lyric" in msg for lvl, msg in check(s))
    with pytest.raises(ValueError):
        v.lyrics(0, "\u4e00 \u4e8c \u4e09 \u56db \u4e94 \u516d \u4e03")
