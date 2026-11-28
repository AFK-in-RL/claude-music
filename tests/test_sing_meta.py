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
    assert a["time"][0] == 900 and abs(sum(durs) * 1000 - (a["time"][1] - a["time"][0])) < 2   # durations fill it
    assert meta[1]["time"][0] == 3900 and meta[1]["phoneme"].split()[1] == "zh_ren2"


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
    v.notes.append(type(v.notes[0])(8.0, 1.0, 64, 76))
    assert any(lvl == "error" and "no lyric" in msg for lvl, msg in check(s))
    with pytest.raises(ValueError):
        v.lyrics(0, "\u4e00 \u4e8c \u4e09 \u56db \u4e94 \u516d \u4e03")
