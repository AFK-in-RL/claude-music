"""compose.feedback: a judgement is stored with its span, sections, labels, words, the build's fingerprint and a
copy of the judged source (and its local imports), so it can be checked against measures later."""
import json, os
import numpy as np, soundfile as sf
from musicears.compose import feedback as fb

PIECE = '''import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from motif import TUNE
from musicears.compose import Score
def score():
    s = Score("t", bpm=120)
    s.section("A", 0).section("B", 8)
    s.part("tune", "trumpet", role="melody").line(0, TUNE)
    return s
'''


def test_add_load_and_snapshot(tmp_path):
    (tmp_path / "motif.py").write_text('TUNE = "C5:4 | D5:4 | E5:4 | F5:4"\n')
    piece = tmp_path / "song.py"; piece.write_text(PIECE)
    (tmp_path / "song.out").mkdir()
    sf.write(tmp_path / "song.out" / "mix.wav", np.zeros((44100, 2), np.float32), 44100)
    path, e = fb.add(str(piece), fb.parse_span("0:05-0:07"), ["busy"], "too much going on")
    assert path == str(tmp_path / "song.feedback.jsonl")
    assert e["sections"] == ["B"] and e["span_s"] == [5.0, 7.0] and e["labels"] == ["busy"]
    snap = tmp_path / e["snapshot"]
    assert sorted(os.listdir(snap)) == ["motif.py", "song.py"]                 # the piece and its local import
    fb.add(str(piece), None, ["good"], "fine")
    entries = fb.load(str(piece))
    assert [x["labels"] for x in entries] == [["busy"], ["good"]] and entries[1]["sections"] == ["A", "B"]
    assert json.loads(open(path, encoding="utf-8").readline())["words"] == "too much going on"
    rows = fb.measures(path)
    assert {(r["section"], tuple(r["labels"])) for r in rows} == {("B", ("busy",)), ("A", ("good",)), ("B", ("good",))}
    assert fb.parse_span("1:05") == (63.0, 67.0) and fb.parse_span("all") is None
