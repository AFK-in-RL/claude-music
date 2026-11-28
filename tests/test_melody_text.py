"""musicears.melody_text on a synthetic listen folder: class choice, skyline, register filter, early releases."""
import json, sys
from musicears import melody_text


def note(on, off, p, cls):
    return {"onset": on, "offset": off, "pitch": p, "is_drum": False, "program": 0, "class": cls}


def test_melody_text_recovers_the_tune(tmp_path, monkeypatch):
    beats = [0.5 * i for i in range(33)]                         # 120 BPM, 4/4, downbeat every 4 beats
    json.dump({"beats": beats, "downbeats": beats[::4]}, open(tmp_path / "beats.json", "w"))
    mel = [(0, 1, 74), (1, 1.5, 76), (1.5, 2, 77), (2, 4, 81),     # D5 E5 F5 A5 (beats 0-7)
           (4, 4.75, 82), (5, 6, 81), (6, 8, 77)]                # Bb5 (released early), [A5 missing], F5
    mel = [m for m in mel if m != (5, 6, 81)]                    # the transcription missed the A5
    notes = [note(a / 2, b / 2, p, "Strings") for a, b, p in mel]
    notes += [note(k * 0.5, k * 0.5 + 0.45, 50 + (k % 3) * 3, "Acoustic Piano") for k in range(16)]   # lower arpeggio
    notes += [note(k * 2.0, k * 2.0 + 1.9, 38, "Bass") for k in range(4)]
    json.dump({"notes": notes}, open(tmp_path / "ymt3.json", "w"))
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path), "--key", "D minor"])
    melody_text.main()
    out = open(tmp_path / "melody.txt", encoding="utf-8").read()
    text = out.strip().splitlines()[-1].strip()
    assert "'Strings'" in out
    # the missing A5 leaves a rest (not the piano's notes); the early-released Bb5 is not stretched over it
    assert text == "D5:1 E5:.5 F5:.5 A5:2 | Bb5:.75 r:1.25 F5:2", text
