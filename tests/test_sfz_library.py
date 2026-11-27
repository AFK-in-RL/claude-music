"""Sound-library plumbing (compose.sfz, compose.library): fallback rules, ARIA bank defines, MIDI timing.
No sound libraries or sfizz needed."""
import os
import mido, pytest
from musicears.compose import Score, sfz, library
from musicears.compose.instruments import REGISTRY


def one_part(inst, notes, **kw):
    s = Score("t", bpm=120, meter=(4, 4), key="C major", seed=1)
    p = s.part("x", inst)
    for b, d, k in notes:
        p.add(b, d, k, vel=90, **kw)
    return s, p


def test_patch_changes_fall_back():
    s, p = one_part("violin", [(0, 1, 67)])
    p.patch(1, "viola")
    with pytest.raises(sfz.SfzUnsupported, match="patch"):
        sfz.render_part_sfz(s, p, 44100, "unused.sfz")


def test_wide_bends_fall_back():
    s, p = one_part("trumpet", [(0, 1, 67)], scoop=-3)
    with pytest.raises(sfz.SfzUnsupported, match="bends"):
        sfz.render_part_sfz(s, p, 44100, "unused.sfz")


def test_out_of_range_and_silent_keys_fall_back():
    s, p = one_part("tuba", [(0, 1, 40), (1, 1, 64)])
    with pytest.raises(sfz.SfzUnsupported, match="outside"):
        sfz.render_part_sfz(s, p, 44100, "unused.sfz", lo=26, hi=62)
    s, p = one_part("brush kit", [(0, 1, 38), (1, 1, 75)])
    with pytest.raises(sfz.SfzUnsupported, match="silent"):
        sfz.render_part_sfz(s, p, 44100, "unused.sfz", silent=[75])


def test_aria_bank_defines_are_wrapped(tmp_path):
    prog = tmp_path / "Lib" / "Programs"; prog.mkdir(parents=True)
    (tmp_path / "Lib" / "Lib.bank.xml").write_text('<AriaBank><Define name="$sample_dir" value="../Samples"/></AriaBank>')
    (prog / "main.sfz").write_text("<control> default_path=$sample_dir/\n<region> sample=a.wav\n")
    w = sfz.prepared(str(prog / "main.sfz"))
    assert os.path.basename(w) == "_musicears_main.sfz"
    text = open(w, encoding="utf-8").read()
    assert "#define $sample_dir ../Samples" in text and '#include "main.sfz"' in text   # value kept verbatim
    plain = tmp_path / "Plain"; plain.mkdir()
    (plain / "x.sfz").write_text("<region> sample=a.wav\n")
    assert sfz.prepared(str(plain / "x.sfz")) == str(plain / "x.sfz")                    # nothing to define


def test_midi_is_millisecond_accurate(tmp_path):
    p = str(tmp_path / "t.mid")
    sfz._midi([(0.0, mido.Message("note_on", note=60, velocity=90)), (1.2345, mido.Message("note_off", note=60))], 2.0, p)
    mf = mido.MidiFile(p)
    times = [m.time for m in mf]                       # mido converts ticks to seconds with the stored tempo
    t, on = 0.0, {}
    for m in mf:
        t += m.time
        if m.type in ("note_on", "note_off"):
            on[m.type] = t
    assert abs(on["note_on"]) < 1e-9 and abs(on["note_off"] - 1.2345) <= 0.0005 + 1e-9   # 1 ms ticks
    assert abs(sum(times) - 2.0) < 1e-6


def test_library_defaults_and_names():
    for name in library.BEST:
        assert name in REGISTRY, name                   # every entry names a registry instrument
    assert library.source("piano", sound="GeneralUser-GS.sf2") is None
    assert library.source("no such instrument") is None
    src = library.source("xylophone")
    if src is not None:                                 # library installed on this machine
        assert src["transpose"] == -12 and src["lo"] == 0 and src["hi"] == 127
