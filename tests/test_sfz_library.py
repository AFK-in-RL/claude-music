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


def test_keymap_covers_orchestral_drums_and_rejects_unmapped_keys():
    keymap = library.BEST["orchestra kit"][2]["keymap"]
    kit = REGISTRY["orchestra kit"]
    for name in ("bass_drum", "bass_drum2", "concert_snare", "cymbals", "suspended", "snare_roll", "cymbal_roll",
                 "cymbal_swell", "cymbal_swell_long"):
        assert kit.drum_key(name) in keymap, name
    s, p = one_part("orchestra kit", [(0, 1, 38), (1, 1, 42)])        # 42 (closed hi-hat) is not in the kit
    with pytest.raises(sfz.SfzUnsupported, match="key map"):
        sfz.render_part_sfz(s, p, 44100, "unused.sfz", keymap=keymap)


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


def test_delay_random_is_removed(tmp_path):
    """sfizz leaves voices of delay_random regions sounding after note-off (dev/check_stuck_notes.py): the
    copy sfizz gets has the opcode removed and everything else byte for byte, including non-UTF-8 paths."""
    d = tmp_path / "Brass"; d.mkdir()
    src = b"<group>\npitch_random=12 delay_random=0.012\nampeg_release=0.6\n<region> sample=..\\libs\\Posa\xfane.wav key=60\n"
    (d / "tbn.sfz").write_bytes(src)
    w = sfz.prepared(str(d / "tbn.sfz"))
    assert os.path.dirname(w) == str(d) and os.path.basename(w) == "_musicears_tbn.sfz"   # paths still resolve
    out = open(w, "rb").read()
    assert b"delay_random" not in out and out == src.replace(b"delay_random=0.012", b"")
    assert sfz.prepared(str(d / "tbn.sfz")) == w and open(w, "rb").read() == out           # idempotent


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


def test_short_notes_go_to_the_staccato_patch(monkeypatch):
    import numpy as np
    s, p = one_part("violins", [(0, 0.5, 74), (0.5, 0.5, 76), (1, 2, 78)])   # two eighths and a half note, 120 BPM
    sent = {}

    def fake_render(path, mid, total, rewrite=None):
        sent[path] = sorted(m.note for m in mido.MidiFile(mid) if m.type == "note_on")
        return np.zeros((total, 2), np.float32)
    monkeypatch.setattr(sfz, "_render", fake_render)
    sfz.render_part_sfz(s, p, 4 * 44100, "sustain.sfz", short=("staccato.sfz", 0.3))
    assert sent == {"staccato.sfz": [74, 76], "sustain.sfz": [78]}
    sent.clear()
    sfz.render_part_sfz(s, p, 4 * 44100, "sustain.sfz")                         # no staccato patch: all sustain
    assert sent == {"sustain.sfz": [74, 76, 78]}


def test_stereo_stems_keep_their_width():
    import numpy as np
    from musicears.compose.mix import is_stereo, mix
    rng = np.random.default_rng(0)
    mono = rng.standard_normal(44100).astype(np.float32)
    assert not is_stereo(np.c_[mono, mono]) and is_stereo(np.c_[mono, rng.standard_normal(44100)])
    s = Score("t", bpm=120, meter=(4, 4), key="C major", seed=1)
    s.part("a", "piano", role="melody", pan=0.0).add(0, 4, 60)
    wide = np.c_[mono, rng.standard_normal(44100).astype(np.float32)] * 0.1
    y, *_ = mix(s, {"a": np.vstack([wide] * 3)}, 44100, reverb_wet=0.0)
    c = np.corrcoef(y[:44100, 0], y[:44100, 1])[0, 1]
    assert abs(c) < 0.2                                  # still decorrelated: not folded to mono


def test_library_defaults_and_names():
    for name in library.BEST:
        assert name in REGISTRY, name                   # every entry names a registry instrument
    assert library.source("piano", sound="GeneralUser-GS.sf2") is None
    assert library.source("no such instrument") is None
    src = library.source("xylophone")
    if src is not None:                                 # library installed on this machine
        assert src["transpose"] == -12 and src["lo"] == 0 and src["hi"] == 127


def test_cc1_expression_and_velocity_floor(monkeypatch):
    """Performance patches: dynamics go to the instrument as CC1 (no gain curve afterwards), CC1 100 when none
    are written, velocities below the floor raised to it and the others unchanged."""
    import numpy as np
    s, p = one_part("trumpets", [(0, 1, 70), (1, 1, 72)])
    p.notes[0].vel, p.notes[1].vel = 1, 100
    p.humanize_vel = 0
    sent = {}

    def fake_render(path, mid, total, rewrite=None):
        msgs = [m for m in mido.MidiFile(mid) if not m.is_meta]
        sent["cc1"] = [m.value for m in msgs if m.type == "control_change" and m.control == 1]
        sent["vel"] = [m.velocity for m in msgs if m.type == "note_on"]
        return np.ones((total, 2), np.float32)
    monkeypatch.setattr(sfz, "_render", fake_render)
    y = sfz.render_part_sfz(s, p, 44100, "perf.sfz", expression="cc1", vel_floor=80)
    assert sent["cc1"] == [sfz.PERF_CC1_DEFAULT] and sent["vel"] == [80, 100] and np.allclose(y, 1.0)
    p.dyn(0, 2, "p", "f")
    y = sfz.render_part_sfz(s, p, 44100, "perf.sfz", expression="cc1", vel_floor=80)
    assert sent["cc1"][0] == 48 and sent["cc1"][-1] == 90 and np.allclose(y, 1.0)    # p -> f as CC1, no gain
    y = sfz.render_part_sfz(s, p, 44100, "sus.sfz")                                  # default: gain curve
    assert y[0, 0] < 0.2 and sent["vel"] == [1, 100]


def test_perf_sound_set_uses_performance_patches():
    a, b = library.source("trumpets", "best"), library.source("trumpets", "perf")
    if a is None:
        pytest.skip("sound libraries not installed")
    assert a["path"].endswith("trumpet-SEC-sustain.sfz") and a.get("expression", "gain") == "gain"
    assert b["path"].endswith("trumpet-SEC-PERF.sfz") and b["expression"] == "cc1" and b["short"] is None
    assert b["vel_floor"] == min(80, library.PERF_FAST_VEL["trumpet-SEC-PERF.sfz"])
    assert b["rewrite"] == {"amp_veltrack": 100}
    assert library.source("violins", "perf")["vel_floor"] == 80                      # capped (fast at 110)
    assert library.source("piano", "perf") == library.source("piano", "best")        # no PERF version: unchanged


def test_prepared_rewrites_opcodes(tmp_path):
    d = tmp_path / "Brass"; d.mkdir()
    src = b"<group>\namp_veltrack=60 ampeg_release=0.6\n<region> sample=a.wav\n<group> amp_veltrack = 40\n"
    (d / "p.sfz").write_bytes(src)
    w = sfz.prepared(str(d / "p.sfz"), {"amp_veltrack": 100})
    out = open(w, "rb").read()
    assert out.count(b"amp_veltrack=100") == 2 and b"amp_veltrack=60" not in out and b"ampeg_release=0.6" in out
    assert os.path.basename(w).startswith("_musicears_") and w != sfz.prepared(str(d / "p.sfz"))   # own copy


def test_cc1_curve_reproduces_the_gain_paths_levels():
    """A written dynamic becomes the CC1 that puts the patch as far below its top as the gain path would
    (40 log10(c/127) dB), on the patch's measured curve; out of range at the bottom the rest is gain."""
    import numpy as np
    pts = (0, 16, 32, 48, 64, 80, 96, 112, 127)
    lv = [-28.0, -25.0, -22.0, -19.0, -16.0, -13.0, -10.0, -7.0, -4.0]               # 3 dB per 16 steps
    assert sfz._cc1_for(127, (pts, lv)) == (127, 0.0)
    c, g = sfz._cc1_for(90, (pts, lv))                                               # f: -6.0 dB below the top
    rel = np.interp(c, pts, np.array(lv) - lv[-1])
    assert g == 0.0 and abs(rel - 40 * np.log10(90 / 127)) < 0.25
    c, g = sfz._cc1_for(20, (pts, lv))                                               # -32 dB: below the -24 dB range
    assert c == 0 and abs(g - (40 * np.log10(20 / 127) + 24)) < 1e-6
    dip = [-20.0, -17.0, -14.0, -13.0, -11.0, -9.0, -10.0, -11.0, -6.0]                # a crossfade dip (solo horn)
    c, _ = sfz._cc1_for(104, (pts, dip))                                             # -3.5 dB below the top
    assert abs(np.interp(c, pts, np.array(dip) - dip[-1]) - 40 * np.log10(104 / 127)) < 0.25   # on the real curve
    assert c < 80                                                                    # reached before the dip
    assert sfz._cc1_for(64, None) == (64, 0.0)                                       # no curve: sent as written
