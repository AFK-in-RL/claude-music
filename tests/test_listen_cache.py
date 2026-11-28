"""listen.check_cache: a listening cache is reused only for the audio it was made from. Without it, a mix rebuilt
under the same name was reported (and verified) with the previous mix's beats, chords and notes."""
import json, os, time
from musicears import listen


def _touch(p, text="x"):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.write(text)


def _fake_cache(d):
    for f in ("beats.json", "ymt3.json", "ast_bass.npz", "clap_other.npz", os.path.join("stems_htdemucs_6s", "bass.wav")):
        _touch(os.path.join(d, f))


def test_same_audio_keeps_cache_changed_audio_clears_it(tmp_path):
    wav, d = tmp_path / "mix.wav", tmp_path / "listen"
    _touch(str(wav), "audio one")
    d.mkdir()
    assert listen.check_cache(str(wav), str(d)) is False          # empty folder: nothing to clear
    _fake_cache(str(d))
    _touch(str(d / "melody.txt"), "my notes")                      # not a listen cache: must survive
    assert listen.check_cache(str(wav), str(d)) is False
    assert (d / "beats.json").exists() and (d / "stems_htdemucs_6s" / "bass.wav").exists()
    _touch(str(wav), "audio two")                                  # rebuilt mix, same name
    assert listen.check_cache(str(wav), str(d)) is True
    for f in ("beats.json", "ymt3.json", "ast_bass.npz", "clap_other.npz", "stems_htdemucs_6s"):
        assert not (d / f).exists(), f
    assert (d / "melody.txt").read_text() == "my notes"
    assert json.load(open(d / "source.json")) == listen.fingerprint(str(wav))


def test_cache_without_source_record_trusted_only_if_newer_than_audio(tmp_path):
    wav, d = tmp_path / "mix.wav", tmp_path / "listen"
    _touch(str(wav), "audio")
    _fake_cache(str(d))
    old = time.time() - 3600
    os.utime(wav, (old, old))                                      # audio older than the cache: trusted
    assert listen.check_cache(str(wav), str(d)) is False
    assert (d / "beats.json").exists()
    os.remove(d / "source.json")
    os.utime(d / "beats.json", (old - 60, old - 60))               # one cached result older than the audio
    assert listen.check_cache(str(wav), str(d)) is True
    assert not (d / "beats.json").exists()
