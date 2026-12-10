# Changelog

## 0.1.0 (first release)

- Listening: a text report of a recording (tempo per section, meter, key, chords, notes per instrument class,
  instrument tags and presence, repeated sections, performance and production measurements, separated stems,
  the sung melody and lyrics with word times) and spectrogram images with one labelled lane per semitone.
- Composing: Python scores with checked bar lines, intended harmony, dynamics, patch changes, swing and seeded
  humanisation; accompaniment, bass, drum, march and fanfare patterns; melody tools (motifs, harmonised inner
  voices); static checks and a critique of each melody line.
- Rendering from sampled libraries (orchestral performance patches by default, sustain patches one flag away),
  sfizz with a fix for stuck voices, mixing to loudness targets, MIDI, WAV and MP3 export.
- Singing in Mandarin and English through SoulX-Singer, seeded per phrase with alternative takes, and in
  Japanese through the VOICEVOX engine (kana lyrics, about 70 voices), checked by pitch per note and a Whisper
  transcript per phrase.
- Verification by listening back (beats, chords, pitch content, melody audibility per section), a per-section
  report, texture measures, and a listener-feedback log.
- The Claude Music skill for Claude Code (`skill/claude-music`, installed by `install_skill.py`) with the API, style guides and the
  measured reliability of every listening component; style profiles (`musicears-style.md` per project,
  `~/.musicears/style.md` per listener) override its defaults, which are listed with their sources; a guide
  to writing lyrics that sing; `dev/vocal_balance.py` for the voice against the band.
