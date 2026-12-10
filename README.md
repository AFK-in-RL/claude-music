# Claude Music

**English** | [日本語](README.ja.md)

Ears and hands for Claude: a [Claude Code](https://claude.com/claude-code) skill, and the tools behind it, for
**listening to music** and **writing music**.

A language model cannot hear. Claude Music turns a recording into text and pictures it can read; lets it write a
score in Python, render it with sampled instruments and a singing voice, and mix it; and lets it check its own
result by listening back with the same tools. The skill is the set of instructions that teaches the agent to use
these tools, and how far to trust each of them. The Python package behind it is named `musicears`: that is the
name in the commands below.

## What it does

- **Listening**: one command runs the analysis models over a recording and writes a plain-text report: tempo per
  section, meter, key and pitch-class profile, chords, notes per instrument class, instrument tags and scored
  instrument presence, repeated sections (melody-line, pitch-content and chord-sequence detectors), performance
  (tempo stretches, swing, dynamics, articulation, drum patterns) and production measurements (loudness, spectrum,
  noise and hum, stereo, panning), source separation with per-stem tags and timing, the sung melody and the
  lyrics with word times, and a bar-by-bar listing. Spectrogram images with one labelled lane per semitone show
  any passage in detail.
- **Composing**: scores are written in Python (note text with bar-line checks, tempo ramps, meter and key changes,
  intended harmony, dynamics curves, scoops and falls, patch changes, swing, seeded humanisation, reusable
  accompaniment/bass/drum patterns, Western and Japanese scales), statically checked (ranges, one-note
  instruments playing chords, parallel fifths and octaves, non-chord tones on strong beats, muddy low voicings),
  rendered per part from sampled instrument libraries where installed (orchestra, grand piano, jazz bass, guitar
  and drums, shamisen, taiko; checked key by key for range and pitch) or a General MIDI SoundFont, mixed to
  loudness targets, and exported to MIDI, WAV and MP3. Sung parts with lyrics are synthesised at the written pitches
  and times: Mandarin and English by SoulX-Singer (repeatable, seeded per phrase, with alternative takes),
  Japanese by the VOICEVOX engine.
- **Closing the loop**: `verify` listens to the rendered mix with the same models and compares what was heard
  with the score (beats, bar starts, chords, pitch-class profile, melody audibility per section);
  `dev/check_singing.py` compares a sung part's pitch with the written notes and its words, phrase by phrase,
  with the lyrics. A listener-feedback log keeps judgements next to the piece they were made on.

## Using it

After the setup below, talk to Claude Code as usual. The skill is picked up when you give it an audio or video
file, or ask for music:

- "Listen to `song.mp3`. What key and tempo is it in, and what are the chords of the chorus?"
- "Which instrument plays the tune at 1:19?"
- "Write the melody of this recording out as notes."
- "Write a two-minute march for wind band, then listen to it and fix what does not come through."
- "Write a song in Japanese for a VOCALOID-style voice."

Claude runs the tools, reads the reports and the images, and says which of its conclusions rest on strong
evidence and which are guesses. The same tools can be run by hand:

```
# listen
.venv_models/Scripts/python -u -m musicears.listen song.wav --out listen/song
.venv/Scripts/python -u -m musicears.views song.wav listen/song/view 30 38 --beats listen/song/beats.json
.venv_models/Scripts/python -u -m musicears.segment song.wav listen/song 78.7 81.8

# compose (see examples/ and skill/claude-music/references/compose-api.md)
.venv/Scripts/python -u -m musicears.compose.build examples/night_ferry.py
.venv/Scripts/python -u -m musicears.compose.verify examples/night_ferry.py
```

## How well it works

Blind tests on 9 synthetic multi-instrument songs (answers hidden until scoring), 3 songs per condition:

| item | text report | images | both |
|---|---|---|---|
| tempo, meter, key, form | 1.00 | 1.00 | 1.00 |
| chords (root + major/minor) | 0.99 | 1.00 | 1.00 |
| melody notes, 10 s window (F1) | 0.62 | 0.79 | 0.96 |
| melody instrument, exact name | 0.56 | 0.67 | 0.67 |

On a 1940 mono orchestral recording: meter and scale correct, tempo correct at the doubled metrical level, 60% of
the reference melody's notes recovered (13% by chance), all six pairings of the four melody statements found by
the repeat detector.

Components measured on public annotated data (scripts in `eval/`):

| component | data | result |
|---|---|---|
| instrument presence, 20 classes | OpenMIC-2018 test split (5,085 real clips) | mean average precision 0.86 (AudioSet labels alone 0.825) |
| the same | MusicNet (330 classical recordings) | piano, violin, cello 0.98-0.99, clarinet 0.87, flute 0.58; double bass not detected |
| the same | BabySlakh (synthetic renders) | 0.65; wind instruments weak on synthetic audio |
| sung pitch contour | vocadito (40 solo singers) | raw pitch accuracy 0.98 |
| sung notes (onset 50 ms, pitch 50 cents) | vocadito | F-measure 0.64 (two human annotators agree at 0.75) |
| lyrics from the separated voice | JamendoLyrics (79 real songs, 4 languages) | word error rate 0.24 (German 0.13, English 0.31) |
| swing, tempo changes, dynamics, articulation, panning | renders with known settings | 13 of 13 checks pass |
| synthesised singing (pitch, words) | an English test song (17 phrases, 102 words) and a Mandarin one (32 characters) | notes within 50 cents 94% and 95%; English word error rate 5% with every phrase in its first take (Whisper per phrase) |
| the same, Japanese (VOICEVOX) | a 150 BPM song (452 notes, 22 phrases) | notes within 50 cents 94%; every line's words heard right (character error rate 6%, all of it script variants) |

Details and caveats: `skill/claude-music/references/listening-guide.md`.

## Requirements

- Developed and tested on Windows 11 with Python 3.12. Linux is untested. Two of the optional downloads are
  Windows builds: sfizz, the player for the sampled instrument libraries (elsewhere, a `sfizz_render` on the
  PATH is used), and the VOICEVOX engine (an engine already running on 127.0.0.1:50021 is used as it is).
- For listening: an NVIDIA GPU is strongly recommended (a minute or so per 3 minutes of audio). The pinned build
  is PyTorch 2.8.0 with CUDA 12.8 (supports RTX 50-series). CPU works but is slow.
- About 5.5 GB for the listening models (transcription, beats, tags, separation, pitch, lyrics); sound libraries
  (about 7 GB), singing (2.8 GB of weights plus its own environment, about 8 GB with PyTorch) and evaluation
  data (about 15 GB) are optional.

## Setup

Clone this repository and run the following inside it. Two environments are needed because the transcription
model pins old versions of numpy and transformers.

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-core.txt -e . --no-deps

python -m venv .venv_models
.venv_models/Scripts/python -m pip install -r requirements-models.txt -e . --no-deps
.venv_models/Scripts/python -u setup_models.py        # pinned, checksummed downloads into ext/
```

(On Linux use `bin/python` instead of `Scripts/python`.)

Sound: put a General MIDI SoundFont at `ext/sounds/GeneralUser-GS.sf2`
([GeneralUser GS](https://github.com/mrbumpy409/GeneralUser-GS), free for any use). Further sampled-instrument
libraries (about 7 GB, each under its own licence listed in `setup/sounds_manifest.json`):

```
.venv_models/Scripts/python -u setup_sounds.py
```

Optional, singing (a third environment: SoulX-Singer pins packages the others cannot share):

```
python -m venv .venv_sing
.venv_sing/Scripts/python -m pip install torch==2.8.0+cu128 torchaudio==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.venv_sing/Scripts/python -m pip install -r setup/venv_sing.txt
.venv_sing/Scripts/python -u setup/fetch_singing.py   # code, weights and pronunciation data, pinned and checksummed
```

Optional, Japanese singing (the VOICEVOX engine, 3.0 GB, run on the CPU; unpacking needs 7-Zip):

```
.venv/Scripts/python -u setup/fetch_voicevox.py
```

Optional, for the instrument-presence probe (otherwise the AudioSet labels are mapped directly) and for the
evaluation scripts: download the datasets in `setup/data_manifest.json` (about 15 GB) and train the probe locally.

```
.venv_models/Scripts/python -u setup_sounds.py --manifest setup/data_manifest.json --dest ext/data
.venv_models/Scripts/python -u -m musicears.instrument_probe train
```

The probe's training audio (OpenMIC-2018, from the Free Music Archive) is mostly under non-commercial Creative
Commons licences, so the weights are made on your machine and never shipped. `train --open-only` uses only the
CC BY / CC0 / public-domain clips (weaker: mean average precision 0.823).

Install the skill for Claude Code (it is copied to `~/.claude/skills/claude-music` with this machine's paths filled
in; `--dest DIR` installs it into a project's `.claude/skills` instead):

```
.venv/Scripts/python install_skill.py
```

## Your own style

The skill's defaults (sound set, how busy an arrangement may get, how far a voice stands over the band, how
high a VOCALOID-style chorus goes, how lyrics read) are one listener's taste, each listed with its source in
`skill/claude-music/references/style-profile.md`. Write your own in `musicears-style.md` in a project folder, or
in `~/.musicears/style.md` for every project (a template is in the same file); the agent reads them before
composing, and what you ask for in the conversation overrides both.

## Repository layout

| path | contents |
|---|---|
| `musicears/` | listening (`listen`, `views`, `segment`, model wrappers) and `compose/` |
| `skill/claude-music/` | the Claude Code skill (instructions and reference guides) |
| `eval/` | blind-test generators and scorers; evaluations of repeats, performance and production measures, singing voice, lyrics and instrument presence on public datasets |
| `examples/` | example pieces |
| `dev/` | listening checks and probes used while developing: sung parts (`check_singing`, `audition_takes`, `vocal_balance`), sound-library measurements, stuck-note detection |
| `tests/` | unit tests (CPU only) |
| `setup/`, `setup_models.py`, `setup_sounds.py` | pinned manifests and downloaders; environments for singing (`venv_sing.txt`, `fetch_singing.py`, `fetch_voicevox.py`) and for re-running the MOSS-Music evaluation (`venv_moss.txt`, `fetch_moss.py`) |

Nothing large is committed: model weights, sound libraries, generated audio and analyses live in gitignored
folders (`ext/`, `work/`, `*.out/`).

## Third-party components (downloaded, not redistributed)

| component | use | licence |
|---|---|---|
| [Beat This!](https://github.com/CPJKU/beat_this) | beats and downbeats | MIT |
| [lv-chordia](https://pypi.org/project/lv-chordia/) | chord recognition | MIT |
| [YourMT3+](https://huggingface.co/mimbres/YourMT3) | multi-instrument transcription | Apache-2.0 on Hugging Face (the authors' GitHub text says GPL-3.0) |
| [AST AudioSet](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) | instrument tags, features for the instrument probe | BSD-3-Clause |
| [Demucs](https://github.com/facebookresearch/demucs) htdemucs_ft, htdemucs_6s | source separation | code MIT; the Hugging Face weight mirrors carry no licence tag, and the models were trained on MUSDB18-HQ (research use) plus internal data: commercial users should check |
| [torchcrepe](https://github.com/maxrmorrison/torchcrepe) | sung pitch contour | MIT |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) with Whisper large-v3 | lyrics | MIT |
| [CLAP](https://huggingface.co/laion/clap-htsat-fused) (clap-htsat-fused) | zero-shot instrument names, including Japanese instruments | Apache-2.0 |
| [TinySoundFont](https://pypi.org/project/tinysoundfont/) | rendering SoundFonts | MIT |
| [sfizz](https://sfz.tools/sfizz/) | rendering SFZ instrument libraries | BSD-2-Clause |
| [SoulX-Singer](https://github.com/Soul-AILab/SoulX-Singer) code and weights | singing voice synthesis (its two example prompt voices) | Apache-2.0 |
| [VOICEVOX ENGINE](https://github.com/VOICEVOX/voicevox_engine) and its voices | Japanese singing | engine LGPL-3.0 (dual-licensed); each voice under its character's terms, which ask for a credit such as "VOICEVOX:" plus the character's name |
| [g2p_en](https://github.com/Kyubyong/g2p), [NLTK](https://www.nltk.org/) with CMUdict 0.6 and the averaged perceptron tagger | English pronunciation | Apache-2.0; CMUdict use unrestricted (acknowledgement requested); tagger MIT |
| sampled instrument libraries (Virtual Playing Orchestra, Salamander Grand Piano, Karoryfer sets, yukishami, SCC Taiko, ...) | instrument sounds | per library, listed in `setup/sounds_manifest.json` (CC0, CC BY, CC BY-SA, free-use terms); renders made with the CC BY-SA taiko may need to carry that licence |

The YourMT3+ checkpoint is loaded with PyTorch's weights-only unpickler and an explicit allow-list of classes;
the Demucs weights are safetensors whose metadata may only name Demucs classes. CLAP
([laion/clap-htsat-fused](https://huggingface.co/laion/clap-htsat-fused), Apache-2.0, safetensors) gives a
zero-shot ranking that includes Japanese instruments; it is weaker than AST on common instruments (OpenMIC mean
AP 0.72) and is used as a hint only. It replaced `laion/larger_clap_music`, whose published weight file holds
untrained weights (every normalisation weight exactly 1.0); the loader still refuses such weights.

Evaluation datasets (`setup/data_manifest.json`, not redistributed): vocadito, BabySlakh, OpenMIC-2018 and
MusicNet (CC BY 4.0; OpenMIC and MusicNet audio under per-recording licences) and JamendoLyrics (per-track,
mostly non-commercial: evaluation only).

## Licence

Claude Music is dual-licensed:

- **GNU Affero General Public License v3.0 only** (`AGPL-3.0-only`, see [LICENSE](LICENSE)). You may use, study,
  modify and share it under the AGPL. If you distribute it, or let people use a modified version over a network,
  you must make the complete corresponding source available to them under the same licence.
- **Commercial licence**: to use Claude Music in a proprietary product or service without the AGPL's obligations,
  obtain a commercial licence from the copyright holder (contact: see the repository owner's profile).

Contributions are accepted under the terms in [CONTRIBUTING.md](CONTRIBUTING.md), which keep dual licensing
possible. Third-party models and sound libraries are not part of Claude Music and keep their own licences (tables
above and in `setup/`).
