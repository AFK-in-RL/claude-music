# musicears

Tools that let a language-model agent (built for Claude Code) **listen to music** and **write music**, and a
Claude Code skill that teaches the agent to use them.

A language model cannot hear. musicears translates audio into things it can read, and lets it check its own
compositions by listening back:

- **Listening**: one command runs four analysis models over a recording and writes a plain-text report: tempo per
  section, meter, key and pitch-class profile, chords, notes per instrument class, instrument tags, repeated
  sections (melody-line, pitch-content and chord-sequence detectors), and a bar-by-bar listing. Spectrogram
  images with one labelled lane per semitone show any passage in detail.
- **Composing**: scores are written in Python (note text with bar-line checks, tempo ramps, meter and key changes,
  intended harmony, dynamics curves, scoops and falls, patch changes, swing, seeded humanisation, reusable
  accompaniment/bass/drum patterns, Western and Japanese scales), statically checked (ranges, one-note
  instruments playing chords, parallel fifths and octaves, non-chord tones on strong beats, muddy low voicings),
  rendered per part with a sound library, mixed to loudness targets, and exported to MIDI, WAV and MP3.
- **Closing the loop**: `verify` listens to the rendered mix with the same models and compares what was heard
  with the score (beats, bar starts, chords, pitch-class profile, melody audibility per section).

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
the repeat detector. Instrument naming is the weak spot (bass instruments almost never identified). Details and
caveats: `skill/musicears/references/listening-guide.md`.

## Requirements

- Windows 10/11 or Linux, Python 3.12.
- For listening: an NVIDIA GPU is strongly recommended (a minute or so per 3 minutes of audio). The pinned build
  is PyTorch 2.8.0 with CUDA 12.8 (supports RTX 50-series). CPU works but is slow.
- About 1 GB for the listening models; sound libraries are optional and large.

## Setup

Two environments are needed because the transcription model pins old versions of numpy and transformers.

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-core.txt -e . --no-deps

python -m venv .venv_models
.venv_models/Scripts/python -m pip install -r requirements-models.txt -e . --no-deps
.venv_models/Scripts/python -u setup_models.py        # pinned, checksummed downloads into ext/
```

(On Linux use `bin/python` instead of `Scripts/python`.)

Sound: put a General MIDI SoundFont at `ext/sounds/GeneralUser-GS.sf2`
([GeneralUser GS](https://github.com/mrbumpy409/GeneralUser-GS), free for any use). Better sound libraries:
`setup_sounds.py` (in progress).

Install the skill for Claude Code:

```
.venv/Scripts/python install_skill.py
```

## Usage

```
# listen
.venv_models/Scripts/python -u -m musicears.listen song.wav --out listen/song
.venv/Scripts/python -u -m musicears.views song.wav listen/song/view 30 38 --beats listen/song/beats.json
.venv_models/Scripts/python -u -m musicears.segment song.wav listen/song 78.7 81.8

# compose (see examples/ and skill/musicears/references/compose-api.md)
.venv/Scripts/python -u -m musicears.compose.build examples/night_ferry.py
.venv/Scripts/python -u -m musicears.compose.verify examples/night_ferry.py
```

## Repository layout

| path | contents |
|---|---|
| `musicears/` | listening (`listen`, `views`, `segment`, model wrappers) and `compose/` |
| `skill/musicears/` | the Claude Code skill (instructions and reference guides) |
| `eval/` | blind-test generators and scorers (quiz and exam songs, repeat-detection evaluation) |
| `examples/` | example pieces |
| `tests/` | unit tests (CPU only) |
| `setup/`, `setup_models.py` | pinned model manifest and downloader |

Nothing large is committed: model weights, sound libraries, generated audio and analyses live in gitignored
folders (`ext/`, `work/`, `*.out/`).

## Third-party components (downloaded, not redistributed)

| component | use | licence |
|---|---|---|
| [Beat This!](https://github.com/CPJKU/beat_this) | beats and downbeats | MIT |
| [lv-chordia](https://pypi.org/project/lv-chordia/) | chord recognition | MIT |
| [YourMT3+](https://huggingface.co/mimbres/YourMT3) | multi-instrument transcription | Apache-2.0 on Hugging Face (the authors' GitHub text says GPL-3.0) |
| [AST AudioSet](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) | instrument tags | BSD-3-Clause |
| [TinySoundFont](https://pypi.org/project/tinysoundfont/) | rendering | MIT |

The YourMT3+ checkpoint is loaded with PyTorch's weights-only unpickler and an explicit allow-list of classes.

## Licence

musicears is dual-licensed:

- **GNU Affero General Public License v3.0 only** (`AGPL-3.0-only`, see [LICENSE](LICENSE)). You may use, study,
  modify and share it under the AGPL. If you distribute it, or let people use a modified version over a network,
  you must make the complete corresponding source available to them under the same licence.
- **Commercial licence**: to use musicears in a proprietary product or service without the AGPL's obligations,
  obtain a commercial licence from the copyright holder (contact: see the repository owner's profile).

Contributions are accepted under the terms in [CONTRIBUTING.md](CONTRIBUTING.md), which keep dual licensing
possible. Third-party models and sound libraries are not part of musicears and keep their own licences (tables
above and in `setup/`).
