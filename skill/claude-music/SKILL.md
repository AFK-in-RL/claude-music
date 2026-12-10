---
name: claude-music
description: Listen to and compose music. Turns audio (wav/mp3/mp4) into a text report and pictures Claude can read (tempo, meter, key, chords, notes per instrument, instrument tags, repeated sections) and lets Claude write multi-part scores in Python, render them with real instrument sounds, mix them, and check the result by listening back. Use this whenever the user shares or names an audio or video file with music, asks what a song or recording sounds like, its tempo, key, chords, melody, instruments, structure or arrangement, wants a transcription or a MIDI of a recording, or asks Claude to compose, arrange, orchestrate, harmonise, re-style or produce music of any kind (orchestral or film score, Japanese traditional or min'yo, jazz or big band, pop or electronic, marches, songs, game music), even if they do not mention tools, MIDI or this skill.
---

# Claude Music: listening to and writing music

You cannot hear. This skill gives you two instruments that make up for it:

- **Ears**: `musicears.listen` runs four analysis models over a recording and writes a plain-text report; `musicears.views` draws spectrogram images with one lane per semitone. You read these the way a musician reads a score and a spectrum analyser.
- **Hands**: `musicears.compose` lets you write a score in Python, check it, render every part with a sound library, mix it, export MIDI and MP3, and then *listen to your own result* with the ears to see whether it came out as intended.

Be honest about this in what you tell the user: you are reading measurements, not hearing. Say which conclusions come from strong evidence and which are guesses (see the reliability table below).

Paths on this machine:
- repository: `{{ROOT}}`
- core Python (composing, images, rendering): `{{CORE_PY}}`
- models Python (listening models, GPU): `{{MODELS_PY}}`

Run every Python command with `-u` so progress lines appear. If an environment is missing, read `{{ROOT}}/README.md` (setup) instead of improvising installs.

## Listening to a recording

1. Make the report (about 1 minute per 3 minutes of audio on a GPU; stages are cached, so re-runs are fast):
   ```
   {{MODELS_PY}} -u -m musicears.listen <audio file> --out <project folder>/listen/<name>
   ```
   Video and mp3 work if soundfile/ffmpeg can read them; otherwise extract a wav first.
2. Read `report.txt` **in full** before saying anything. It has: tempo (per 30 s, with metrical-level switches flagged), meter, key candidates and the pitch-class mix, instrument classes from the transcription, AudioSet tags per 4 bars, INSTRUMENTS (20 instruments scored per 10 s against a presence threshold), repeated sections (by melody line, pitch content and chords), PERFORMANCE (tempo stretches, swing, dynamics, articulation, drum patterns), PRODUCTION (loudness, spectrum, hum and noise, stereo, panning), STEMS (separated vocals/drums/bass/guitar/piano/other with tags and timing; VOICE, sung MELODY and LYRICS), then every bar with its chords, lyric words, the sung line and the notes per instrument.
3. Look before concluding when it matters: draw a zoomed image of the passage and read it.
   ```
   {{CORE_PY}} -u -m musicears.views <audio> <out prefix> <t0> <t1> --beats <listen dir>/beats.json
   ```
   Keep windows to about 8 seconds: the image is downscaled, and narrower windows resolve notes and slides. Lanes are labelled semitones; the lowest bright line of a harmonic stack is the note; wavy lines are vibrato; diagonal strokes are slides; vertical streaks are attacks.
4. For a specific question about one passage ("what instrument plays at 1:19?"), tag just that segment:
   ```
   {{MODELS_PY}} -u -m musicears.segment <audio> <listen dir> <t0> <t1>
   ```
5. To read or reuse a tune, write its melody out as note text, bar by bar (the sung line when there is a singer, otherwise the top line of the melody instrument):
   ```
   {{CORE_PY}} -u -m musicears.melody_text <listen dir> [--from S --to S] [--meter 4] [--key "Eb major"]
   ```
   Notes the transcription missed become rests; check doubtful bars in an image. Set `--meter` when the report's METER line shows the tracker counted half or double bars.
6. Answer with evidence: cite times, numbers and which model said what.

Read `references/listening-guide.md` before your first analysis in a session. It explains each report section and the known failure modes; skipping it leads to confident wrong answers (for example a tempo off by 2x, or "clarinet" for an oboe).

### How far to trust each part (blind synthetic songs, a 1940 recording, and public annotated datasets)

| Report item | Reliability | Notes |
|---|---|---|
| tempo, meter, key, chords (major/minor level), form | high (about 100% on clean music) | tempo may be at half or double the felt beat; static harmony makes chord repeats meaningless |
| melody notes | moderate (60% of notes on an old recording; some instruments' lines are dropped) | confirm important passages in an image |
| instruments present (INSTRUMENTS) | high on real recordings for guitar, piano, voice, violin, cello, drums, synthesizer, sax; lower for clarinet, organ, flute, mandolin | 2x the threshold or more = present, 1-2x = possible; double bass is never detected; on synthetic renders (including your compositions) winds are near chance |
| instrument names from the transcription classes | low (about 60% for melody, near 0 for bass) | use INSTRUMENTS and the stems instead |
| voice present (VOICE) | good | from the separated vocal stem; the transcription's "Singing Voice" class alone also catches trombone and cello |
| sung melody | moderate (note F 0.64 solo, 0.62 after separating the voice from accompaniment; humans agree at 0.75) | pitch accuracy 0.96 after separation; durations loose |
| lyrics | rough (about 1 word in 4 wrong on real songs, English worse than German) | repeated lines may be missing; quote as "the recognition reads" |
| performance, production numbers | validated on renders with known settings | read the guide's caveats (timing size halved, no reverb time) |

## Composing

The workflow is plan -> write -> check -> build -> verify -> revise. Verification is the step that replaces your missing ears, so do not skip it.

Taste is the listener's. Before planning, look for a style profile: `musicears-style.md` in the project folder, then `~/.musicears/style.md`. What the user says now beats the project profile, which beats the global one, which beats this skill's defaults. Every default in this skill (sound set, busy limit, how far the voice stands out, how high a VOCALOID chorus goes, how ornate, how lyrics read) came from one listener and is listed with its source in `references/style-profile.md`, which also has a template. Say in one line which profile you followed and which defaults you assumed.

1. **Plan in words first**: form (sections and bar counts), key and modulations, tempo and meter, the harmonic plan, instrumentation with a role per part (melody, counter, harmony, pad, bass, drums, perc), and the dynamic shape. For a style, read the matching guide: `references/styles/orchestral.md`, `japanese.md`, `jazz.md`, `pop-electronic.md`. For a VOCALOID-style song (Hatsune Miku, Kasane Teto) read "VOCALOID-style J-pop" in `pop-electronic.md` first: the style is heard in three things, all needed: a high voice (how high is the listener's call: one found a chorus at D5-A5 a little too high and settled on a top of about F#5-G5), exact pitch (`sung_pitch = "exact"`: flat notes, quick glides, programmed vibrato; the natural curve sounds like a person), and an ornate J-pop arrangement (string runs, brass hits in the rests, a synth lead hook, four-on-the-floor chorus, a last chorus a semitone up). Piano rock with a natural voice at G4-D5 was heard as no VOCALOID style at all. For a song with words, read `references/lyrics.md` before writing them: a lyric can be right in every word and still read like an essay. For the tune itself read `references/melody.md`: start from a motif and develop it (`musicears.compose.melody`: sequence, invert, augment; `to_text` places the bar lines for you), shape one high point, end phrases on stable degrees.
2. **Write `<name>.py`** in the user's project folder, defining `def score() -> Score`. The API is in `references/compose-api.md`; the short version:
   ```python
   from musicears.compose import Score, theory as th
   def score():
       s = Score("Title", bpm=96, meter=(4, 4), key="D minor", seed=1)
       s.section("A", 0).section("B", s.bar(9))
       prog = s.chords(0, "Dm:4 | Bb:4 | Gm7:2 A7:2 | Dm:4")           # intended harmony, checked later
       v = s.part("violin", "violin", role="melody", pan=0.2)
       v.line(0, "D5:1 E5:.5 F5:.5 A5:2 | G5:1.5 F5:.5 D5:2 | Bb4:1 C5:1 E5:2:s-1 | D5:4")
       v.dyn(0, s.bar(4), "p", "mf")
       ...
       return s
   ```
   Write bar lines (`|`) in every line: the builder checks they land on bar boundaries, which catches miscounted durations immediately.
3. **Build** (static checks, MIDI, stems, mix, mp3; outputs in `<name>.out/` next to the file):
   ```
   {{CORE_PY}} -u -m musicears.compose.build <name>.py
   ```
   Read `check.txt`. Errors (a one-note instrument playing chords) stop the build. Treat warnings as questions: parallel octaves may be an intended doubling; out-of-range notes are usually mistakes. Each melody part also gets a critique (range, steps against leaps, recovery after large leaps, the high point, recurring figures, phrase endings); revise the tune when it says the line has no recurring figure, an unrecovered leap or no clear peak, or that most lines of a section start the same way (heard as a flat verse), unless that is what you meant.
   For a song, check the voice against everything else, section by section (default target: +3 LU or more wherever it sings):
   ```
   {{CORE_PY}} -u {{ROOT}}/dev/vocal_balance.py <name>.py
   ```
   Lower the accompanying parts together (one offset on their `level`s) rather than the voice; if the verses stay low while the choruses pass, put the voice's choruses a little under its verses with `dyn` (every other part is set against the voice's loudness, so that lifts the verses). Instrumental sections then drop with the accompaniment: give the instrument that carries the tune there a part of its own at a level near the voice's.
   Read `sections.txt`: the loudness of each section (is there a dynamic shape, and is any quiet section quiet on purpose? An opening drum corps 16 LU under the fanfare was a mistake; a trio 15 LU under the final strophe was intended), what is loudest besides the melody, and notes where two melody-role parts play different lines (a counter-line on a melody track is mixed at melody level: give it its own part).
4. **Verify by listening** (runs the listening models on the mix, so it uses the GPU for about a minute):
   ```
   {{CORE_PY}} -u -m musicears.compose.verify <name>.py
   ```
   Read `verify.txt`: beat and downbeat agreement, harmony match, pitch-class correlation, melody recall per section, and instrument tags. A LOW mark is a reason to look, not proof of a mistake:
   - low melody recall: the melody is masked (too quiet, same octave as a pad) or in an awkward register;
   - low harmony match: voicings or bass do not state the chord clearly (an inversion like F/C can be heard as another chord); the report names the chords that were misheard;
   - low downbeats: bar starts are ambiguous (no drums, bass changing every two beats). Fine for a rubato piece; for dance-like music put the bass and accents on beat 1;
   - low pitch correlation: wrong notes or a part far too loud.
   Passing marks do not mean it sounds clear: recall stays low for a low-register tune even when a listener finds it clear, and a busy texture that buries a tune can still pass. Clarity, thinness and busyness are judged by the listener (step 6).
   Look at an image of the doubtful passage, fix the score, rebuild, verify again.
5. **Deliver** the mp3 (and MIDI on request) and summarise honestly: what was checked and passed, what you could not check (how it actually sounds to a person), and the sound library's limits.
6. **Ask how it sounds, and log the answer.** Only the listener can say thin, busy, unclear, static or right. Ask for a time or section with the comment, and record it next to the piece:
   ```
   {{CORE_PY}} -u -m musicears.compose.feedback <name>.py --at 0:48-1:20 --label busy,melody_unclear --say "<their words>"
   ```
   Labels: good thin busy melody_unclear static too_quiet too_loud muddy harsh. The log keeps the build's fingerprint and a copy of the judged source; `--measures` prints the texture measures for every judged section, which is how a measure earns trust (compose/texture.py). Fix what they named, rebuild, and ask again.
   When what they say is lasting taste rather than a comment on this piece ("too high for me", "I like it ornate", "always more voice"), offer to add it to their style profile (`references/style-profile.md`).

Keep everything the user may want later (the .py score, outputs) in their project folder, not in a temp directory.

When other work depends on a piece (a video, subtitles, a translation, another session), save each revision under a new file name instead of overwriting the one in use, tell that work before you change anything it reads and again when the new files are ready (what changed, by bar; what did not), and check what you hand over against the score by program: a lyric table's lines and bar numbers against the piece's own lines, not by eye.

## Limits to state plainly

- Builds use sampled instruments where installed (orchestra, piano, baritone sax, jazz bass/guitar/drums, shamisen, taiko; see compose-api.md "Sound sets"). The default `--sound perf` uses the orchestral performance patches (quick attacks, dynamics that change the timbre, automatic legato on long notes); `--sound best` the sustain + staccato patches (softer attacks). Listeners differ in which they prefer: when the sound matters, offer both and log the choice; the rest is the General MIDI SoundFont (GeneralUser GS, demo quality). `mix.txt` says which part used which. The render is only as realistic as the samples.
- Songs with lyrics: Mandarin and English (SoulX-Singer) and Japanese (VOICEVOX, kana lyrics) singing work (a `singer` part with `lyrics`, compose-api.md "Singing"). Check every sung part with `dev/check_singing.py` (pitch per note, a Whisper transcript per numbered phrase) and fix unclear phrases with `dev/audition_takes.py` (other takes) or by rewriting: an unstressed syllable on a short note is the usual cause. Mandarin and English have one timbre each, a narrow range (English about C4-Bb4); Japanese has about 70 VOICEVOX voices, whose published audio needs the character's credit. Report the take-0 word error rate, and say when takes were chosen by the same recogniser.
- Analysis models were trained on Western recordings; Japanese instruments, old recordings and dense mixes are less reliable. Neither the 20 instrument classes nor the AudioSet labels name Japanese instruments (AudioSet's nearest are Zither, Sitar and Gong): identify shamisen, koto, shakuhachi or taiko from images and context, and say it is a judgement.
- Verification checks that what you wrote is audible and coherent; it cannot judge whether it is beautiful. Say so instead of claiming it sounds good.
