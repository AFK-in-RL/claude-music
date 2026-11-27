# Reading a listening report

How each part of `report.txt` is made, what it is good for, and how it fails. The numbers come from blind tests
on synthetic multi-instrument songs (known answers) and from a 1940 orchestral recording checked against a
reference score. Read this once per session before analysing music.

Contents: 1 Tempo and meter · 2 Key and scale · 3 Chords · 4 Notes and instrument classes · 5 Instrument tags ·
6 Repetition and form · 7 Reading images · 8 Answering the user · 9 Measured accuracy · 10 Performance ·
11 Production

## 1 Tempo and meter (Beat This!)

- The tracker picks one metrical level. For fast duple music (marches, min'yo, polka) it often tracks half notes,
  so the report's tempo can be half the felt beat. The report prints the doubled value too; decide from the
  music (where do the bass and snare alternate? what note value moves the melody?).
- It can switch level mid-piece. The "local tempo" line shows this per 30 s and flags switches. A real tempo
  change looks gradual or happens at a section boundary; a level switch is an exact factor of 2.
- Downbeats can be spurious. Look at "beats-per-bar counts": a few bars of 1 or 2 beats in a 3/4 or 4/4 piece
  mean extra downbeats were inserted. Re-number bars from the steady bar length rather than trusting the bar
  numbers in that stretch.
- Swing: the tracker reports beats, not swing. Judge swing from the notes (offbeat eighths placed around 2/3 of
  the beat instead of 1/2).

## 2 Key and scale

- The key line is a Krumhansl-Kessler profile match. Treat the top two as candidates, then decide from cadences:
  the chord before a section end (V or V7) and the final chord. Example from testing: the profile said E-flat
  major, but every section ended E-flat7 -> A-flat, so the key was A-flat major.
- Non-Western scales: read the pitch-class weights instead of the key name. A set like G B-flat C D F with A and
  E near zero is the min'yo scale on G (see the scale list in compose-api.md); E F A B C is the in (miyako-bushi)
  scale. Name the scale and its final, and say the key profile does not fit.
- Old recordings may be tuned off A440 (the 1940 test was about 20 cents flat). The models round to the nearest
  semitone, which is fine up to about 40 cents.

## 3 Chords (lv-chordia)

- Root and major/minor are reliable on clear harmony (96-100% of the time on synthetic songs). Sevenths are
  approximate; a 7th reported at a cadence is usually right, elsewhere treat it as a triad.
- Chord changes in the report can lag or lead by a beat when the bass moves (e.g. a root then fifth bass line
  is sometimes read as the fifth's chord on beat 3). Take the chord that covers most of the bar.
- When one chord covers more than half the bars (drones, modal or folk music) the report says so: then the
  chord list says little about form, and harmony questions need the notes instead.

## 4 Notes and instrument classes (YourMT3+)

- Pitches and onsets are much more reliable than the instrument labels. The model has 13 coarse classes (Acoustic
  Piano, Electric Piano, Chromatic Percussion, Organ, Guitar clean/distortion, Bass, Strings, Brass, Reed, Pipe,
  Synth Lead, Synth Pad, Singing Voice) plus Drums.
- Observed confusions (General MIDI sound fonts and one real orchestra):
  - harmonica -> "Brass" (with no trumpet in the tags; this pattern was harmonica 4 times out of 5)
  - jazz guitar -> "Electric Piano", merged with the accompaniment
  - harp -> "Acoustic Piano"/"Electric Piano"
  - violin -> "Strings", sometimes "Singing Voice"
  - oboe -> "Reed" with a few stray "Guitar (distortion)" notes
  - flute -> often dropped entirely (only 6 of 23 notes in one song)
  - a melody may be merged into the accompaniment's class; then the melody is usually the top voice of that class
  - bass is reliably "Bass", but which bass instrument cannot be told from the class
- Missing melody notes happen: about 60% of a reference melody was found in the 1940 recording, 62% in text-only
  tests of synthetic songs. When the melody matters, read it from an image as well (section 7).
- Octave doublings (violins in octaves) appear as pairs like [D4 D5]; the melody is usually the upper one.

## 5 Instrument tags (AST, AudioSet labels)

- Probabilities are small on synthetic audio (0.01-0.2) and somewhat larger on real recordings (up to 0.35 for
  violin). Compare labels with each other, block by block, not with a fixed threshold.
- Reliable when it is the top label: Trumpet, Flute, Violin, Electric piano, Marimba/xylophone. Weak: bass
  instruments (almost never named), guitars, harp.
- Known bias on General MIDI sounds: "Clarinet" as the top label was an oboe in 4 of 4 cases; a real clarinet
  rarely got "Clarinet". On real recordings this bias is untested.
- Tags for the last block (the decay after the music ends) are unreliable.
- Singing labels at 0.01-0.03 are not evidence of a voice; a sung lead typically scores far higher. Say "probably
  instrumental, weak hints of a voice near ..." rather than claiming a singer.
- For one passage, run `musicears.segment` (3 s windows) instead of reading the 4-bar averages.

## 6 Repetition and form

Three detectors, each with its own blind spot:
- **By melody line** (top voice, pitch classes, 8-beat windows; thresholds from shuffled copies of the same
  melody, so chance matches are controlled over the whole piece). Best evidence of repeated tunes; found all six
  pairings of the four melody statements in the 1940 recording. Misses repeats whose top voice changed (a
  different instrument whose notes were transcribed differently, or an accompaniment above the melody).
- **By pitch content** (per-bar pitch-class histograms): catches repeats where the accompaniment also repeats.
- **By chord sequence**: exact per-bar chord matches; good for pop forms, meaningless with static harmony.
- Read offsets as structure: the same offset found in several places (e.g. 109 s between the two halves of a
  piece, 25 s between statements inside each half) is strong evidence of the form. Two offsets that add up to a
  third one confirm each other.

## 7 Reading images (`musicears.views`)

- One lane per semitone, note names on the left; green lines are downbeats, cyan dashes beats (when a beats file
  is given). Use windows of about 8 s; wider windows lose detail because the image is downscaled.
- A note is a harmonic stack: the lowest bright line is the note, the lines above are its harmonics. Do not read
  harmonics as extra notes. A sustained bass also paints lines an octave, a twelfth and two octaves up (F2 gives
  F3, C4, F4); these look like a held chord but move exactly with the bass.
- Timbre cues: wavy lines = vibrato (violin, flute, sax, voice); beaded lines on high harmonics are also vibrato
  crossing lane edges; a strong partial two octaves up (4x) with weak 2x suggests vibraphone; odd harmonics
  stronger than even ones suggest clarinet in its low register; tapering lines with vertical attack streaks are
  plucked or struck (piano, guitar, harp, marimba); straight constant lines with many harmonics are organ, brass
  or reeds without vibrato.
- Drums: kick = broad low blobs, snare = blobs around G3-A3 on beats 2 and 4 with a vertical streak, hi-hat =
  thin vertical streaks at the top.
- Slides show as diagonal strokes; portamento between notes of a string section shows on every octave of a
  doubled line.

## 8 Answering the user

- Lead with the musical answer, then the evidence: "duple meter at about 154 quarter notes per minute (the tracker
  counted half notes, 77 BPM)".
- Mark confidence by source: structure from the models (high), melody from transcription plus image (medium),
  instrument identity (low unless several cues agree).
- Never say you heard something. Say the analysis shows it.
- Offer a zoomed image or a segment check when a question rests on one passage.

## 9 Measured accuracy

Blind tests, 9 synthetic songs, 3 per condition (text report / images only / both):

| item | text | images | both |
|---|---|---|---|
| tempo, meter, key, form | 1.00 | 1.00 | 1.00 |
| chords (root + major/minor, time-weighted) | 0.99 | 1.00 | 1.00 |
| melody notes in a 10 s window (onset + pitch F1) | 0.62 | 0.79 | 0.96 |
| melody instrument, exact | 0.56 | 0.67 | 0.67 |
| instrument set F1 per section | 0.53 | 0.32 | 0.63 |

Caveats: 3 songs per condition, conditions taken in a fixed order (learning effect), and the image condition
used the known song structure to get the tempo. Real recording (1940, mono, orchestral): meter and scale right,
tempo right at the doubled level, 60% of reference melody notes found (chance 13%), all repeated statements found.

## 10 Performance (PERFORMANCE section)

Validated on renders with known settings (`eval/eval_expressive.py`, all 12 checks pass):

| line | what it measures | validation |
|---|---|---|
| tempo | per-beat tempo; ritardando/accelerando stretches; beat-to-beat jitter (under ~2% machine-steady, over ~4% free) | a 110->140 accelerando and 140->80 ritardando were both found at the right times |
| swing | where offbeat onsets fall, measured from the on-beat onsets (cancels the tracker's beat offset) | set 0.50 / 0.60 / 0.67, measured 0.50 / 0.59 / 0.66 |
| dynamics | per-beat level: crescendo/diminuendo stretches, average level by beat in the bar (accent pattern) | a pp->ff->pp arc was found as crescendo 0.5-14.5 s and diminuendo 16-31 s |
| velocity | spread of note onset strength per class (how much the playing varies) | not validated against set velocities; compare classes, not absolute numbers |
| articulation | sounding length / time to next note, top line per class | staccato 0.52 (threshold 0.55: little margin, release tails lengthen notes), legato 1.00 |
| drums | most common 16-step pattern per drum, share of offbeat-16th hits | the transcription relabels drums: a jazz ride came out as low tom and cabasa, so read patterns by position, not by name |

Not measured on purpose: playing ahead of or behind the beat. The transcription pulls onsets onto the grid (a bass
rendered 25 ms late and a hi-hat 20 ms late were both transcribed on the beat), so it needs separated stems.
Vibrato needs a pitch tracker (not installed yet); read it from images (wavy lines).

## 11 Production (PRODUCTION section)

| line | what it measures | validation / caveat |
|---|---|---|
| loudness | integrated LUFS, loudness range, true peak, peak-to-loudness ratio (under 8 dB = heavily limited) | standard BS.1770 / EBU-style measures |
| spectrum | energy share in 7 bands, centroid (brightness), tilt, effective bandwidth | a 4 kHz low-pass measured 4.0 kHz; the 1940 recording reads about 6.3 kHz |
| condition | quietest/loudest frame gap (an upper bound on the noise floor), mains hum, clicks | hum-free renders stay under 3 dB; a hum 30 dB below the music read 7 dB; flagged above 5 dB |
| stereo | L/R correlation per band, side/mid, balance, mono fold-down; mono sources are recognised | |
| pan | median pan per transcribed class from the energy at each note's fundamental | set -0.7 / 0 / +0.7, measured -0.66 / -0.02 / +0.66 |

Not measured on purpose: reverberation time. Decay-based estimates measured the instruments' own release instead
of the room (a dry mix read longer than a reverberant one). Judge space from images (tails after notes) and say
it is a judgement.
