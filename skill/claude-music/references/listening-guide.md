# Reading a listening report

How each part of `report.txt` is made, what it is good for, and how it fails. The numbers come from blind tests
on synthetic multi-instrument songs (known answers) and from a 1940 orchestral recording checked against a
reference score. Read this once per session before analysing music.

Contents: 1 Tempo and meter · 2 Key and scale · 3 Chords · 4 Notes and instrument classes · 5 Instruments ·
6 Repetition and form · 7 Reading images · 8 Answering the user · 9 Measured accuracy · 10 Performance ·
11 Production · 12a Melody as note text · 12 Stems, voice, sung melody and lyrics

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

## 5 Instruments: AUDIO TAGS (AST, AudioSet labels) and INSTRUMENTS (20 classes)

Two views of the same model. AUDIO TAGS prints raw AudioSet labels (more instruments, such as harmonica, harp,
sitar, zither, gong; no Japanese instruments by name); INSTRUMENTS scores 20 common instruments with a presence
threshold and measured accuracy.

**INSTRUMENTS** (`musicears.instrument_probe`): 10 s windows; each number is score / threshold, so 1.0x is the
boundary (thresholds set for best F1 on labelled real recordings). The scorer is the mean of a probe trained on
OpenMIC-2018 and the AudioSet labels mapped to the 20 classes (or the mapping alone if no probe is installed; the
section header says which). Average precision per class (1.0 = perfect ranking; chance = share of positives):

| instrument | real recordings (OpenMIC test, 5,085 clips) | synthetic renders (BabySlakh, 10 s windows) |
|---|---|---|
| guitar, piano, voice, violin, cymbals, drums, synthesizer | 0.98-0.997 | guitar 0.93, piano 0.95, drums 0.985, synthesizer 0.45 (chance 0.35) |
| saxophone, mallet percussion, cello | 0.89-0.94 | saxophone 0.11 (chance 0.07), mallets 0.47 (chance 0.12) |
| trumpet, trombone, ukulele, banjo, bass | 0.76-0.90 | trumpet 0.94, trombone 0.51 (chance 0.04), bass 0.95 (chance 0.91) |
| accordion, flute, mandolin, organ | 0.66-0.75 | flute 0.34 (chance 0.19), organ 0.55 (chance 0.17) |
| clarinet | 0.56 | not scored |
| mean | 0.86 (mapping alone 0.825, probe alone 0.867) | 0.65 (mapping alone 0.656, probe alone 0.641) |

Classical chamber and solo recordings (MusicNet: 330 recordings, 34 h, 24,080 windows, every note labelled;
neither model trained on it; `eval/eval_musicnet_instruments.py`), F1 per window at >= 1x / >= 2x:
piano 0.90 / 0.93, violin 0.88 / 0.92 (viola counted as violin), cello 0.83 / 0.91, clarinet 0.72 / 0.69,
flute 0.44 / 0.36, double bass 0.01 / 0.00. By ensemble (>= 1x): solo piano 0.99, string quartet 0.92, piano
trio 0.97, accompanied violin 0.76, wind quintet 0.66, solo cello 0.48. Horn, oboe and bassoon have no class and
come out as saxophone, trumpet or trombone in 47-81% of their windows at >= 1x (14-18% at >= 2x). So in classical
music: trust piano, violin and cello; read clarinet and flute as possible; a double bass in an ensemble is not
detected; a wind "saxophone" or "trumpet" under 2x in a classical piece is more likely a horn, oboe or bassoon.
A probe trained on MusicNet for viola, horn, oboe, bassoon and flute did well on MusicNet pieces it had not
heard (average precision 0.66-0.92, cross-validated by composition) but not on sampled orchestral instruments
(on rendered stems it called trombones and tuba "horn" and clarinets "flute"), so it is not used
(`eval/eval_musicnet_probe.py`).
An audio language model was tried for this too: MOSS-Music-8B-Instruct (OpenMOSS, Apache-2.0), asked to name the
instruments of 105 MusicNet clips of 30 s (`eval/eval_moss_instruments.py`). It answered "piano" for 85 of them,
named no horn, oboe, bassoon or clarinet (recall 0 for each; the scorer above reaches clarinet F1 0.72), and
asked in Chinese it called a wind quintet and a string quartet "a cappella voices". Free descriptions were
sometimes right (a piano quintet's strings and piano) but not reliably. Not used for instruments.

- On real recordings trust the strong classes; for clarinet, organ, mandolin, flute and accordion say "possibly".
- Classical recordings (MusicNet: 330 recordings, 24,000 windows, never seen by AST or the probe): piano 0.99,
  violin 0.985, cello 0.98, clarinet 0.87, flute 0.58, and double bass 0.03 = chance: the "bass" class learned
  bass guitar and does not detect a double bass at all. The thresholds were set on mostly popular music, so in
  classical ensembles 1-2x is weak evidence: without the instrument, piano reached 1x in 39% of windows but 2x
  in 4%; violin 20% / 11%; cello 22% / 8%; clarinet and flute 4-6% / 0%. Popular-music classes rarely fire on
  classical music (voice, drums, guitar at most 0.1% of windows; saxophone 6%, organ and accordion 4%).
- Rule of thumb: 2x or more = present; 1-2x = possible (check the AUDIO TAGS, stems and images); a single window
  at 1-2x means little.
- Double bass in classical music is not identified by anything in the report. Tested on 85 MusicNet recordings
  with cello or double bass (cello as the hard case): the mix's "bass" score was at chance (AP 0.05, chance
  0.05); the separated bass stem's level and its own "bass" score did better (0.18 and 0.22) but still fired on
  cello passages, because Demucs puts low cello into the bass stem. So an active bass stem means "a bass or low
  strings". In jazz and pop (no cello) an active bass stem with "bass" in its INSTR is a fair sign of a bass;
  say upright or electric from the style and images (plucked decay, slides), as a judgement.
- On synthetic audio (General MIDI or sampled-instrument renders, including your own compositions) the wind
  classes are weak: saxophone and flute are barely better than chance. Use images (section 7) for winds.
- "bass" was the biggest gain from the probe on real recordings (AP 0.46 with the AudioSet labels, 0.76 now).
- Stems: the STEMS section prints the same scores per separated stem (INSTR). That is not validated (the probe
  saw only full mixes); use it to name what is in a stem, together with the stem's AST tags.

**CLAP** (the "CLAP" part of each STEMS line; laion/clap-htsat-fused): zero-shot ranking among 51 instrument
names, including shamisen, koto, shakuhachi, shinobue and taiko, which AudioSet does not have.
- Common instruments: weaker than the AudioSet labels (OpenMIC mean AP 0.72 vs 0.83); it called a piano
  "celesta" and a violin "viola". Use INSTRUMENTS and AUDIO TAGS for these, not CLAP.
- Japanese instruments, 51 test clips (indicative only, partly synthetic): a sampled shamisen was named first
  in 3 of 3 clips (AudioSet said Pizzicato / Banjo); taiko was in the top 3 in 6 of 6 (AudioSet said Timpani;
  CLAP's first pick was often "brushed jazz drums"); shakuhachi ranked third behind "shinobue bamboo flute"
  (the family is right); koto was never in the top 3 in 12 clips, 9 of them from real recordings (read as
  guitar, harp, sitar or marimba). The General MIDI shamisen patch was not recognised at all.
- False alarms on Western music (5,085 OpenMIC clips, full mixes): a Japanese name came first in 8% of clips,
  mostly "shinobue bamboo flute" (6%; top 3 in 17%) and "shamisen" (1.6%; top 3 in 7%); "taiko" and
  "shakuhachi" came first in 0.2%. On separated stems it is worse: the drum stem of a pop song ranked
  "shakuhachi" first (breathy cymbal noise).
- So: "taiko" in CLAP's top 3 is good evidence; "shamisen" first is a useful hint (check for plucked attacks
  with a snapped, buzzy onset in images); a bamboo flute means little; CLAP's silence about koto means nothing.
- Koto: use the INSTRUMENTS section's "zither" line instead (koto is a long zither, and AudioSet's Zither label
  responds to it). Zither >= 0.08 held for 8 of 12 koto clips (6 of 9 from real recordings, 2 of 3 General MIDI
  ones), for none of 39 other clips (shamisen, guitar, harp, sitar, banjo, ...) and for 2.7% of windows of
  Western music. So a high share of windows means "a zither: koto, or another zither (guzheng, kayagum,
  hammered dulcimer)"; decide which from the scale (in / hirajoshi pentatonic) and context, and say so.

**AUDIO TAGS** (raw AudioSet labels, 3 s windows averaged per 4 bars):
- Probabilities are small (0.001-0.2): the F1-best thresholds on real recordings are 0.001-0.04. Compare labels
  with each other, block by block, not with a fixed threshold.
- On General MIDI renders the top label was often wrong: "Clarinet" was an oboe in 4 of 4 cases, bass
  instruments were almost never named, guitars and harp were weak. On real recordings the same labels are far
  better (table above), so the earlier weakness was largely the synthetic sounds.
- Tags for the last block (the decay after the music ends) are unreliable.
- Singing labels at 0.01-0.03 are not evidence of a voice; check the STEMS section's VOICE line (section 12).
- For one passage, run `musicears.segment` (3 s windows) instead of reading the 4-bar averages.
- Licence note: the probe is trained locally (`python -u -m musicears.instrument_probe train`) from OpenMIC, whose
  audio is mostly under non-commercial licences; `train --open-only` uses only CC BY / CC0 / public-domain clips
  (mean AP 0.823 on real recordings, no better than the mapping alone).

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

Playing ahead of or behind the beat is never taken from the transcription: it pulls onsets onto the grid (a bass
rendered 25 ms late and a hi-hat 20 ms late were both transcribed on the beat). The STEMS section's TIMING line
measures it on separated stems instead, with these limits: a bass played exactly with the kick reads about +9 ms
(slower attack), and a bass 25 ms late read +20 ms (the size comes out roughly halved because kick bleed in the
bass stem adds on-beat onsets). Use it for direction ("the bass sits clearly behind the drums"), not exact
milliseconds; differences under about 10 ms mean nothing.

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

## 12a Melody as note text (`musicears.melody_text`)

Writes a recording's melody bar by bar in the composing notation. Source: the sung notes when the report found a
voice, otherwise the top line of one transcription class (the class that is on top while others sound below it),
with notes more than an octave below the line's upper register dropped as accompaniment showing through.
- On a General MIDI render of a known score, 7 of 8 bars came back exactly (pitches and durations); the eighth
  lost one note the transcription missed. On the same score rendered with sampled strings, the transcription
  missed many violin notes: those bars come back with rests, and where nearly all melody notes were missing the
  harp's notes showed through. So rests in the output can be missed notes: look at an image of those bars.
- Durations are quantised to a quarter beat, or a third where a beat's onsets fit triplets; sung lines with
  ornaments give values like 5/6. Read them as approximate rhythm.
- The bar grid follows the tracked downbeats: if the report's METER line shows half or double bars, pass
  `--meter`; the key is the report's first estimate (written conventionally, Eb not D#) unless `--key` is given.

## 12 Stems, voice, sung melody and lyrics (STEMS section, and Voice / Lyrics rows in BARS)

**Separation** (Demucs): vocals, drums and bass come from htdemucs_ft, guitar, piano and other from htdemucs_6s
(the 6-stem model put a plucked upright bass into its guitar stem). Each stem line gives its level against the
sum of stems and the share of seconds it is active; low-level activity in a stem is often bleed of other parts.

**VOICE**: voice counts as present where the vocal stem is within 12 dB of the mix and not near silence. A 1940
orchestral recording with no singer read "no sustained voice (vocal stem active 4%)". When present, the line
gives the pitched-frame share, range, median note and vibrato.
- Pitch contour (torchcrepe, with a level gate: frames more than 40 dB below the stem's loud frames are unpitched).
  On 40 solo singers (vocadito): raw pitch accuracy 0.98, voicing recall 0.99. False voicing 0.21, but 0.07 when
  note edges may differ by 50 ms: pitched stretches run slightly long at note ends.

**MELODY / "Voice (stem)" rows in BARS**: note boundaries from YourMT3 run on the vocal stem, pitch from the
contour (median inside each note). The singer's median offset from A440 is printed and removed before naming
notes, so a singer 30 cents flat is not rounded onto the wrong semitone.
- vocadito, onset within 50 ms and pitch within 50 cents: F-measure 0.64. Two human annotators agree at 0.75;
  YourMT3's own pitches give 0.49 and the contour alone 0.53 (YourMT3 finds onsets better, 0.72 vs 0.59 onset
  F; the contour has the better pitch).
- After separation (the same 40 singers mixed over instrumental accompaniment, then the report's pipeline):
  vocal level with the accompaniment (0 dB): pitch accuracy 0.96, note F 0.62; vocal 6 dB quieter: 0.92 and
  0.57. So the sung line survives separation well; backing vocals, which were not tested, will be mixed in.
- Note ends are weak (with offsets also scored, F is about 0.36). Read durations loosely.

**LYRICS** (Whisper large-v3 on the whole vocal stem; every segment is shown, and its words appear per bar in
BARS as `word@beat`). Word error rate (edits / reference words):

| data | result |
|---|---|
| 79 real songs, separated vocals (JamendoLyrics) | 0.24 overall (two runs): English 0.30-0.31, French 0.28, German 0.13-0.14, Spanish 0.21-0.22; language identified 79/79 |
| the same 79 songs, MOSS-Music-8B-Instruct (an audio language model; `eval/eval_moss_lyrics.py`) | 0.61 on the mix, 0.51 on the separated vocals: 4 songs ran into endless repetition ("oh oh oh ...", 2,000 words); without them 0.31 against Whisper's 0.235 on the same songs; per-song median 0.29 against 0.21. Better than Whisper on 24 of 79 songs. Not used |
| 40 solo singers (vocadito) | English 0.10 (17 clips), French 0.13 (9), Tagalog 0.20 (6); Catalan, Spanish, Hawaiian 0.5-0.6 (1-2 clips each); Mandarin 0.12 character error rate (2 clips) |

Read lyrics as "the recognition reads ...", never as the official text. Known failure modes:
- Repeated lines can be missing: three sung repeats of a line came out once. Do not count repeats from the text;
  use the melody and form sections. Missing words are the main error in English (17% of the sung words were
  missing, against 4% in German); in the worst songs whole verses were absent. Decoding the missing phrases a
  second time (sung phrases that got no word) was tested and not adopted: 0.238 -> 0.234 overall, but better on
  one half of the songs and worse on the other. Replacing Whisper's speech detector with the sung phrases
  (silence elsewhere) helped English (0.31 -> 0.24) but hurt the other languages (German 0.13 -> 0.24) and was
  inconsistent between halves even for English, so it was not adopted either: the missing words are a limit of
  the recogniser on singing.
- Invented text where nobody sings clearly: "Thank you for watching" on a held final note; "Thank you." in
  instrumental gaps when stretches without voice were sent to the recogniser.
- Syllable singing ("la la la") can give nothing at all or a long loop; segments with very repetitive text are
  marked "possibly a decoding loop" (sung choruses can trigger this too, so they are marked, not removed).
- Less common languages: word boundaries and close-language confusion (Catalan read as Spanish once).
- Two filters were tested and rejected because they removed real lyrics: Whisper's no-speech probability
  (0.45-0.83 on correctly recognised sung lines; error rate 0.24 -> 0.43) and dropping repetitive segments
  (0.24 -> 0.27). Decoding each sung phrase separately recovers repeated lines but is worse overall (0.26 and
  0.27 in two runs, against 0.24 and 0.24 for the whole stem; the run-to-run spread from Whisper's retry sampling
  was 0.001 for the whole stem and 0.01 per phrase). Its apparent advantage for English (0.27 vs 0.31) did not
  repeat in the second run (0.31 vs 0.30). It remains available as
  `vocals.lyrics(..., clips=vocals.voiced_clips(vocals.phrases(t, f0), vocal, mix, sr))`, e.g. to check whether
  a line is repeated.
