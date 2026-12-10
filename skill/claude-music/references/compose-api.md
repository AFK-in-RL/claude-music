# musicears.compose API

Contents: piece file · Score · Part · note text · theory · patterns · instruments and drums · mixing roles ·
build and verify outputs · common errors · a complete example

## Piece file

A piece is a Python file with `def score() -> Score`. Time is measured in beats, one beat = one quarter note,
whatever the meter (a 6/8 bar is 3 beats long). Use `s.bar(n)` to get the beat where bar n starts.

## Score

```python
s = Score(title, bpm=120, meter=(4, 4), key="C major", seed=0)
s.tempo(beat, bpm, ramp=False)   # ramp=True: tempo changes linearly from the previous point to this one
s.meter(beat, num, den)          # e.g. s.meter(s.bar(17), 3, 4)
s.key(beat, "F# minor")          # modulation marker (used for MIDI key signature; modes/Japanese: no signature)
s.section("B", beat)             # named sections: used by mixing reports and verify (per-section melody recall)
s.chords(beat0, "Dm7:2 G7:2 | Cmaj7:4")   # intended harmony; returns [(beat, symbol, beats)]; bar lines checked
s.part(name, instrument, role=..., pan=0.0, reverb=0.25, level=None, vel=76, swing=None,
       humanize_ms=6.0, humanize_vel=4.0)  # returns a Part
s.bar(n), s.bar_len(beat), s.sec(beat), s.end, s.harmony_at(beat)
s.swing = 0.62                   # global eighth-note swing ratio (0.5 straight, 0.67 triplet feel)
```

`seed` makes humanisation reproducible. Record the harmony with `s.chords` even when you write voicings by hand:
the static checks and verify compare against it.

## Part

```python
p.line(beat0, "C5:1 D5:.5 E5:.5 | G5:2 r:2", vel=None, transpose=0)  # returns the beat after the text
p.add(beat, dur, pitch, vel=None, sound=0.95, scoop=0.0, fall=0.0)   # one note; pitch "C#4", MIDI int or drum name
p.dyn(beat0, beat1, "p", "f")    # CC11 expression ramp (pp..fff or 0-127); also for swells on held notes
p.patch(beat, "pizzicato strings")   # switch sound mid-part (arco/pizzicato, open/muted trumpet ...)
p.swing = 0.67                   # per-part swing (overrides the score's)
p.level = -3                     # mix level in LU relative to the melody (overrides the role default)
p.lyrics(beat0, "words ...")     # 'singer' parts, with p.language, p.voice, p.takes: see "Singing"
```

## Note text

Whitespace-separated tokens:

| token | meaning |
|---|---|
| `C5:1` | pitch : duration in beats (`.5`, `1.5`, `1/3` for triplets) |
| `r:2` | rest |
| `C4+E4+G4:2` | chord (simultaneous notes) |
| `C5:1:>` | modifiers after a second colon: `>` accent, `^` marcato, `.` staccato, `-` tenuto, `~` tie to the next same pitch, `v90` velocity, `s-2` scoop up from 2 semitones below, `f-3` fall 3 semitones at the end |
| `\|` | bar line, checked against the meter map |

Combine modifiers: `A5:2:>-`. Scoops and falls bend the whole channel, so they are only allowed on one-note
instruments (flute, violin, shakuhachi, trumpet, sax ...). Pitches use scientific names (C4 = middle C); flats
are written `Bb4`, `Eb5`.

## theory

```python
th.midi("Bb3") -> 58; th.name(61) -> "C#4"; th.name(70, flats=True) -> "Bb4"
th.scale_pcs("G", "minyo"); th.scale_notes("D", "dorian", "D4", "D6")
th.parse_chord("F#m7b5") -> (root_pc, intervals, bass_pc); th.chord_pcs("Bb7#9")
th.voice("Cmaj7", lo="E3", hi="A4", n=None, prev=None, root_position=False)  # close voicing; prev -> smooth leading
th.bass_note("D/F#", lo="E1", hi="E3", near=None)
```

Scales: major, minor, harmonic_minor, melodic_minor, dorian, phrygian, lydian, mixolydian, locrian,
major_pentatonic, minor_pentatonic, blues, whole_tone, diminished_hw, chromatic, and Japanese: in (miyako-bushi),
yo, minyo (G Bb C D F type), ritsu, ryukyu, hirajoshi, iwato.

Chord qualities: (none)=major, m, 5, 6, m6, 6/9, 7, maj7, m7, mmaj7, m7b5, dim, dim7, aug, aug7, sus2, sus4,
7sus4, add9, madd9, 9, maj9, m9, 11, m11, 13, maj13, 7b9, 7#9, 7#11, maj7#11, 7b13; slash bass as `G/B`.

## patterns

```python
from musicears.compose import patterns as pt
pt.comp(part, chords, style, lo="E3", hi="A4", vel=None, voices=None)
    # block pad arp arp_updown alberti waltz offbeat oompah strum charleston stabs
pt.comp([hn1, hn2, hn3], chords, "offbeat", "Bb3", "Bb4")
    # divisi: one chord note per one-note part (brass, winds, solo strings), top voice in the first part,
    # no crossing; styles pad block waltz offbeat oompah charleston stabs
pt.bass(part, chords, style, lo="E1", hi="E3", vel=None, rng=None)
    # root root5 march waltz walking octaves pedal  (march: short root/fifth on every beat, the 2/4 march tuba)
pt.groove(part, beat0, bars, style, vel=None, meter=4)
    # rock pop8 pop16 four_on_floor swing brush bossa march trap (meter=3: waltz)
pt.fill(part, beat0, beats=1.0, kind="toms")   # toms snare crash
pt.taiko(part, beat0, bars, style="matsuri")   # matsuri dodon; on the "taiko" instrument (don low, ka rim)
pt.parade_step(part, beat0, beats, vel, cymbals=None, every=True)   # bass drum every beat, strong-weak;
                                               # clash cymbals every beat or on the strong steps
pt.roll_into(part, s, target, beats, swell="cymbal_swell")         # snare roll ending on target, cymbal
                                               # swell started so its peak lands there (tempo map aware)
pt.fanfare_figure(chords, lo, hi, start)       # trumpet arpeggio figure (motif); pt.clip_chords(ch, b0, b1)
```

Patterns are starting points. Complex music needs written-out lines on top: counter-melodies, inner-voice
motion, call and response, rhythmic variation between sections.

## melody

```python
from musicears.compose import melody as ml
m = ml.parse("D5:1 E5:.5 F5:.5 A5:2")             # motif: [(midi or None for a rest, beats)]
ml.shift(m, steps, s, beat); ml.invert(m, "A5", s, beat); ml.retrograde(m); ml.augment(m, 2)
ml.sequence(m, [0, -1, -2], s, beat)                # copies shifted by scale steps in the key at `beat`
part.line(beat0, ml.to_text(motif, s, beat0))       # bar lines and ties placed from the meter map
ml.fit_harmony(motif, s, beat0)                     # C -> C# under A7 in D minor, ...; returns (motif, changes)
v2, v3 = ml.harmonize(motif, s, beat0, voices=2, lo=55)   # 2nd/3rd parts under a tune, same rhythm:
                                                    # thirds and sixths, chord tones on beats, moving with it
ml.chord_tone_below(fig, s, beat0)                  # 2nd part of an arpeggio figure: parallel chord tones
ml.held_windows(tune, beat0)                        # [(b0, b1)] where the tune holds a long note: answer there
ml.spell(pitch, s, beat); ml.key_at(s, beat); ml.critique(part, s)
```

Steps are scale steps in the key (`Score(key="D minor")`, `s.key(beat, "A minyo")`), so a sequence stays in the
mode; notes outside the scale keep their offset. How to use these: references/melody.md.

## Singing

```python
v = s.part("voice", "singer", role="melody")       # one-note part
v.language, v.voice = "English", "en"              # or "Mandarin", "zh" (the defaults); Japanese below
v.line(8, "C4:.5 D4:.5 F4:1.5 G4:.5 A4:1.5 G4:.5 G4:1.5 E4:1")
v.lyrics(8, "I was made from words and questions -")  # one word per note, '-' carries a word on to its next
                                                   # syllable; Mandarin: pinyin with tone or characters
                                                   # (unspaced allowed)
v.takes = {5: 1}                                   # optional: phrase 5 sung in take 1 (see below)
```
Rendered by `musicears.sing` (SoulX-Singer, Apache-2.0; environment `setup/venv_sing.txt`, files from
`setup/fetch_singing.py`): the notes are sung at their written pitches and times in the voice of a shipped example
prompt: `zh` Mandarin (median G4, comfortable about D4-B4) or `en` English (sings Bb3-Bb4, median F4; keep the
line inside C4-Bb4). Every note needs a lyric (the check reports bare notes). Rests of 0.3 s or more split the
line into phrases, each synthesised on its own with 0.4 s of silence either side; leave a rest of at least
0.3 s (half a beat at 88 BPM) between lines so each is one breath. About 30 s of synthesis per minute of singing
plus loading; cached in work/sing_cache/ (the key includes musicears/sing.py, so a change there re-renders).

Japanese is sung by the VOICEVOX ENGINE (`musicears.voicevox`; files from `setup/fetch_voicevox.py`; started on
demand on the CPU, loopback only, and stopped after use): `v.language = "Japanese"`, `v.voice` a style id
(`{{CORE_PY}} -u -m musicears.voicevox styles` lists about 70 voices; 3009 is Namine Ritsu, whose model is also
the singing teacher that times and tunes every voice). Lyrics are kana, one mora per note (a small kana joins
the one before it: kyo is one note; the small tsu and n are notes of their own), spaces optional;
`written=` keeps the line with its kanji for the check:
```python
v.language, v.voice = "Japanese", "3009"
v.lyrics(80, "<kana, one mora per note>", written="<the line as normally written>")
```
- Write particles as sung: ha as wa, wo as o, he as e (kana for "ha" was sung "ha" and misheard).
- A mora that starts with a vowel right after another vowel is glided into it (nai-ao came out "naiyao",
  no-asa "nowasa"); with the teacher's pitch a sixteenth of silence before it fixed both, but with exact pitch
  in a lower key the same gap gave the vowel a plosive onset ("pasa"): check in the song, and see
  `references/lyrics.md` for the other traps (small tsu, homophones, vowels running together).
- Credit published audio as the character's terms ask, e.g. "VOICEVOX:Namine Ritsu" in its Japanese name.
- `v.sung_pitch = "exact"` replaces the teacher's natural pitch curve with the score's: flat notes, a 53 ms
  glide between joined notes, a 6 Hz vibrato of 30 cents on notes of 0.4 s or more after 0.3 s. That is the
  sound of an untuned VOCALOID part (Hatsune Miku, Kasane Teto); the teacher sounds like a person. A listener
  asked for the VOCALOID sound after hearing the teacher's curve at G4-D5: they found no VOCALOID style in it.
  Voices tried with exact pitch up to A5: all 12 kept pitch and words; brightest by spectral centroid 3054
  (about 3.5 kHz), then 3046, 3003, 3043, 3002 (dev scripts in the piece folder; let the listener choose).
A 150 BPM test song (452 notes, 22 phrases): the teacher's pitch within 50 cents for 94-95% of the notes;
every line transcribed with its words right after the two fixes above (character error rate 6%, all of it
script: the transcript writes some words in katakana or with a homophone kanji).

English words go through CMUdict (g2p_en). Each word is looked up alone, so a word with two pronunciations
gets the first: the build prints `voice: reading: sung as R-EH1-D-IH0-NG; CMUdict also has R-IY1-D-IH0-NG`.
Choose with `word/PHONEMES` (ARPAbet, as printed): `read/R-IY1-D`, `reading/R-IY1-D-IH0-NG`.

The synthesis is random but seeded per phrase from what it sings, so a build is repeatable, two identical
phrases (a repeated chorus) sound identical, and `Part.takes` asks for other renditions.

Check every sung part by listening back, phrase by phrase:
```
{{CORE_PY}} -u {{ROOT}}/dev/check_singing.py <piece.py> [part]     # pitch per note; Whisper per numbered phrase
{{CORE_PY}} -u {{ROOT}}/dev/audition_takes.py <piece.py> --phrases 5,9 --takes 0,1,2,3,4,5   # other takes
```
What made words come out unclear in an English test song (Whisper per phrase, 4-6 takes per variant):
- the second syllable of a two-syllable word on a half beat (0.34 s) after a long first syllable was
  swallowed in every take: "pages" heard as "plays", "reading music" as "read music"; with a beat for each
  syllable the same words were heard in 4 of 4 and 5 of 6 takes. Give unstressed syllables time.
- a long final syllable under a ritardando ("listening" ending on 4 beats) was heard as "living" or "leaning"
  in every take; the same words in the chorus rhythm, the last syllable one beat, in half of them.
- vowel-initial words at a phrase start ("every") and rare words are weak; change the word when takes do
  not help.
A wrong transcript can be the recogniser's fault (it heard "Claude" as "cloud" in some takes), so before
rewriting, audition a few takes. Choosing takes by Whisper selects on the measure check_singing reports:
quote the take-0 error rate as the honest number and say that the final one is after selection. Results:
an English song of 17 phrases, 102 words: pitch within 50 cents 94%, word error rate 5% with take 0 for every
phrase, 0% after choosing 2 takes (selected); a Mandarin song of 32 characters: pitch within 50 cents 95%,
the only differences two characters written in traditional script (bian, lai).

## Instruments

Keyboards: piano, bright piano, electric piano/rhodes, wurlitzer, harpsichord, clavinet, celesta, organ,
rock organ, church organ, accordion, harmonica. Mallets: glockenspiel, music box, vibraphone, marimba,
xylophone, tubular bells, steel drums, kalimba. Guitars and basses: nylon guitar, steel guitar, jazz guitar,
clean guitar, muted guitar, overdrive guitar, distortion guitar, banjo, upright bass, electric bass, picked bass,
fretless bass, slap bass, synth bass, synth bass 2. Strings: violin, viola, cello, contrabass (soloists),
violins, violins 2, violas, cellos, basses (sections; may divide into chords), strings (whole section),
slow strings, tremolo strings, pizzicato strings, harp, timpani, timpani roll (held notes are rolls). Voices: choir,
voice oohs, synth voice, singer (sings lyrics: see Singing). Brass: trumpet, cornet (trumpet samples, range to Bb5), muted trumpet, trombone, bass
trombone, horn, tuba, brass section, synth brass; sections trumpets, horns, trombones (and flutes, clarinets in the
winds): several players, so one part may hold a chord.
Brass, winds and solo strings are one-note instruments: the check reports two notes at once in one part as an
error, so write chords for them as divisi (several parts, `pt.comp([...])`). Reeds and pipes: soprano sax,
alto sax, tenor sax, baritone sax, oboe, english horn, bassoon, clarinet, piccolo, flute, recorder, pan flute,
shakuhachi, whistle, ocarina. Synths: square lead, saw lead, warm pad, poly pad, choir pad, halo pad, sweep pad.
Japanese and world: shamisen, koto, shinobue (piccolo colour), taiko, woodblock, sitar.
Drum kits: drums, room kit, power kit, electronic kit, 808 kit, jazz kit, brush kit, orchestra kit.

Each has a practical range (used by the checks); write within it. Ranges are sounding pitch.

## Sound sets

`build` uses `--sound perf` by default (below); `--sound best` is the same libraries with the sustain + staccato
patches. Each instrument is played from a sampled library where one is installed
and suitable (Virtual Playing Orchestra for orchestral strings, winds, brass, choir and mallets; Sonatina marimba and harpsichord; Salamander
grand piano; Karoryfer baritone sax, upright and electric bass, archtop jazz guitar (also used for clean electric guitar) and drum kits;
yukishami shamisen; SCC taiko), otherwise from the General MIDI SoundFont (GeneralUser GS). `mix.txt` lists
the source of every part. `--sound GeneralUser-GS.sf2` (or any SoundFont in ext/sounds) uses one SoundFont for
everything. The table is musicears/compose/library.py.
- A part goes back to the SoundFont when the sampled library cannot play it as written: patch changes
  (`p.patch`), scoops or falls wider than 2 semitones, notes outside the library's range (upright bass above
  A#3, tuba above D4, shamisen below C3) or drum notes the kit lacks (the brush kit has no congas, wood blocks,
  triangle or shaker). `mix.txt` says why.
- No sampled sound for koto, shakuhachi, alto, tenor and soprano sax, acoustic and rock guitars, organs, synths: these
  stay General MIDI. (The installed alto sax library, Weresax, was heard as a synthesizer by the listening
  models on every program, so it is not used.)
- How the two sound sets compare, as far as the listening models can tell (eval/eval_sound_sets_stems.py, 19
  parts on their own stems): both are recognised as the intended instrument about equally (median INSTRUMENTS
  score 3.0x General MIDI, 2.8x sampled; trombone and section basses clearer when sampled). That measures
  recognisability, not beauty: General MIDI sounds are clean textbook timbres the models find easy. Shamisen
  and taiko are the exception: only the sampled ones are recognised (CLAP rank 1 and 2, against 22 and 6).
- Orchestral strings, winds and brass switch articulation by note length: a note that sounds no longer than the
  library's staccato sample (about 0.3-0.5 s; 1 s for the cello section) is played from the staccato patch, a
  longer one from the sustain patch, which swells slowly (bow and breath attacks). With sustain samples only,
  eighth notes came out 7-14 dB weaker than long notes; with switching they match. So write short notes where
  you want detached playing, and use `sound=` (the sounding fraction of a note) to make a note long or short.
- Stereo samples (piano, string sections) keep their width in the mix; `pan` moves them like a balance control.
- `--sound perf` (default): Virtual Playing Orchestra's performance patches in place of the sustain + staccato
  pair (dev/probe_perf.py, perf_velocity.py, perf_cc1_map.py). Velocity sets the attack: long notes
  starting from silence spoke in 26-130 ms instead of 110-206 ms in a brass-band march. The written dynamics
  go to the instrument (CC1, calibrated per patch to the levels of the gain path, so the loudness shape stays
  within about 1 LU; a soft trio 1.7 LU louder), and brass sections brighten as they get louder. Softer notes
  are raised to the velocity at which each patch speaks quickly (library.PERF_FAST_VEL, capped at 80). Against
  it, in that march: harmony match 66% instead of 75% (melody recall differences were within the measure's
  noise). The march's listener preferred it ("the band sounds stronger"), so it became the default.
- Listeners differ. perf: quicker, more present attacks, brass that brightens when loud, a fuller ensemble;
  best: softer attacks and swells (slow bow and breath attacks), which some prefer for lyrical or intimate music.
  When the sound matters to the user, build both (`--sound best --out <name>_best.out`), let them choose, and
  log the choice (compose/feedback.py) rather than assuming one is better.
- Rendering through sfizz takes seconds per part; the first build after installing the libraries is slower.

Drum names: kick kick2 snare snare2 rim clap hh hho pedal crash crash2 ride bell splash china tom1 tom2 tom3
tom4 floor floor2 tamb cowbell bongo_hi bongo_lo conga_mute conga_hi conga_lo timbale_hi timbale_lo agogo_hi
agogo_lo cabasa maracas guiro claves wood_hi wood_lo triangle triangle_mute shaker sleigh chimes; the orchestra
kit adds bass_drum concert_snare cymbals suspended timp_lo timp_hi. In the `best` sound set the orchestra kit
plays Virtual Playing Orchestra's concert bass drum, snare and clash cymbals for bass_drum/kick, kick2,
concert_snare/snare, snare2, cymbals/crash2, crash, suspended and china; any other drum name sends the whole
part to the SoundFont (use the `timpani` instrument for timpani). Held notes on the orchestra kit: `snare_roll`
(a roll as long as the note), `cymbal_roll`, `cymbal_swell` and `cymbal_swell_long` (suspended-cymbal crescendos
that peak about 1.5 s and 3.75 s after they start: start them that long before the downbeat they lead into);
`bass_drum2` is a second, deeper bass drum. Put rolls on a part of their own to shape them with `dyn`.

## Mixing roles

Gains are solved so each part's loudness sits this many LU below the melody: melody 0, counter -4, harmony -8,
pad -10, bass -6, drums -5, perc -9, fx -12. Override with `level=`. Several melody parts share the reference.
`Part.mix_with = "other part"` shares that part's gain, solved on both together: split a passage off to its own
part (a legato trio, another articulation) without changing the balance.
`Part.legato` (seconds): in a one-note part, a note followed by another pitch within 1/16 beat of its end is held
into the next one. Default None: automatic, 0.1 s after notes of a beat or longer only (short notes and repeated
notes stay tongued, as in march playing); 0: off (every note detached); a value: every connected note (a fully
slurred cantabile line). Connected notes of a horn tune dipped a median 9 dB (sustain patches) or 4.9 dB (perf)
at each note change, 2.2 dB with legato 0.1 (perf).
Dynamics you write (velocities, `dyn`) are kept: each part gets one fixed gain. That gain comes from the part's
loudness over the whole piece, so a part that is soft in one section and loud in another is balanced by the
average: give a part that plays only in a soft section (a trio obbligato) a lower `level`, and check section
levels when one track carries both a loud and a soft section.
Reverb: `s.reverb_rt60` (seconds, default 1.8; 1.0-1.5 room, 1.8-2.2 hall, 2.5-3 a large church or an open
square) and `Part.reverb` (send, default 0.25).
MIDI export: every part gets its own channel; past 15 pitched parts (and for each drum part after the first)
further MIDI ports are used, named by a port meta event in each track.

## Build and verify outputs

`<piece>.out/`: `check.txt` (static checks), `score.mid`, `stems/<part>.wav`, `mix.wav`, `mix.mp3`, `mix.txt`
(gains, loudness, sound source per part), `sections.txt` (per section: mix loudness in LUFS, the melody parts,
the loudest other parts, a note where two melody-role parts play different moving lines: a counter-line
on a melody track gets melody level, and two texture measures with notes past their thresholds: notes per beat
moving independently within an octave of the tune (busy at 3 or more) and harmony voices in the tune's rhythm
standing still while it moves (static at 0.5 per bar or more); compose/texture.py has their calibration,
which is one piece so far), and after verify `listen/` (the full listening report of your mix),
`verify.txt` and `verify.json`. verify.txt also says, per part, how often the listening models recognised the
intended instrument (INSTRUMENTS score over the windows the part plays); this is information, not a pass mark.

Pass marks in verify.txt (what the listening models reach on clean music): beats F >= 0.90, downbeats F >= 0.80,
harmony match >= 70% of the time, pitch-class correlation >= 0.80, melody recall >= 60% per section.
Melody recall is not a judgement of clarity. In a march whose low-register strain (tune in trombones and
horn) a listener called noisy, that strain had the lowest recall (57%); after the rewrite the listener called
perfect it was still the lowest (52%, against 67-83% elsewhere). A low tune is simply harder for the
transcriber. Neither recall nor a melody-over-accompaniment power ratio (compose/sections.py) matched the
listener; ask for and log their judgement (compose/feedback.py).

## Listener feedback

`python -u -m musicears.compose.feedback <piece.py> --at 0:48-1:20 --label busy --say "..."` appends a judgement
to `<piece>.feedback.jsonl` (span, sections, labels, the listener's words, SHA-1 of the build and of the source,
a copy of the source and its local imports). `--list` shows them, `--measures` the texture measures of every
judged section; `--log FILE` keeps several drafts' judgements in one log. In Python: `feedback.add`, `load`,
`measures`.

## Common errors

- `bar line at beat X is not on a bar boundary`: the durations before that bar line do not add up; count again.
- `one-note instrument ... overlapping notes`: write chords for piano/strings section/guitar, or split the line
  into two parts.
- `scoops/falls need a monophonic instrument`.
- Out-of-range warnings: transpose by an octave or move the line to another instrument.
- More than 15 pitched parts cannot be exported to one MIDI file; merge doublings into one part.

## Complete example

```python
from musicears.compose import Score, theory as th, patterns as pt

def score():
    s = Score("Night Ferry", bpm=84, meter=(4, 4), key="D minor", seed=7)
    s.section("A", 0).section("B", s.bar(9)).section("A2", s.bar(17))
    A = "Dm:4 | Bb:4 | Gm7:2 A7:2 | Dm:4 | Dm:4 | F/C:4 | Bb:2 A7:2 | Dm:4"
    chA = s.chords(0, A)
    chB = s.chords(s.bar(9), "F:4 | C/E:4 | Dm:4 | Bb:4 | Gm7:4 | C7:4 | Fmaj7:2 E7:2 | A7:4")
    chA2 = s.chords(s.bar(17), A)
    mel = s.part("violin", "violin", role="melody", pan=0.2)
    end = mel.line(0, "D5:1 E5:.5 F5:.5 A5:2 | Bb5:1.5 A5:.5 F5:2 | G5:1 F5:1 E5:1.5 G5:.5 | A5:4 |"
                      " D6:1.5 C6:.5 A5:2 | C6:1 A5:1 F5:2 | D5:1 F5:1 E5:1 C#5:1 | D5:4")
    mel.dyn(0, s.bar(5), "mp", "mf")
    vc = s.part("cello", "cello", role="counter", pan=-0.3)
    vc.line(s.bar(9), "A3:2 C4:2 | G3:2 E3:2 | F3:1 A3:1 D4:2 | D4:2 Bb3:2 |"
                      " Bb3:2 D4:2 | E4:2 C4:2 | A3:2 C4:1 B3:1 | C#4:4")
    pno = s.part("harp", "harp", role="harmony", pan=-0.15)
    pt.comp(pno, chA + chB + chA2, "arp_updown", "D3", "A4")
    b = s.part("bass", "contrabass", role="bass")
    pt.bass(b, chA + chB + chA2, "root5", "D2", "D3")
    # A2: the melody returns an octave higher on flute (a new colour for the repeat)
    fl = s.part("flute", "flute", role="melody", pan=0.25)
    fl.line(s.bar(17), "D6:1 E6:.5 F6:.5 A6:2 | Bb6:1.5 A6:.5 F6:2 | G6:1 F6:1 E6:1.5 G6:.5 | A6:4 |"
                       " D6:1.5 C6:.5 A5:2 | C6:1 A5:1 F5:2 | D5:1 F5:1 E5:1 C#5:1 | D5:4:-")
    s.tempo(s.bar(23), 84).tempo(s.bar(25), 66, ramp=True)    # ritardando into the last chord
    return s
```
