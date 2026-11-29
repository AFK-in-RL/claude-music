# Pop and electronic

## Form and energy

- Pop: intro (4-8 bars) -> verse (8-16) -> pre-chorus (4-8) -> chorus (8) -> verse 2 -> pre -> chorus -> bridge
  (8) -> final chorus (often up a step) -> outro. Mark each with `s.section`.
- Electronic (house, techno, EDM): 8- and 16-bar blocks; build-ups (filter-like: thin the texture, add a rising
  snare roll and a crescendo with `dyn`), drop (full kit, bass and lead together), breakdown (pads, no kick).
- Energy comes from arrangement, not volume: add a layer every 8 bars, remove the kick for the breakdown, change
  the drum pattern from `pop8` to `pop16` for the chorus.

## Harmony

- Loops of 4 chords: I-V-vi-IV (C G Am F), vi-IV-I-V (Am F C G), i-VI-III-VII (Am F C G in minor), i-iv-v.
- Pads hold triads or add9/sus2 chords; the bass plays roots in eighths (`pt.bass(..., "octaves")`) or a
  syncopated pattern written by hand.
- A key change up a whole step for the last chorus: `s.key(...)`, transpose the chorus lines with `transpose=2`.

## Patterns

```python
d = s.part("drums", "electronic kit", role="drums")        # or "808 kit", "drums", "power kit"
pt.groove(d, s.bar(9), 8, "four_on_floor")               # house
pt.groove(d, s.bar(17), 8, "trap")                       # trap: 16th hats, sparse kick
pt.fill(d, s.bar(16) + 3, 1, "snare")                     # snare roll into the drop
bass = s.part("bass", "synth bass", role="bass")
pt.bass(bass, chords, "octaves", "C1", "C3")
pad = s.part("pad", "warm pad", role="pad")
pt.comp(pad, chords, "pad", "G3", "D5")
keys = s.part("keys", "electric piano", role="harmony")
pt.comp(keys, chords, "stabs", "E3", "B4")                # syncopated stabs
lead = s.part("lead", "saw lead", role="melody")
```

Hooks: a 1- or 2-bar motif repeated with small changes (last note varied, rhythm displaced by an eighth). Keep
chorus melodies in a higher register than verses; verses more speech-like (repeated notes, small range).

## Synth sounds

The General MIDI synth presets (square lead, saw lead, pads, synth bass) are basic. Layer two parts for a bigger
lead (saw lead + square lead an octave up at -6 LU). Better instruments may be installed from the sound-library
setup; check `ext/sounds`.

## Mixing

Kick and bass are the loudest elements after the lead: drums -3 to -4 LU, bass -4, lead 0, pads -10 to -12,
stabs -8. Less reverb on drums and bass (0.05-0.1), more on pads (0.35). In electronic music the "melody" may
be a riff; give it role melody so the mixer and verify treat it as the reference.

## Verify tips

Beat F should be near 1.0 with a four-on-the-floor kick; if not, the kick is masked by the bass (lower the bass
level or move it off the kick's onsets). With repetitive loops, the repetition report will show many matches at
4- and 8-bar offsets: that is the form working.

## VOCALOID-style J-pop

What makes it heard as VOCALOID (Hatsune Miku, Kasane Teto) is first the voice: high (verses about D#4-C#5,
chorus up to F#5-G5; D5-A5 was "a little too high" for the listener who asked; the style profile decides), exact pitch (`sung_pitch = "exact"` for a VOICEVOX singer) and a bright voice. A first version
with the natural pitch curve at G4-D5 over piano rock was judged to have no VOCALOID style at all. Then the
arrangement: J-pop is ornate. What worked without burying the tune (sections.txt 0.1-0.8 notes a beat around
it): 16th string runs into each phrase and into the chorus's held rests, brass hits in those rests, celesta
arpeggios above the voice (from F#6), glockenspiel doubling the hook an octave up (on the voice's onsets, so
it adds no clutter), a saw lead for the instrumental hook, orchestra hits on section starts, choir in the
last chorus, four-on-the-floor drums with open hats on the offbeats in the chorus, 16th hats in the verses,
and the last chorus a semitone up, reached through its dominant (A7 then Bb7 into E-flat).
Ornaments sit at -5 to -12 LU: at -8 to -14 they were drowned by drums, bass and piano.

### Symphonic J-pop

Asked for "more gorgeous, use the whole orchestra", this worked with the tune still clear (0.3-2.2 notes a
beat around it):
- strings in sections: violins I with a long-note descant above the voice in the chorus and 16th runs into
  phrases; violins II repeating one chord tone in eighths (kizami) for drive; violas holding the harmony;
  cellos and basses on the bass line, cellos with a slow chromatic counter-line in verse 2; pizzicato
  (oompah) in the verses; tremolo strings building into the last chorus;
- winds: flutes doubling the hook an octave up and a fast flourish into each chorus; oboe answering the voice
  in its gaps and a long descant in the bridge; clarinets holding chords low in the verses; bassoon on the
  bridge's bass;
- brass: horns with a counter-melody under the voice in the chorus (whole and half notes, chord thirds moving
  by step); trumpets and trombones hitting in the chorus's held rest; trombones and tuba in the last chorus;
- percussion and colour: timpani strokes every four bars and rolls into the choruses, a snare roll with a
  cymbal swell into them, harp glissando into each chorus and arpeggios in the intro and bridge, glockenspiel
  two octaves over the hook, celesta above the voice in the verses, tubular bells on each chorus's first
  beat, choir in the bridge and last chorus; a harmony voice a third below in the choruses
  (`melody.harmonize`), mixed 9 LU under the lead;
- the band stays (piano, bass, drums) but under the orchestra: drums and bass at -10 and -11 LU against
  violins I at -8 and horns at -9 (before the common offset), and the General MIDI synth lead, orchestra hit
  and distortion guitar went: the sampled orchestra replaced them.

### Piano rock basics

- 140-170 BPM, 4/4; a 16th-note piano riff (root, fifth, octave or seventh, tenth per beat) for the intro and
  interludes, band entering after 4 bars; distortion guitar power chords in eighths and a `rock` groove in the
  chorus, `pop8` in the verses, a half-time bridge, a snare run into each chorus.
- Harmony: the "royal road" IV-V-iii-vi (Cmaj7 D Bm7 Em7 in G) for the chorus, the "marusa" progression
  IVmaj7-III7-vim7-I7 (Cmaj7 B7 Em7 G7) for the verses.
- Melody: one mora or syllable per eighth in the verses; a chorus hook of quarter notes (four bars) that rises
  and glides down, played by glockenspiel two octaves up in the intro and interludes so it is known before it
  is sung.
- Keep chorus keyboards out of the voice's octave: eighth-note chords around the tune measured 3.5 notes a
  beat (`sections.txt`), where a listener of this project called 3.3 busy; quarter chords from E3 measured 1.1.
- When the score is moved to another key for another singer, keep guitar and bass at their lowest open strings
  (power chords from E2, bass from E1) and piano chords from E3, or they fall into mud.
