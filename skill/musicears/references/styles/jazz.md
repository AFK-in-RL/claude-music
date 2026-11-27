# Jazz and big band

## Feel

- Swing: `s.swing = 0.62` to `0.67` (0.62 for medium-up tempos, 0.67 for slow swing). Ballads and bossa nova
  are straight (`swing=None`). Swing applies to eighth-note offbeats in every part unless a part overrides it.
- Accent the offbeats and the 2 and 4: hi-hat pedal on 2 and 4 (`pt.groove(d, ..., "swing")`), ghosted kick.
- Tempo ranges: ballad 60-80, medium swing 120-160, up-tempo 200+ (keep up-tempo lines simple; fast passages
  smear on sampled sounds).

## Harmony

- Every chord is at least a 7th: maj7, m7, 7, m7b5, dim7; add 9, 11, 13 on top voices. Write symbols with
  extensions in `s.chords` (`Dm9:4 G13:4 Cmaj9:8`).
- ii-V-I is the unit: Dm7 G7 Cmaj7; in minor Bm7b5 E7b9 Am6. Turnarounds: I-vi-ii-V (Cmaj7 A7 Dm7 G7),
  iii-VI-ii-V. Tritone substitution: G7 -> Db7.
- Voicings: rootless (the bass plays the root): left hand 3-7 or 7-3 with 9 or 13 (`th.voice(sym, "D3", "E4",
  n=4)` then drop the root by hand), drop-2 for horn sections (take a 4-note close voicing and drop the second
  note from the top by an octave).
- Guide tones: the 3rd and 7th of each chord moving by step make the harmony audible; put them in the comping
  instrument's top voice.

## Rhythm section

```python
pno = s.part("piano", "piano", role="harmony")
pt.comp(pno, chords, "charleston", "D3", "F4", voices=4)      # beat 1 and the and of 2
gtr = s.part("guitar", "jazz guitar", role="harmony", pan=0.3)
pt.comp(gtr, chords, "block", "E3", "B4", voices=3)          # Freddie Green style 4-to-the-bar (keep it soft)
b = s.part("bass", "upright bass", role="bass")
pt.bass(b, chords, "walking", "E1", "G3")                    # quarter notes, chromatic approach to each root
d = s.part("drums", "jazz kit", role="drums")                # or "brush kit" for ballads
pt.groove(d, 0, bars, "swing")
```

Vary the comping rhythm per chorus: charleston, then anticipations (push the chord an eighth early: add it at
beat -0.5 of the next chord), then sparser hits behind solos.

## Big band writing

- Sections: 5 saxes (2 alto, 2 tenor, baritone), 4 trumpets, 4 trombones; with General MIDI use alto sax, tenor
  sax, baritone sax, trumpet x2, trombone x2, each a one-note part.
- Soli: a melody harmonised in close 4- or 5-part voicing under the lead (lead alto or lead trumpet on top),
  all parts moving in the same rhythm. Build each voice from `th.voice(chord, ...)` aligned so the top voice is the
  melody note.
- Shout chorus: the climax, full band in rhythmic unison, brass high (lead trumpet up to C6), saxes under.
- Backgrounds behind a solo: long pads in trombones or riffs (2-bar repeated figures) in the saxes.
- Falls and doits on brass endings: `f-3` on the last note of a phrase; scoops `s-1` into accented notes.

## Form

Head (melody, AABA or 12-bar blues) -> solos over the same changes -> optional shout chorus -> head out -> ending
(tag the last ii-V three times, or ritardando onto a maj9 or 6/9 chord). Mark each chorus with `s.section`.

## Mixing

Melody (lead horn or head) 0; solo instrument 0 during its chorus (`level`), comping -9, walking bass -5 (bass is
loud in jazz), drums -6 with the ride clear; reverb moderate (0.2-0.25), small-room feel.

## Pitfalls

- Walking bass from `pt.bass(..., "walking")` is generic; for a feature, write the line: arpeggio up, scale down,
  chromatic approach on beat 4.
- Swing plus humanize: keep `humanize_ms` small (4-6 ms) for the rhythm section so the groove stays tight.
- The analysis models report swung eighths as straight onsets shifted late; the beat tracker is unaffected.
