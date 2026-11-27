# Japanese traditional and min'yo-style music

## Scales and melody

| scale | pitch classes (on D) | character | `th.scale_pcs` name |
|---|---|---|---|
| min'yo | D F G A C | folk songs (e.g. Tairyo-bushi type), work songs | minyo |
| in / miyako-bushi | D Eb G A Bb | urban, koto and shamisen art music, melancholy | in |
| yo | D E G A B | bright folk, children's songs, festival | yo |
| ritsu | D E G A B C | gagaku, solemn | ritsu |
| ryukyu | D F# G A C# | Okinawan | ryukyu |

- Melodies move mostly by step within these sets, with leaps of a fourth to the "nuclear" tones (D G A in min'yo
  on D). Phrases often end on the scale's final or a fourth/fifth above it.
- Ornament with scoops into long notes (`s-1`, `s-2`) and small falls (`f-1`) at phrase ends on one-note
  instruments (shakuhachi, shinobue, shamisen, voice substitutes). Shakuhachi also bends by meri (a half step
  down: write the lower note and scoop up from it, or `f-1` while holding).
- Heterophony, not harmony: two instruments play the same melody with small differences (one ornaments, the
  other simplifies, or plays it an octave apart and slightly delayed). Write the main line, then a varied copy.
  Expect parallel-octave warnings: that is the style.
- Ma (space): leave rests and long held notes. Rhythmic density should breathe.

## Instruments (registry names; GM colours until better samples are installed)

| instrument | name | range | role |
|---|---|---|---|
| shamisen | shamisen | A2-A5 | melody or rhythmic accompaniment; plucked, short decay; use for driving 8ths |
| koto | koto | D3-D6 | arpeggiated accompaniment, glissandi (fast scale runs), melody |
| shakuhachi | shakuhachi | D4-E6 | melody with scoops, breathy long tones |
| shinobue | shinobue (piccolo colour) | A4-C7 | festival melody, high and bright |
| taiko | taiko | don C2-C3, ka (rim) around G4 | rhythm: `pt.taiko` |
| other percussion | woodblock, drums kit `wood_hi`, `wood_lo`, `claves`, `cowbell` (kane substitute), `triangle` | | festival colour |

## Rhythm and form

- Festival (matsuri) feel: 2/4 or 4/4 at 100-140 BPM, taiko `matsuri` pattern, shinobue melody, shamisen 8ths.
- Min'yo songs: verse-like strophes repeated with instrumental interludes (aikata) between them; the 1940
  Tairyo-bushi recording states its tune four times with interludes. Use `s.section` for each strophe and vary
  the instrumentation per strophe.
- Free-rhythm openings (shakuhachi solo): simulate with a slow tempo (40-60) and tempo ramps between phrases.
- Endings: slow down (`ramp=True`) onto the final, often with a taiko roll (repeated 16ths on `don` with a
  `dyn`-like velocity rise) and a single last stroke.

## Harmony when mixing with Western instruments

Keep chords sparse: open fifths and fourths (D-A-D, D-G), drones on the final, quartal stacks (D G C). Avoid
dominant-seventh cadences unless you intend a Western flavour. When writing `s.chords` for checks, use power
chords or sus chords (`D5`, `Dsus4`) so the harmony check measures something meaningful; non-chord-tone shares
will be high and that is expected.

## Patterns

```python
s = Score("Matsuri", bpm=126, meter=(4, 4), key="D minor")   # 4/4 so pt.taiko's 4-beat patterns fit
s.chords(0, "D5:4 | D5:4")
fue = s.part("shinobue", "shinobue", role="melody", pan=0.2)
fue.line(0, "r:2 A5:.5 C6:.5 D6:1:s-2 | C6:.5 A5:.5 G5:.5 A5:.5 D5:2:f-1 |")
shami = s.part("shamisen", "shamisen", role="counter", pan=-0.3)
shami.line(0, "D4:.5 D4:.5 A4:.5 D4:.5 G4:.5 A4:.5 D5:1 | C5:.5 A4:.5 G4:.5 A4:.5 D4:2 |")
tk = s.part("taiko", "taiko", role="perc")
pt.taiko(tk, 0, 2, "matsuri")
```

## Mixing

Melody (shakuhachi/shinobue) 0; shamisen -3 to -5 (it is a lead colour, not a pad); koto -6; taiko -4 to -6
with less reverb (0.15) so it stays punchy; drones -10.

## Pitfalls

- General MIDI shamisen and koto are rough; shakuhachi is a soft flute-like tone without breath noise. Say so.
- The analysis models often mislabel these instruments (no Japanese instruments in their training data), so
  verify instrument tags will not name them; judge by melody recall, pitch-class correlation (scale correct?)
  and beats.
- Pitch-class correlation should be high (>0.9): the scale is the identity of the style.
