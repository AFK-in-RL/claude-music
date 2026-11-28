# Orchestral and film score

## Sections, roles and registers (sounding pitch)

| section | instruments (registry names) | typical role | sweet spot |
|---|---|---|---|
| strings | violin (x2 parts), viola, cello, contrabass; strings / slow strings for pads | melody, counter, harmony, bass | vln G4-A6, vla C4-E5, vc C3-A4, cb E1-D3 |
| woodwinds | flute, piccolo, oboe, english horn, clarinet, bassoon | melody colour, doubling, inner lines | fl D5-C7, ob D5-D6, cl G3-C6, bsn Bb1-F4 |
| brass | horn, trumpet, trombone, tuba, brass section | warmth (horns), fanfare and climax (trumpets), weight (trombones, tuba) | hn F3-F5, tpt C4-C6, tbn A2-F4, tba D1-C3 |
| percussion | timpani, orchestra kit (bass_drum, cymbals, suspended), glockenspiel, tubular bells, harp, celesta | punctuation, colour | timp tonic and dominant |

Write separate parts for violin 1 and violin 2 (both `violin`): the registry marks violin as one-note, and two
real lines are better than a chord in one part. Use `strings` (section patch) for sustained pads and chords.

## Textures that make it sound orchestral

- **Melody + counter + pad + bass** is the minimum. Put the counter-melody in a different register from the
  melody (cello under a violin tune, horn under flute) and let it move when the melody holds.
- **Doubling**: melody in octaves (violins 1+2 an octave apart, or flute an octave above oboe) for climaxes;
  unison doubling (violin + flute) for colour. Mark intended doublings so parallel-octave warnings make sense.
- **Inner voices move**: write viola/second violin lines with suspensions (hold a chord tone into the next chord,
  resolve down a step) instead of block chords.
- **Ostinato**: repeated short figure in strings (e.g. `pt.comp(..., "arp")` on viola, or written 16ths in
  violin 2) under a slow melody builds tension.
- **Orchestration by section**: present the theme in one colour (solo oboe over strings), repeat it in another
  (horns over string tremolo), and the climax in tutti (violins + flutes in octaves, brass chords, timpani rolls).

## Harmony

- Diatonic with secondary dominants (V/V, V/vi) and borrowed chords from the parallel minor (bVI, bVII, iv in
  major) for the film sound; chromatic mediants (C -> Ab, C -> E) for wonder or menace.
- Pedal points in the bass under changing harmony (contrabass + timpani on the tonic) at openings and endings.
- Modulate between sections: up a step (with the new V7 the bar before) or to the relative key.
- Suspensions (4-3, 9-8) in the strings at cadences.

## Dynamics and shape

- Plan an arc: p opening -> mf development -> ff climax about two thirds through -> p ending. Use `dyn` on
  sustained parts for crescendo and diminuendo; raise velocities with the arc on short-note parts.
- Swells on long notes: `p.dyn(b, b+2, "p", "mf")` then back down.
- Tempo: `s.tempo(..., ramp=True)` for ritardando at the end of sections; a brief accelerando into a climax.

## Patterns

```python
pt.comp(vla, chords, "arp", "C4", "E5")              # moving inner voice
pt.comp(strings, chords, "pad", "G3", "D5")          # sustained bed (strings or slow strings)
pt.bass(cb, chords, "root", "E1", "D3")
timp.line(s.bar(16), "D2:.25 D2:.25 D2:.25 D2:.25 A1:1 D2:2")   # timpani roll-ish and cadence
hn.line(..., "D4:2 F4:1 A4:1 | G4:3 r:1")             # horn counter-melody
s.part("cymbals", "orchestra kit", role="perc").line(s.bar(17), "cymbals:4")
```

## Brass band and military march

- One-note instruments: every trumpet, cornet, horn, trombone and tuba part plays one note at a time (the check
  reports overlaps as errors), so write chords as divisi: `pt.comp([hn1, hn2, hn3], chords, "offbeat", "Bb3", "Bb4")`.
- Make one track per musical function (melody, second voice, after-beats, chords, counter-melody, bass), not
  per player: the mix sets levels by role, so a cornet that plays the tune in one strophe and after-beats in the
  next belongs on two tracks.
- Divide the sections as a band does: 1st trumpets (with the cornet) on the tune, 2nd and 3rd trumpets under
  it from `ml.harmonize` (in unison the whole brass sounds like one instrument, however many parts double
  it). Avoid inner parts that hold one note while the tune moves, and figures that repeat one pitch for bars:
  playable, but static, and with samples every repeat is the same recording.
- The march texture: melody in cornet/trumpets with a second trumpet in thirds and sixths below; horn
  after-beats (`"offbeat"`) in three parts; trombone chords kept above E3 (lower close chords are mud) and
  below the melody; tuba `"root5"` on beats 1 and 3; snare on every bar (`1 & 2 & a 3 & 4 & a`), bass drum and
  clash cymbals on 1 (and 3 when loud); timpani on chord roots in loud strophes; snare rolls into each section.
- Form: intro fanfare on the tune's head, strophe in the high brass, repeat with the melody low (trombones and
  horns in unison), trio in the subdominant key (soft: horn melody, glockenspiel, light snare), final tutti. A hallmark of the Russian march is the lyrical low-brass counter-melody (baritone,
  tenor horn or trombone) in half notes and passing quarters against the final strophe.
- A tune in the low brass needs room. Double it an octave up (clarinets); let the trumpets answer only where
  the tune holds a long note (`ml.held_windows`, `pt.fanfare_figure`, `ml.chord_tone_below` for the 2nd part);
  keep the upper parts out of continuous motion (no running arpeggios); no bass instrument on every beat just
  under the tune; lighter after-beats. Written the other way (a trumpet figure through all 16 bars, clarinet
  arpeggios and a bass trombone on every beat under a trombone/horn tune), the strain was heard as noisy with
  the tune lost, although its levels were no worse than in strains heard as clear.
- Practical tops: cornet Bb5, trumpet C6, horn F5, tuba D4 (the sampled tuba's top keys are silent).
- A massed parade band (Red Square style): section instruments (`trumpets`, `horns`, `trombones`), the tune
  doubled by `clarinets` in unison and `flutes` (piccolo in the last strophe) an octave up; bass drum and
  clash cymbals on every beat, strong-weak (the 2/4 step); tuba `pt.bass(..., "march")` on every beat and horn
  after-beats on the eighth off-beats (`pt.parade_step` for the step; every-beat cymbals kept for the final
  strophe); a drum-corps opening (two snare sounds, `concert_snare` and `snare2`, on parts of their own so the
  opening is not left 16 LU under the band); `pt.roll_into` into each section's downbeat; `s.reverb_rt60 = 2.6`
  and sends around 0.35-0.4. A track shared by a loud strophe and a soft trio needs a lower `level` (the mix
  balances its whole-piece loudness); read sections.txt for the arc (a parade march judged well shaped by ear
  measured drum corps -22, fanfare -15, A -21, B -22, trio -30, final -15, coda -11 LUFS).

## Mixing

Melody 0 LU; counter -4; strings pad -9 to -10; brass chords -6 at climaxes (set `level`); timpani and cymbals
-9; harp/celesta colour -8. Reverb higher than for pop (0.3-0.4 sends): orchestral music lives in a hall.

## Pitfalls with the default sounds

- General MIDI violin is quiet and thin; the mixer compensates, but avoid exposed solo violin in its low
  register. Strings section (`strings`) sounds fuller.
- Fast passages in brass and slow-attack strings smear: keep fast figures in woodwinds, harp, piano, or pizzicato.
- Contrabass below E1 does not exist; tuba below D1 is mud.

## Verify tips

Orchestral music without drums can give weak downbeat scores (the tracker cannot find bar starts). If that
matters (dance-like pieces), mark downbeats: bass and timpani on beat 1, harmonic changes on bar lines, accents
on downbeats. Low melody recall usually means the melody sits under a louder pad in the same octave: move it up
an octave, thin the pad, or raise its level.
