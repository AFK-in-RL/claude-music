# Writing melodies

Read this before writing a melody. The tools are in `musicears.compose.melody` (API at the end); the build's
`check.txt` prints a critique of every part with `role="melody"`.

## Start from a motif

A memorable tune is mostly one or two short ideas (a motif: 3-6 notes with a recognisable rhythm and shape)
heard several times with changes, not a string of new notes. Write the motif first, then decide what happens
to it:

- **repeat** it (exactly, or with the last note changed so it leads somewhere new);
- **sequence** it: the same shape a step lower or higher in the scale (`sequence(m, [0, -1, -2], s)`); two or
  three statements, then break the pattern;
- **invert** it (rising becomes falling), **augment** it (slower, for a climax or an ending) or **diminish** it;
- **fragment** it: keep only its head or tail and develop that.

The critique counts 4-note figures that come back; "no 4-note figure comes back" over a long line means the
tune will be hard to remember.

## Phrases and form

- Phrases are usually 2 or 4 bars; listeners expect them to group in pairs.
- **Sentence** (8 bars): idea (2 bars), the idea again or sequenced (2), then 4 bars that fragment it and drive
  to a cadence.
- **Period** (8 bars): antecedent (4 bars) ending open (on scale degree 2, 5 or 7, over V) and consequent (4 bars)
  starting like the antecedent but ending closed (on 1, over I).
- Song forms reuse whole phrases: verse and chorus contrast in register and rhythm (chorus higher, longer notes or
  a repeated hook), and the chorus usually holds the highest note of the song.

## Lines within a section

A verse whose lines all start the same way (22 of 24 lines on the half beat with two eighths) and stay in the
same sixth, each rising a few steps and falling, was heard as "the tune in the middle hardly changes", even
after its lines were shortened. Give pairs of lines a role:
- lines 1-2, the statement: start on the beat with a long note, low;
- lines 3-4, the same shape a third higher (a sequence: direction without new material);
- lines 5-6, the contrast: start after a beat's rest, leap (a sixth), hold a note across the beat;
- lines 7-8, the climb: eighths driving to the section's peak (under the chorus's), settling on the dominant.
`check.txt` reports, per section, how many phrases start at the same place in the bar with the same first
two durations (`melody.phrase_variety`), and warns at three quarters or more.

## Contour

- Move mostly by step (the critique reports the share; under 30% is angular) and use leaps as events.
- After a large leap (a 5th or more) turn back by step: the leap then sounds intended. A run of leaps in the same
  direction outlines a chord (fine) but should then turn.
- Give each line one high point, placed late (about two thirds of the way through) and approached by a climb;
  a high note repeated in many places flattens the arc.
- Stay within an octave and a fifth for anything sung, and write in the instrument's good register (the build
  checks practical ranges).

## Phrase ends and cadences

- Phrase ends (long notes, notes before a rest) on stable degrees 1, 3 or 5 sound settled; on 2, 4, 6 or 7 they
  ask for continuation, which is right for the middle of a period.
- End the piece on the tonic in the melody (or on 3 for a softer close); approach it by step (2-1 or 7-1).

## Rhythm

- Vary note lengths: long notes at phrase ends, shorter ones in the middle, pickups (anacrusis) leading into the
  bar. One duration throughout is monotonous.
- A repeated rhythm with new pitches holds a melody together as well as repeated pitches do.
- Leave space: rests between phrases let the listener (and a singer) breathe.

## Melody against harmony

- On strong beats use chord tones (the build warns when many strong-beat notes are not); on weak beats passing
  and neighbour notes connect them.
- Scale steps follow the key's scale, but chords can be chromatic: in a minor key V is major (A7 in D minor has
  C#), secondary dominants add sharps. Run `fit_harmony(motif, s, beat0)` on a melody built with shift/sequence:
  a note that is a spelling of a chord tone's neighbour (C against the C# of A7, B against the Bb of Gm) is
  changed to the chord's version and the changes are listed. It leaves real dissonances alone (Bb over A7 is a
  minor ninth: rewrite that yourself if it falls on a strong beat).
- Appoggiaturas (a non-chord tone on the beat resolving by step) are the expressive exception: use a few, on
  purpose.
- Where the melody holds, let the accompaniment move, and the other way round.

## Style notes

- **Japanese / min'yo**: use the scale's own degrees (`theory.SCALES`: minyo, yo, in, ...); phrases often fall
  to the scale's final from a fourth above; ornament long notes with small turns and slides (`scoop`, `fall`)
  rather than vibrato alone. See styles/japanese.md.
- **Jazz**: chord tones on strong beats, chromatic approach notes from a semitone below or above on the
  off-beat, phrases starting off the beat; swing set with `Score.swing`. See styles/jazz.md.
- **Pop**: a short hook (2 bars) repeated with small changes; chorus higher than verse; syncopation against a
  steady beat. See styles/pop-electronic.md.
- **Orchestral / film**: long-breathed lines, rising sequences for tension, augmentation for climaxes, the theme
  passed between instruments (orchestration as variation). See styles/orchestral.md.

## Learning from a recording

`python -u -m musicears.melody_text <listen dir>` writes the melody of an analysed recording as note text bar by
bar (see the listening guide). Study it with `melody.critique`, or use it as material: re-harmonise it,
change its rhythm, move it to another mode with `shift`, or develop its motif. Do not hand someone else's tune
back as an original composition.

## API (musicears.compose.melody)

```python
from musicears.compose import melody as ml
m = ml.parse("D5:1 E5:.5 F5:.5 A5:2")            # [(74, 1.0), (76, .5), (77, .5), (81, 2.0)]
ml.shift(m, -1, s, beat)                          # one scale step down in the key at `beat`
ml.invert(m, "A5", s); ml.retrograde(m); ml.augment(m, 2)
ml.sequence(m, [0, -1, -2], s)                    # three statements, each a step lower
txt = ml.to_text(ml.sequence(m, [0, -1], s), s, beat0)   # note text with bar lines (and ties) placed for you
part.line(beat0, txt)
ml.fit_harmony(motif, s, beat0)                   # (motif, changes): C -> C# where the chord is A7, ...
ml.spell(61, s)                                   # 'C#4' in D minor, 'Db4' in Ab major
ml.critique(part, s)                              # [(level, message)], also printed in check.txt
```

A worked example: `examples/motif_study.py` (one motif, sentence-like phrases, inversion, a single high point
in bar 6 of 8, fit_harmony; verify passes on it with sampled strings and flute).

`to_text` places bar lines from the score's meter map, so a motif of any length can be written into a part
without counting beats by hand.
