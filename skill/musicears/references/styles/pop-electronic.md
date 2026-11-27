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
