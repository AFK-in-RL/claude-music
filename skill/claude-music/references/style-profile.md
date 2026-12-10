# Style profiles: the defaults, and how a listener sets their own

Taste differs between listeners. Everything this skill calls a "default" below came from one listener's ears
during its development (logged with compose/feedback.py); another listener may want the opposite. A style
profile is a short file where a listener writes down their own taste once, so it does not have to be
rediscovered piece by piece.

## Where profiles live, and which wins

1. What the user asks for in the conversation now.
2. `musicears-style.md` in the project folder (the folder holding the piece files): taste for this project.
3. `~/.musicears/style.md`: the listener's taste for every project.
4. The defaults in the table below.

Read both files (when they exist) before planning a piece, and say in one line which profile you followed and
which defaults you assumed. A profile is free text: follow what it means, not only its field names.
When a listener states a lasting preference ("always...", "I don't like...", "too high for me"), offer to add
it to their profile; write it only with their yes, in their words. A judgement of one piece ("this chorus is
busy") goes to that piece's feedback log instead (SKILL.md step 6).
Profiles are never part of the skill folder: reinstalling the skill replaces that folder.

## The defaults, and where each came from

| Setting | Default | Source |
|---|---|---|
| sound set | `perf` (performance patches, automatic legato) | a listener's A/B of a brass band: "the band sounds stronger"; `best` stays one flag away |
| clutter around the tune | at most about 2.3 notes a beat (`sections.txt`, "around the tune") | judged busy at 3.3, fine at 1.5-2.3 |
| voice over the accompaniment (songs) | +3 LU or more in every sung section (`dev/vocal_balance.py`) | +0.5 to +1.4 LU in the choruses was "a little quiet" |
| VOCALOID-style voice | VOICEVOX, exact pitch, bright voice (3054), chorus top about F#5-G5 | the natural curve at G4-D5 had "no VOCALOID style"; a chorus at D5-A5 was "a little too high" |
| arrangement | ornate is welcome (full orchestra, runs, hits, harmony vocals) if the tune stays clear | "more instruments, more gorgeous; use the whole orchestra" |
| lyrics | written to be sung and to read as a poem (`references/lyrics.md`): one arc, scenes, an unresolved want, spoken to someone, a refrain that changes | an essay-like lyric was "correct, but no feel of a lyric"; a looser third verse was "watery" |
| song form | verses longer than the chorus (16 bars and a 4-bar pre-chorus against 16) | "the verses are too short next to the chorus" |
| verse melody | room to breathe: about 9-12 syllables or morae per 2 bars at 160-170 BPM; pairs of lines with their own role and start (fewer than 3/4 of a section's lines starting alike) | 13-14 on straight eighths was "reading the words out on a flat melody"; lines that all started alike were "flat in the middle" |
| brass writing | real divisi (two or three lines), no repeated notes a player cannot tongue fast | "the brass sounds like one voice"; "the same note twice in a row is hard to play" |

## Template

Copy into the project folder as `musicears-style.md` (or to `~/.musicears/style.md`), keep the lines that
matter, delete the rest. Anything not written falls back to the defaults above.

```markdown
# My musicears style

## Listening
- I listen on: (headphones / phone speaker / studio monitors)
- Reference songs or artists for feel (never to copy):

## Sound and arrangement
- sound set: perf | best
- density: plain / balanced / ornate; busy limit around the tune: 2.3 notes a beat
- instruments I like / avoid:

## Vocals
- languages:
- singer: VOICEVOX style id (python -u -m musicears.voicevox styles) / SoulX voice zh or en
- pitch: exact (VOCALOID) | teacher (natural)
- comfortable chorus top note:
- harmony vocals: yes / no
- voice over the band: +3 LU

## Lyrics
- tone: spoken / literary / playful
- first person and who is addressed:
- themes or words to avoid:

## Form
- typical length, tempo range, key changes (e.g. last chorus up a semitone), how endings should feel
```
