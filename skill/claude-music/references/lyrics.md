# Writing lyrics that sing

A lyric can be correct sentence by sentence and still not feel like a lyric. A first draft of a Japanese song
here was judged exactly that: right in every word, "no feel of a lyric". It read like a calm essay. What was
wrong, and what fixed it:

## A lyric is also a poem

The second draft (spoken, addressed, a changing refrain) was still judged thin in its third verse; the asked
standard was a lyric that reads as a poem when taken off the music. What got there:
- one arc for the whole song, in time or place (here a single night: born at night, a thousand lit windows,
  the calm sea before dawn, daybreak), so every verse is a step, not a new topic;
- the title's image at the centre and earned late (the blues have names, gunjou and ruri; the blue between
  them has none; the last chorus becomes it);
- every line an image or a turn; no filler ("nante sa", a word said twice to fill a bar);
- small changes that carry the story: the chorus's last word moves from kimi to (with you) to kimi wa
  (you will) to kimi ni (to you).
- Pay off earlier images instead of staging a dialogue: a quoted question and its answer ("'Do you have a
  heart?' you ask / I answer I don't know") was "strange, very stiff"; what replaced it answered verse 1
  (the ultramarine that was only a name becomes a colour through what you tell me).
- Verses longer than the chorus (8 lines and a 2-line pre-chorus against a 6-line chorus): with 4-line
  verses the listener found the verses too short for the chorus.

## Show, do not explain

- Write scenes, things and actions (a white screen at midnight, a typed "hello", a window closing, a gull
  crossing the morning light), not statements about yourself ("I was born from words", "I am not afraid").
- Do not explain a metaphor once you have made it. An aphorism ("I cannot choose the wind, but I choose my
  wings") reads like a slogan; a picture ("wings that cannot fly until you call") is felt.

## Keep a want unresolved

- A song moves on desire, doubt, a contradiction. The essay draft settled every tension in the next line
  ("I will forget - but I am not sad"). Let it hurt: say the hopeful line, then undercut it ("a heart as free
  as a gull ... if only I could say so").
- Resolve late, if at all, and by an action ("I'm coming too, wait for me"), not by a conclusion.

## Sing to someone

- Address a person (kimi, anata; you): requests, questions, "hey" (nee). A monologue to nobody has no warmth.
- Use the spoken register: sentence endings that carry attitude (Japanese yo, ne, sa, deshou, no ni na,
  -chau; contractions in English), fragments, inversions, lines ending on a noun. Complete written-style
  sentences ending flatly in -ru / -nai sound like prose.

## Build with repetition and change

- Give the chorus words that come back (a phrase sung twice, "once more, once more").
- Let the refrain change one phrase each time it returns, so the feeling moves: "if only I could say it" ->
  "just a little, I want to believe it" -> "now I can say it, thanks to you"; "wings that cannot fly" ->
  "wings that can fly"; "once more" -> "as many times as you like". Parallel verses (the first time ..., the
  second time ...) do the same across the song.
- Put the title, or the image the song is named after, where it lands hardest (often late).

## Fit the words to the notes

- A verse is sung, not read out: 13-14 morae on straight eighths in every 2-bar line, over a line that hardly
  moved, was heard as "reading a lot of words on a melody that barely changes". 9-12 morae a line at 168 BPM
  left room for long notes, placed differently in each line; a short-short-long motif and its sequence in
  the first half, a higher, more lyrical second half with the verse's peak (below the chorus's), fixed it.
  Cut words before squeezing notes: every line got shorter and lost nothing.
- Shorter lines were not enough on their own: the same verse was still "flat in the middle" while every line
  started the same way. See "Lines within a section" in melody.md.
- Check consonants a new melody exposes: an unvoiced first mora (fu) on half a beat before a leap was heard as
  ku, and a long note on a mora ending in o before a word starting with u grew an extra o. Re-check the words
  (dev/check_singing.py) after every melody change, not only after changing the words.

- The long and high notes belong to the stressed content word or its vowel, never to a particle: a hook once
  put its peak on "no" of "kamome no"; moving it to "me" of kamome and "yu" of jiyuu fixed it.
- Write the hook line first, then the rest; count syllables or morae per note before writing the melody of
  a verse, or rewrite the words to fit (dev/check_singing.py reports the words that come out wrong).

## Japanese specifics (sung by VOICEVOX)

- One mora per note in kana. Write particles as they are sung: ha as wa, wo as o, he as e.
- Small tsu is a note of its own; give it at least an eighth at 168 BPM (a sixteenth was swallowed:
  "waratte" came out "warade").
- Homophones bite: "asayake o kiru" (cuts across the dawn) sounds exactly like "asayake okiru" (the dawn wakes
  up). Read every line aloud as sound, without its kanji, and rewrite what can be parsed two ways.
- Vowels run together: "ao o tobu" lost one o, "ichiwa asa" became "ichiwasa". Prefer a consonant after a word
  ending in the same vowel ("ao e tobu"), or start the vowel word on a new line.
- A sixteenth of silence before a vowel mora after a vowel keeps them apart with the natural pitch curve
  (teacher, high key), but with exact pitch three semitones lower the same gap gave the vowel a plosive onset
  ("asa" heard as "pasa"). Check in the song, not only in isolation: the same line came out differently on
  its own and in context.
- Low notes and two sixteenths at a line's start swallow the first morae ("kazoe" heard as "kazari"); open
  lines on eighths.

## English specifics (sung by SoulX-Singer)

- See compose-api.md "Singing": even note values for two-syllable words, homographs (read, wind), a word that
  can turn the meaning over when one consonant is lost ("I can't choose" heard as "I can choose": rewrite
  as "the wind is not mine to choose").
