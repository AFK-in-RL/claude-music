"""Smoke test touching every score feature: tempo ramp, meter change, crescendo (CC11), scoop and fall,
arco -> pizzicato patch change, drums, chord voicing with voice leading, bar-line checks."""
from musicears.compose import Score, theory as th


def score():
    s = Score("Smoke test", bpm=100, meter=(4, 4), key="D major", seed=3)
    s.meter(s.bar(7), 3, 4)                      # bars 7-8 in 3/4
    s.tempo(s.bar(7), 100).tempo(s.bar(9), 70, ramp=True)   # ritardando over the last two bars
    s.section("A", 0).section("coda", s.bar(7))
    prog = s.chords(0, "D:4 | Bm7:4 | G:4 | A7:4 | D:4 | Em7:2 A7:2 | D:3 | D:3")
    mel = s.part("flute", "flute", role="melody", pan=0.2)
    mel.line(0, "F#5:1 E5:.5 D5:.5 A5:2:s-2 | B5:1.5 A5:.5 F#5:2 | G5:1 B5:1 D6:1 B5:1 | "
                "A5:3 r:1 | F#5:1 A5:1 D6:2:f-3 | E5:1 G5:1 C#6:2 | D6:3 | D6:3:-")
    mel.dyn(0, s.bar(5), "mp", "f")
    pno = s.part("piano", "piano", role="harmony", pan=-0.25)
    prev = None
    for b, sym, d in prog:
        v = th.voice(sym, "D3", "A4", prev=prev); prev = v
        for k in range(int(d)):
            for n in v:
                pno.add(b + k, 0.9, n, 62 if k else 70)
    bass = s.part("strings_bass", "contrabass", role="bass", pan=0.0)
    for b, sym, d in prog:
        bass.add(b, d * 0.95, th.bass_note(sym, "D2", "D3"), 80)
    bass.patch(s.bar(5), "pizzicato strings")
    dr = s.part("drums", "brush kit", role="drums")
    for bar in range(1, 7):
        dr.line(s.bar(bar), "kick+hh:1 snare+hh:1 kick+hh:1 snare+hh:1")
    dr.line(s.bar(7), "kick:1 snare:1 snare:1 | crash+kick:3")
    return s
