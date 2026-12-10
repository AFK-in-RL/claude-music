"""The complete example from skill/claude-music/references/compose-api.md (kept identical; built by the tests)."""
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
