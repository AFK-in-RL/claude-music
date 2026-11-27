"""Sound-set test piece, orchestral: violins, flute, clarinet, cellos, basses, trumpet, trombone, timpani, harp."""
from musicears.compose import Score, patterns as pt


def score():
    s = Score("Orchestral test", bpm=96, meter=(4, 4), key="D minor", seed=3)
    s.section("A", 0).section("B", s.bar(9))
    prog = "Dm:4 | Gm:4 | A7:4 | Dm:4 | Bb:4 | Gm:4 | E7:2 A7:2 | Dm:4"
    ch = s.chords(0, prog) + s.chords(s.bar(9), prog)
    mel = "A4:1 D5:1 F5:1 E5:1 | D5:2 Bb4:2 | C#5:1 E5:1 G5:1.5 F5:.5 | E5:2 D5:2 | D5:1 F5:1 Bb5:2 | A5:1 G5:1 Bb4:2 | B4:1 D5:1 E5:1 C#5:1 | D5:4"
    vn = s.part("violins", "violins", role="melody", pan=-0.3)
    vn.line(0, mel)
    vn.dyn(0, s.bar(8), "mp", "mf")
    fl = s.part("flute", "flute", role="melody", pan=0.3)
    fl.line(s.bar(9), mel, transpose=12)
    cl = s.part("clarinet", "clarinet", role="counter", pan=0.2)
    cl.line(s.bar(9), "F4:2 A4:2 | G4:2 D4:2 | E4:2 G4:2 | F4:2 A4:2 | F4:2 D4:2 | Bb3:2 D4:2 | G#3:2 A3:2 | A3:4")
    vc = s.part("cellos", "cellos", role="harmony", pan=0.1)
    pt.comp(vc, ch, "pad", "D3", "D4")
    cb = s.part("basses", "basses", role="bass")
    pt.bass(cb, ch, "root", "D2", "D3")
    tp = s.part("trumpet", "trumpet", role="harmony", pan=0.15)
    tp.line(s.bar(9), "D5:4 | D5:4 | E5:4 | D5:4 | D5:4 | D5:4 | E5:2 E5:2 | D5:4")
    tb = s.part("trombone", "trombone", role="harmony", pan=-0.15)
    tb.line(s.bar(9), "F3:4 | G3:4 | A3:4 | F3:4 | F3:4 | Bb3:4 | G#3:2 G3:2 | F3:4")
    ti = s.part("timpani", "timpani", role="perc")
    ti.line(0, " | ".join(["D2:1 r:3", "D2:1 r:3", "A2:1 r:3", "D2:1 r:1 A2:1 r:1"] * 4))
    hp = s.part("harp", "harp", role="harmony", pan=-0.4)
    pt.comp(hp, ch[:9], "arp_updown", "D3", "A4")
    return s
