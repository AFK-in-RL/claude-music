"""Sound-set test piece, pop: synth lead, piano, electric bass, rock kit, strings pad, clean guitar (no sampled
library for the last two: they stay on the SoundFont)."""
from musicears.compose import Score, patterns as pt


def score():
    s = Score("Pop test", bpm=108, meter=(4, 4), key="C major", seed=11)
    s.section("V", 0).section("C", s.bar(9))
    prog = "C:4 | G/B:4 | Am:4 | F:4 | C:4 | G/B:4 | Am:4 | F:4"
    ch = s.chords(0, prog) + s.chords(s.bar(9), prog)
    mel = "E5:1 G5:1 C6:1 G5:1 | D5:2 G5:2 | C5:1 E5:1 A5:1.5 G5:.5 | F5:4 | E5:1 G5:1 C6:1 D6:1 | B5:2 G5:2 | A5:1 C6:1 E6:1.5 D6:.5 | C6:4"
    ld = s.part("lead", "saw lead", role="melody", pan=0.0)
    ld.line(0, mel); ld.line(s.bar(9), mel)
    pn = s.part("piano", "piano", role="harmony", pan=0.3)
    pt.comp(pn, ch, "stabs", "E3", "C5")
    gt = s.part("guitar", "clean guitar", role="harmony", pan=-0.3)
    pt.comp(gt, ch, "strum", "E3", "B4")
    st = s.part("strings", "strings", role="pad", pan=0.0)
    pt.comp(st, ch[8:], "pad", "G3", "E5")
    bs = s.part("bass", "electric bass", role="bass")
    pt.bass(bs, ch, "root5", "C2", "C3")
    dr = s.part("drums", "drums", role="drums")
    pt.groove(dr, 0, 16, "pop8")
    return s
