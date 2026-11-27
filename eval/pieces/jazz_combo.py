"""Sound-set test piece, jazz combo: alto sax, jazz guitar, piano, upright bass (walking), jazz kit; swung."""
from musicears.compose import Score, patterns as pt


def score():
    s = Score("Jazz test", bpm=132, meter=(4, 4), key="Bb major", seed=5)
    s.swing = 0.62
    s.section("A", 0).section("A2", s.bar(9))
    prog = "Bbmaj7:4 | Gm7:4 | Cm7:4 | F7:4 | Dm7:2 G7:2 | Cm7:2 F7:2 | Bbmaj7:4 | Cm7:2 F7:2"
    ch = s.chords(0, prog) + s.chords(s.bar(9), prog)
    mel = "D5:1.5 C5:.5 Bb4:1 G4:1 | F4:2 G4:1 A4:1 | Bb4:1 C5:1 Eb5:1.5 D5:.5 | C5:4 | F5:1 E5:1 D5:1 B4:1 | Eb5:1 D5:1 C5:1 A4:1 | Bb4:3 D5:1 | C5:2 A4:2"
    sx = s.part("sax", "alto sax", role="melody", pan=0.2)
    sx.line(0, mel); sx.line(s.bar(9), mel)
    gt = s.part("guitar", "jazz guitar", role="harmony", pan=-0.35)
    pt.comp(gt, ch, "charleston", "D3", "D4")
    pn = s.part("piano", "piano", role="harmony", pan=0.35)
    pt.comp(pn, ch, "pad", "Bb3", "F5")
    bs = s.part("bass", "upright bass", role="bass")
    pt.bass(bs, ch, "walking", "Bb1", "D3")
    dr = s.part("drums", "jazz kit", role="drums")
    pt.groove(dr, 0, 16, "swing")
    return s
