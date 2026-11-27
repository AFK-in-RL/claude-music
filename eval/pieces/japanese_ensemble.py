"""Sound-set test piece, Japanese: shamisen (sampled library), taiko (sampled library), shakuhachi and koto
(SoundFont only), min'yo scale on A."""
from musicears.compose import Score, patterns as pt


def score():
    s = Score("Japanese test", bpm=100, meter=(4, 4), key="A minor", seed=13)
    s.section("A", 0).section("B", s.bar(9))
    prog = "Am:4 | Am:4 | Dm:4 | Am:4 | Am:4 | G:4 | Dm:4 | Am:4"
    ch = s.chords(0, prog) + s.chords(s.bar(9), prog)
    mel = ("A4:.5 C5:.5 D5:1 E5:1 D5:.5 C5:.5 | A4:2 G4:1 A4:1 | C5:1 D5:.5 E5:.5 G5:1 E5:1 | D5:2 C5:1 A4:1 |"
           " E5:.5 G5:.5 A5:1 G5:1 E5:1 | D5:1 C5:1 A4:2 | G4:1 A4:.5 C5:.5 D5:1 C5:1 | A4:4")
    sh = s.part("shamisen", "shamisen", role="melody", pan=-0.2)
    sh.line(0, mel); sh.line(s.bar(9), mel)
    fu = s.part("shakuhachi", "shakuhachi", role="counter", pan=0.25)
    fu.line(s.bar(9), "E5:4 | D5:2 C5:2 | D5:4 | A4:4 | E5:2 G5:2 | D5:4 | C5:2 D5:2 | A4:4")
    ko = s.part("koto", "koto", role="harmony", pan=0.35)
    pt.comp(ko, ch, "arp", "A3", "E5")
    tk = s.part("taiko", "taiko", role="perc")
    pt.taiko(tk, 0, 16, "matsuri")
    return s
