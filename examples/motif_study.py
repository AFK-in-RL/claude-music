"""Example: a melody built from one motif with compose.melody, in D minor for violins and flute over cellos, harp
and basses. Form: an 8-bar antecedent ending open on the dominant, an 8-bar consequent (flute, an octave up)
ending on the tonic; in each, the motif, its sequence a step higher, a fragment developed, and a single high
point in bar 6 of 8."""
from musicears.compose import Score, melody as ml, patterns as pt


def phrase(s, beat0, *bars):
    m = [x for b in bars for x in b]
    total = sum(d for _, d in m)
    assert abs(total - 32) < 1e-9, f"phrase at beat {beat0} lasts {total} beats, not 8 bars"
    m, changes = ml.fit_harmony(m, s, beat0)      # e.g. C -> C# where the harmony is A7
    return m, changes


def score():
    s = Score("Motif Study", bpm=88, meter=(4, 4), key="D minor", seed=21)
    s.section("A", 0).section("A2", s.bar(9))
    s.chords(0, "Dm:4 | Gm:4 | Dm/F:4 | A7:4 | Bb:4 | Gm:2 A7:2 | Dm:2 Bb:2 | A7:4")
    s.chords(s.bar(9), "Dm:4 | Gm:4 | Dm/F:4 | A7:4 | Bb:4 | Gm:2 A7:2 | Dm:2 A7:2 | Dm:4")

    motif = ml.parse("A4:.5 D5:.5 F5:1 E5:.5 D5:.5 E5:1")        # rise, turn, lean on E
    head = motif[:3]                                               # A4 D5 F5 (2 beats)
    ant, c1 = phrase(s, 0,
                     motif,                                        # 1 idea
                     ml.shift(motif, 1, s),                        # 2 a step higher
                     ml.sequence(head, [2, 3], s),                 # 3 the head, rising
                     ml.parse("A5:2 G5:1 F5:1"),                   # 4 relax
                     ml.shift(motif, 3, s),                        # 5 the idea, higher still
                     ml.parse("D6:1.5 C6:.5 Bb5:1 A5:1"),          # 6 high point
                     ml.parse("F5:1.5 E5:.5 D5:1 F5:1"),           # 7
                     ml.parse("E5:2 C5:2"))                        # 8 open: on the dominant (C -> C#)
    inv = ml.invert(head, "D5", s)                                 # G5 D5 Bb4: the head turned downwards
    cons, c2 = phrase(s, s.bar(9),
                      motif, ml.shift(motif, 1, s),                # 9-10 as before
                      inv + ml.shift(inv, -1, s),                  # 11 falling sequence of the inverted head
                      ml.parse("A4:1 C5:1 E5:2"),                  # 12 climbing back up the A7 chord (C -> C#)
                      ml.shift(motif, 2, s),                       # 13 the idea, not yet at the top
                      ml.parse("Bb5:1.5 A5:.5 G5:1 E5:1"),         # 14 high point (an octave up on the flute)
                      ml.parse("D5:1 F5:1 E5:1 C5:1"),             # 15 leading tone (C -> C#)
                      ml.augment(ml.parse("D5:2"), 2))             # 16 closed: the tonic, held
    vn = s.part("violins", "violins", role="melody", pan=-0.25)
    vn.line(0, ml.to_text(ant, s, 0))
    vn.dyn(0, s.bar(6), "mp", "f"); vn.dyn(s.bar(6), s.bar(9), "f", "mp")
    fl = s.part("flute", "flute", role="melody", pan=0.25)
    fl.line(s.bar(9), ml.to_text(ml.shift(cons, 7, s), s, s.bar(9)))   # 7 scale steps = an octave
    fl.dyn(s.bar(9), s.bar(14), "mp", "f"); fl.dyn(s.bar(14), s.bar(17), "f", "p")
    ch = s.harmony and [(b, sym, d) for b, sym, d in s.harmony]
    pt.comp(s.part("cellos", "cellos", role="harmony", pan=0.15), ch, "pad", "D3", "D4")
    pt.comp(s.part("harp", "harp", role="harmony", pan=-0.4), ch, "arp_updown", "D3", "A4")
    pt.bass(s.part("basses", "basses", role="bass"), ch, "root", "D2", "D3")
    s.tempo(s.bar(15), 88).tempo(s.bar(17), 72, ramp=True)
    s.fitted = c1 + c2                                              # for the build log of this example
    return s


if __name__ == "__main__":
    for b, old, new in score().fitted:
        print(f"beat {b:g}: {old} -> {new}")
