"""Phrase cutting for lyrics decoding: pure numpy, no models."""
import numpy as np
from musicears.vocals import phrases, notes_from, tuning_cents


def contour(runs, total=20.0, dt=0.01):
    t = np.arange(int(total / dt)) * dt
    f0 = np.full(len(t), np.nan)
    for a, b in runs:
        f0[(t >= a) & (t < b)] = 220.0
    return t, f0


def check_sorted_disjoint(ph):
    for (a, b), (c, d) in zip(ph, ph[1:]):
        assert a < b <= c < d, ph


def test_phrases_split_at_breaths_and_pad():
    t, f0 = contour([(1.0, 4.0), (4.1, 6.0), (7.0, 10.0)])      # 0.1 s gap is inside a line, 1 s gap is a breath
    ph = phrases(t, f0)
    check_sorted_disjoint(ph)
    assert len(ph) == 2
    assert abs(ph[0][0] - 0.85) < 0.02 and abs(ph[0][1] - 6.15) < 0.02
    assert abs(ph[1][0] - 6.85) < 0.02 and abs(ph[1][1] - 10.15) < 0.02


def test_short_last_phrase_merges_into_its_neighbour():
    # the case that exposed an evaluation-order bug: a short final phrase after three normal ones
    t, f0 = contour([(1.2, 5.0), (5.6, 8.8), (9.5, 16.7), (17.4, 17.6)], total=17.9)
    ph = phrases(t, f0)
    check_sorted_disjoint(ph)
    assert len(ph) == 3 and ph[-1][0] > 9.0 and ph[-1][1] > 17.5


def test_short_phrase_merges_forward():
    t, f0 = contour([(1.0, 1.4), (2.0, 5.0)])
    ph = phrases(t, f0)
    check_sorted_disjoint(ph)
    assert len(ph) == 1 and ph[0][0] < 1.0 and ph[0][1] > 5.0


def test_long_run_is_cut_at_longest_unvoiced_stretch():
    t, f0 = contour([(0.0, 14.0), (14.2, 40.0)], total=41.0)     # 0.2 s gap is bridged, giving one 40 s run
    ph = phrases(t, f0)
    check_sorted_disjoint(ph)
    assert all(b - a <= 28.0 for a, b in ph)
    assert len(ph) == 2 and abs(ph[0][1] - 14.1) < 0.05


def test_notes_from_uses_unrounded_contour_pitch():
    t = np.arange(300) * 0.01
    f0 = np.full(300, 440.0 * 2 ** (-0.2 / 12))                 # 20 cents flat A4
    n = notes_from([(0.5, 1.5, 69)], t, f0)
    assert abs(n[0][2] - 68.8) < 1e-6 and abs(n[0][1] - 1.0) < 1e-9
    assert abs(tuning_cents(n) + 20) < 1e-6
    assert notes_from([(5.0, 6.0, 60)], t, f0)[0][2] == 60.0      # no contour there: transcribed pitch kept
