"""musicears.instrument_probe pure functions (numpy only, no models)."""
import numpy as np
from musicears import instrument_probe as ip


def test_open_licence_classification():
    yes = ["Attribution", "Creative Commons Attribution", "Attribution 3.0 United States", "CC0 1.0 Universal",
           "Public Domain Mark 1.0", "Public Domain", "Attribution 1.0 Finland"]
    no = ["Attribution-NonCommercial-NoDerivatives (aka Music Sharing) 3.0 International",
          "Attribution-Noncommercial-Share Alike 3.0 United States", "Attribution-ShareAlike",
          "Attribution-NoDerivatives 4.0 International", "Attribution-No Derivative Works 3.0 United States",
          "Attribution NonCommercial 2.5", "Noncommercial Sampling Plus", "Attribution-Share Alike 3.0 Germany",
          "Attribution-NoDerivs 2.5 Canada", "", None]
    assert all(ip.open_licence(t) for t in yes)
    assert not any(ip.open_licence(t) for t in no)


def test_map_scores_takes_max_over_mapped_labels():
    names = [l for v in ip.AST_MAP.values() for l in v] + ["Speech"]
    logits = np.full((1, len(names)), -10.0)
    logits[0, names.index("Double bass")] = 2.0          # bass maps from Bass guitar and Double bass
    s = ip.map_scores(logits, names)
    j = ip.CLASSES.index("bass")
    assert abs(s[0, j] - 1 / (1 + np.exp(-2.0))) < 1e-9
    assert s[0, ip.CLASSES.index("piano")] < 1e-4


def test_best_threshold_separates_clean_scores():
    y = np.array([0] * 50 + [1] * 50, bool)
    s = np.r_[np.linspace(0, 0.4, 50), np.linspace(0.6, 1.0, 50)]
    t = ip.best_threshold(y, s)
    assert 0.4 < t <= 0.6 and ip.f1(y, s >= t) == 1.0


def test_score_without_probe_falls_back_to_map():
    names = [l for v in ip.AST_MAP.values() for l in v]
    s, thr, how = ip.score(np.zeros((2, 768)), np.zeros((2, len(names))), names, prefer="map")
    assert s.shape == (2, 20) and list(thr) == ip.MAP_THRESHOLDS and how.startswith("AudioSet")


def test_apply_probe_is_logistic():
    p = {"mean": np.zeros(3), "std": np.ones(3), "W": np.array([[1.0, 0, 0]]), "b": np.array([0.5])}
    out = ip.apply_probe(p, np.array([[2.0, 5.0, -1.0]]))
    assert abs(out[0, 0] - 1 / (1 + np.exp(-2.5))) < 1e-12
