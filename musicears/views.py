"""Image views of an audio file for reading by eye (the 'semitone lane' view that scored 100% in quiz v1).

  python -u -m musicears.views <wav> <out_prefix> [t0 t1] [--beats beats.json]
Without t0/t1 the whole file is split into windows of at most WIN_S seconds.
"""
import json, sys
import numpy as np, soundfile as sf, librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HOP = 256
LO, HI = 28, 96          # E1 .. C7 lanes (bass included)
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
W_PX, DPI = 1560, 100
WIN_S = 8.0


def cqt_lanes(y, sr):
    C = np.abs(librosa.cqt(y, sr=sr, hop_length=HOP, fmin=librosa.midi_to_hz(LO), n_bins=(HI - LO + 1) * 3, bins_per_octave=36))
    return np.clip(librosa.amplitude_to_db(C, ref=np.max), -70, 0)


def draw(D, sr, t0, t1, out, beats=None, downbeats=None, title=""):
    a, b = int(t0 * sr / HOP), int(t1 * sr / HOP)
    fig, ax = plt.subplots(figsize=(W_PX / DPI, 12), dpi=DPI)
    ax.imshow(D[:, a:b], origin="lower", aspect="auto", cmap="magma",
              extent=[a * HOP / sr, b * HOP / sr, LO - 1 / 6, LO + (D.shape[0] - 1) / 3 + 1 / 6])
    for m in range(LO, HI + 1):
        ax.axhline(m - 0.5, color="white", lw=0.8 if m % 12 == 0 else 0.25, alpha=0.6 if m % 12 == 0 else 0.3)
    ax.set_yticks(range(LO, HI + 1))
    ax.set_yticklabels([f"{NAMES[m % 12]}{m // 12 - 1}" for m in range(LO, HI + 1)], fontsize=5)
    for t in (beats or []):
        if t0 <= t <= t1:
            ax.axvline(t, color="cyan", lw=0.5, ls="--", alpha=0.6)
    for i, t in enumerate(downbeats or []):
        if t0 <= t <= t1:
            ax.axvline(t, color="lime", lw=1.2, alpha=0.8)
            ax.text(t, HI + 0.3, f"bar {i + 1}", color="lime", fontsize=7, va="bottom")
    step = 0.25 if t1 - t0 <= 10 else 0.5
    ax.set_xticks(np.arange(np.ceil(t0 / step) * step, t1 + 1e-9, step))
    ax.tick_params(axis="x", labelsize=6)
    ax.set_xlim(t0, t1); ax.set_ylim(LO - 0.5, HI + 0.5)
    ax.set_xlabel("time (s); green = downbeats, cyan dashes = beats"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def main():
    args = sys.argv[1:]
    bj = None
    if "--beats" in args:
        i = args.index("--beats"); bj = json.load(open(args[i + 1])); del args[i:i + 2]
    wav, prefix = args[0], args[1]
    import os
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    y, sr = sf.read(wav, dtype="float32")
    y = y.mean(axis=1) if y.ndim == 2 else y
    D, dur = cqt_lanes(y, sr), len(y) / sr
    beats = bj["beats"] if bj else None
    downs = bj["downbeats"] if bj else None
    if len(args) >= 4:
        spans = [(float(args[2]), float(args[3]))]
    else:
        n = int(np.ceil(dur / WIN_S)); e = np.linspace(0, dur, n + 1); spans = list(zip(e[:-1], e[1:]))
    for i, (t0, t1) in enumerate(spans):
        out = f"{prefix}_{i}.png" if len(spans) > 1 else f"{prefix}.png"
        draw(D, sr, t0, t1, out, beats, downs, f"{wav}: {t0:.2f}-{t1:.2f} s, one lane per semitone")
        print("wrote", out)


if __name__ == "__main__":
    main()
