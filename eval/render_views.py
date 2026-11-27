"""Turn each quiz wav into images for reading by eye. One view style per quiz so no melody is seen twice.

A (q0): plain mel spectrogram, whole clip in one image (the usual ML-style picture).
B (q1): constant-Q spectrogram on a piano-roll grid (one labelled lane per semitone), beat lines, whole clip.
C (q2): same as B, but split into 4 equal windows (4x the horizontal resolution).
Beat lines come from librosa's beat tracker, not from the answer key.
"""
import numpy as np, soundfile as sf, librosa, librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
from musicears.paths import ROOT

os.chdir(ROOT)  # reads and writes quiz/ under the repository root

HOP = 256
LO, HI = 45, 96          # A2 .. C7 lanes, fixed for every clip
BPO = 36                 # 3 bins per semitone
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
W_PX, DPI = 1560, 100


def load(q):
    y, sr = sf.read(f"quiz/q{q}.wav", dtype="float32")
    return y.mean(axis=1), sr


def beats(y, sr):
    _, b = librosa.beat.beat_track(y=y, sr=sr, hop_length=HOP, units="time")
    return b


def view_mel(q):
    y, sr = load(q)
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, hop_length=HOP, n_mels=128, fmax=8000), ref=np.max)
    fig, ax = plt.subplots(figsize=(W_PX / DPI, 6), dpi=DPI)
    librosa.display.specshow(S, sr=sr, hop_length=HOP, x_axis="time", y_axis="mel", fmax=8000, ax=ax, cmap="magma")
    ax.set_title(f"q{q}: mel spectrogram (dB)")
    fig.tight_layout(); fig.savefig(f"quiz/view_q{q}_A.png"); plt.close(fig)


def cqt_lanes(y, sr):
    C = np.abs(librosa.cqt(y, sr=sr, hop_length=HOP, fmin=librosa.midi_to_hz(LO), n_bins=(HI - LO + 1) * 3, bins_per_octave=BPO))
    return np.clip(librosa.amplitude_to_db(C, ref=np.max), -60, 0)


def draw_roll(ax, D, sr, t0, t1, bt, title):
    a, b = int(t0 * sr / HOP), int(t1 * sr / HOP)
    ax.imshow(D[:, a:b], origin="lower", aspect="auto", cmap="magma",
              extent=[a * HOP / sr, b * HOP / sr, LO - 1 / 6, LO + (D.shape[0] - 1) / 3 + 1 / 6])
    for m in range(LO, HI + 1):
        ax.axhline(m - 0.5, color="white", lw=0.8 if m % 12 == 0 else 0.25, alpha=0.6 if m % 12 == 0 else 0.3)
    ax.set_yticks(range(LO, HI + 1))
    ax.set_yticklabels([f"{NAMES[m % 12]}{m // 12 - 1}" for m in range(LO, HI + 1)], fontsize=6)
    for t in bt:
        if t0 <= t <= t1:
            ax.axvline(t, color="cyan", lw=0.6, ls="--", alpha=0.7)
    step = 0.25 if t1 - t0 < 8 else 0.5
    ax.set_xticks(np.arange(np.ceil(t0 / step) * step, t1 + 1e-9, step))
    ax.tick_params(axis="x", labelsize=7)
    ax.set_xlim(t0, t1); ax.set_ylim(LO - 0.5, HI + 0.5)
    ax.set_xlabel("time (s); cyan dashes = tracked beats"); ax.set_title(title)


def view_roll(q, style, n_win=1):
    y, sr = load(q)
    D, bt, dur = cqt_lanes(y, sr), beats(y, sr), len(y) / sr
    edges = np.linspace(0.0, dur, n_win + 1)
    spans = list(zip(edges[:-1], edges[1:]))
    for i, (t0, t1) in enumerate(spans):
        fig, ax = plt.subplots(figsize=(W_PX / DPI, 9), dpi=DPI)
        draw_roll(ax, D, sr, t0, t1, bt, f"q{q}: constant-Q, one lane per semitone, {t0:.2f}-{t1:.2f} s")
        fig.tight_layout()
        fig.savefig(f"quiz/view_q{q}_{style}.png" if n_win == 1 else f"quiz/view_q{q}_{style}{i}.png")
        plt.close(fig)
    print(f"q{q} style {style}: {len(spans)} image(s); tracked tempo {60 / np.median(np.diff(bt)):.1f} BPM")


if __name__ == "__main__":
    view_mel(0)
    view_roll(1, "B")
    view_roll(2, "C", n_win=4)
