"""Production and mix measurements from the stereo file (pure signal processing, no models).

analyse(x, sr, notes=None) -> (dict, report lines)
  loudness    integrated LUFS (BS.1770), loudness range (EBU R128 style, from 3 s short-term loudness), sample and
              true peak (4x oversampled), peak-to-loudness ratio (low = heavily limited)
  spectrum    long-term average spectrum: share of energy in seven bands, spectral centroid, tilt (dB/octave
              between 100 Hz and 8 kHz), effective bandwidth (highest frequency within 50 dB of the spectrum peak)
  condition   noise floor (quietest 5% of 50 ms frames relative to the loudest 5%), mains hum (50/60 Hz series
              against neighbouring bins), clicks (impulsive samples per minute)
  stereo      L/R correlation overall and per band, side/mid energy, level balance, mono fold-down loss
  pan         per transcribed instrument class: median pan of its notes' fundamentals (-1 left .. +1 right)
"""
import numpy as np, scipy.signal as ss, pyloudnorm as pyln

BANDS = [("sub", 20, 60), ("bass", 60, 250), ("low-mid", 250, 500), ("mid", 500, 2000), ("presence", 2000, 5000),
         ("brilliance", 5000, 10000), ("air", 10000, 20000)]


def _frames_db(m, sr, win_s):
    n = int(win_s * sr)
    k = len(m) // n
    e = np.sqrt(np.mean(m[:k * n].reshape(k, n) ** 2, axis=1) + 1e-20)
    return 20 * np.log10(e)


def loudness(x, sr):
    meter = pyln.Meter(sr)
    I = meter.integrated_loudness(x)
    # short-term loudness: BS.1770 loudness of 3 s windows every 1 s (public pyloudnorm API only)
    st = np.array([meter.integrated_loudness(x[i:i + 3 * sr]) for i in range(0, len(x) - 3 * sr, sr)])
    st = st[np.isfinite(st) & (st > -70)]
    st = st[st > I - 20] if len(st) else st
    lra = float(np.percentile(st, 95) - np.percentile(st, 10)) if len(st) > 3 else float("nan")
    peak = 20 * np.log10(np.abs(x).max() + 1e-12)
    up = ss.resample_poly(x, 4, 1, axis=0)
    tpeak = 20 * np.log10(np.abs(up).max() + 1e-12)
    return {"lufs": I, "lra": lra, "peak_db": peak, "true_peak_db": tpeak, "plr": tpeak - I}


def spectrum(m, sr):
    f, p = ss.welch(m, sr, nperseg=8192)
    tot = p[(f >= 20) & (f <= 20000)].sum()
    bands = {n: float(p[(f >= a) & (f < b)].sum() / tot) for n, a, b in BANDS}
    centroid = float((f * p).sum() / p.sum())
    sel = (f >= 100) & (f <= 8000)
    tilt = float(np.polyfit(np.log2(f[sel]), 10 * np.log10(p[sel] + 1e-30), 1)[0])
    # effective bandwidth on a 1/3-octave smoothed spectrum
    centres = 1000 * 2 ** (np.arange(-17, 14) / 3)
    lev = np.array([10 * np.log10(p[(f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))].mean() + 1e-30) for c in centres])
    ok = np.where(lev >= lev.max() - 50)[0]
    bw = float(centres[ok.max()]) if len(ok) else float("nan")
    return {"bands": bands, "centroid_hz": centroid, "tilt_db_per_oct": tilt, "bandwidth_hz": bw}


def condition(m, sr):
    db = _frames_db(m, sr, 0.05)
    loud = np.percentile(db, 95)
    noise = float(np.percentile(db, 5) - loud)
    # mains hum is a steady pure tone at exactly 50/60 Hz and harmonics: with 0.34 Hz resolution it stays in one
    # bin, while bass notes nearby (G1 = 49.0 Hz, G#1 = 51.9 Hz) fall into the neighbouring bins
    f, p = ss.welch(m, sr, nperseg=1 << 17)
    df = f[1] - f[0]
    hum = {}
    for base in (50, 60):
        ratios = []
        for h in (1, 2, 3):
            fc = base * h
            pk = p[(f >= fc - 0.45) & (f <= fc + 0.45)].max()
            neigh = p[((f >= fc - 4) & (f <= fc - 0.9)) | ((f >= fc + 0.9) & (f <= fc + 4))]
            ratios.append(10 * np.log10(pk / (np.median(neigh) + 1e-30)))
        hum[base] = float(np.max(ratios))
    d = np.diff(ss.lfilter(*ss.butter(2, 3000 / (sr / 2), "high"), m))
    z = np.abs(d) / (1.4826 * np.median(np.abs(d)) + 1e-12)
    clicks = int(np.sum((z[1:] > 25) & (z[:-1] <= 25)))
    return {"noise_floor_db": noise, "hum_db": hum, "clicks_per_min": clicks / (len(m) / sr / 60)}


def stereo(x, sr):
    if x.ndim < 2 or x.shape[1] < 2:
        return None
    L, R = x[:, 0].astype(np.float64), x[:, 1].astype(np.float64)
    corr = float(np.corrcoef(L, R)[0, 1]) if L.std() > 0 and R.std() > 0 else 1.0
    S_db = 10 * np.log10(np.mean((L - R) ** 2) / (np.mean((L + R) ** 2) + 1e-20) + 1e-20)
    if corr > 0.999 and S_db < -40:                  # identical up to codec noise: a mono source in a stereo file
        return {"mono": True, "corr": corr, "side_mid_db": float(S_db)}
    per = {}
    for name, lo, hi in (("low", 20, 250), ("mid", 250, 4000), ("high", 4000, 16000)):
        b, a = ss.butter(2, [lo / (sr / 2), min(hi, sr / 2 - 100) / (sr / 2)], "band")
        l, r = ss.lfilter(b, a, L), ss.lfilter(b, a, R)
        per[name] = float(np.corrcoef(l, r)[0, 1])
    M, S = (L + R) / 2, (L - R) / 2
    side_mid = 10 * np.log10(np.mean(S ** 2) / (np.mean(M ** 2) + 1e-20) + 1e-20)
    bal = 10 * np.log10(np.mean(R ** 2) / (np.mean(L ** 2) + 1e-20))
    mono_loss = 10 * np.log10(np.mean(M ** 2) / ((np.mean(L ** 2) + np.mean(R ** 2)) / 2 + 1e-20))
    return {"mono": False, "corr": corr, "corr_bands": per, "side_mid_db": float(side_mid), "balance_r_minus_l_db": float(bal),
            "mono_foldown_db": float(mono_loss)}


# Reverberation time is deliberately not reported: decay-based estimates (after internal note endings and after
# the final note) were tested on renders with and without a 1.8 s reverb and measured the instruments' own
# release instead (a dry mix read 4.9 s, the reverberant one 3.3 s). A blind reverberation model is needed.


def pans(x, sr, notes):
    """Median pan per transcribed instrument class, from the stereo energy at each note's fundamental."""
    if x.ndim < 2 or x.shape[1] < 2 or not notes:
        return {}
    import librosa
    C = [np.abs(librosa.cqt(x[:, c], sr=sr, hop_length=512, fmin=librosa.midi_to_hz(24), n_bins=96 * 3, bins_per_octave=36))
         for c in (0, 1)]
    out = {}
    for n in notes:
        if n["is_drum"]:
            continue
        a = int((n["onset"] + 0.03) * sr / 512); b = max(a + 1, int(min(n["offset"], n["onset"] + 0.3) * sr / 512))
        k = (n["pitch"] - 24) * 3
        if not 0 <= k < 96 * 3 or b >= C[0].shape[1]:
            continue
        l, r = C[0][k, a:b].sum(), C[1][k, a:b].sum()
        if l + r <= 0:
            continue
        out.setdefault(n["class"], []).append(4 / np.pi * np.arctan2(r, l) - 1)   # inverse of constant-power panning
    return {k: (float(np.median(v)), len(v)) for k, v in out.items() if len(v) >= 5}


def analyse(x, sr, notes=None):
    x = x if x.ndim == 2 else x[:, None]
    m = x.mean(axis=1)
    r = {"loudness": loudness(x, sr), "spectrum": spectrum(m, sr), "condition": condition(m, sr),
         "stereo": stereo(x, sr), "pan": pans(x, sr, notes)}
    L = []
    lo = r["loudness"]
    L.append(f"  loudness   {lo['lufs']:.1f} LUFS integrated, loudness range {lo['lra']:.1f} LU, true peak {lo['true_peak_db']:.1f} dBTP, "
             f"peak-to-loudness {lo['plr']:.1f} dB ({'heavily limited' if lo['plr'] < 8 else 'moderately compressed' if lo['plr'] < 12 else 'open dynamics'})")
    sp = r["spectrum"]
    L.append("  spectrum   " + ", ".join(f"{k} {v * 100:.0f}%" for k, v in sp["bands"].items())
             + f"; centroid {sp['centroid_hz']:.0f} Hz, tilt {sp['tilt_db_per_oct']:.1f} dB/oct, bandwidth about {sp['bandwidth_hz'] / 1000:.1f} kHz")
    c = r["condition"]
    hum = max(c["hum_db"].items(), key=lambda kv: kv[1])
    # threshold from data: 11 hum-free renders peaked at 2.8 dB; a hum 30 dB below the music measured 7.0 dB
    L.append(f"  condition  quietest 50 ms frames are {-c['noise_floor_db']:.0f} dB below the loudest (an upper bound on the noise "
             f"floor; equal to it only if the recording has silences); mains hum: {hum[1]:.1f} dB over neighbouring bins "
             f"at {hum[0]} Hz ({'hum likely' if hum[1] > 5 else 'no clear hum'}; hum-free music stays under ~3 dB); "
             f"clicks {c['clicks_per_min']:.1f}/min")
    st = r["stereo"]
    if st is None or st.get("mono"):
        L.append("  stereo     mono (single channel, or two channels identical up to codec noise); no panning to measure")
        r["pan"] = {}
    else:
        L.append(f"  stereo     L/R correlation {st['corr']:.2f} (low {st['corr_bands']['low']:.2f}, mid {st['corr_bands']['mid']:.2f}, "
                 f"high {st['corr_bands']['high']:.2f}); side/mid {st['side_mid_db']:.1f} dB; balance R-L {st['balance_r_minus_l_db']:+.1f} dB; "
                 f"mono fold-down {st['mono_foldown_db']:+.1f} dB")
    L.append("  space      reverberation is not measured (decay-based estimates failed validation; judge it from images)")
    if r["pan"]:
        L.append("  pan        " + ", ".join(f"{k} {v:+.2f} ({n} notes)" for k, (v, n) in sorted(r["pan"].items(), key=lambda kv: kv[1][0]))
                 + "   (-1 left, +1 right)")
    return r, L
