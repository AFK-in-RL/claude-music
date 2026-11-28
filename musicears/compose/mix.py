"""Loudness-targeted mix: each stem's gain is solved so its BS.1770 loudness sits a set number of LU relative to
the melody stems (role defaults below, or Part.level). Then constant-power pan (mono stems) or balance (stereo
stems, e.g. sampled pianos and sections, so their width is kept), a synthetic stereo reverb,
a 30 Hz high-pass and peak normalisation to -1 dBFS. Composed dynamics (velocities, CC11) are left intact:
one fixed gain per stem."""
import numpy as np, scipy.signal as ss, pyloudnorm as pyln

ROLE_LU = {"melody": 0.0, "counter": -4.0, "harmony": -8.0, "pad": -10.0, "bass": -6.0, "drums": -5.0,
           "perc": -9.0, "fx": -12.0}


def reverb_ir(sr, rt60=1.8, predelay=0.02, length=3.0, seed=7):
    rng = np.random.default_rng(seed)
    n = int(length * sr); t = np.arange(n) / sr
    env = np.exp(-6.91 * t / rt60)
    b, a = ss.butter(2, 6500 / (sr / 2), "low")
    ir = np.stack([ss.lfilter(b, a, rng.standard_normal(n)) * env for _ in range(2)], axis=1)
    for dt, g in ((0.011, 0.5), (0.019, 0.42), (0.027, 0.33), (0.041, 0.25)):
        i = int(dt * sr); ir[i, 0] += g; ir[int(i * 1.13), 1] += g
    ir = np.vstack([np.zeros((int(predelay * sr), 2)), ir])
    return ir / np.sqrt((ir ** 2).sum(axis=0, keepdims=True))


def loudness(y, sr):
    """Integrated loudness over the part of y that is not near-silent (so sparse parts are not penalised)."""
    m = y.mean(axis=1) if y.ndim == 2 else y
    blk = int(0.4 * sr)
    e = np.array([np.sqrt(np.mean(m[i:i + blk] ** 2)) for i in range(0, len(m) - blk, blk)])
    act = np.repeat(e > e.max() * 0.03, blk)
    act = np.concatenate([act, np.zeros(len(m) - len(act), bool)])
    seg = m[act] if act.sum() > sr else m
    return pyln.Meter(sr).integrated_loudness(seg)


def is_stereo(y, max_corr=0.995):
    """True when the two channels differ (L/R correlation below max_corr): a stereo recording to be balanced,
    not folded to mono."""
    if y.ndim != 2 or y.shape[1] < 2:
        return False
    a, b = y[:, 0].astype(np.float64), y[:, 1].astype(np.float64)
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return bool(den > 0 and (a * b).sum() / den < max_corr)


def mix(score, stems, sr, reverb_wet=0.9):
    parts = score.parts
    mel = [k for k in stems if parts[k].role == "melody"]
    ref_names = mel or [max(stems, key=lambda k: loudness(stems[k], sr))]
    ref = loudness(sum(stems[k] for k in ref_names), sr)
    gains, report = {}, []
    for k, y in stems.items():
        p = parts[k]
        if getattr(p, "mix_with", None):
            continue
        target = p.level if p.level is not None else ROLE_LU.get(p.role, -8.0)
        # parts that take this part's gain (mix_with) are measured together with it: the same audio as the
        # unsplit track, so splitting a passage off to another part leaves every gain as it was
        group = [y] + [stems[j] for j in stems if getattr(parts[j], "mix_with", None) == k]
        lk = loudness(sum(group) if len(group) > 1 else y, sr)
        gains[k] = (ref + target) - lk if np.isfinite(lk) else 0.0
        report.append((k, p.role, target, gains[k]))
    for k in stems:                     # parts that share another part's gain (Part.mix_with)
        other = getattr(parts[k], "mix_with", None)
        if other:
            if other not in gains:
                raise ValueError(f"{k}: mix_with {other!r} is not a rendered part")
            gains[k] = gains[other]
            report.append((k, parts[k].role, float("nan"), gains[k]))
    n = len(next(iter(stems.values())))
    dry = np.zeros((n, 2)); send = np.zeros((n, 2))
    for k, y in stems.items():
        p = parts[k]
        th = (np.clip(p.pan, -1, 1) + 1) * np.pi / 4
        g = np.sqrt(2) * 10 ** (gains[k] / 20)
        if is_stereo(y):
            # a stereo recording (sampled piano, string section): constant-power balance keeps its width
            st = np.c_[y[:, 0] * np.cos(th), y[:, 1] * np.sin(th)] * g
        else:
            mono = y.mean(axis=1)
            st = np.c_[mono * np.cos(th), mono * np.sin(th)] * g
        dry += st; send += st * p.reverb
    rt60 = float(getattr(score, "reverb_rt60", 1.8))
    ir = reverb_ir(sr, rt60=rt60, length=max(3.0, 1.5 * rt60))
    wet = np.c_[ss.fftconvolve(send[:, 0], ir[:, 0])[:n], ss.fftconvolve(send[:, 1], ir[:, 1])[:n]]
    out = dry + reverb_wet * wet
    b, a = ss.butter(2, 30 / (sr / 2), "high")
    out = ss.lfilter(b, a, out, axis=0)
    nf = int(1.0 * sr)
    out[-nf:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, nf)))[:, None]
    peak = np.abs(out).max()
    if not np.isfinite(peak) or peak == 0:
        raise RuntimeError("mix is silent or non-finite")
    out = out / peak * 10 ** (-1 / 20)
    return out.astype(np.float32), gains, report, pyln.Meter(sr).integrated_loudness(out)


def write_mp3(path, y, sr, kbps=256):
    import av
    out = av.open(path, "w")
    st = out.add_stream("libmp3lame", rate=sr, layout="stereo")
    st.bit_rate = kbps * 1000
    pcm = np.ascontiguousarray(y.T.astype(np.float32))
    for i in range(0, pcm.shape[1], 4096):
        fr = av.AudioFrame.from_ndarray(pcm[:, i:i + 4096], format="fltp", layout="stereo")
        fr.sample_rate = sr
        for pk in st.encode(fr):
            out.mux(pk)
    for pk in st.encode(None):
        out.mux(pk)
    out.close()
