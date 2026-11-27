"""Singing voice from a separated vocal stem: activity, pitch contour (torchcrepe), vibrato, notes, lyrics
(faster-whisper large-v3, pinned snapshot in ext/hf).

  activity(vocal, mix, sr)            -> share of time with voice, segments
  pitch(vocal, sr)                    -> times, f0 Hz (nan where unvoiced or near-silent), periodicity
  describe(times, f0)                 -> range, vibrato rate/extent on held notes, contour note list
  notes_from(segments, times, f0)     -> sung notes: transcribed boundaries, contour pitch (fractional MIDI)
  tuning_cents(notes)                 -> median offset from the A440 grid
  phrases(times, f0)                  -> sung phrases for per-phrase lyrics decoding
  voiced_clips(clips, vocal, mix, sr) -> phrases that are voice rather than separation bleed
  lyrics(vocal, sr, clips=None)       -> segments with words and times; repetitive(segment) -> possible loop
Measured accuracy: eval/eval_vocals.py (vocadito, solo singing) and eval/eval_lyrics_jamendo.py (real songs).
"""
import os
import numpy as np
from musicears.paths import EXT

WHISPER = ("Systran/faster-whisper-large-v3", "edaa852ec7e145841d8ffdb056a99866b5f0a478")
VERSION = 2               # of the cached voice analysis (listen.py voice.json); bump when the method changes
# Lyrics decoding used by the report. JamendoLyrics, 79 real songs, separated vocals (eval/eval_lyrics_jamendo.py),
# pooled word error rate in two runs (unseeded, seed 1): whole stem 0.238 / 0.237, per phrase 0.263 / 0.274.
# Per phrase looked better for English in the first run (0.265 vs 0.311) but not in the second (0.307 vs 0.302).
LYRICS_MODE = "whole"
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _resample(y, sr, to):
    if sr == to:
        return y.astype(np.float32)
    import scipy.signal as ss
    from math import gcd
    g = gcd(int(sr), int(to))
    return ss.resample_poly(y, to // g, int(sr) // g).astype(np.float32)


VOICE_VS_MIX_DB = -12.0   # vocal stem at least this close to the mix level counts as voice, not separation bleed


def _db(x):
    return 10 * np.log10(np.mean(np.asarray(x, dtype=np.float64) ** 2) + 1e-12) if len(x) else -120.0


def activity(vocal, mix, sr, win_s=1.0):
    """Voice present where the vocal stem is loud in absolute terms and not far below the mix (Demucs leaves
    low-level bleed of other instruments in the vocal stem of instrumental music)."""
    n = int(win_s * sr); k = min(len(vocal), len(mix)) // n
    v = 10 * np.log10(np.mean(vocal[:k * n].reshape(k, n) ** 2, axis=1) + 1e-12)
    m = 10 * np.log10(np.mean(mix[:k * n].reshape(k, n) ** 2, axis=1) + 1e-12)
    loud = np.percentile(m, 95)
    on = (v - m > VOICE_VS_MIX_DB) & (v > loud - 35)
    segs, i = [], 0
    while i < k:
        if on[i]:
            j = i
            while j + 1 < k and on[j + 1]:
                j += 1
            segs.append((i * win_s, (j + 1) * win_s)); i = j + 1
        else:
            i += 1
    return {"share": float(on.mean()) if k else 0.0, "segments": segs, "vocal_minus_mix_db": float(np.median(v - m)) if k else float("nan")}


def pitch(vocal, sr, device="cuda", hop_s=0.01, periodicity_min=0.5, floor_db=40.0):
    """Pitch contour. A frame is pitched when CREPE's periodicity is >= periodicity_min and its level is within
    floor_db of the stem's loud frames (95th percentile). The level gate matters: CREPE normalises every frame,
    so near-silence in a separated stem (80 dB down) can look periodic, and such 'phrases' made Whisper write
    'Thank you.' in every instrumental gap of real songs."""
    import torch, torchcrepe
    y = _resample(vocal, sr, 16000)
    audio = torch.from_numpy(y)[None]
    hop = int(16000 * hop_s)
    f0, per = torchcrepe.predict(audio, 16000, hop, 50.0, 1100.0, "full", decoder=torchcrepe.decode.viterbi,
                                 return_periodicity=True, batch_size=2048, device=device)
    f0, per = f0[0].cpu().numpy(), per[0].cpu().numpy()
    per = torchcrepe.filter.median(torch.from_numpy(per)[None], 3)[0].numpy()
    # frame level on the same grid as CREPE's centred 1024-sample frames
    pad = np.pad(y.astype(np.float64), 512)
    lv = np.array([10 * np.log10(np.mean(pad[i * hop:i * hop + 1024] ** 2) + 1e-12) for i in range(len(f0))])
    loud = np.percentile(lv, 95)
    f0 = np.where((per >= periodicity_min) & (lv > loud - floor_db), f0, np.nan)
    return np.arange(len(f0)) * hop_s, f0, per


def describe(t, f0, min_note_s=0.12):
    v = ~np.isnan(f0)
    if v.sum() < 20:
        return {"voiced_share": float(v.mean()), "notes": []}
    midi = 69 + 12 * np.log2(f0[v] / 440.0)
    lo, hi = np.percentile(midi, 5), np.percentile(midi, 95)
    # notes: runs of voiced frames whose pitch stays within half a semitone of the run's median
    notes, i, dt = [], 0, t[1] - t[0]
    m_all = np.where(v, 69 + 12 * np.log2(np.where(v, f0, 440.0) / 440.0), np.nan)
    while i < len(m_all):
        if np.isnan(m_all[i]):
            i += 1; continue
        j = i
        while j + 1 < len(m_all) and not np.isnan(m_all[j + 1]) and abs(m_all[j + 1] - np.median(m_all[i:j + 1])) < 0.6:
            j += 1
        if (j - i + 1) * dt >= min_note_s:
            seg = m_all[i:j + 1]
            notes.append((float(t[i]), float((j - i + 1) * dt), int(round(np.median(seg))), seg))
        i = j + 1
    # vibrato on notes held >= 0.4 s: detrended pitch in cents, spectral peak between 3 and 9 Hz
    rates, extents = [], []
    for st, du, p, seg in notes:
        if du < 0.4:
            continue
        c = (seg - np.polyval(np.polyfit(np.arange(len(seg)), seg, 1), np.arange(len(seg)))) * 100
        spec = np.abs(np.fft.rfft(c * np.hanning(len(c))))
        fr = np.fft.rfftfreq(len(c), dt)
        band = (fr >= 3) & (fr <= 9)
        if band.any() and spec[band].max() > 3 * np.median(spec[1:] + 1e-9):
            rates.append(fr[band][np.argmax(spec[band])]); extents.append(np.std(c) * np.sqrt(2))
    name = lambda m: f"{NAMES[int(round(m)) % 12]}{int(round(m)) // 12 - 1}"
    return {"voiced_share": float(v.mean()), "range": (name(lo), name(hi)), "range_semitones": float(hi - lo),
            "median_note": name(np.median(midi)),
            "vibrato_share": float(len(rates) / max(1, sum(1 for n in notes if n[1] >= 0.4))),
            "vibrato_rate_hz": float(np.median(rates)) if rates else float("nan"),
            "vibrato_extent_cents": float(np.median(extents)) if extents else float("nan"),
            "notes": [(s, d, p) for s, d, p, _ in notes]}


def notes_from(segments, t, f0, keep_unsupported=True):
    """Notes with onsets/offsets from a note transcription of the vocal stem (YourMT3) and pitch from the
    contour: the median contour pitch inside each note, unrounded (fractional MIDI), so singers off the A440 grid
    are not rounded onto the wrong semitone. segments: [(onset, offset, midi)]. A note with fewer than 3 pitched
    contour frames keeps its transcribed pitch, or is dropped with keep_unsupported=False (in a separated stem
    such notes are mostly bleed of other instruments)."""
    ok = np.isfinite(f0) & (f0 > 0)
    out = []
    for on, off, p in segments:
        m = ok & (t >= on) & (t < off)
        if m.sum() >= 3:
            out.append((float(on), float(off - on), float(69 + 12 * np.log2(np.median(f0[m]) / 440.0))))
        elif keep_unsupported:
            out.append((float(on), float(off - on), float(p)))
    return out


def tuning_cents(notes):
    """Median deviation of the notes' pitch from the A440 semitone grid, in cents (-50..50)."""
    if not notes:
        return float("nan")
    c = (np.array([n[2] for n in notes]) * 100 + 50) % 100 - 50
    return float(np.median(c))


def phrases(t, f0, gap_s=0.3, pad_s=0.15, min_s=1.0, max_s=28.0):
    """Sung phrases from the pitch contour: pitched runs joined across gaps shorter than gap_s (unvoiced consonants
    inside a line), padded by pad_s for consonants before and after the pitched part (gaps are longer than
    2*pad_s, so phrases never overlap), phrases shorter than min_s merged into the next, and none longer than
    max_s (one Whisper window; longer runs are cut at their longest internal unvoiced stretch)."""
    v = np.isfinite(f0) & (f0 > 0)
    idx = np.flatnonzero(v)
    if not len(idx):
        return []
    dt = float(t[1] - t[0]); end_t = float(t[-1] + dt)
    br = np.flatnonzero(np.diff(idx) * dt > gap_s)
    ph = [[max(0.0, t[a] - pad_s), min(end_t, t[b] + dt + pad_s)] for a, b in zip(np.r_[idx[0], idx[br + 1]], np.r_[idx[br], idx[-1]])]
    merged = []
    for p in ph:
        if merged and merged[-1][1] - merged[-1][0] < min_s and p[1] - merged[-1][0] <= max_s:
            merged[-1][1] = p[1]
        else:
            merged.append(p)
    if len(merged) > 1 and merged[-1][1] - merged[-1][0] < min_s and merged[-1][1] - merged[-2][0] <= max_s:
        last = merged.pop()               # pop first: in "merged[-2][1] = merged.pop()[1]" the target is
        merged[-1][1] = last[1]           # indexed after the pop and lands on the wrong phrase

    def split(a, b):
        if b - a <= max_s:
            return [(a, b)]
        inner = np.flatnonzero((t > a + min_s) & (t < b - min_s))
        un = ~v[inner]
        best, run, cut = 0, 0, None
        for k, u in enumerate(un):           # longest unvoiced run inside the phrase
            run = run + 1 if u else 0
            if run > best:
                best, cut = run, float(t[inner[k - run // 2]])
        cut = cut if cut is not None else (a + b) / 2
        return split(a, cut) + split(cut, b)
    return [s for a, b in merged for s in split(a, b)]


def voiced_clips(clips, vocal, mix, sr, min_db=VOICE_VS_MIX_DB):
    """Phrases where the vocal stem is not far below the mix (same rule as activity()); the rest is bleed of
    other instruments into the vocal stem and is not sent to speech recognition."""
    return [(a, b) for a, b in clips if _db(vocal[int(a * sr):int(b * sr)]) - _db(mix[int(a * sr):int(b * sr)]) > min_db]


def repetitive(seg):
    """Text that compresses unusually well (gzip ratio above 2.4, Whisper's own threshold for a failed decode):
    possibly a decoding loop ('La La La ...' 150 times for 36 sung syllables), but sung choruses compress well too.
    The report marks such segments instead of dropping them: on 79 real songs dropping them raised the word error
    rate from 0.238 to 0.270. Whisper's no-speech probability is not used either: it was 0.45-0.83 for correctly
    transcribed sung lines, and its 0.6 threshold raised the error rate to 0.427."""
    return seg.get("compression_ratio", 0.0) > 2.4


_whisper = None


def _model(device):
    global _whisper
    if _whisper is None:
        import torch  # loads the CUDA runtime DLLs that ctranslate2 needs on Windows
        from huggingface_hub import snapshot_download
        from faster_whisper import WhisperModel
        snap = snapshot_download(WHISPER[0], revision=WHISPER[1], cache_dir=os.path.join(EXT, "hf"), local_files_only=True)
        _whisper = WhisperModel(snap, device=device, compute_type="float16")
    return _whisper


def lyrics(vocal, sr, language=None, device="cuda", clips=None, seed=0, vad=True):
    """Speech recognition on a vocal stem. clips=None: one pass over the whole stem with Whisper's speech
    detector (it drops repeated lines: three sung repeats of a line came out once). clips=[(start, end)] (from
    phrases() and voiced_clips()): each phrase decoded in its own window without the previous text as prompt
    (with the prompt, Whisper copied the previous line into following phrases), language detected once on the
    phrases' audio. When a decode fails Whisper's checks it is retried with temperature sampling; seed fixes
    that sampling, so the same audio gives the same text (unseeded, repeated runs differed)."""
    import ctranslate2
    model = _model(device)
    ctranslate2.set_random_seed(seed)
    y = _resample(vocal, sr, 16000)
    lang_p = None
    if clips:
        if language is None:
            a = np.concatenate([y[int(s * 16000):int(e * 16000)] for s, e in clips])
            language, lang_p, _ = model.detect_language(a, language_detection_segments=max(1, min(4, int(len(a) / 16000 // 30))))
        segs, info = model.transcribe(y, language=language, beam_size=5, word_timestamps=True, vad_filter=False,
                                      condition_on_previous_text=False,
                                      clip_timestamps=[float(x) for c in clips for x in c])
    else:
        segs, info = model.transcribe(y, language=language, beam_size=5, word_timestamps=True, vad_filter=vad,
                                      condition_on_previous_text=False)
    out = []
    for s in segs:
        out.append({"start": s.start, "end": s.end, "text": s.text.strip(), "avg_logprob": s.avg_logprob,
                    "no_speech_prob": s.no_speech_prob, "compression_ratio": s.compression_ratio,
                    "temperature": s.temperature,
                    "words": [(w.start, w.end, w.word, w.probability) for w in (s.words or [])]})
    return {"language": info.language, "language_prob": float(info.language_probability if lang_p is None else lang_p),
            "segments": out,
            "mode": "phrases" if clips else "whole"}
