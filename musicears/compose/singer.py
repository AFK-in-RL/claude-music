"""Render a 'singer' part (notes with lyrics) through musicears.sing (SoulX-Singer) in .venv_sing, or, for
Japanese, through musicears.voicevox (the VOICEVOX engine, called from this environment).

The notes are passed at their written times (score.sec; no timing humanisation, so the syllables stay on the
grid), each lasting its written length unless the next note starts more than 10 ms later (a rest). The sung audio
(24 kHz mono) is resampled to render.SR, made stereo, and the part's dynamics (CC11) applied as a gain curve.
Results are cached in work/sing_cache/ by the SHA-1 of the request (notes, language, voice, takes) and of
musicears/sing.py.
"""
import hashlib, json, os, subprocess
import numpy as np, soundfile as sf
import scipy.signal as ss
from musicears.paths import WORK, ROOT, sing_python
from .render import SR, swing_beat


def request(score, part):
    ratio = part.swing if part.swing is not None else score.swing
    notes = []
    for n in sorted(part.notes, key=lambda n: n.beat):
        if not n.lyric:
            raise ValueError(f"{part.name}: note at beat {n.beat:g} has no lyric (Part.lyrics)")
        t0 = score.sec(swing_beat(n.beat, ratio))
        t1 = score.sec(swing_beat(n.beat + n.dur, ratio))
        notes.append([round(t0, 4), round(t1 - t0, 4), int(n.pitch), n.lyric])
    req = {"language": part.language, "voice": part.voice, "notes": notes}
    if part.language == "Japanese":
        req["pitch"] = part.sung_pitch
    if part.takes:
        n = max(part.takes) + 1
        req["takes"] = [int(part.takes.get(i, 0)) for i in range(n)]
    return req


def render_singer(score, part, total):
    req = request(score, part)
    japanese = part.language == "Japanese"
    # the key covers the synthesis code too: a change to musicears/sing.py (segmenting, lead-in) re-renders;
    # for Japanese also musicears/voicevox.py and the engine's manifest (its version)
    code = open(os.path.join(ROOT, "musicears", "sing.py"), "rb").read()
    if japanese:
        from musicears import voicevox
        code += open(os.path.join(ROOT, "musicears", "voicevox.py"), "rb").read()
        man = os.path.join(os.path.dirname(voicevox.ENGINE), "engine_manifest.json")
        code += open(man, "rb").read() if os.path.exists(man) else b""
    key = hashlib.sha1(json.dumps(req, ensure_ascii=False, sort_keys=True).encode("utf-8") + code).hexdigest()[:16]
    d = os.path.join(WORK, "sing_cache"); os.makedirs(d, exist_ok=True)
    wav = os.path.join(d, key + ".wav")
    if not os.path.exists(wav) and japanese:
        if not str(part.voice).isdigit():
            raise ValueError(f"{part.name}: Japanese is sung by VOICEVOX: set Part.voice to a style id "
                             f"(python -u -m musicears.voicevox styles), not {part.voice!r}")
        y, sr = voicevox.sing(req["notes"], int(part.voice), pitch=part.sung_pitch)
        sf.write(wav + ".tmp.wav", y, sr); os.replace(wav + ".tmp.wav", wav)
    if not os.path.exists(wav):
        spec = os.path.join(d, key + ".json")
        with open(spec, "w", encoding="utf-8") as f:
            json.dump(req, f, ensure_ascii=False)
        r = subprocess.run([sing_python(), "-u", "-m", "musicears.sing", spec, wav, "--voice", part.voice],
                           cwd=ROOT, capture_output=True, text=True, timeout=3600)
        if r.returncode != 0 or not os.path.exists(wav):
            raise RuntimeError(f"{part.name}: musicears.sing failed:\n{(r.stderr or r.stdout)[-3000:]}")
        for line in r.stdout.splitlines():           # pronunciation choices and tone substitutions
            if line.startswith("note:"):
                print(f"  {part.name}: {line[5:].strip()}", flush=True)
    y, sr = sf.read(wav, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    g = np.gcd(SR, sr)
    y = ss.resample_poly(y, SR // g, sr // g).astype(np.float32)
    y = y[:total] if len(y) >= total else np.concatenate([y, np.zeros(total - len(y), np.float32)])
    expr = [(0, 127)] + sorted((int(score.sec(b) * SR), int(v)) for b, c, v in part.cc if c == 11)
    expr.sort(key=lambda e: e[0])
    gain = np.ones(total, np.float32)
    for (s0, v), (s1, _) in zip(expr, expr[1:] + [(total, None)]):
        gain[min(s0, total):min(s1, total)] = (v / 127.0) ** 2
    y = y * gain
    return np.ascontiguousarray(np.c_[y, y])
