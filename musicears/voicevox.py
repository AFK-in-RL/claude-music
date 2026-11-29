"""Japanese singing through the VOICEVOX ENGINE: a local HTTP server (engine LGPL-3.0, dual-licensed; each voice
under its character's terms, which ask for a credit such as "VOICEVOX:<character>"). Files: setup/fetch_voicevox.py.

The engine is started on demand on this machine's loopback address only, on the CPU (--no-use_gpu: no CUDA
context, so it may be stopped like any process; on this machine a 7 s phrase took under 2 s), and stopped
again after use if this module started it.

Singing takes two styles: the engine's singing teacher (the only style of type "sing", Namine Ritsu) turns a
score (MIDI key, length in frames of 1/93.75 s, one kana mora per note) into phonemes with their lengths, a
pitch curve and a loudness curve; any style of type "frame_decode" (about 70 voices) then renders that query.
Measured on the chorus hook of a 150 BPM song: the teacher's pitch is within a median 10 cents of the notes,
and Whisper wrote the sung line exactly as written for three voices.

  python -u -m musicears.voicevox styles      # the voices that can sing (style id, character, style)

A lyric is one mora in kana (hiragana or katakana, a small kana joined: kyo); '-' or the long-vowel mark holds
the previous mora's vowel on to a new note. Kanji cannot be sung: write the reading.
"""
import contextlib, json, os, subprocess, sys, time, unicodedata, urllib.error, urllib.request
import numpy as np

from .paths import EXT
from .sing import groups

ENGINE = os.path.join(EXT, "voicevox", "engine", "windows-nvidia", "run.exe")
LOG = os.path.join(EXT, "voicevox", "engine.log")
HOST, PORT = "127.0.0.1", 50021
URL = f"http://{HOST}:{PORT}"
LEAD_S = 0.3            # rest before and after each phrase (the engine wants a score to start with a rest)
START_TIMEOUT_S = 180
REQUEST_TIMEOUT_S = 600


def _call(path, body=None, **query):
    qs = "&".join(f"{k}={v}" for k, v in query.items())
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(f"{URL}{path}" + (f"?{qs}" if qs else ""), data=data,
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"VOICEVOX {path}: HTTP {e.code}: {e.read()[:800].decode('utf-8', 'replace')}") from None


def running():
    try:
        with urllib.request.urlopen(f"{URL}/version", timeout=2) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


@contextlib.contextmanager
def engine():
    """Yield while the engine answers: use one already running, or start one (CPU, loopback only) and stop it."""
    if running():
        yield; return
    if not os.path.exists(ENGINE):
        raise FileNotFoundError(f"{ENGINE} not found: run setup/fetch_voicevox.py")
    log = open(LOG, "ab")
    proc = subprocess.Popen([ENGINE, "--host", HOST, "--port", str(PORT), "--no-use_gpu", "--output_log_utf8",
                             "--disable_mutable_api"], cwd=os.path.dirname(ENGINE), stdout=log, stderr=log,
                            stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        t0 = time.time()
        while not running():
            if proc.poll() is not None:
                raise RuntimeError(f"VOICEVOX engine exited with code {proc.returncode}; see {LOG}")
            if time.time() - t0 > START_TIMEOUT_S:
                raise RuntimeError(f"VOICEVOX engine did not answer within {START_TIMEOUT_S} s; see {LOG}")
            time.sleep(0.5)
        yield
    finally:
        proc.terminate()                  # CPU-only process: no GPU context to wedge
        try:
            proc.wait(timeout=30)
        finally:
            log.close()


def styles():
    """[(style id, character, style name, type)] of every style that can sing or render singing."""
    out = []
    for c in json.loads(_call("/singers")):
        for st in c["styles"]:
            out.append((st["id"], c["name"], st["name"], st.get("type")))
    return out


def teacher():
    t = [s for s in styles() if s[3] == "sing"]
    if not t:
        raise RuntimeError("VOICEVOX offers no singing teacher (a style of type 'sing')")
    return t[0][0]


def frame_rate():
    return float(json.loads(_call("/engine_manifest"))["frame_rate"])


def vowel(unit):
    """The kana that holds a mora's vowel on to a new note ('-'): ka -> a, kyo -> o, n -> n."""
    name = unicodedata.name(unit[-1], "")
    syl = name.split()[-1] if name else ""
    if syl == "N":
        return unicodedata.lookup("HIRAGANA LETTER N")
    if "LETTER" not in name or not syl or syl[-1] not in "AIUEO" or syl == "TU" and "SMALL" in name:
        raise ValueError(f"no vowel to hold after {unit!r}")
    return unicodedata.lookup(f"HIRAGANA LETTER {syl[-1]}")


def bad_lyric(unit):
    """None if unit is one kana mora the engine can sing, else the reason."""
    if not unit:
        return "empty"
    if unit == "-" or len(unit) == 1 and unicodedata.name(unit, "") == "KATAKANA-HIRAGANA PROLONGED SOUND MARK":
        return None
    for i, ch in enumerate(unit):
        name = unicodedata.name(ch, "")
        if not ("HIRAGANA LETTER" in name or "KATAKANA LETTER" in name):
            return f"{unit!r} is not kana (write the reading in hiragana or katakana)"
        if i > 0 and "SMALL" not in name:
            return f"{unit!r} is more than one mora (one per note)"
    return None


def _lyrics(notes):
    """Lyrics of a phrase as the engine wants them: holds become the previous mora's vowel."""
    out, prev = [], None
    for n in notes:
        ly = n[3]
        why = bad_lyric(ly)
        if why:
            raise ValueError(f"note at {n[0]:.2f} s: {why}")
        if ly == "-" or len(ly) == 1 and unicodedata.name(ly, "") == "KATAKANA-HIRAGANA PROLONGED SOUND MARK":
            if prev is None:
                raise ValueError(f"note at {n[0]:.2f} s: '-' holds a vowel, but no mora comes before it")
            ly = vowel(prev)
        out.append(ly); prev = ly
    return out


MIN_REST_FRAMES = 3      # a shorter gap joins the note before it: a 1-frame rest left by rounding the note
                         # times made the engine fail (HTTP 500, phonemes and notes of unequal length)


def score(notes, fps, t0):
    """One phrase [[start_s, dur_s, midi, kana]] -> the engine's Score, frames counted from t0 (each note's
    edges rounded on the absolute time, so lengths do not drift)."""
    f = lambda t: int(round((t - t0) * fps))
    out, cur = [], 0
    for n, ly in zip(notes, _lyrics(notes)):
        a, b = f(n[0]), f(n[0] + n[1])
        if 0 < a - cur < MIN_REST_FRAMES and out and out[-1]["key"] is not None:
            out[-1]["frame_length"] += a - cur
        elif a > cur:
            out.append({"key": None, "frame_length": a - cur, "lyric": ""})
        if b <= a:
            raise ValueError(f"note at {n[0]:.2f} s is shorter than one frame (1/{fps:g} s)")
        out.append({"key": int(n[2]), "frame_length": b - a, "lyric": ly})
        cur = b
    out.append({"key": None, "frame_length": int(round(LEAD_S * fps)), "lyric": ""})
    return {"notes": out}


GLIDE_FRAMES = 5         # exact pitch: frames of the glide between two notes (about 53 ms, a quick portamento)
VIB_DELAY_S, VIB_RISE_S, VIB_CENTS, VIB_HZ = 0.3, 0.25, 30.0, 6.0   # exact pitch: vibrato on notes held longer
VIB_MIN_S = 0.4


def exact_f0(sc, q, fps):
    """Replace the teacher's pitch with the score's: flat on each note, a GLIDE_FRAMES cosine glide where one
    note runs into the next, and a programmed vibrato on notes of VIB_MIN_S or more (starting VIB_DELAY_S in,
    rising to VIB_CENTS over VIB_RISE_S). This is the sound of an untuned VOCALOID part: exact steps and
    regular vibrato, where the teacher sings like a person (overshoot, drift). Rests keep the teacher's
    curve, unvoiced frames stay unvoiced."""
    f0 = np.asarray(q["f0"], float)
    key = np.full(len(f0), np.nan)
    spans, pos = [], 0
    for n in sc["notes"]:
        a, b = pos, pos + n["frame_length"]
        if n["key"] is not None:
            key[a:b] = n["key"]; spans.append((a, b, n["key"]))
        pos = b
    out = key.copy()
    h = GLIDE_FRAMES / 2
    for (a0, b0, k0), (a1, b1, k1) in zip(spans, spans[1:]):
        if a1 == b0 and k1 != k0:
            for j in range(-int(h), int(np.ceil(h))):
                if 0 <= b0 + j < len(out):
                    x = (j + h + 0.5) / GLIDE_FRAMES
                    out[b0 + j] = k0 + (k1 - k0) * (1 - np.cos(np.pi * x)) / 2
    for a, b, k in spans:
        if (b - a) / fps >= VIB_MIN_S:
            t = np.arange(b - a) / fps
            depth = np.clip((t - VIB_DELAY_S) / VIB_RISE_S, 0, 1) * VIB_CENTS / 100
            out[a:b] += depth * np.sin(2 * np.pi * VIB_HZ * np.maximum(t - VIB_DELAY_S, 0))
    hz = np.where(np.isnan(out), f0, 440.0 * 2 ** ((out - 69) / 12))
    return dict(q, f0=np.where(f0 <= 0, 0.0, hz).tolist())


def sing(notes, voice, pitch="teacher"):
    """notes [[start_s, dur_s, midi, kana]] -> (audio, sample rate): each phrase (musicears.sing.groups) is
    queried with the singing teacher and rendered in style `voice`, then placed at its time. pitch: "teacher"
    (its natural curve) or "exact" (exact_f0: the VOCALOID sound)."""
    import io, soundfile as sf
    voice = int(voice)
    if pitch not in ("teacher", "exact"):
        raise ValueError(f"pitch must be 'teacher' or 'exact', not {pitch!r}")
    with engine():
        fps, tid = frame_rate(), teacher()
        known = {s[0]: s for s in styles()}
        if voice not in known or known[voice][3] != "frame_decode":
            raise ValueError(f"VOICEVOX style {voice} cannot render singing: python -m musicears.voicevox styles")
        pieces = []
        for g in groups(notes):
            t0 = g[0][0] - LEAD_S                 # may be negative: the score must open with a rest
            sc = score(g, fps, t0)
            q = json.loads(_call("/sing_frame_audio_query", sc, speaker=tid))
            if pitch == "exact":
                q = exact_f0(sc, q, fps)
            y, sr = sf.read(io.BytesIO(_call("/frame_synthesis", q, speaker=voice)), dtype="float32")
            pieces.append((t0, y if y.ndim == 1 else y.mean(axis=1), sr))
    sr = pieces[0][2]
    total = int(max(t0 * sr + len(y) for t0, y, _ in pieces)) + sr
    out = np.zeros(total, np.float32)
    for t0, y, _ in pieces:
        a = int(round(t0 * sr))
        if a < 0:
            y, a = y[-a:], 0
        out[a:a + len(y)] += y
    return out, sr


def main():
    if sys.argv[1:2] == ["styles"]:
        sys.stdout.reconfigure(encoding="utf-8")
        with engine():
            for sid, char, name, typ in styles():
                print(f"{sid:5d}  {typ:12s}  {char}  {name}")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
