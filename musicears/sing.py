"""Singing voice synthesis with SoulX-Singer (Soul-AILab, Apache-2.0: code in ext/soulx-singer, weights in
ext/models/SoulX-Singer). Runs in .venv_sing (setup/venv_sing.txt); compose.render calls it for "singer" parts.

  python -u -m musicears.sing <notes.json> <out.wav> [--voice zh|en]

notes.json: {"language": "Mandarin" | "English", "notes": [[start_s, dur_s, midi, syllable], ...]}
  syllable: a Chinese character or pinyin with tone ("ni3", neutral tone 5) for Mandarin, an English word for
  English, "-" to hold the previous syllable on to this note's pitch (a melisma). Notes are sung as written
  (score control: the model is given pitches and durations, not a pitch curve); rests come from the gaps.
voice: the timbre prompt, one of the example recordings shipped with SoulX-Singer (zh: Mandarin, median G4;
  en: English, median F4). The model sings in the prompt's voice.
Output: 24 kHz mono.

The model is a state dict loaded with torch.load(weights_only=True): SoulX-Singer's own inference script uses
weights_only=False, which would run any code pickled into the file.
"""
import json, os, sys
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")   # nothing here may download: fail instead (the SVC-only Whisper encoder would)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOULX = os.path.join(ROOT, "ext", "soulx-singer")
WEIGHTS = os.path.join(ROOT, "ext", "models", "SoulX-Singer", "model.pt")
VOICES = {"zh": ("example/audio/zh_prompt.mp3", "example/audio/zh_prompt.json"),
          "en": ("example/audio/en_prompt.mp3", "example/audio/en_prompt.json")}
SEG_REST_S = 0.3      # a rest at least this long ends a segment (the examples are 5-10 s phrases)
SEG_MAX_S = 12.0
LEAD_S = 0.1          # silence the model gets before a segment's first note


def _phone_set():
    return set(json.load(open(os.path.join(SOULX, "soulxsinger", "utils", "phoneme", "phone_set.json"), encoding="utf-8")))


def mandarin_token(syl, phones):
    """A Chinese character or pinyin with tone ('xiang3') -> 'zh_xiang3' (pypinyin, tone 5 for the neutral tone); a tone the phone set lacks is
    replaced by the nearest one it has, and that is reported."""
    if syl.isascii():
        py = syl
    else:
        from pypinyin import lazy_pinyin, Style
        py = lazy_pinyin(syl, style=Style.TONE3, neutral_tone_with_five=True)[0]
    tok = "zh_" + py
    if tok in phones:
        return tok, None
    base = py.rstrip("012345")
    alt = [f"zh_{base}{t}" for t in "51234" if f"zh_{base}{t}" in phones]
    if alt:
        return alt[0], f"{syl}: {tok} not in the phone set, sung as {alt[0]}"
    raise ValueError(f"{syl}: no phoneme {tok} (or another tone of it) in SoulX-Singer's phone set")


def english_token(word, phones):
    """English words -> 'en_HH-AH0-L-OW1' via g2p_en. Not installed in .venv_sing: g2p_en downloads NLTK data at
    first use, which needs its own approval; Mandarin works without it."""
    from g2p_en import G2p
    g2p = english_token.g2p = getattr(english_token, "g2p", None) or G2p()
    ph = [p for p in g2p(word) if p.strip() and p not in "',.!?"]
    tok = "en_" + "-".join(ph)
    missing = [p for p in ph if "en_" + p not in phones]
    if missing:
        raise ValueError(f"{word}: phonemes {missing} not in SoulX-Singer's phone set")
    return tok, None


def segments(notes, language):
    """notes [[start, dur, midi, syllable]] -> SoulX-Singer metadata segments and a list of warnings."""
    phones = _phone_set()
    token = mandarin_token if language == "Mandarin" else english_token
    notes = sorted(notes, key=lambda n: n[0])
    groups, cur = [], []
    for n in notes:
        if cur and (n[0] - (cur[-1][0] + cur[-1][1]) >= SEG_REST_S - 1e-9 or n[0] + n[1] - cur[0][0] > SEG_MAX_S):
            groups.append(cur); cur = []
        cur.append(n)
    if cur:
        groups.append(cur)
    out, warn = [], []
    for g in groups:
        t0 = max(0.0, g[0][0] - LEAD_S)
        toks, durs, pitches, types, text = [], [], [], [], []
        t = t0
        prev_tok = None
        for start, dur, midi, syl in g:
            if start - t > 0.005:                                  # a short rest inside the phrase
                toks.append("<SP>"); durs.append(start - t); pitches.append(0); types.append(1); text.append("<SP>")
            if syl == "-":
                if prev_tok is None:
                    raise ValueError(f"note at {start:.2f} s: '-' continues a syllable, but none comes before it")
                tok, typ = prev_tok, 3
            else:
                tok, w = token(syl, phones)
                if w:
                    warn.append(w)
                typ = 2
            toks.append(tok); durs.append(dur); pitches.append(int(midi)); types.append(typ); text.append(syl)
            prev_tok = tok
            t = start + dur
        toks.append("<SP>"); durs.append(LEAD_S); pitches.append(0); types.append(1); text.append("<SP>")
        t1 = t + LEAD_S
        out.append({"index": f"seg_{int(t0 * 1000)}_{int(t1 * 1000)}", "language": language,
                    "time": [int(round(t0 * 1000)), int(round(t1 * 1000))],
                    "duration": " ".join(f"{d:.3f}" for d in durs), "text": " ".join(text),
                    "phoneme": " ".join(toks), "note_pitch": " ".join(str(p) for p in pitches),
                    "note_type": " ".join(str(x) for x in types)})
    return out, warn


def synth(meta, voice="zh", fp16=True):
    import torch
    sys.path.insert(0, SOULX)
    from soulxsinger.utils.file_utils import load_config
    from soulxsinger.models.soulxsinger import SoulXSinger
    from soulxsinger.utils.data_processor import DataProcessor
    cfg = load_config(os.path.join(SOULX, "soulxsinger", "config", "soulxsinger.yaml"))
    model = SoulXSinger(cfg).to("cuda")
    state = torch.load(WEIGHTS, weights_only=True, map_location="cpu")["state_dict"]
    model.load_state_dict(state, strict=True)
    if fp16:
        model.half(); model.mel.float()
    model.eval()
    dp = DataProcessor(hop_size=cfg.audio.hop_size, sample_rate=cfg.audio.sample_rate,
                       phoneset_path=os.path.join(SOULX, "soulxsinger", "utils", "phoneme", "phone_set.json"), device="cuda")
    wav, js = (os.path.join(SOULX, p) for p in VOICES[voice])
    prompt = dp.process(json.load(open(js, encoding="utf-8"))[0], wav)
    sr = cfg.audio.sample_rate
    total = int(meta[-1]["time"][1] / 1000 * sr) + sr
    out = np.zeros(total, np.float32)
    for seg in meta:
        a = int(seg["time"][0] / 1000 * sr)
        with torch.no_grad():
            y = model.infer({"prompt": prompt, "target": dp.process(seg, None)}, auto_shift=False, pitch_shift=0,
                            n_steps=cfg.infer.n_steps, cfg=cfg.infer.cfg, control="score", use_fp16=fp16)
        y = y.squeeze().float().cpu().numpy()
        n = min(len(y), total - a)
        out[a:a + n] += y[:n]
    return out, sr


def main():
    import soundfile as sf
    a = sys.argv[1:]
    voice = a[a.index("--voice") + 1] if "--voice" in a else "zh"
    spec = json.load(open(a[0], encoding="utf-8"))
    meta, warn = segments(spec["notes"], spec.get("language", "Mandarin"))
    for w in warn:
        print("note:", w, flush=True)
    y, sr = synth(meta, voice)
    tmp = a[1] + ".tmp.wav"
    sf.write(tmp, y, sr)
    os.replace(tmp, a[1])
    print(f"wrote {a[1]}: {len(meta)} segments, {len(y) / sr:.1f} s", flush=True)


if __name__ == "__main__":
    main()
