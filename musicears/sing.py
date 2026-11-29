"""Singing voice synthesis with SoulX-Singer (Soul-AILab, Apache-2.0: code in ext/soulx-singer, weights in
ext/models/SoulX-Singer). Runs in .venv_sing (setup/venv_sing.txt); compose.render calls it for "singer" parts.

  python -u -m musicears.sing <notes.json> <out.wav> [--voice zh|en]

notes.json: {"language": "Mandarin" | "English", "notes": [[start_s, dur_s, midi, syllable], ...],
             "takes": [take of phrase 0, of phrase 1, ...] (optional, default 0: see segment_seed)}
  syllable: a Chinese character or pinyin with tone ("ni3", neutral tone 5) for Mandarin, an English word for
  English, "-" to hold the previous syllable on to this note's pitch (a melisma). Notes are sung as written
  (score control: the model is given pitches and durations, not a pitch curve); rests come from the gaps.
voice: the timbre prompt, one of the example recordings shipped with SoulX-Singer (zh: Mandarin, median G4;
  en: English, median F4). The model sings in the prompt's voice.
Output: 24 kHz mono.

The model is a state dict loaded with torch.load(weights_only=True): SoulX-Singer's own inference script uses
weights_only=False, which would run any code pickled into the file.
"""
import hashlib, json, os, sys
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")   # nothing here may download: fail instead (the SVC-only Whisper encoder would)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOULX = os.path.join(ROOT, "ext", "soulx-singer")
WEIGHTS = os.path.join(ROOT, "ext", "models", "SoulX-Singer", "model.pt")
VOICES = {"zh": ("example/audio/zh_prompt.mp3", "example/audio/zh_prompt.json"),
          "en": ("example/audio/en_prompt.mp3", "example/audio/en_prompt.json")}
SEG_REST_S = 0.3      # a rest at least this long ends a segment (the examples are 5-10 s phrases)
SEG_MAX_S = 12.0
LEAD_S = 0.4          # silence the model gets before a segment's first note (and after its last). Measured on
                      # 6 lines x 3 takes (dev/probe_lead_in.py: Whisper per phrase, pYIN onsets):
                      #   0.1 s: first word heard right 6/18 ('Call me' came out 'Oh me'), WER 25%
                      #   0.25 s: 15/18, WER 16%, but the first syllable spreads into the lead-in (it is only
                      #     10 dB below the phrase peak, 68% of its frames pitched): an early entry
                      #   0.4 s: 15/18, WER 15%, lead-in 25 dB down, first note on time (median -8 ms)
                      # The model always makes some sound from the segment start; the release after the last
                      # note is about 30 dB down at every length.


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


NLTK_DATA = os.path.join(ROOT, "ext", "nltk_data")   # cmudict + averaged_perceptron_tagger_eng (setup/venv_sing.txt)


def _g2p():
    """g2p_en's G2p, reading NLTK data from ext/nltk_data only. At import g2p_en looks for the old pickled tagger
    'averaged_perceptron_tagger' and calls nltk.download when it is missing; nltk 3.9+ tags with the JSON
    'averaged_perceptron_tagger_eng' instead, so that download is both unneeded and unapproved: it is blocked,
    and a missing file fails loudly at first use instead."""
    g = getattr(_g2p, "cached", None)
    if g is None:
        import nltk
        if NLTK_DATA not in nltk.data.path:
            nltk.data.path.insert(0, NLTK_DATA)
        for res in ("corpora/cmudict", "taggers/averaged_perceptron_tagger_eng"):
            nltk.data.find(res)                       # LookupError names the missing resource
        real, nltk.download = nltk.download, lambda *a, **k: False
        try:
            from g2p_en import G2p
        finally:
            nltk.download = real
        g = _g2p.cached = G2p()
    return g


def english_token(word, phones):
    """An English word -> 'en_HH-AH0-L-OW1' (g2p_en: CMUdict, a neural guess for words it lacks). Each word is
    looked up alone, so for a word CMUdict lists with several pronunciations the first is taken ('reading' comes
    out as the town, R-EH1-D-IH0-NG). That is reported when another pronunciation stresses a different vowel
    (read, live, wind; not the reduced forms of 'the' or 'every'); 'word/R-IY1-D-IH0-NG' gives the phonemes."""
    warn = None
    if "/" in word:
        word, spec = word.split("/", 1)
        ph = spec.split("-")
    else:
        g2p = _g2p()
        ph = [p for p in g2p(word) if p.strip() and p not in "',.!?"]
        stressed = lambda pr: tuple(p[:-1] for p in pr if p.endswith("1"))
        ours = stressed(ph)
        alt = sorted({"-".join(x) for x in g2p.cmu.get(word.lower(), []) if stressed(x) and stressed(x) != ours})
        if ours and alt:
            warn = (f"{word}: sung as {'-'.join(ph)}; CMUdict also has {', '.join(alt)} "
                    f"(write {word}/PHONEMES to choose)")
    missing = [p for p in ph if "en_" + p not in phones]
    if missing:
        raise ValueError(f"{word}: phonemes {missing} not in SoulX-Singer's phone set")
    return "en_" + "-".join(ph), warn


def groups(notes):
    """Phrases of notes [[start, dur, midi, syllable]]: a rest of SEG_REST_S or more ends one. A phrase that
    would last longer than SEG_MAX_S is split before the note after its longest rest (the latest, if several
    are equal), never before a '-' (it continues a word); fast lines with only short breaths used to be cut
    before whatever note crossed the limit."""
    out, cur = [], []
    for n in sorted(notes, key=lambda n: n[0]):
        if cur and n[0] - (cur[-1][0] + cur[-1][1]) >= SEG_REST_S - 1e-9:
            out.append(cur); cur = []
        cur.append(n)
        while cur[-1][0] + cur[-1][1] - cur[0][0] > SEG_MAX_S:
            cands = [j for j in range(1, len(cur)) if cur[j][3] != "-"]
            if not cands:
                raise ValueError(f"note at {cur[0][0]:.2f} s: one word held for over {SEG_MAX_S:g} s")
            j = max(cands, key=lambda j: (cur[j][0] - (cur[j - 1][0] + cur[j - 1][1]), j))
            out.append(cur[:j]); cur = cur[j:]
    if cur:
        out.append(cur)
    return out


def segments(notes, language):
    """notes [[start, dur, midi, syllable]] -> SoulX-Singer metadata segments and a list of warnings."""
    phones = _phone_set()
    token = mandarin_token if language == "Mandarin" else english_token
    out, warn = [], []
    for g in groups(notes):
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


def segment_seed(seg, take=0):
    """The noise seed of one segment: from what it sings (phonemes, pitches, durations), not where, so a
    phrase sounds the same wherever it is placed and whatever else changes in the piece; take > 0 gives
    other renditions of it (the synthesis is random: the same phrase sung twice comes out differently)."""
    key = json.dumps([seg["language"], seg["phoneme"], seg["note_pitch"], seg["duration"], seg["note_type"], int(take)])
    return int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16)


def synth(meta, voice="zh", fp16=True, takes=None):
    """takes: one take number per segment (default all 0), see segment_seed."""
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
    takes = list(takes or []) + [0] * (len(meta) - len(takes or []))
    for seg, take in zip(meta, takes):
        a = int(seg["time"][0] / 1000 * sr)
        torch.manual_seed(segment_seed(seg, take))
        with torch.no_grad():
            y = model.infer({"prompt": prompt, "target": dp.process(seg, None)}, auto_shift=False, pitch_shift=0,
                            n_steps=cfg.infer.n_steps, cfg=cfg.infer.cfg, control="score", use_fp16=fp16)
        y = y.squeeze().float().cpu().numpy()
        n = min(len(y), total - a)
        out[a:a + n] += y[:n]
    return out, sr


def audition(notes, language, voice, phrases, takes, gap_s=1.0):
    """Sing the given phrases (segment numbers) once per take, one after another, with gap_s between them:
    -> (audio, sr, [[phrase, take, start_s, end_s], ...]). A segment's seed does not depend on its time, so a
    take sounds here as it will in the piece."""
    meta, _ = segments(notes, language)
    seq, spans, t = [], [], 0.0
    for k in phrases:
        seg = meta[k]
        dur = (seg["time"][1] - seg["time"][0]) / 1000
        for take in takes:
            seq.append((dict(seg, time=[int(round(t * 1000)), int(round((t + dur) * 1000))]), take))
            spans.append([k, take, t, t + dur])
            t += dur + gap_s
    y, sr = synth([c for c, _ in seq], voice, takes=[tk for _, tk in seq])
    return y, sr, spans


def main():
    import soundfile as sf
    a = sys.argv[1:]
    voice = a[a.index("--voice") + 1] if "--voice" in a else "zh"
    spec = json.load(open(a[0], encoding="utf-8"))
    meta, warn = segments(spec["notes"], spec.get("language", "Mandarin"))
    for w in warn:
        print("note:", w, flush=True)
    takes = spec.get("takes") or []
    if len(takes) > len(meta):
        raise ValueError(f"{len(takes)} takes given for {len(meta)} phrases")
    y, sr = synth(meta, voice, takes=takes)
    tmp = a[1] + ".tmp.wav"
    sf.write(tmp, y, sr)
    os.replace(tmp, a[1])
    print(f"wrote {a[1]}: {len(meta)} segments, {len(y) / sr:.1f} s", flush=True)


if __name__ == "__main__":
    main()
