"""Open-vocabulary instrument tags with CLAP (laion/clap-htsat-fused, Apache-2.0, pinned snapshot in ext/hf,
safetensors weights only). It replaces laion/larger_clap_music@a0b4534a, whose published weight file holds
untrained weights (all 67 normalisation weights exactly 1.0, logit scale 0.03); the check in _load stays.

  rank(y, sr, labels=None, win_s=10, hop_s=5) -> (window centres, labels, probabilities [windows x labels])
Probabilities are a softmax over the given label set (so they say "which of these", not "present or not").
Measured (eval/eval_clap_openmic.py, eval/eval_clap_japanese.py): OpenMIC mean AP 0.72 (AST labels 0.83), so a
hint for instruments AudioSet lacks (shamisen, taiko), not a replacement; koto is not recognised.
"""
import os
import numpy as np
from musicears.paths import EXT

REPO = ("laion/clap-htsat-fused", "365dea6ef167def6676140ed93bbc43f84dabb28")
INSTRUMENTS = ["piano", "electric piano", "organ", "accordion", "harmonica", "acoustic guitar", "electric guitar",
               "distorted electric guitar", "banjo", "harp", "violin", "viola", "cello", "double bass",
               "string section", "electric bass guitar", "synthesizer bass", "trumpet", "trombone", "french horn",
               "tuba", "brass section", "saxophone", "clarinet", "oboe", "bassoon", "flute", "piccolo",
               "recorder", "marimba", "xylophone", "vibraphone", "glockenspiel", "celesta", "timpani",
               "drum kit", "brushed jazz drums", "electronic drum machine", "hand percussion", "synthesizer lead",
               "synthesizer pad", "choir", "male singing voice", "female singing voice",
               "shamisen", "koto", "shakuhachi", "shinobue bamboo flute", "taiko drums", "erhu", "sitar"]
_m = None


def _load(device):
    global _m
    if _m is None:
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        import torch
        from transformers import ClapModel, ClapProcessor
        kw = dict(revision=REPO[1], cache_dir=os.path.join(EXT, "hf"), local_files_only=True)
        model = ClapModel.from_pretrained(REPO[0], use_safetensors=True, **kw)
        # sanity check: a previously pinned CLAP snapshot held untrained weights (every LayerNorm weight exactly
        # 1.0, "a dog barking" vs "a piano waltz" text embeddings 0.999 similar); refuse such weights
        ln = [p for n, p in model.named_parameters() if n.endswith("LayerNorm.weight") or n.endswith("norm.weight")]
        if ln and all(bool(torch.all(p == 1)) for p in ln[:8]):
            raise RuntimeError(f"{REPO[0]}@{REPO[1][:8]} holds untrained weights (LayerNorm weights all 1.0); not used")
        _m = (ClapProcessor.from_pretrained(REPO[0], **kw), model.to(device).eval())
    return _m


TEMPLATE = "the sound of {}"


def embed_text(labels, template=TEMPLATE, device="cuda"):
    """Unit-length text embeddings of template.format(label) for each label."""
    import torch
    proc, model = _load(device)
    with torch.no_grad():
        t = proc(text=[template.format(l) for l in labels], return_tensors="pt", padding=True).to(device)
        te = model.get_text_features(**t)
        return (te / te.norm(dim=-1, keepdim=True)).float().cpu().numpy()


def embed_audio(clips48k, device="cuda", batch=8):
    """Unit-length audio embeddings of 48 kHz mono clips (the model reads 10 s; longer clips are fused)."""
    import torch
    proc, model = _load(device)
    out = []
    with torch.no_grad():
        for i in range(0, len(clips48k), batch):
            a = proc(audios=list(clips48k[i:i + batch]), sampling_rate=48000, return_tensors="pt").to(device)
            ae = model.get_audio_features(**a)
            out.append((ae / ae.norm(dim=-1, keepdim=True)).float().cpu().numpy())
    return np.concatenate(out)


def logit_scale(device="cuda"):
    return float(_load(device)[1].logit_scale_a.exp())


def rank(y, sr, labels=None, win_s=10.0, hop_s=5.0, device="cuda", template=TEMPLATE):
    from musicears.vocals import _resample
    labels = labels or INSTRUMENTS
    y48 = _resample(y, sr, 48000)
    w, h = int(win_s * 48000), int(hop_s * 48000)
    starts = list(range(0, max(1, len(y48) - w + 1), h)) or [0]
    te = embed_text(labels, template, device)
    ae = embed_audio([y48[s:s + w] for s in starts], device)
    logits = logit_scale(device) * ae @ te.T
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    return np.array([(s + w / 2) / 48000 for s in starts]), labels, p / p.sum(axis=1, keepdims=True)
