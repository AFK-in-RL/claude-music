"""Open-vocabulary instrument tags with CLAP (laion/larger_clap_music, Apache-2.0, pinned snapshot in ext/hf).

  rank(y, sr, labels=None, win_s=10, hop_s=5) -> (window centres, labels, probabilities [windows x labels])
Probabilities are a softmax over the given label set (so they say "which of these", not "present or not").
"""
import os
import numpy as np
from musicears.paths import EXT

REPO = ("laion/larger_clap_music", "a0b4534a14f58e20944452dff00a22a06ce629d1")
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
        model = ClapModel.from_pretrained(REPO[0], **kw)
        # sanity check: this snapshot was found to hold untrained weights (every LayerNorm weight exactly 1.0,
        # logit scale ~1.03, "a dog barking" vs "a piano waltz" text embeddings 0.999 similar); refuse such weights
        ln = [p for n, p in model.named_parameters() if n.endswith("LayerNorm.weight") or n.endswith("norm.weight")]
        if ln and all(bool(torch.all(p == 1)) for p in ln[:8]):
            raise RuntimeError(f"{REPO[0]}@{REPO[1][:8]} holds untrained weights (LayerNorm weights all 1.0); not used")
        _m = (ClapProcessor.from_pretrained(REPO[0], **kw), model.to(device).eval())
    return _m


def rank(y, sr, labels=None, win_s=10.0, hop_s=5.0, device="cuda", template="the sound of {}"):
    import torch
    from musicears.vocals import _resample
    labels = labels or INSTRUMENTS
    proc, model = _load(device)
    y48 = _resample(y, sr, 48000)
    w, h = int(win_s * 48000), int(hop_s * 48000)
    starts = list(range(0, max(1, len(y48) - w + 1), h)) or [0]
    with torch.no_grad():
        t = proc(text=[template.format(l) for l in labels], return_tensors="pt", padding=True).to(device)
        te = model.get_text_features(**t)
        te = te / te.norm(dim=-1, keepdim=True)
        out = []
        for i in range(0, len(starts), 8):
            clips = [y48[s:s + w] for s in starts[i:i + 8]]
            a = proc(audios=clips, sampling_rate=48000, return_tensors="pt").to(device)
            ae = model.get_audio_features(**a)
            ae = ae / ae.norm(dim=-1, keepdim=True)
            logits = model.logit_scale_a.exp() * ae @ te.T
            out.append(torch.softmax(logits, dim=-1).float().cpu().numpy())
    return np.array([(s + w / 2) / 48000 for s in starts]), labels, np.concatenate(out)
