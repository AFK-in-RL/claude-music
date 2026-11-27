"""AudioSet instrument tagging with AST (MIT/ast-finetuned-audioset-10-10-0.4593), on sliding windows.

  tags(wav, win_s, hop_s) -> (centres_s, labels, probs[n_windows, n_labels])   (instrument + singing labels only)
"""
import os
import numpy as np, soundfile as sf, torch, torchaudio

from musicears.paths import EXT

MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
CACHE = os.path.join(EXT, "hf")
VOCAL = ["Singing", "Male singing", "Female singing", "Child singing", "Choir", "Humming", "Whistling", "Rapping", "Yodeling", "Chant"]
_model = None


def _load():
    global _model
    if _model is None:
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        from transformers import ASTForAudioClassification, ASTFeatureExtractor
        fe = ASTFeatureExtractor.from_pretrained(MODEL, cache_dir=CACHE, local_files_only=True)
        m = ASTForAudioClassification.from_pretrained(MODEL, cache_dir=CACHE, use_safetensors=True, local_files_only=True)
        m = m.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        names = [m.config.id2label[i] for i in range(len(m.config.id2label))]
        a, b = names.index("Musical instrument"), names.index("Scratching (performance technique)")
        keep = list(range(a + 1, b)) + [names.index(v) for v in VOCAL if v in names]
        _model = (fe, m, names, keep)
    return _model


def embed(clips16k, batch=32):
    """AST pooled embeddings (n x 768) and all AudioSet logits (n x 527) for 16 kHz mono clips; the feature
    extractor pads or cuts each clip to 10.24 s. Returns (embeddings, logits, label names)."""
    fe, m, names, keep = _load()
    E, G = [], []
    for i in range(0, len(clips16k), batch):
        feats = fe(list(clips16k[i:i + batch]), sampling_rate=16000, return_tensors="pt")["input_values"].to(m.device)
        with torch.no_grad():
            pooled = m.audio_spectrogram_transformer(feats).pooler_output   # what the AudioSet classifier reads
            G.append(m.classifier(pooled).float().cpu().numpy())
            E.append(pooled.float().cpu().numpy())
    return np.concatenate(E), np.concatenate(G), names


def tags(wav, win_s=3.0, hop_s=1.0, batch=16):
    fe, m, names, keep = _load()
    x, sr = sf.read(wav, dtype="float32", always_2d=True)
    y = torchaudio.functional.resample(torch.from_numpy(x.mean(axis=1)), sr, 16000).numpy()
    w, h = int(win_s * 16000), int(hop_s * 16000)
    starts = list(range(0, max(len(y) - w, 0) + 1, h))
    out = []
    for i in range(0, len(starts), batch):
        clips = [y[s:s + w] for s in starts[i:i + batch]]
        feats = fe(clips, sampling_rate=16000, return_tensors="pt")["input_values"].to(m.device)
        with torch.no_grad():
            out.append(torch.sigmoid(m(feats).logits)[:, keep].float().cpu().numpy())
    probs = np.concatenate(out)
    centres = np.array([(s + w / 2) / 16000 for s in starts])
    return centres, [names[k] for k in keep], probs
