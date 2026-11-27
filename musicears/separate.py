"""Source separation with Demucs (pinned Hugging Face snapshots in ext/hf), cached per output folder.

  separate(wav, out_dir, model="htdemucs_6s") -> {stem name: path}
  python -u -m musicears.separate <audio> <out dir> [htdemucs_6s|htdemucs_ft]

Models are loaded from the pinned local snapshot, not by name from the hub. Before loading, every class named in
a weights file's metadata is checked to belong to the demucs package (the loader imports classes by name from
that metadata). Licence note: Demucs code is MIT, but its weights' licence is unclear and likely non-commercial.
"""
import json, os, sys
import numpy as np, soundfile as sf
from musicears.paths import EXT

SNAPSHOTS = {"htdemucs_ft": ("adefossez/HTDemucs-ft", "d74ac89c3a1e874fc78f152555cf4d8533f06cd4"),
             "htdemucs_6s": ("adefossez/HTDemucs-6s", "3c5ee475be622df764938de97e4281a7b07ffa58")}
_cache = {}


def _classes(node, out):
    if isinstance(node, dict):
        if "_class" in node:
            out.append(node["_class"])
        for v in node.values():
            _classes(v, out)
    elif isinstance(node, list):
        for v in node:
            _classes(v, out)
    return out


def load(model="htdemucs_6s", device="cuda"):
    if model in _cache:
        return _cache[model]
    import yaml, torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from demucs.hf import load_safetensors_model
    from demucs.apply import BagOfModels
    repo, rev = SNAPSHOTS[model]
    snap = snapshot_download(repo, revision=rev, cache_dir=os.path.join(EXT, "hf"), local_files_only=True)
    bag = yaml.safe_load(open(os.path.join(snap, f"{model}.yaml")))
    models = []
    for sig in bag["models"]:
        path = os.path.join(snap, f"{sig}.safetensors")
        with safe_open(path, framework="pt") as f:
            meta = f.metadata()
        named = [meta["klass"]] + (_classes(json.loads(meta["structure"]), []) if "structure" in meta else [])
        bad = [c for c in named if not c.startswith("demucs.")]
        if bad:
            raise RuntimeError(f"{path}: metadata names classes outside demucs: {bad}")
        models.append(load_safetensors_model(path))
    m = BagOfModels(models, bag.get("weights"), bag.get("segment")).to(device).eval()
    _cache[model] = m
    return m


def separate(wav, out_dir, model="htdemucs_6s", device="cuda", keep=None):
    """Write <out_dir>/stems_<model>/<source>.wav (float, model sample rate); skip if already done.
    keep: write only these sources (e.g. ["vocals"] for batch evaluation, to save disk)."""
    d = os.path.join(out_dir, f"stems_{model}")
    done = os.path.join(d, ".complete")
    if os.path.exists(done):
        return {os.path.splitext(f)[0]: os.path.join(d, f) for f in os.listdir(d) if f.endswith(".wav")}
    import torch
    from demucs.apply import apply_model
    from demucs.audio import convert_audio
    bag = load(model, device)
    x, sr = sf.read(wav, dtype="float32", always_2d=True)
    w = torch.from_numpy(x.T.copy())
    w = convert_audio(w, sr, bag.samplerate, bag.audio_channels)
    ref = w.mean(0); mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        out = apply_model(bag, ((w - mean) / std)[None], shifts=1, split=True, overlap=0.25, device=device, progress=False)
    out = out * std + mean
    os.makedirs(d, exist_ok=True)
    paths = {}
    for name, y in zip(bag.sources, out[0]):
        if keep is not None and name not in keep:
            continue
        p = os.path.join(d, f"{name}.wav")
        sf.write(p, y.cpu().numpy().T, bag.samplerate, subtype="FLOAT")
        paths[name] = p
    open(done, "w").write(f"{model} {SNAPSHOTS[model][1]}\n")
    return paths


if __name__ == "__main__":
    a = sys.argv[1:]
    print(separate(os.path.abspath(a[0]), os.path.abspath(a[1]), a[2] if len(a) > 2 else "htdemucs_6s"))
