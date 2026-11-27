"""Maintainer tool: write setup/models_manifest.json from the files currently in ext/ (url, size, sha256).
Run after a deliberate model update; setup_models.py downloads exactly what this manifest lists."""
import hashlib, json, os
from musicears.paths import ROOT, EXT

YM_SPACE = "https://huggingface.co/spaces/mimbres/YourMT3/resolve/5e66c1ea173a8186e0d20432b841d3180cc015b5/"
YM_MODEL = "https://huggingface.co/mimbres/YourMT3/resolve/e45ebd70398682d54b7bb1901a5216e18f3b1824/"
CKPT = "logs/2024/mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops/checkpoints/last.ckpt"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


entries = []
ym = os.path.join(EXT, "yourmt3")
for dp, _, fs in os.walk(os.path.join(ym, "amt", "src")):
    for f in sorted(fs):
        if f.endswith(".py"):
            rel = os.path.relpath(os.path.join(dp, f), ym).replace("\\", "/")
            entries.append({"dest": f"yourmt3/{rel}", "url": YM_SPACE + rel})
entries.append({"dest": "yourmt3/model_helper.py", "url": YM_SPACE + "model_helper.py"})
entries.append({"dest": "yourmt3/amt/" + CKPT.replace("logs/", "logs/", 1), "url": YM_MODEL + CKPT})
entries.append({"dest": "beat_this/final0.ckpt", "url": "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt"})
for e in entries:
    p = os.path.join(EXT, e["dest"])
    e["size"] = os.path.getsize(p); e["sha256"] = sha(p)
manifest = {
    "note": "Third-party files fetched by setup_models.py into ext/. Licences: YourMT3+ code and checkpoint (Apache-2.0 "
            "on Hugging Face; the authors' GitHub repo text says GPL-3.0), Beat This! (MIT). Not redistributed here.",
    "hf_models": [{"repo": "MIT/ast-finetuned-audioset-10-10-0.4593", "revision": "f826b80d28226b62986cc218e5cec390b1096902",
                   "licence": "BSD-3-Clause"}],
    "files": entries,
}
os.makedirs(os.path.join(ROOT, "setup"), exist_ok=True)
with open(os.path.join(ROOT, "setup", "models_manifest.json"), "w") as f:
    json.dump(manifest, f, indent=1)
print(f"{len(entries)} files, {sum(e['size'] for e in entries) / 1e6:.1f} MB")
