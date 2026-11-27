"""Download the listening models into ext/, pinned and checksummed (setup/models_manifest.json).

  .venv_models/Scripts/python -u setup_models.py

Files already present with the right SHA256 are skipped. Each download goes to a temporary file, is verified,
then atomically renamed; a checksum mismatch stops with an error. About 645 MB plus the AST model (~350 MB,
fetched through transformers at a pinned revision).
"""
import hashlib, json, os, sys, urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
EXT = os.path.join(ROOT, "ext")
TIMEOUT_S = 60


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url, dest, size, digest):
    tmp = dest + ".part"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "musicears-setup"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r, open(tmp, "wb") as f:
        got = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b); got += len(b)
            if size > 50e6:
                print(f"\r    {got / 1e6:7.1f} / {size / 1e6:.1f} MB", end="", flush=True)
    if size > 50e6:
        print()
    d = sha256(tmp)
    if d != digest:
        os.remove(tmp)
        raise SystemExit(f"checksum mismatch for {url}\n  expected {digest}\n  got      {d}")
    os.replace(tmp, dest)


def main():
    m = json.load(open(os.path.join(ROOT, "setup", "models_manifest.json")))
    todo = [e for e in m["files"] if not (os.path.exists(os.path.join(EXT, e["dest"])) and
                                          sha256(os.path.join(EXT, e["dest"])) == e["sha256"])]
    print(f"{len(m['files']) - len(todo)} of {len(m['files'])} files already present and verified; "
          f"downloading {len(todo)} ({sum(e['size'] for e in todo) / 1e6:.1f} MB)")
    for e in todo:
        print(f"  {e['dest']}")
        fetch(e["url"], os.path.join(EXT, e["dest"]), e["size"], e["sha256"])
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from transformers import ASTForAudioClassification, ASTFeatureExtractor
    for h in m["hf_models"]:
        ASTFeatureExtractor.from_pretrained(h["repo"], revision=h["revision"], cache_dir=os.path.join(EXT, "hf"))
        ASTForAudioClassification.from_pretrained(h["repo"], revision=h["revision"], cache_dir=os.path.join(EXT, "hf"),
                                                  use_safetensors=True)
        print(f"  {h['repo']}@{h['revision'][:8]} ready")
    from huggingface_hub import snapshot_download
    for h in m.get("hf_snapshots", []):     # separation, lyrics and audio-text models, pinned to a commit
        # allow_patterns: fetch only the listed files (e.g. safetensors weights, not a duplicate pickle copy)
        p = snapshot_download(h["repo"], revision=h["revision"], cache_dir=os.path.join(EXT, "hf"),
                              allow_patterns=h.get("allow_patterns"))
        print(f"  {h['repo']}@{h['revision'][:8]} ready in {p}", flush=True)
    print("all listening models present and verified")


if __name__ == "__main__":
    sys.exit(main())
