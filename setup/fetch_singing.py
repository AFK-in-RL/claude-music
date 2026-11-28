"""Fetch what singing needs into ext/ (not part of the repository), pinned and checksummed; re-run to resume.

  .venv_sing/Scripts/python -u setup/fetch_singing.py

  ext/soulx-singer                     SoulX-Singer code (Soul-AILab, Apache-2.0), git clone at a pinned commit
  ext/models/SoulX-Singer/model.pt     its weights (2.82 GB, Apache-2.0) at a pinned Hugging Face revision
  ext/nltk_data/corpora/cmudict        CMU Pronouncing Dictionary 0.6 (use unrestricted), for English lyrics
  ext/nltk_data/taggers/averaged_perceptron_tagger_eng   NLTK's part-of-speech tagger (MIT), for English lyrics

The SoulX-Singer preprocessing models and the voice-conversion checkpoint (model-svc.pt) are not needed: the
score is given as notes, so nothing is transcribed. Install .venv_sing first (setup/venv_sing.txt).
Each file goes to a temporary name, is verified, then renamed; a checksum mismatch stops with an error.
"""
import hashlib, os, subprocess, sys, time, urllib.request, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, "ext")
TIMEOUT_S = 60

SOULX_GIT = "https://github.com/Soul-AILab/SoulX-Singer"
SOULX_COMMIT = "81aeb3ae772c70093c3de74dc23c92d983801ae4"
WEIGHTS_REPO = "Soul-AILab/SoulX-Singer"
WEIGHTS_REVISION = "40493ad90286056c7a9095035164434a79daa8c9"
WEIGHTS_SHA256 = "447eaf41f91a6b6659d55e9ec3c9b809221724fb8592aebaec35a23751a5b500"
NLTK = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/"
NLTK_FILES = [("corpora/cmudict.zip", 896069, "d07cca47fd72ad32ea9d8ad1219f85301eeaf4568f8b6b73747506a71fb5afd6"),
              ("taggers/averaged_perceptron_tagger_eng.zip", 1539115,
               "6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b")]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*a, cwd=None):
    subprocess.run(["git", *a], cwd=cwd, check=True, timeout=1800)


def code():
    dest = os.path.join(EXT, "soulx-singer")
    if not os.path.isdir(os.path.join(dest, ".git")):
        git("clone", SOULX_GIT, dest)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=dest, capture_output=True, text=True, check=True).stdout.strip()
    if head != SOULX_COMMIT:
        git("fetch", "origin", cwd=dest)
        git("checkout", "--detach", SOULX_COMMIT, cwd=dest)
    print(f"  ext/soulx-singer at {SOULX_COMMIT[:8]}", flush=True)


def weights():
    dest = os.path.join(EXT, "models", "SoulX-Singer")
    p = os.path.join(dest, "model.pt")
    if os.path.exists(p) and sha256(p) == WEIGHTS_SHA256:
        print("  model.pt already present and verified", flush=True); return
    from huggingface_hub import hf_hub_download
    for attempt in range(1, 6):
        try:
            hf_hub_download(WEIGHTS_REPO, "model.pt", revision=WEIGHTS_REVISION, local_dir=dest)
            break
        except Exception as e:                       # network drop: retry, the download resumes
            print(f"  model.pt: {type(e).__name__}: {e}", flush=True)
            if attempt == 5:
                sys.exit("model.pt: giving up after 5 attempts")
            time.sleep(30 * attempt)
    d = sha256(p)
    if d != WEIGHTS_SHA256:
        sys.exit(f"model.pt: checksum mismatch\n  expected {WEIGHTS_SHA256}\n  got      {d}")
    print("  model.pt downloaded and verified", flush=True)


def nltk_data():
    for rel, size, digest in NLTK_FILES:
        z = os.path.join(EXT, "nltk_data", *rel.split("/"))
        if not (os.path.exists(z) and sha256(z) == digest):
            os.makedirs(os.path.dirname(z), exist_ok=True)
            req = urllib.request.Request(NLTK + rel, headers={"User-Agent": "musicears-setup"})
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r, open(z + ".part", "wb") as f:
                f.write(r.read())
            d = sha256(z + ".part")
            if d != digest:
                os.remove(z + ".part")
                sys.exit(f"{rel}: checksum mismatch\n  expected {digest}\n  got      {d}")
            os.replace(z + ".part", z)
        out = os.path.dirname(z)
        with zipfile.ZipFile(z) as zf:                  # names must stay inside the folder
            for n in zf.namelist():
                t = os.path.realpath(os.path.join(out, n))
                if not t.startswith(os.path.realpath(out) + os.sep):
                    sys.exit(f"{rel}: unsafe path in archive: {n}")
            zf.extractall(out)
        print(f"  ext/nltk_data/{rel[:-4]} ready", flush=True)


if __name__ == "__main__":
    code(); weights(); nltk_data()
    print("singing: all files present and verified", flush=True)
