"""Download the models approved on 2026-11-28 (resumable; re-run to continue):
  Soul-AILab/SoulX-Singer             singing voice synthesis weights (model.pt 2.82 GB; model-svc.pt skipped)
  Soul-AILab/SoulX-Singer-Preprocess  its preprocessing models (6.92 GB)
  OpenMOSS-Team/MOSS-Music-8B-Instruct  music understanding model (18.1 GB)
into ext/models/<repo name>/ (ext/ is not part of the repository). The SoulX-Singer code comes from GitHub
separately (git clone into ext/soulx-singer).
Run:  python -u setup/fetch_round3.py
"""
import os, sys, time
from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, "ext", "models")
JOBS = [("Soul-AILab/SoulX-Singer", ["model-svc.pt"]),
        ("Soul-AILab/SoulX-Singer-Preprocess", []),
        ("OpenMOSS-Team/MOSS-Music-8B-Instruct", [])]

for repo, skip in JOBS:
    local = os.path.join(DEST, repo.split("/")[1])
    for attempt in range(1, 6):
        try:
            t = time.time()
            print(f"{repo}: downloading to {local} (attempt {attempt})", flush=True)
            snapshot_download(repo_id=repo, local_dir=local, ignore_patterns=skip or None, max_workers=4)
            print(f"{repo}: done in {time.time() - t:.0f} s", flush=True)
            break
        except Exception as e:                      # network drop: retry, the download resumes
            print(f"{repo}: {type(e).__name__}: {e}", flush=True)
            if attempt == 5:
                sys.exit(f"{repo}: giving up after 5 attempts")
            time.sleep(30 * attempt)
print("all downloads finished", flush=True)
