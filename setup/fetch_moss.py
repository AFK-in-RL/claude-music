"""Only to reproduce eval/eval_moss_*.py (MOSS-Music-8B-Instruct was measured and is not used by musicears):

  .venv_moss/Scripts/python -u setup/fetch_moss.py      (environment: setup/venv_moss.txt)

  ext/moss-music                          MOSS-Music code (OpenMOSS, Apache-2.0), commit ad107c7 (the one evaluated)
  ext/models/MOSS-Music-8B-Instruct       its weights, 18.1 GB. The weights' revision used in the evaluation was
                                          not recorded; this fetches the current one, so numbers may differ.
Resumable: re-run after a network drop.
"""
import os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, "ext")
CODE_GIT, CODE_COMMIT = "https://github.com/OpenMOSS/MOSS-Music", "ad107c7"
REPO = "OpenMOSS-Team/MOSS-Music-8B-Instruct"

if __name__ == "__main__":
    dest = os.path.join(EXT, "moss-music")
    if not os.path.isdir(os.path.join(dest, ".git")):
        subprocess.run(["git", "clone", CODE_GIT, dest], check=True, timeout=1800)
    subprocess.run(["git", "checkout", "--detach", CODE_COMMIT], cwd=dest, check=True, timeout=600)
    from huggingface_hub import snapshot_download
    for attempt in range(1, 6):
        try:
            snapshot_download(repo_id=REPO, local_dir=os.path.join(EXT, "models", REPO.split("/")[1]), max_workers=4)
            break
        except Exception as e:                       # network drop: retry, the download resumes
            print(f"{REPO}: {type(e).__name__}: {e}", flush=True)
            if attempt == 5:
                sys.exit(f"{REPO}: giving up after 5 attempts")
            time.sleep(30 * attempt)
    print("MOSS-Music code and weights present", flush=True)
