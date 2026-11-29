"""Fetch the VOICEVOX ENGINE for Japanese singing into ext/voicevox/ (not part of the repository), pinned and
checksummed; re-run to resume.

  .venv/Scripts/python -u setup/fetch_voicevox.py

  ext/voicevox/engine/windows-nvidia/run.exe   VOICEVOX ENGINE 0.26.2, Windows build (3.0 GB download, 4.5 GB
                                               unpacked). Engine LGPL-3.0 (dual-licensed); each voice is under
                                               its character's terms (credit such as "VOICEVOX:<character>").
musicears runs it on the CPU only (--no-use_gpu), so the NVIDIA build needs no GPU. Unpacking the multi-part
7z archive needs 7-Zip (7z.exe on PATH or in Program Files). Each part goes to a temporary name, is verified,
then renamed; a checksum mismatch stops with an error.
"""
import hashlib, os, shutil, subprocess, sys, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, "ext", "voicevox")
VERSION = "0.26.2"
BASE = f"https://github.com/VOICEVOX/voicevox_engine/releases/download/{VERSION}/"
PARTS = [(f"voicevox_engine-windows-nvidia-{VERSION}.7z.001",
          "bd13511611e480bc8299b0b905251ae18fd2ef5b856082933c23dd5e94d9e4c3"),
         (f"voicevox_engine-windows-nvidia-{VERSION}.7z.002",
          "729dacb4afbd326844193713260933e66e7991a3a7ccc16dc60a6b69f5b8b9b5")]
RUN = os.path.join(DEST, "engine", "windows-nvidia", "run.exe")
TIMEOUT_S = 60


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(name, digest):
    dest = os.path.join(DEST, "dl", name)
    if os.path.exists(dest) and sha256(dest) == digest:
        print(f"  {name} already present and verified", flush=True); return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    req = urllib.request.Request(BASE + name, headers={"User-Agent": "musicears-setup", "Range": f"bytes={have}-"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r, open(tmp, "ab" if r.status == 206 else "wb") as f:
        while True:
            b = r.read(1 << 22)
            if not b:
                break
            f.write(b)
    d = sha256(tmp)
    if d != digest:
        os.remove(tmp)
        sys.exit(f"{name}: checksum mismatch\n  expected {digest}\n  got      {d}")
    os.replace(tmp, dest)
    print(f"  {name} downloaded and verified", flush=True)
    return dest


def seven_zip():
    for c in (shutil.which("7z"), shutil.which("7za"), r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe"):
        if c and os.path.exists(c):
            return c
    sys.exit("7-Zip not found: install it (https://www.7-zip.org) to unpack the engine")


if __name__ == "__main__":
    first = [fetch(n, d) for n, d in PARTS][0]
    if not os.path.exists(RUN):
        tmp = os.path.join(DEST, "engine.tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run([seven_zip(), "x", "-y", f"-o{tmp}", first], check=True, timeout=3600, stdout=subprocess.DEVNULL)
        if not os.path.exists(os.path.join(tmp, "windows-nvidia", "run.exe")):
            sys.exit(f"unpacked, but no windows-nvidia/run.exe in {tmp}")
        os.replace(tmp, os.path.join(DEST, "engine"))
    print(f"VOICEVOX ENGINE {VERSION} ready: {RUN}", flush=True)
