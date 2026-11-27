"""Download and unpack the sound libraries listed in setup/sounds_manifest.json into ext/sounds/<id>/.

  python -u setup_sounds.py [--only id,id] [--record]
  python -u setup_sounds.py --manifest setup/data_manifest.json --dest ext/data      (evaluation datasets)

A manifest may also list "hf_datasets" ({repo, revision, id}): fetched with huggingface_hub at that revision
(run with the models environment, which has huggingface_hub).

Downloads resume after interruption (HTTP Range where the server supports it), use a timeout on every read,
check the published size and checksum where there is one, and are renamed into place only when complete.
Archives are kept in ext/downloads/. Each library is unpacked into its own folder and marked complete, so
re-running skips finished work. --record writes the sha256 of every downloaded archive into the manifest
(maintainer use, first download), so later installs can verify them.
"""
import hashlib, json, os, shutil, subprocess, sys, tarfile, time, urllib.request, zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
MAN = os.path.join(ROOT, "setup", "sounds_manifest.json")
DL = os.path.join(ROOT, "ext", "downloads")
SOUNDS = os.path.join(ROOT, "ext", "sounds")
TIMEOUT_S = 60


def digest(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url, dest, size=None, tries=5, timeout=TIMEOUT_S):
    part = dest + ".part"
    for attempt in range(1, tries + 1):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        headers = {"User-Agent": "musicears-setup"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
                if have and r.status != 206:      # server ignored the range: start over
                    have = 0
                with open(part, "ab" if have else "wb") as f:
                    got, t0, last = have, time.time(), 0
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b); got += len(b)
                        if time.time() - last > 15:
                            tot = f"/{size / 1e6:.0f}" if size else ""
                            print(f"    {got / 1e6:.0f}{tot} MB", flush=True); last = time.time()
            if size and os.path.getsize(part) < size:     # server closed early: keep the bytes and resume
                raise ConnectionError(f"connection closed at {os.path.getsize(part)} of {size} bytes")
            if size and os.path.getsize(part) > size:
                raise IOError(f"size {os.path.getsize(part)} exceeds expected {size}")
            os.replace(part, dest)
            return
        except Exception as e:  # network errors: retry with resume; only an oversized file restarts from zero
            print(f"    attempt {attempt} failed: {e}", flush=True)
            if isinstance(e, IOError) and "exceeds expected" in str(e):
                os.remove(part)
            elif ("SSL" in str(e) or "timed out" in str(e)) and _curl(url, part, timeout):
                # some hosts break Python's TLS handshake on this network but work with the system curl
                if not size or os.path.getsize(part) == size:
                    os.replace(part, dest)
                    return
                print(f"    curl got {os.path.getsize(part)} bytes, expected {size}", flush=True)
            time.sleep(min(60, 5 * attempt))
    raise SystemExit(f"giving up on {url}")


def _curl(url, part, timeout):
    exe = shutil.which("curl")
    if not exe:
        return False
    print("    retrying with curl", flush=True)
    r = subprocess.run([exe, "-fL", "-sS", "--connect-timeout", str(timeout), "--max-time", "3600", "-C", "-",
                        "-A", "musicears-setup", "-o", part, url], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"    curl failed ({r.returncode}): {r.stderr.strip()[:200]}", flush=True)
    return r.returncode == 0


def safe_zip_extract(zpath, dest):
    with zipfile.ZipFile(zpath) as z:
        root = os.path.realpath(dest)
        for m in z.infolist():
            target = os.path.realpath(os.path.join(dest, m.filename))
            if not target.startswith(root + os.sep) and target != root:
                raise SystemExit(f"{zpath}: entry escapes the target folder: {m.filename}")
        z.extractall(dest)


def extract(path, fmt, dest):
    os.makedirs(dest, exist_ok=True)
    if fmt == "zip":
        safe_zip_extract(path, dest)
    elif fmt == "tar.gz":
        with tarfile.open(path) as t:
            t.extractall(dest, filter="data")
    elif fmt in ("7z", "rar"):
        r = subprocess.run(["tar", "-xf", path, "-C", dest], capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"tar could not unpack {path}: {r.stderr[-500:]} (install 7-Zip and unpack it by hand)")
    elif fmt == "none":
        shutil.copy2(path, dest)
    else:
        raise SystemExit(f"unknown format {fmt}")


def main():
    global MAN, SOUNDS
    args = sys.argv[1:]
    only = set(args[args.index("--only") + 1].split(",")) if "--only" in args else None
    record = "--record" in args
    if "--manifest" in args:
        MAN = os.path.abspath(args[args.index("--manifest") + 1])
    if "--dest" in args:
        SOUNDS = os.path.abspath(args[args.index("--dest") + 1])
    man = json.load(open(MAN, encoding="utf-8"))
    for h in man.get("hf_datasets", []):
        if only is None or h["id"] in only:
            from huggingface_hub import snapshot_download
            p = snapshot_download(h["repo"], repo_type="dataset", revision=h["revision"],
                                  local_dir=os.path.join(SOUNDS, h["id"]))
            print(f"  {h['id']}: {h['repo']}@{h['revision'][:8]} in {p}", flush=True)
    os.makedirs(DL, exist_ok=True)
    items = [it for it in man["items"] if (only is None or it["id"] in only)
             and (it.get("platform") != "windows" or os.name == "nt")]
    total = sum(it.get("size", 0) for it in items)
    print(f"{len(items)} files, {total / 1e9:.2f} GB with known sizes (plus any without a published size)")
    failed = []
    for it in items:
        name = it.get("name") or it["url"].rsplit("/", 1)[-1]
        path = os.path.join(DL, name)
        dest = os.path.join(SOUNDS, it["id"])
        mark = os.path.join(dest, f".complete_{name}")
        if os.path.exists(mark):
            print(f"  {it['id']}: {name} already unpacked"); continue
        try:
            if not os.path.exists(path):
                print(f"  {it['id']}: downloading {name} ({it.get('size', 0) / 1e6:.0f} MB)", flush=True)
                fetch(it["url"], path, it.get("size"), timeout=it.get("timeout", TIMEOUT_S))
            for algo in ("sha256", "md5"):
                if algo in it and digest(path, algo) != it[algo]:
                    raise SystemExit(f"{name}: {algo} mismatch: delete {path} and retry")
            if record and "sha256" not in it:
                it["sha256"] = digest(path, "sha256"); it["sha256_source"] = "tofu"
            print(f"  {it['id']}: unpacking {name}", flush=True)
            extract(path, it["format"], dest)
            open(mark, "w").write(digest(path, "sha256") + "\n")
        except SystemExit as e:           # one failed library must not stop the others
            print(f"  {it['id']}: FAILED: {e}", flush=True)
            failed.append((it["id"], name, str(e)))
    if record:
        json.dump(man, open(MAN, "w", encoding="utf-8"), indent=1)
    for m in man.get("manual", []):
        print(f"manual download (optional): {m['id']}: {m['page']} ({m['why']})")
    if failed:
        print("FAILED (re-run later to resume):")
        for f in failed:
            print("  ", *f)
        sys.exit(1)
    print("done")


if __name__ == "__main__":
    main()
