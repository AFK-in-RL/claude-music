"""Test setup_models.fetch without touching ext/: a real download must verify, a wrong digest must stop with an error."""
import json, os, sys
from musicears.paths import ROOT

sys.path.insert(0, ROOT)
import setup_models as sm

m = json.load(open(os.path.join(ROOT, "setup", "models_manifest.json")))
out = os.path.join(ROOT, "local", "fetch_test"); os.makedirs(out, exist_ok=True)
small = next(e for e in m["files"] if e["dest"].endswith("model_helper.py"))
big = next(e for e in m["files"] if e["dest"] == "beat_this/final0.ckpt")
sm.fetch(small["url"], os.path.join(out, "model_helper.py"), small["size"], small["sha256"])
print("small file downloaded and verified")
sm.fetch(big["url"], os.path.join(out, "final0.ckpt"), big["size"], big["sha256"])
print("81 MB checkpoint downloaded and verified")
try:
    sm.fetch(small["url"], os.path.join(out, "wrong.py"), small["size"], "0" * 64)
    print("FAIL: wrong digest was accepted")
except SystemExit as e:
    print("wrong digest rejected as expected:", str(e).splitlines()[0], "| temp file left behind:",
          os.path.exists(os.path.join(out, "wrong.py.part")), "| dest created:", os.path.exists(os.path.join(out, "wrong.py")))
