"""Repository-relative locations. Large things (third-party code, model weights, sound libraries, outputs)
live in gitignored folders under the repository root, filled by the setup scripts."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, "ext")        # downloaded third-party code, weights and sound libraries
SOUNDS = os.path.join(EXT, "sounds")   # sound libraries (SF2 etc.)
WORK = os.path.join(ROOT, "work")      # per-file analysis outputs (reports, cached model results, images)


def models_python():
    """Interpreter of the listening-model environment (.venv_models), used to run musicears.listen."""
    for p in (os.path.join(ROOT, ".venv_models", "Scripts", "python.exe"), os.path.join(ROOT, ".venv_models", "bin", "python")):
        if os.path.exists(p):
            return p
    raise FileNotFoundError("no .venv_models environment: see README (requirements-models.txt, setup_models.py)")


def sing_python():
    """Interpreter of the singing environment (.venv_sing, setup/venv_sing.txt), used to run musicears.sing."""
    for p in (os.path.join(ROOT, ".venv_sing", "Scripts", "python.exe"), os.path.join(ROOT, ".venv_sing", "bin", "python")):
        if os.path.exists(p):
            return p
    raise FileNotFoundError("no .venv_sing environment: see setup/venv_sing.txt")


def soundfont(name="GeneralUser-GS.sf2"):
    p = os.path.join(SOUNDS, name)
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} is missing: run setup_sounds.py first")
    return p
