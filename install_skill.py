"""Install the Claude Music skill for Claude Code (user level), pointing it at this repository.

  python install_skill.py            -> ~/.claude/skills/claude-music/
  python install_skill.py --dest DIR -> DIR/claude-music/   (e.g. a project's .claude/skills)

Copies skill/claude-music and fills the {{ROOT}}, {{CORE_PY}} and {{MODELS_PY}} placeholders with this machine's
paths. An existing installation is replaced only if it was installed by this script (marker file).
"""
import os, shutil, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
NAME = "claude-music"
SRC = os.path.join(ROOT, "skill", NAME)
MARK = ".installed_from"


def env_python(name):
    for p in (os.path.join(ROOT, name, "Scripts", "python.exe"), os.path.join(ROOT, name, "bin", "python")):
        if os.path.exists(p):
            return p
    return os.path.join(ROOT, name, "Scripts" if os.name == "nt" else "bin", "python.exe" if os.name == "nt" else "python")


def main():
    args = sys.argv[1:]
    base = os.path.join(os.path.expanduser("~"), ".claude", "skills")
    if "--dest" in args:
        base = os.path.abspath(args[args.index("--dest") + 1])
    dest = os.path.join(base, NAME)
    if os.path.exists(dest):
        if not os.path.exists(os.path.join(dest, MARK)):
            raise SystemExit(f"{dest} exists and was not installed by this script; remove it yourself first")
        shutil.rmtree(dest)
    shutil.copytree(SRC, dest)
    subs = {"{{ROOT}}": ROOT, "{{CORE_PY}}": env_python(".venv"), "{{MODELS_PY}}": env_python(".venv_models")}
    for dp, _, fs in os.walk(dest):
        for f in fs:
            if f.endswith(".md"):
                p = os.path.join(dp, f)
                txt = open(p, encoding="utf-8").read()
                for k, v in subs.items():
                    txt = txt.replace(k, v)
                open(p, "w", encoding="utf-8").write(txt)
    open(os.path.join(dest, MARK), "w", encoding="utf-8").write(ROOT + "\n")
    left = [f for dp, _, fs in os.walk(dest) for f in fs if f.endswith(".md") and "{{" in open(os.path.join(dp, f), encoding="utf-8").read()]
    if left:
        raise SystemExit(f"unfilled placeholders remain in {left}")
    print(f"installed {dest}")
    for k, v in subs.items():
        print(f"  {k} -> {v}{'' if os.path.exists(v) else '   (missing: create this environment, see README)'}")


if __name__ == "__main__":
    main()
