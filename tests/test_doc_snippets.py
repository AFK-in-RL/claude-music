"""Code in the skill's reference docs must run: extract the complete example and the style snippets that are
self-contained, execute them, and run the static checks (no errors allowed)."""
import os, re
from musicears.compose import Score, theory as th, patterns as pt
from musicears.compose.check import check
from musicears.paths import ROOT

REF = os.path.join(ROOT, "skill", "claude-music", "references")


def _blocks(path):
    return re.findall(r"```python\n(.*?)```", open(path, encoding="utf-8").read(), re.S)


def test_complete_example_matches_examples_file_and_builds():
    code = _blocks(os.path.join(REF, "compose-api.md"))[-1]
    ex = open(os.path.join(ROOT, "examples", "night_ferry.py"), encoding="utf-8").read()
    assert code.strip() in ex, "examples/night_ferry.py must stay identical to the doc's complete example"
    ns = {}
    exec(code, ns)
    s = ns["score"]()
    assert not [m for lvl, m in check(s) if lvl == "error"]


def test_japanese_snippet_runs_clean():
    code = _blocks(os.path.join(REF, "styles", "japanese.md"))[0]
    ns = {"Score": Score, "th": th, "pt": pt}
    exec(code, ns)
    s = ns["s"]
    assert len(s.parts) == 3 and not [m for lvl, m in check(s) if lvl == "error"]
