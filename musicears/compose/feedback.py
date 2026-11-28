"""Listener feedback on a built piece, kept next to the piece as <piece>.feedback.jsonl.

A person's ears are the only judge of how a piece sounds; this keeps what they said, tied to the exact build
and time span, so measures (compose/texture.py) can be checked against it instead of against intuition.

  python -u -m musicears.compose.feedback <piece.py> --at 0:48-1:20 --label busy,melody_unclear --say "..."
  python -u -m musicears.compose.feedback <piece.py> --at all --label good --say "perfect"
  python -u -m musicears.compose.feedback <piece.py> --list
  python -u -m musicears.compose.feedback <piece.py> --measures   (texture measures per judged section)
  (--log FILE.jsonl to keep the judgements of several drafts in one log; --note TEXT; --out DIR for the build)

Each entry (one JSON line): date, span in seconds (or the whole piece), the sections it overlaps, labels, the
listener's own words, and the build it refers to: SHA-1 of <piece>.out/mix.wav and of the piece source. A copy
of the piece source (and of the .py files it imports from its own folder) goes to <piece>.feedback/<sha>/ so the
judged version can be rebuilt later. Labels are free, but these are the ones the measures are checked against:
"""
import datetime, hashlib, json, os, re, runpy, shutil, sys

LABELS = {
    "good": "sounds right",
    "thin": "too little going on besides the tune; the brass/ensemble sounds like one voice",
    "busy": "too much going on; noisy, messy",
    "melody_unclear": "the tune cannot be followed",
    "static": "inner parts stand still or repeat one note",
    "too_quiet": "a section or part too soft",
    "too_loud": "a section or part too loud",
    "muddy": "the low register is unclear",
    "harsh": "too bright or piercing",
}


def _sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _local_imports(piece_path):
    """.py files in the piece's folder that the piece imports (one level)."""
    d = os.path.dirname(os.path.abspath(piece_path))
    text = open(piece_path, encoding="utf-8").read()
    names = set(re.findall(r"^\s*(?:from|import)\s+([A-Za-z_]\w*)", text, re.M))
    return [os.path.join(d, n + ".py") for n in sorted(names) if os.path.exists(os.path.join(d, n + ".py"))]


def parse_span(text):
    """'0:48-1:20', '48-80', '1:05' (a point: +-2 s) or 'all' -> (start s, end s) or None for the whole piece."""
    if text in ("all", "", None):
        return None
    def sec(t):
        parts = [float(x) for x in t.split(":")]
        return parts[0] * 60 + parts[1] if len(parts) == 2 else parts[0]
    if "-" in text:
        a, b = text.split("-", 1)
        return sec(a), sec(b)
    t = sec(text)
    return max(0.0, t - 2), t + 2


def add(piece_path, span, labels, words, out=None, log=None, note=""):
    """Append one judgement. log: the .jsonl to append to (default <piece>.feedback.jsonl; one log can hold
    judgements of several drafts kept as separate files); note: anything the entry needs, e.g. that the judged
    build was reconstructed."""
    from .build import out_dir
    piece_path = os.path.abspath(piece_path)
    o = out_dir(piece_path, out)
    mix = os.path.join(o, "mix.wav")
    if not os.path.exists(mix):
        raise SystemExit(f"{mix} missing: feedback refers to a build; run musicears.compose.build first")
    sc = runpy.run_path(piece_path)["score"]()
    secs = sorted(sc.sections, key=lambda x: x[1])
    bounds = [(n, sc.sec(b), sc.sec(secs[i + 1][1]) if i + 1 < len(secs) else sc.sec(sc.end)) for i, (n, b) in enumerate(secs)]
    t0, t1 = span if span else (0.0, sc.sec(sc.end))
    overl = [n for n, a, b in bounds if a < t1 and b > t0]
    src_sha = hashlib.sha1(open(piece_path, "rb").read()).hexdigest()
    path = os.path.abspath(log) if log else os.path.splitext(piece_path)[0] + ".feedback.jsonl"
    snap = os.path.splitext(path)[0]
    dest = os.path.join(snap, src_sha[:12])
    if not os.path.isdir(dest):
        os.makedirs(dest)
        for f in [piece_path] + _local_imports(piece_path):
            shutil.copy2(f, dest)
    entry = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "span_s": [round(t0, 2), round(t1, 2)],
             "whole_piece": span is None, "sections": overl, "labels": sorted(set(labels)), "words": words,
             "mix_sha1": _sha1(mix), "source_sha1": src_sha, "snapshot": os.path.relpath(dest, os.path.dirname(path)),
             "piece": os.path.relpath(piece_path, os.path.dirname(path)), "build": os.path.relpath(o, os.path.dirname(path))}
    if note:
        entry["note"] = note
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return path, entry


def load(piece_path, log=None):
    path = os.path.abspath(log) if log else os.path.splitext(os.path.abspath(piece_path))[0] + ".feedback.jsonl"
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def measures(log):
    """For every logged judgement and every section it covers: the labels and the texture measures of the judged
    version (re-read from the piece file the entry names). The table to check a measure against."""
    from . import texture
    rows, base = [], os.path.dirname(os.path.abspath(log))
    for e in [json.loads(l) for l in open(log, encoding="utf-8") if l.strip()]:
        piece = os.path.join(base, e["piece"])
        sc = runpy.run_path(piece)["score"]()
        secs = sorted(sc.sections, key=lambda x: x[1])
        for i, (name, b0) in enumerate(secs):
            if name not in e["sections"]:
                continue
            b1 = secs[i + 1][1] if i + 1 < len(secs) else sc.end
            from .sections import different_lines
            mel = sorted(k for k, p in sc.parts.items() if p.role == "melody" and any(b0 <= n.beat < b1 for n in p.notes))
            rows.append({"piece": e["piece"], "section": name, "labels": e["labels"],
                         "near_onsets": texture.near_onsets(sc, b0, b1)[0], "inner_holds": texture.inner_holds(sc, b0, b1)[0],
                         "different_lines": bool(different_lines(sc, mel, b0, b1))})
    return rows


if __name__ == "__main__":
    a = sys.argv[1:]
    opt = {}
    for flag in ("--at", "--label", "--say", "--out", "--log", "--note"):
        if flag in a:
            i = a.index(flag); opt[flag] = a[i + 1]; del a[i:i + 2]
    piece = a[0]
    if "--measures" in a:
        log = opt.get("--log") or os.path.splitext(os.path.abspath(piece))[0] + ".feedback.jsonl"
        print(f"{'piece':34s} {'section':12s} {'labels':22s} near_onsets inner_holds melody_lines_differ")
        for r in measures(log):
            print(f"{r['piece'][:34]:34s} {r['section']:12s} {','.join(r['labels']):22s} {r['near_onsets']:11.2f} {r['inner_holds']:11.2f} {'yes' if r['different_lines'] else ''}")
    elif "--list" in a:
        for e in load(piece, opt.get("--log")):
            span = "whole piece" if e["whole_piece"] else f"{e['span_s'][0]:.0f}-{e['span_s'][1]:.0f} s"
            print(f"{e['date']}  {span:12s} {','.join(e['labels']):24s} {', '.join(e['sections']):20s} {e['words']}")
    else:
        labels = [x for x in opt.get("--label", "").split(",") if x]
        unknown = [x for x in labels if x not in LABELS]
        if unknown:
            print(f"note: labels not in the standard set: {unknown} (standard: {', '.join(LABELS)})")
        path, e = add(piece, parse_span(opt.get("--at", "all")), labels, opt.get("--say", ""), opt.get("--out"),
                      opt.get("--log"), opt.get("--note", ""))
        print(f"added to {path}: {e['sections']} {e['labels']}")
