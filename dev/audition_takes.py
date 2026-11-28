"""Audition other takes of sung phrases: each phrase is sung once per take and transcribed by Whisper, as
check_singing.py does, so a phrase whose words come out unclear can be given a better take (Part.takes).

  python -u dev/audition_takes.py <piece.py> [<part name>] --phrases 0,7 [--takes 0,1,2,3,4,5] [--out DIR]

Phrase numbers are those check_singing.py lists. Writes <out>/stems/<part>.audition.wav (the takes one after
another, to listen to) and prints, per phrase, each take's error rate and transcript.
Choosing takes by Whisper's transcript selects on the same measure that check_singing.py reports, so after a
choice that number is optimistic: say so, and let the listener judge.
"""
import json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "dev"))
from musicears.paths import sing_python
from musicears.compose.build import out_dir
from musicears.compose.singer import request
from check_singing import load, phrases, transcribe, errors, LANG, PAD_S


def main():
    a = sys.argv[1:]
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    out = opt("--out")
    nums = [int(x) for x in opt("--phrases").split(",")]
    takes = [int(x) for x in opt("--takes", "0,1,2,3,4,5").split(",")]
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or not a[i - 1].startswith("--"))]
    piece = pos[0]
    s, part, p = load(piece, pos[1] if len(pos) > 1 else None)
    ph = phrases(s, p)
    d = os.path.join(out_dir(piece, out), "stems")
    os.makedirs(d, exist_ok=True)
    spec, wav, spans_f = (os.path.join(d, f"{part}.audition{x}") for x in (".json", ".wav", ".spans.json"))
    req = request(s, p)
    json.dump({**req, "phrases": nums, "takes": takes}, open(spec, "w", encoding="utf-8"), ensure_ascii=False)
    code = ("import json, sys, os, soundfile as sf; from musicears.sing import audition; "
            "q = json.load(open(sys.argv[1], encoding='utf-8')); "
            "y, sr, spans = audition(q['notes'], q['language'], q['voice'], q['phrases'], q['takes']); "
            "sf.write(sys.argv[2] + '.tmp.wav', y, sr); os.replace(sys.argv[2] + '.tmp.wav', sys.argv[2]); "
            "json.dump(spans, open(sys.argv[3], 'w'))")
    r = subprocess.run([sing_python(), "-u", "-c", code, spec, wav, spans_f], cwd=ROOT, capture_output=True,
                       text=True, timeout=3600)
    if r.returncode != 0:
        sys.exit("singing failed:\n" + r.stderr[-3000:])
    spans = json.load(open(spans_f))
    lang = LANG.get(p.language)
    heard = transcribe(wav, [[t0 - PAD_S, t1 + PAD_S] for _, _, t0, t1 in spans], lang,
                       os.path.join(d, f"{part}.audition.heard.json"))
    best = {}
    for (k, take, t0, t1), h in zip(spans, heard):
        ed, n, unit = errors(ph[k][2], h, lang)
        if k not in best or ed < best[k][1]:
            best[k] = (take, ed)
        if take == takes[0]:
            print(f"phrase {k} ({ph[k][0]:.1f} s): {ph[k][2]}")
        print(f"  take {take}  {ed / max(n, 1):4.0%}  {h}")
    print("fewest errors:", ", ".join(f"phrase {k} take {t}" for k, (t, _) in best.items()),
          f"\nlisten: {wav}")


if __name__ == "__main__":
    main()
