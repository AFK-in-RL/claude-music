"""Lyrics by MOSS-Music-8B-Instruct against Whisper on the same songs: JamendoLyrics (79 songs in English, French,
German, Spanish; non-commercial Creative Commons recordings: evaluation only), scored exactly as
eval/eval_lyrics_jamendo.py (its norm_words and edit_distance; pooled word error rate per language).

MOSS hears (a) the full mix and (b) the vocal stem that eval_lyrics_jamendo.py separated (cached in
work/eval_jamendo/<song>/stems_htdemucs_ft/vocals.wav). Prompt: "Transcribe the lyrics of this song.";
decoding as on the model card (sampling, temperature 1.0, top_p 0.8, top_k 50), seeded, so reruns agree.
Whisper's numbers are read from work/eval_jamendo/results.json ('whole/raw': the report's setting).
Resumable: work/eval_moss/lyrics.jsonl; work/eval_moss/STOP stops between songs.
Run with .venv_moss:  python -u eval/eval_moss_lyrics.py [--limit N] [--summary]
"""
import csv, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "eval")); sys.path.insert(0, os.path.join(ROOT, "ext", "moss-music"))
D = os.path.join(ROOT, "ext", "data", "jamendolyrics")
OUT = os.path.join(ROOT, "work", "eval_moss")
JAM = os.path.join(ROOT, "work", "eval_jamendo")
PROMPT = "Transcribe the lyrics of this song."


def _jam():
    import importlib.util
    spec = importlib.util.spec_from_file_location("ejam", os.path.join(ROOT, "eval", "eval_lyrics_jamendo.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["ejam"] = m
    return m


def norm_words(s):
    import re, unicodedata
    s = unicodedata.normalize("NFKC", s.lower()).replace("’", "'")
    return re.sub(r"[^\w\s']", " ", s).split()


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[len(b)]


def audio_path(fp):
    p = os.path.join(D, "mp3", fp)
    if os.path.getsize(p) < 1024:
        p = os.path.normpath(os.path.join(D, "mp3", open(p, encoding="utf-8").read().strip()))
    return p


def run(limit):
    import torch, torchaudio, soundfile as sf
    from eval_moss_instruments import load_moss, MOSS_W
    from src.modeling_moss_music import MossMusicModel
    from src.processing_moss_music import MossMusicProcessor
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "lyrics.jsonl")
    done = {(r["song"], r["input"]) for r in map(json.loads, open(path, encoding="utf-8"))} if os.path.exists(path) else set()
    model = load_moss(MossMusicModel)
    proc = MossMusicProcessor.from_pretrained(MOSS_W, trust_remote_code=False, enable_time_marker=True)
    rows = list(csv.DictReader(open(os.path.join(D, "JamendoLyrics.csv"), encoding="utf-8")))
    rows = rows[:limit] if limit else rows
    t0 = time.time()
    for i, row in enumerate(rows):
        if os.path.exists(os.path.join(OUT, "STOP")):
            print("STOP file found: stopping", flush=True); break
        name = os.path.splitext(row["Filepath"])[0]
        for kind, wav in (("mix", audio_path(row["Filepath"])),
                          ("vocals", os.path.join(JAM, name, "stems_htdemucs_ft", "vocals.wav"))):
            if (row["Filepath"], kind) in done:
                continue
            if not os.path.exists(wav):
                print(f"{name}: no {kind} file, skipped", flush=True); continue
            x, sr = torchaudio.load(wav)
            x = torchaudio.functional.resample(x.mean(dim=0), sr, proc.config.mel_sr).numpy()
            inputs = proc(text=PROMPT, audios=[x], return_tensors="pt").to(model.device)
            inputs["audio_data"] = inputs["audio_data"].to(model.dtype)
            inputs["audio_input_mask"] = inputs["input_ids"] == proc.audio_token_id
            torch.manual_seed(0)
            with torch.no_grad():
                g = model.generate(**inputs, max_new_tokens=2048, do_sample=True, temperature=1.0, top_p=0.8, top_k=50,
                                   num_beams=1, use_cache=True)
            text = proc.decode(g[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            ref = norm_words(open(os.path.join(D, "lyrics", name + ".txt"), encoding="utf-8").read())
            e = edit_distance(ref, norm_words(text))
            rec = {"song": row["Filepath"], "lang": row["Language"], "input": kind, "n": len(ref), "edits": e,
                   "text": text, "seconds": round(len(x) / proc.config.mel_sr, 1)}
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{i + 1}/{len(rows)}] {row['Language']:8s} {kind:6s} WER {e / max(len(ref), 1):.2f} "
                  f"({len(norm_words(text))} words heard, {len(ref)} written)  {time.time() - t0:.0f} s", flush=True)


def summary():
    recs = [json.loads(l) for l in open(os.path.join(OUT, "lyrics.jsonl"), encoding="utf-8")]
    wh = {s["song"]: s for s in json.load(open(os.path.join(JAM, "results.json")))}
    songs = sorted({r["song"] for r in recs if r["song"] in wh and {(r["song"], k) for k in ("mix", "vocals")} <= {(x["song"], x["input"]) for x in recs}})
    by = {(r["song"], r["input"]): r for r in recs}
    print(f"{len(songs)} songs scored by both (pooled WER = edits / reference words)")
    print(f"  {'language':9s} {'songs':>5s} {'Whisper vocals':>14s} {'MOSS mix':>9s} {'MOSS vocals':>11s}")
    for lg in sorted({wh[s]['lang'] for s in songs}) + ["all"]:
        ss = [s for s in songs if lg == "all" or wh[s]["lang"] == lg]
        n = sum(wh[s]["n"] for s in ss)
        w = sum(wh[s]["whole/raw"] for s in ss) / n
        mm = sum(by[(s, "mix")]["edits"] for s in ss) / n
        mv = sum(by[(s, "vocals")]["edits"] for s in ss) / n
        print(f"  {lg:9s} {len(ss):5d} {w:14.3f} {mm:9.3f} {mv:11.3f}")
    better = sum(by[(s, "mix")]["edits"] < wh[s]["whole/raw"] for s in songs)
    print(f"  songs where MOSS on the mix beats Whisper: {better} of {len(songs)}")


if __name__ == "__main__":
    if "--summary" in sys.argv:
        summary()
    else:
        lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 0
        run(lim)
