"""Does MOSS-Music-8B-Instruct (OpenMOSS, Apache-2.0) name the instruments of real classical recordings, where the
INSTRUMENTS scorer is weak (eval/eval_musicnet_instruments.py: horn, oboe and bassoon heard as saxophone or
trumpet, double bass never detected)?

Clips: every MusicNet recording with a horn, oboe, bassoon or double bass, and as controls every 4th of the
others (sorted by id); from each, 30 s from the middle. Question: name the instruments, comma-separated.
Decoding greedy, so a rerun gives the same answer. Answers are mapped to MusicNet's instruments by name
(MAP_WORDS); the labels are the instruments with a note in the clip.
Resumable: work/eval_moss/answers.jsonl; work/eval_moss/STOP stops after the current clip.
Run with .venv_moss (setup/venv_moss.txt):  python -u eval/eval_moss_instruments.py [--summary]
"""
import csv, json, os, re, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MN = os.path.join(ROOT, "ext", "data", "musicnet")
MOSS_CODE = os.path.join(ROOT, "ext", "moss-music")
MOSS_W = os.path.join(ROOT, "ext", "models", "MOSS-Music-8B-Instruct")
OUT = os.path.join(ROOT, "work", "eval_moss")
INSTR = {1: "piano", 7: "harpsichord", 41: "violin", 42: "viola", 43: "cello", 44: "double bass", 61: "horn",
         69: "oboe", 71: "bassoon", 72: "clarinet", 74: "flute"}
FOCUS = {44, 61, 69, 71}
MAP_WORDS = {"piano": "piano", "pianoforte": "piano", "harpsichord": "harpsichord", "violin": "violin",
             "fiddle": "violin", "viola": "viola", "cello": "cello", "violoncello": "cello", "double bass": "double bass",
             "contrabass": "double bass", "doublebass": "double bass", "string bass": "double bass", "upright bass": "double bass", "bass": "double bass",
             "bass clarinet": "clarinet",
             "horn": "horn", "french horn": "horn", "oboe": "oboe", "bassoon": "bassoon", "clarinet": "clarinet",
             "flute": "flute"}
PROMPT = ("Which instruments play in this recording? Answer with a comma-separated list of instrument names only, "
          "most prominent first.")
CLIP_S = 30.0


def clips():
    meta = {r["id"]: r for r in csv.DictReader(open(os.path.join(MN, "musicnet_metadata.csv")))}
    rows = []
    for split in ("test", "train"):
        d = os.path.join(MN, "musicnet", f"{split}_data")
        for f in sorted(os.listdir(d)):
            rid = f[:-4]
            lab = os.path.join(MN, "musicnet", f"{split}_labels", rid + ".csv")
            notes = [(int(r["start_time"]) / 44100, int(r["end_time"]) / 44100, int(r["instrument"])) for r in csv.DictReader(open(lab))]
            rows.append((rid, os.path.join(d, f), notes, meta[rid]["ensemble"]))
    rows.sort(key=lambda r: int(r[0]))
    focus = [r for r in rows if {i for _, _, i in r[2]} & FOCUS]
    others = [r for r in rows if not {i for _, _, i in r[2]} & FOCUS][::4]
    return focus + others


def parse(answer):
    """Instrument names in an answer -> MusicNet instruments. The answer is cut into items at commas, semicolons,
    slashes, 'and' and line breaks; in each item the longest matching name wins (whole words, plural allowed),
    so 'bass clarinet' is a clarinet and 'double bass' not a plain bass."""
    found = set()
    for item in re.split(r",|;|/|\band\b|\n", answer.lower()):
        item = " " + re.sub(r"[^a-z ]", " ", item) + " "
        for w in sorted(MAP_WORDS, key=len, reverse=True):
            if re.search(rf"\b{w}(e?s)?\b", item):
                found.add(MAP_WORDS[w]); break
    return found


def load_moss(model_cls, device="cuda:0"):
    """The model built empty (meta device) and filled one shard at a time on the GPU. transformers' from_pretrained
    failed here with Windows error 1455 (paging file too small): each open shard reserves about 5 GB of commit
    memory on Windows, and from_pretrained needed more on top (.scratch probe: reading the four shards one by one
    kept commit free above 29 GB). The classes come from the reviewed clone (ext/moss-music/src), so no .py file
    shipped in the weights folder runs. Every weight of the index must land on the GPU: loading is checked,
    because accelerate skips missing keys silently."""
    import torch
    from accelerate import init_empty_weights, load_checkpoint_and_dispatch
    from src.configuration_moss_music import MossMusicConfig
    cfg = MossMusicConfig.from_pretrained(MOSS_W)
    with init_empty_weights():
        model = model_cls(cfg)
    model = load_checkpoint_and_dispatch(model, MOSS_W, device_map={"": device}, dtype=torch.bfloat16,
                                         no_split_module_classes=["Qwen3DecoderLayer"])
    on_meta = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    index = set(json.load(open(os.path.join(MOSS_W, "model.safetensors.index.json")))["weight_map"])
    params = {n for n, _ in model.named_parameters()}
    if on_meta or params - index:
        raise RuntimeError(f"MOSS-Music weights not loaded: {len(on_meta)} on meta, {len(params - index)} not in the "
                           f"checkpoint, e.g. {sorted(on_meta or (params - index))[:3]}")
    return model.eval()


def run():
    import torch, soundfile as sf, torchaudio
    sys.path.insert(0, MOSS_CODE)
    from src.modeling_moss_music import MossMusicModel
    from src.processing_moss_music import MossMusicProcessor
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "answers.jsonl")
    done = {json.loads(l)["id"] for l in open(path, encoding="utf-8")} if os.path.exists(path) else set()
    model = load_moss(MossMusicModel)
    proc = MossMusicProcessor.from_pretrained(MOSS_W, trust_remote_code=False, enable_time_marker=True)
    sr_m = proc.config.mel_sr
    t0 = time.time()
    for rid, wav, notes, ens in clips():
        if os.path.exists(os.path.join(OUT, "STOP")):
            print("STOP file found: stopping", flush=True); break
        if rid in done:
            continue
        info = sf.info(wav)
        mid = info.duration / 2
        a, b = max(0.0, mid - CLIP_S / 2), min(info.duration, mid + CLIP_S / 2)
        y, sr = sf.read(wav, start=int(a * info.samplerate), stop=int(b * info.samplerate), dtype="float32", always_2d=True)
        x = torch.from_numpy(y.mean(axis=1))
        x = torchaudio.functional.resample(x, sr, sr_m).numpy()
        inputs = proc(text=PROMPT, audios=[x], return_tensors="pt").to(model.device)
        if inputs.get("audio_data") is not None:
            inputs["audio_data"] = inputs["audio_data"].to(model.dtype)
        inputs["audio_input_mask"] = inputs["input_ids"] == proc.audio_token_id
        with torch.no_grad():
            g = model.generate(**inputs, max_new_tokens=96, do_sample=False, num_beams=1, use_cache=True)
        answer = proc.decode(g[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        truth = sorted({INSTR[i] for s, e, i in notes if s < b and e > a and i in INSTR})
        rec = {"id": rid, "ensemble": ens, "clip_s": [round(a, 1), round(b, 1)], "truth": truth, "answer": answer}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{rid} {ens:26s} truth {','.join(truth):40s} answer: {answer[:90]}  ({time.time() - t0:.0f} s)", flush=True)


def summary():
    recs = [json.loads(l) for l in open(os.path.join(OUT, "answers.jsonl"), encoding="utf-8")]
    print(f"{len(recs)} clips of {CLIP_S:.0f} s")
    names = sorted(set(INSTR.values()))
    print(f"  {'instrument':12s} {'clips':>5s} {'named':>5s} {'recall':>6s} {'precision':>9s}")
    for n in names:
        y = np.array([n in r["truth"] for r in recs]); p = np.array([n in parse(r["answer"]) for r in recs])
        if y.sum() == 0 and p.sum() == 0:
            continue
        print(f"  {n:12s} {y.sum():5d} {p.sum():5d} {(y & p).sum() / max(y.sum(), 1):6.2f} {(y & p).sum() / max(p.sum(), 1):9.2f}")
    f1 = [2 * len(set(r["truth"]) & parse(r["answer"])) / max(len(r["truth"]) + len(parse(r["answer"])), 1) for r in recs]
    print(f"  instrument-set F1 per clip: mean {np.mean(f1):.2f}")
    other = {}
    for r in recs:
        for w in re.split(r"[,;/]| and ", r["answer"].lower()):
            w = w.strip(" .")
            if w and not parse(w):
                other[w] = other.get(w, 0) + 1
    print("  named but not a MusicNet instrument:", ", ".join(f"{k} {v}" for k, v in sorted(other.items(), key=lambda kv: -kv[1])[:10]))


if __name__ == "__main__":
    summary() if "--summary" in sys.argv else run()
