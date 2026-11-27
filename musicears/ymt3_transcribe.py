"""YourMT3+ (YPTF.MoE+Multi, noPS) multi-instrument transcription -> notes JSON.

  python -u -m musicears.ymt3_transcribe --inspect                 list non-tensor globals in the checkpoint pickle (no code run)
  python -u -m musicears.ymt3_transcribe <in.wav> <out.json> [...]  transcribe (pairs of in/out)

Mirrors the Space's model_helper.load_model_checkpoint/transcribe, with two changes:
the checkpoint is loaded with weights_only=True and an explicit allow-list (no arbitrary
unpickling), and audio is read with soundfile instead of torchaudio.load.
"""
import json, os, sys, time
from musicears.paths import EXT

YM = os.path.join(EXT, "yourmt3")
EXP = "mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops"
CKPT = os.path.join(YM, "amt", "logs", "2024", EXP, "checkpoints", "last.ckpt")
ARGS = [EXP + "@last.ckpt", "-p", "2024", "-tk", "mc13_full_plus_256", "-dec", "multi-t5", "-nl", "26",
        "-enc", "perceiver-tf", "-sqr", "1", "-ff", "moe", "-wf", "4", "-nmoe", "8", "-kmoe", "2", "-act", "silu",
        "-epe", "rope", "-rp", "1", "-ac", "spec", "-hop", "300", "-atc", "1", "-pr", "16"]
# Globals reported by --inspect on 2026-11-27 (checkpoint SHA256 ae38e415...fc25), reviewed by hand: the authors'
# tokenizer/codec dataclasses plus numpy array reconstruction. Nothing that executes commands or evaluates code.
ALLOWED = [("utils.tokenizer", "NoteEventTokenizer"), ("utils.event_codec", "FastCodec"),
           ("utils.note_event_dataclasses", "Event"), ("utils.note_event_dataclasses", "EventRange"),
           ("utils.task_manager", "TaskManager"), ("numpy.core.multiarray", "scalar"), ("numpy", "dtype"),
           ("numpy", "ndarray"), ("numpy.core.multiarray", "_reconstruct"),
           ("numpy.dtypes", "Int64DType")]  # concrete dtype class, requested by the safe unpickler at BUILD time

import torch


def inspect():
    from torch.serialization import get_unsafe_globals_in_checkpoint
    for g in get_unsafe_globals_in_checkpoint(CKPT):
        print(g)


def build_model(device):
    sys.path.insert(0, os.path.join(YM, "amt", "src"))
    sys.path.insert(0, YM)  # model_helper.py lives at the Space root
    os.environ["WANDB_MODE"] = "disabled"  # ymt3.py imports wandb at module level; never log anywhere
    os.chdir(YM)  # the code resolves checkpoints relative to amt/logs
    import argparse
    from model.init_train import update_config
    from config.config import shared_cfg as default_shared_cfg
    from utils.task_manager import TaskManager
    from model.ymt3 import YourMT3
    import model_helper  # reuse its argument parser definition only
    from copy import deepcopy
    # Parse args exactly as model_helper does (its parser is local to load_model_checkpoint; replicate by parsing via a stub)
    parser_args = _parse_args(ARGS)
    shared_cfg = deepcopy(default_shared_cfg)
    shared_cfg, audio_cfg, model_cfg = update_config(parser_args, shared_cfg, stage="test")
    tm = TaskManager(task_name=parser_args.task, max_shift_steps=int(shared_cfg["TOKENIZER"]["max_shift_steps"]),
                     debug_mode=False)
    model = YourMT3(audio_cfg=audio_cfg, model_cfg=model_cfg, shared_cfg=shared_cfg, optimizer=None,
                    task_manager=tm, eval_subtask_key="default", write_output_dir=None)
    assert ALLOWED is not None, "run --inspect, review the globals, and fill in ALLOWED first"
    allowed = []
    for mod, name in ALLOWED:
        m = __import__(mod, fromlist=[name]); allowed.append(getattr(m, name))
    with torch.serialization.safe_globals(allowed):
        ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    sd = {k: v for k, v in ck["state_dict"].items() if "pitchshift" not in k}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"state_dict: {len(sd)} tensors, missing {len(missing)}, unexpected {len(unexpected)}")
    if missing:
        print("  missing (first 10):", missing[:10])
    return model.to(device).eval()


def _parse_args(argv):
    """Run model_helper.load_model_checkpoint's argparse section without its torch.load."""
    import model_helper, inspect as ins, argparse, textwrap
    src = ins.getsource(model_helper.load_model_checkpoint)
    body = src[src.index("    parser = argparse.ArgumentParser"): src.index("    args = parser.parse_args(args)")]
    ns = {"argparse": argparse, "str2bool": model_helper.str2bool}
    exec(textwrap.dedent(body), ns)
    a = ns["parser"].parse_args(argv)
    a.epochs = None
    a.exp_id = a.exp_id.split("@")[0]
    return a


def transcribe(model, wav):
    import numpy as np, soundfile as sf, torchaudio
    from utils.audio import slice_padded_array
    from utils.note2event import mix_notes
    from utils.event2note import merge_zipped_note_events_and_ties_to_notes
    x, sr = sf.read(wav, dtype="float32", always_2d=True)
    audio = torch.from_numpy(x.mean(axis=1))[None]
    audio = torchaudio.functional.resample(audio, sr, model.audio_cfg["sample_rate"])
    seg = slice_padded_array(audio.numpy(), model.audio_cfg["input_frames"], model.audio_cfg["input_frames"])
    seg = torch.from_numpy(seg.astype("float32")).to(next(model.parameters()).device).unsqueeze(1)
    t = time.time()
    with torch.no_grad():
        pred, _ = model.inference_file(bsz=8, audio_segments=seg)
    t_inf = time.time() - t
    starts = [model.audio_cfg["input_frames"] * i / model.audio_cfg["sample_rate"] for i in range(seg.shape[0])]
    notes_ch = []
    for ch in range(model.task_manager.num_decoding_channels):
        z, _, _ = model.task_manager.detokenize_list_batches([a[:, ch, :] for a in pred], starts, return_events=True)
        n, _ = merge_zipped_note_events_and_ties_to_notes(z)
        notes_ch.append(n)
    notes = mix_notes(notes_ch)
    # Same class table the Space uses when writing MIDI (ymt3.py sets it only when write_output_dir is given)
    from config.vocabulary import program_vocab_presets
    from utils.utils import create_inverse_vocab
    inv = create_inverse_vocab(program_vocab_presets["gm_ext_plus"])
    out = [{"onset": round(n.onset, 4), "offset": round(n.offset, 4), "pitch": int(n.pitch), "is_drum": bool(n.is_drum),
            "program": int(n.program), "class": "Drums" if n.is_drum else inv.get(n.program, (n.program, f"Prg {n.program}"))[1]}
           for n in notes]
    return out, t_inf, len(x) / sr


def main():
    if sys.argv[1] == "--inspect":
        inspect(); return
    if sys.argv[1] == "--list":     # many files: one "<audio>\t<output json>" per line (command lines are length-limited)
        pairs = [tuple(os.path.abspath(p) for p in line.rstrip("\n").split("\t"))
                 for line in open(sys.argv[2], encoding="utf-8") if line.strip()]
    else:
        pairs = [(os.path.abspath(sys.argv[i]), os.path.abspath(sys.argv[i + 1])) for i in range(1, len(sys.argv), 2)]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(dev)
    # long batches stop cleanly between files when this file appears (never kill a CUDA process)
    stop = os.path.join(os.path.dirname(os.path.abspath(sys.argv[2] if sys.argv[1] == "--list" else pairs[0][1])),
                        "ymt3_transcribe.STOP")
    for wav, out in pairs:
        if os.path.exists(stop):
            print(f"stop file {stop} found, stopping"); return
        notes, t_inf, dur = transcribe(model, wav)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out + ".tmp", "w") as f:
            json.dump({"source": wav, "model": EXP, "notes": notes}, f)
        os.replace(out + ".tmp", out)
        cls = {}
        for n in notes:
            cls[n["class"]] = cls.get(n["class"], 0) + 1
        print(f"{os.path.basename(wav)}: {dur:.1f}s audio, inference {t_inf:.1f}s on {dev}, {len(notes)} notes: {cls}")


if __name__ == "__main__":
    main()
