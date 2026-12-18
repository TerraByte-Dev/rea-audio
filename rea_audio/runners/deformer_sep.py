"""DeFormer (Meta, 2026): 12 instrument-family stems from a stereo mix. Run by file path in rea-audio's own
torch env (never imported by the package: the main env has no torch):

    python -X utf8 deformer_sep.py IN.wav OUT_DIR --ckpt deformer_m.pt [--device auto|cuda|cpu] [--lock FILE]
                   [--overlap 0.5]

Stems, in the model's order: drums bass vocals piano ac_guitar e_guitar wind pitched_perc keys sitar sfx strings.
Writes OUT_DIR/<stem>.wav (the input's rate, stereo, 32-bit float) and OUT_DIR/separator.json
({ok, model, checkpoint, device, seconds, audio_seconds, stems, licence, ...}).

LICENCE: DeFormer's code and checkpoints are CC-BY-NC 4.0 (non-commercial). rea-audio does not ship either.
(Named deformer_sep.py, not deformer.py: run by path, a deformer.py here would shadow the package.)
Setup (once):

    git clone https://github.com/facebookresearch/DeFormer
    uv pip install --python <TORCH_PY> --no-deps ./DeFormer          (needs torch and torchaudio >= 2.6)
    a checkpoint from https://huggingface.co/facebook/DeFormer into <REA_AUDIO_MODELS>/deformer/
    (deformer_m.pt is the strongest; deformer_s.pt is a third of the size and close behind)

GPU: one job at a time. With --lock FILE the runner creates FILE exclusively (its PID inside), waits while
somebody else holds it, and deletes it when done. CPU: 2 threads; not practical for the released checkpoints (see exit 4).
Exit 3 = the package or the checkpoint is missing (the JSON says which and how to get it).
Exit 4 = no CUDA GPU for a full-size checkpoint (--device cpu overrides; expect well over 14 GB of RAM).
"""

import json
import os
import sys
import time
from pathlib import Path

THREADS = 2
LICENCE = "DeFormer code and weights: CC-BY-NC 4.0 (Meta): non-commercial use only"
SETUP = ("git clone https://github.com/facebookresearch/DeFormer && uv pip install --python <TORCH_PY> --no-deps "
         "./DeFormer; checkpoint from https://huggingface.co/facebook/DeFormer into <REA_AUDIO_MODELS>/deformer/")


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _lock(path: Path | None):
    if path is None:
        return None
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return path
        except FileExistsError:
            time.sleep(2)


def _chunk_rows(rows: int) -> None:
    """Run DeFormer's row-independent layers a few rows at a time. Same maths, far less memory: as
    released, one 4 s window wants ~20 GB of VRAM (measured on an 8 GB RTX 3070: S then fits in 3.9 GiB,
    M in 5.7 GiB, with rows=4). Patches the installed package's classes in this process only."""
    import deformer.model.blocks as B
    import deformer.model.layers as L
    import torch

    def chunked(fn):
        def forward(self, x):
            flat = x.reshape(-1, *x.shape[-2:]) if x.dim() > 3 else x
            if x.dim() < 3 or flat.shape[0] <= rows:
                return fn(self, x)
            out = torch.empty_like(flat)
            for i in range(0, flat.shape[0], rows):
                out[i:i + rows] = fn(self, flat[i:i + rows])
            return out.view_as(x)
        return forward

    fuse = B.JointFusionLayer._fuse
    L.ResidualAttention.forward = chunked(L.ResidualAttention.forward)
    L.ResidualMLP.forward = chunked(L.ResidualMLP.forward)
    B.JointFusionLayer._fuse = lambda self, x, skip: torch.cat(
        [fuse(self, x[i:i + 1], skip[i:i + 1]) for i in range(x.shape[0])])


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--lock", type=Path)
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--rows", type=int, default=4, help="rows per chunk on GPU (0 = as released, ~20 GB)")
    a = ap.parse_args(argv)
    facts = {"ok": False, "model": "deformer", "checkpoint": a.ckpt.name, "licence": LICENCE, "pid": os.getpid()}
    try:
        import soundfile as sf
        import torch
        from deformer import Separator, load_model
    except ImportError as e:
        facts.update(error=f"missing package: {e.name}", setup=SETUP)
        _write_json(a.out / "separator.json", facts)
        print(facts["error"], file=sys.stderr)
        return 3
    if not a.ckpt.is_file():
        facts.update(error=f"checkpoint not found: {a.ckpt}", setup=SETUP)
        _write_json(a.out / "separator.json", facts)
        print(facts["error"], file=sys.stderr)
        return 3
    torch.set_num_threads(THREADS)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    held = _lock(a.lock) if device == "cuda" else None
    if device == "cuda" and a.rows > 0:
        _chunk_rows(a.rows)
        facts["rows"] = a.rows
    try:
        t0 = time.monotonic()
        data, sr = sf.read(str(a.src), dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.T.copy())
        model = load_model(a.ckpt, device=device)
        params = sum(p.numel() for p in model.parameters())
        facts["parameters_m"] = round(params / 1e6, 1)
        if device == "cpu" and a.device == "auto" and params > 20e6:
            # measured: one 4 s window of DeFormer-S (46M) on CPU passed 14 GB of RAM and was killed
            facts.update(error="no CUDA GPU: the released DeFormer checkpoints need one (on CPU a single 4 s "
                               "window of DeFormer-S went past 14 GB of RAM). Pass --device cpu to try anyway.")
            _write_json(a.out / "separator.json", facts)
            print(facts["error"], file=sys.stderr)
            return 4
        sep = Separator(model, overlap=a.overlap)
        stems = sep.separate(wav, sr)
        a.out.mkdir(parents=True, exist_ok=True)
        for name, sig in stems.items():
            sf.write(str(a.out / f"{name}.wav"), sig.detach().float().cpu().numpy().T, sr, subtype="FLOAT")
        if device == "cuda":
            facts["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        facts.update(ok=True, device=device, seconds=round(time.monotonic() - t0, 1),
                     audio_seconds=round(len(data) / sr, 2), stems=list(stems), rate_hz=sr)
    finally:
        if held is not None:
            held.unlink(missing_ok=True)
    _write_json(a.out / "separator.json", facts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
