"""Speech / music / effects separation with BandIt v2 (multilingual checkpoint) via onnxruntime: on the
GPU when one is usable, on the CPU otherwise.

Modified from rea-video (https://github.com/JuneYaooo/rea-video, commit 601e82b, rea_video/effects.py),
Apache-2.0; see NOTICE. Changes: model path resolution (reuses rea-video's verified cache, never
downloads), thread cap from rea_audio.config, ffmpeg path from config, returns arrays instead of
writing a file, execution-provider choice + batched chunks, and run() (GPU runner subprocess with an
in-process CPU fallback).

Speed, measured on this machine (RTX 3070 Laptop 8 GB, 2026-12-11, other jobs running beside it), on a
60 s cut: CPU (4 threads) 184 s = 3.1 s per second of audio. GPU (DirectML) 22 - 36 s for the same
cut: about 18 s is fixed (10 s to build the session, 8 s for the first chunk while DirectML compiles
the graph), then 0.55 s per 4 s step = 8 s per minute of audio when the GPU is free. A whole 4.8 min
clip (speech-fdr) took 79 s = 16.5 s per minute of audio; the same clip took about 590 s on the CPU
with 8 threads. The three energy shares came out identical to three decimals on both paths, on the
cut (0.896 / 0.013 / 0.092) and on the whole clip (0.457 / 0.050 / 0.492).

Where the GPU build lives: the main env keeps the plain CPU `onnxruntime` wheel. The GPU build
(`onnxruntime-directml` on Windows, `onnxruntime-gpu` on Linux) gets its OWN small env,
<REA_AUDIO_HOME>/envs/bandit (150 MB, built by `rea-audio setup --only bandit-gpu`), reached through
runners/bandit.py: one model per process like every other heavy model. It cannot share an env with
anything else that depends on `onnxruntime`: the wheels install the same module folder and the last
one installed wins (measured: faster-whisper pulled plain onnxruntime 1.32 into envs/torch and the
DirectML provider was gone a minute after it was installed there).

Model: Watcharasupat, Wu and Orife, "Remastering Divide and Remaster" (arXiv 2407.07275). Weights
CC BY-SA 4.0 (share-alike), ONNX conversion with unchanged weights (~149 MB).
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from .. import config

MODEL_NAME = "bandit-v2-multi.onnx"
MODEL_SHA256 = "319b6293f007e27b43026953ef80d88bb000cf52bbc5ffc382683c97445171e4"
SR, N_FFT, HOP = 48000, 2048, 512          # the checkpoint's STFT
CHUNK_S, STEP_S = 8.0, 4.0                 # trained on 8 s chunks; half-overlapped, cross-faded
GPU_PROVIDERS = ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider")
GPU_BATCH = 1                              # 8 s chunks per GPU call. 1: DirectML recompiles for every new batch
                                           # shape (8-14 s each), and one chunk already takes 0.4 s
GPU_ENV = "bandit"                         # <REA_AUDIO_HOME>/envs/bandit: the GPU onnxruntime build, alone
STEMS = ("speech", "music", "effects")
WINDOW = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)


def model_path() -> Path | None:
    """The cached model: REA_AUDIO_MODELS first, then rea-video's cache. Never downloads (the only
    public copy is a third-party release); `rea-audio doctor` says how to get it."""
    for d in (config.MODELS, Path(os.environ.get("REA_VIDEO_MODELS") or Path.home() / ".cache" / "rea-video" / "models")):
        p = Path(d) / MODEL_NAME
        if p.is_file():
            return p
    return None


def verify(p: Path) -> bool:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == MODEL_SHA256


def _load_mono(path: str | Path) -> np.ndarray | None:
    r = subprocess.run([config.ffmpeg(), "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR),
                        "-f", "f32le", "-"], capture_output=True)
    if r.returncode != 0 or not r.stdout:
        return None
    return np.frombuffer(r.stdout, np.float32).copy()


def _stft(y: np.ndarray) -> np.ndarray:
    y = np.pad(y, (N_FFT // 2, N_FFT // 2), mode="reflect")
    n = 1 + (len(y) - N_FFT) // HOP
    idx = np.arange(N_FFT)[:, None] + HOP * np.arange(n)[None, :]
    return np.fft.rfft(y[idx] * WINDOW[:, None], axis=0) / np.sqrt(N_FFT)


def _istft(S: np.ndarray, length: int) -> np.ndarray:
    fr = np.fft.irfft(S * np.sqrt(N_FFT), n=N_FFT, axis=0) * WINDOW[:, None]
    n = fr.shape[1]
    out = np.zeros(N_FFT + HOP * (n - 1))
    wsum = np.zeros_like(out)
    w2 = WINDOW.astype(np.float64) ** 2
    r = N_FFT // HOP                      # frames j, j+r, j+2r... do not overlap: add each set in one go
    for j in range(r):
        cols = fr[:, j::r]
        m = cols.shape[1]
        if m:
            out[j * HOP:j * HOP + m * N_FFT] += cols.T.reshape(-1)
            wsum[j * HOP:j * HOP + m * N_FFT] += np.tile(w2, m)
    return (out / np.maximum(wsum, 1e-8))[N_FFT // 2:N_FFT // 2 + length]


def _separate(x: np.ndarray, session, batch: int = 1) -> np.ndarray:
    ch, step = int(CHUNK_S * SR), int(STEP_S * SR)
    fade = np.hanning(ch).astype(np.float32)
    starts = list(range(0, max(1, len(x) - ch + step), step))
    out = np.zeros((3, len(x)))
    wts = np.zeros(len(x))
    for b0 in range(0, len(starts), max(1, batch)):
        group = starts[b0:b0 + max(1, batch)]
        specs, lens = [], []
        for a in group:
            seg = x[a:a + ch]
            lens.append(len(seg))
            if len(seg) < ch:
                seg = np.pad(seg, (0, ch - len(seg)))
            specs.append(_stft(seg))
        feed = np.stack([np.stack([S.real, S.imag], -1) for S in specs]).astype(np.float32)
        masks = session.run(None, {"spec": feed})[0]
        for a, n, S, m in zip(group, lens, specs, masks):
            w = fade[:n] if len(starts) > 1 else np.ones(n)
            for k in range(3):
                out[k, a:a + n] += _istft((m[k, ..., 0] + 1j * m[k, ..., 1]) * S, ch)[:n] * w
            wts[a:a + n] += w
    return out / np.maximum(wts, 1e-6)


def pick_providers(device: str = "auto") -> list[str]:
    """Execution providers to ask onnxruntime for, best first. device: auto | gpu | cpu."""
    import onnxruntime as ort
    have = ort.get_available_providers()
    gpu = [p for p in GPU_PROVIDERS if p in have]
    if device == "cpu" or not gpu:
        if device == "gpu":
            raise RuntimeError(f"no GPU execution provider in this onnxruntime build (has: {', '.join(have)})")
        return ["CPUExecutionProvider"]
    return [gpu[0], "CPUExecutionProvider"]


def _session(p: Path, providers: list[str]):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = config.MAX_THREADS
    if providers[0] == "DmlExecutionProvider":   # DirectML's two documented requirements
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(p), so, providers=providers)


def separate(src: str | Path, device: str = "cpu") -> dict:
    """{'ok', 'sr', 'speech', 'music', 'effects'} (mono float32 at 48 kHz) plus 'provider' and
    'seconds', or {'ok': False, 'reason'}. device: cpu (default: what the main env can do) | auto | gpu.
    A GPU session that fails mid-run (out of memory, an op the driver rejects) is retried on the CPU
    unless device is 'gpu'."""
    p = model_path()
    if p is None:
        return {"ok": False, "reason": f"{MODEL_NAME} not cached (run: rea-audio setup --only bandit)"}
    x = _load_mono(src)
    if x is None or len(x) < SR // 4:
        return {"ok": False, "reason": "no audio"}
    t0 = time.monotonic()
    try:
        providers = pick_providers(device)
    except Exception as e:
        return {"ok": False, "reason": f"{type(e).__name__}: {e}"}
    note = None
    while True:
        try:
            session = _session(p, providers)
            used = session.get_providers()[0]
            y = _separate(x, session, GPU_BATCH if used != "CPUExecutionProvider" else 1)
            break
        except Exception as e:
            if providers[0] == "CPUExecutionProvider" or device == "gpu":
                return {"ok": False, "reason": f"{type(e).__name__}: {e}"}
            note = f"{providers[0]} failed ({type(e).__name__}: {str(e)[:200]}); ran on the CPU instead"
            providers = ["CPUExecutionProvider"]
    res = {"ok": True, "sr": SR, **{k: np.clip(y[i], -1, 1).astype(np.float32) for i, k in enumerate(STEMS)},
           "model": MODEL_NAME, "license": "CC BY-SA 4.0", "provider": used,
           "seconds": round(time.monotonic() - t0, 1), "audio_seconds": round(len(x) / SR, 1)}
    if note:
        res["note"] = note
    return res


def shares(stems: dict) -> dict:
    """Energy share of each stem (mean square over the whole clip; the three sum to 1)."""
    e = {k: float(np.mean(np.asarray(stems[k], dtype=np.float64) ** 2)) for k in STEMS}
    tot = sum(e.values()) or 1e-12
    return {k: round(e[k] / tot, 3) for k in STEMS}


def write_stems(res: dict, out_dir: Path) -> None:
    """speech.wav / music.wav / effects.wav (16-bit, 48 kHz), each written to a temp name and renamed."""
    import soundfile as sf
    out_dir.mkdir(parents=True, exist_ok=True)
    for k in STEMS:
        tmp = out_dir / f"{k}.tmp.wav"
        sf.write(str(tmp), res[k], res["sr"], subtype="PCM_16")
        os.replace(tmp, out_dir / f"{k}.wav")


def gpu_python() -> Path | None:
    """The interpreter that holds the GPU build of onnxruntime: REA_AUDIO_BANDIT_PY, else rea-audio's
    own envs/bandit once setup marked it ok. None = no GPU path on this machine."""
    env = os.environ.get("REA_AUDIO_BANDIT_PY")
    if env:
        return Path(env) if Path(env).exists() else None
    py = config.env_python(config.ENVS / GPU_ENV)
    return py if py.exists() and (config.env_root(py) / config.OK_MARKER).exists() else None


def run(master: Path, out_dir: Path, device: str = "auto") -> dict:
    """Separate `master` into out_dir/{speech,music,effects}.wav and return the facts (no arrays):
    {'ok', 'provider', 'seconds', 'audio_seconds', 'shares', 'via', ...}.

    Order: (1) runners/bandit.py in the GPU interpreter (gpu_python()); (2) this process on the CPU.
    Step 1 is skipped for device='cpu' or when that env was never built, and is allowed to fail for
    any reason (no usable GPU provider, driver trouble, out of memory): the CPU path is slow, not
    wrong. Speeds are in the module docstring."""
    from ..util import log, read_json, run_model
    master, out_dir = Path(master), Path(out_dir)
    py = gpu_python()
    why_cpu = "device=cpu" if device == "cpu" else "no GPU env (run: rea-audio setup --only bandit-gpu)"
    if device != "cpu" and py is not None:
        try:
            run_model(py, [config.RUNNERS / "bandit.py", master, out_dir, "--device", "gpu"], out_dir.parent,
                      "splitting speech / music / effects (BandIt v2, GPU)", timeout=1800)
            res = read_json(out_dir / "bandit.json") or {}
            if res.get("ok") and all((out_dir / f"{k}.wav").exists() for k in STEMS):
                return {**res, "via": "runner"}
            why_cpu = res.get("reason") or "the GPU runner wrote no result"
        except Exception as e:
            why_cpu = f"{type(e).__name__}: {str(e)[-300:]}"
    if device != "cpu":
        log(f"   BandIt on the GPU is unavailable ({why_cpu.splitlines()[-1][:160]})")
    log("-> splitting speech / music / effects (BandIt v2, CPU: about 3 min per minute of audio)")
    res = separate(master, "cpu")
    if res.get("ok"):
        write_stems(res, out_dir)
        res["shares"] = shares(res)
    out = {k: v for k, v in res.items() if k not in STEMS}
    out["via"] = "in-process"
    if device != "cpu":
        out["gpu_skipped"] = why_cpu[-300:]
    return out
