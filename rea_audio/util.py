"""Small shared helpers: decoding, atomic writes, model subprocesses with a PID log."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import config

SR = 44100          # master rate: everything is keyed to this
ASR = 22050         # analysis rate for chroma/onsets


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def decode(path: Path | str, sr: int = SR, mono: bool = False) -> np.ndarray:
    """ffmpeg -> float32 numpy, shape (n,) mono or (n, 2) stereo. Never torchaudio (DLL trap)."""
    ch = 1 if mono else 2
    if not mono and _channels(path) == 1:
        # ffmpeg upmixes mono at -3 dB per side; a mono file should play at its own level in both channels
        y = decode(path, sr, mono=True)
        return np.repeat(y[:, None], 2, 1)
    cmd = [config.ffmpeg(), "-v", "error", "-i", str(path), "-vn", "-f", "f32le", "-acodec", "pcm_f32le",
           "-ac", str(ch), "-ar", str(sr), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    y = np.frombuffer(raw, dtype=np.float32)
    return y if mono else y.reshape(-1, 2)


def _channels(path: Path | str) -> int | None:
    try:
        import soundfile as sf

        return int(sf.info(str(path)).channels)
    except Exception:                                                # noqa: BLE001 - any format soundfile can't read
        return None


def to_mono(y: np.ndarray) -> np.ndarray:
    return y.mean(axis=1) if y.ndim == 2 else y


def write_wav(path: Path, y: np.ndarray, sr: int = SR) -> Path:
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.wav")
    sf.write(str(tmp), y, sr, subtype="PCM_16")
    os.replace(tmp, path)
    return path


def publish_folder(staged: Path, dest: Path) -> None:
    """Allow a brief Windows sharing lock on a newly written folder to clear."""
    for attempt in range(6):
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(f"Output folder already exists: {dest}")
        try:
            staged.rename(dest)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32) or attempt == 5:
                raise
            time.sleep(0.04 * 2**attempt)


def write_text(path: Path, text: str) -> Path:
    """Atomic UTF-8 write (temp + rename): a failed write never truncates the old file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return path


def write_json(path: Path, obj, compact: bool = False) -> Path:
    txt = json.dumps(obj, ensure_ascii=False, separators=(",", ":")) if compact else \
        json.dumps(obj, ensure_ascii=False, indent=1)
    return write_text(path, txt)


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def sha256_head(path: Path, limit: int = 64 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(limit))
    return h.hexdigest()


def tokens(text: str) -> int:
    """Rough token estimate (same rule as videomd): ASCII/4 + non-ASCII * 0.75."""
    a = sum(1 for c in text if ord(c) < 128)
    return int(a / 4 + (len(text) - a) * 0.75) + 1


def run_model(python: Path, args: list, out_dir: Path, label: str, timeout: int = 3600) -> float:
    """Run one heavy model in its own interpreter. The PID goes to out_dir/runs.jsonl before we
    wait, so an aborted run leaves a record of what to kill. Returns wall seconds."""
    if not Path(python).exists():
        raise RuntimeError(f"{label}: interpreter missing: {python} (run: rea-audio doctor)")
    cmd = [str(python), "-X", "utf8", *[str(a) for a in args]]
    log(f"-> {label}")
    t0 = time.monotonic()
    p = subprocess.Popen(cmd, env=config.runner_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace")
    runs = out_dir / "runs.jsonl"
    with open(runs, "a", encoding="utf-8") as f:
        f.write(json.dumps({"label": label, "pid": p.pid, "cmd": cmd, "start": time.time()}) + "\n")
    tail: list[str] = []
    try:
        assert p.stdout is not None
        for line in p.stdout:
            tail = (tail + [line.rstrip()])[-25:]
        p.wait(timeout=timeout)
    except BaseException:
        p.kill()
        p.wait()
        raise
    secs = time.monotonic() - t0
    with open(runs, "a", encoding="utf-8") as f:
        f.write(json.dumps({"label": label, "pid": p.pid, "exit": p.returncode, "seconds": round(secs, 1)}) + "\n")
    if p.returncode != 0:
        raise RuntimeError(f"{label} failed (exit {p.returncode}):\n" + "\n".join(tail))
    log(f"   {label}: {secs:.0f}s")
    return secs


def r(x: float, n: int = 3) -> float:
    return float(round(float(x), n))
