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


def resample(y: np.ndarray, a: int, b: int, n: int | None = None) -> np.ndarray:
    """Linear-phase rate change along axis 0; `n` pads or trims to an exact length."""
    if a != b:
        import soxr

        y = soxr.resample(np.ascontiguousarray(y), a, b, quality="VHQ")
    if n is None or len(y) == n:
        return y
    if len(y) > n:
        return y[:n]
    return np.concatenate([y, np.zeros((n - len(y), *y.shape[1:]), y.dtype)])


def _format(path: Path | str) -> tuple[int, int]:
    p = subprocess.run([config.ffprobe(), "-v", "error", "-select_streams", "a:0", "-show_entries",
                        "stream=sample_rate,channels", "-of", "json", str(path)], capture_output=True, text=True,
                       check=False)
    streams = json.loads(p.stdout or "{}").get("streams") or []
    if not streams:
        raise ValueError(f"No audio in {Path(path).name}")
    return int(streams[0]["sample_rate"]), int(streams[0]["channels"])


def file_rate(path: Path | str) -> int:
    return _format(path)[0]


def decode_native(path: Path | str) -> tuple[np.ndarray, int]:
    """The file at its own sample rate and channel count: (n, 1) or (n, 2) float32, and the rate.

    More than two channels is refused rather than folded down: a polyphonic field recording or a 5.1 stem would
    come back as a stereo mix nobody asked for."""
    sr, ch = _format(path)
    if ch > 2:
        raise ValueError(f"{Path(path).name} has {ch} channels; this command works on mono or stereo. Split it "
                         f"first, e.g. ffmpeg -i {Path(path).name} -filter_complex "
                         '"[0:a]pan=mono|c0=c0[a]" -map "[a]" ch1.wav')
    raw = subprocess.run([config.ffmpeg(), "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", "f32le", "-acodec",
                          "pcm_f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, ch), sr


def _riff_chunks(path: Path | str) -> dict[bytes, bytes]:
    """The metadata chunks of a WAV (never the audio); {} for anything else."""
    keep, out = {b"fmt ", b"bext", b"iXML", b"cue ", b"LIST", b"smpl"}, {}
    try:
        with open(path, "rb") as f:
            head = f.read(12)
            if head[:4] not in (b"RIFF", b"RF64") or head[8:12] != b"WAVE":
                return {}
            data64 = None
            while len(h := f.read(8)) == 8:
                cid, size = h[:4], int.from_bytes(h[4:], "little")
                if cid == b"ds64":
                    body = f.read(size)
                    data64 = int.from_bytes(body[8:16], "little")
                    continue
                if cid == b"data" and size == 0xFFFFFFFF and data64 is not None:
                    size = data64
                if cid in keep and size < 1 << 24:
                    out.setdefault(cid, f.read(size))
                    f.seek(size & 1, 1)
                else:
                    f.seek(size + (size & 1), 1)
    except OSError:
        return {}
    return out


def save_wav(path: Path, y: np.ndarray, sr: int, like: Path | None = None) -> Path:
    """32-bit float WAV. `like` is the source this file starts in sync with: its timecode (bext), scene and take
    (iXML), markers and loop points come along, so the result drops back onto the timeline where the source was."""
    import soundfile as sf

    sf.write(str(path), np.asarray(y, np.float32), sr, subtype="FLOAT")
    meta = _riff_chunks(like) if like else {}
    fmt = meta.pop(b"fmt ", b"")
    if not meta or len(fmt) < 8:
        return path
    src_sr = int.from_bytes(fmt[4:8], "little")
    if src_sr != sr:
        # positions are in samples: only the timecode survives a rate change, rescaled
        bext = meta.get(b"bext", b"")
        if len(bext) < 346:
            return path
        t = round(int.from_bytes(bext[338:346], "little") * sr / src_sr)
        meta = {b"bext": bext[:338] + t.to_bytes(8, "little") + bext[346:]}
    raw = Path(path).read_bytes()
    extra = b"".join(k + len(v).to_bytes(4, "little") + v + b"\0" * (len(v) & 1) for k, v in meta.items())
    if raw[:4] != b"RIFF" or raw[12:16] != b"fmt " or len(raw) + len(extra) > 0xFFFFFFF0:
        return path
    at = 20 + int.from_bytes(raw[16:20], "little")
    out = raw[:4] + (len(raw) - 8 + len(extra)).to_bytes(4, "little") + raw[8:at] + extra + raw[at:]
    Path(path).write_bytes(out)
    return path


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
