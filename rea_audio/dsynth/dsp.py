"""Torch DSP shared by the differentiable synths (rea_audio.dsynth.pitched / drums). Imports torch:
only import it from code that runs in rea-audio's torch env (config.TORCH_PY).

Everything works on batches: audio is (B, N) float32, spectra are (B, F, T). All functions are
differentiable where that makes sense and deterministic (noise comes from seeded generators).

    setup(threads=2)                 thread caps + the device ("cuda" when there is one)
    gpu_lock()                       context manager: the machine-wide one-GPU-job-at-a-time lock file
    stft_mag(x, n_fft, hop)          |STFT| (B, F, T), Hann window, centred
    MRSTFT(sr, ffts)                 multi-resolution STFT views of a fixed target + a masked log loss
    harmonic_table(spec)             complex harmonic spectrum (B, K) -> one cycle (B, size)
    SHAPES / shape_spectrum(...)     saw / pulse / triangle / sine as band-limited harmonic spectra
    table_read(table, phase)         wavetable oscillator read, linear interpolation
    waveshape(x, kind, drive_db)     tanh / hard clip / foldback
    adsr(t, gate, a, d, s, r)        envelope value at time t (seconds since note-on)
    filter_response(f, fc, q, kind)  |H| of a 12 / 24 dB low / band / high-pass at frequencies f
    stft_filter(x, H_fn, ...)        time-varying filter: multiply the STFT by |H|(f, t), resynthesise
    reverb(x, ir)                    FFT convolution with a (seeded) decaying-noise impulse response
    resample(x, sr_in, sr_out)
"""

from __future__ import annotations

import contextlib
import math
import os
import time
from pathlib import Path

import torch

GPU_LOCK = Path("D:/cache/tmp/rea-gpu.lock")
LN100 = math.log(100.0)


def setup(threads: int = 2, device: str | None = None) -> torch.device:
    torch.set_num_threads(max(1, threads))
    try:
        torch.set_num_interop_threads(max(1, threads))
    except RuntimeError:
        pass
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


@contextlib.contextmanager
def gpu_lock(path: Path = GPU_LOCK, poll: float = 0.5, timeout: float = 7200.0, log=None):
    """One GPU job at a time on this machine: the lock file is created exclusively with our PID and
    removed afterwards; while someone else's exists we wait. A lock whose PID is dead is taken over."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    told = False
    while True:
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except FileExistsError:
            try:
                pid = int(path.read_text().strip() or 0)
            except (OSError, ValueError):
                pid = 0
            if pid and not _alive(pid):
                try:
                    path.unlink()
                except OSError:
                    pass
                continue
            if log and not told:
                log(f"waiting for the GPU lock (held by PID {pid})")
                told = True
            if time.monotonic() - t0 > timeout:
                raise TimeoutError(f"GPU lock {path} held by PID {pid} for {timeout:.0f}s")
            time.sleep(poll)
    try:
        yield
    finally:
        try:
            if path.read_text().strip() == str(os.getpid()):
                path.unlink()
        except OSError:
            pass


def _alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259                                      # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


# ------------------------------------------------------------------------------------------ spectra

_WIN: dict = {}


def hann(n: int, like: torch.Tensor) -> torch.Tensor:
    k = (n, like.device, like.dtype)
    if k not in _WIN:
        _WIN[k] = torch.hann_window(n, device=like.device, dtype=like.dtype)
    return _WIN[k]


def stft(x: torch.Tensor, n_fft: int, hop: int) -> torch.Tensor:
    return torch.stft(x, n_fft, hop, window=hann(n_fft, x), center=True, pad_mode="constant", return_complex=True)


def stft_mag(x: torch.Tensor, n_fft: int, hop: int | None = None) -> torch.Tensor:
    return stft(x, n_fft, hop or n_fft // 4).abs()


class MRSTFT:
    """A fixed target seen at several STFT sizes, with per-cell weights, and the loss of a candidate
    against it. The loss is the weighted mean |dB| difference after BOTH are floored `range_db` under
    each note's own peak and the candidate is moved to its best level per note (closed form, so level
    is a nuisance, not something to fit): 0 = identical, and energy the candidate puts where the
    target has none costs the same as energy it fails to put where the target has some.

    weights(n_fft, freqs (F,), frame_times (T,)) -> (B, F, T) lets the caller keep the loss on the
    instrument's own band, on the frames where the note sounds and on its harmonics."""

    def __init__(self, target: torch.Tensor, sr: int, ffts=(512, 1024, 2048), weights=None, range_db: float = 50.0):
        self.sr, self.ffts, self.range = sr, tuple(ffts), range_db
        self.views = []
        for n in self.ffts:
            hop = n // 4
            T = stft_mag(target, n, hop)
            f = torch.fft.rfftfreq(n, 1.0 / sr).to(target.device)
            ft = torch.arange(T.shape[-1], device=target.device) * hop / sr
            W = weights(n, f, ft) if weights is not None else torch.ones_like(T)
            peak = (T * (W > 0)).amax(dim=(1, 2), keepdim=True).clamp_min(1e-7)
            floor = peak * 10 ** (-range_db / 20)
            Tl = 20 * torch.log10(torch.maximum(T, floor))
            self.views.append({"n": n, "hop": hop, "W": W, "Tl": Tl, "floor": floor, "wsum": W.sum(dim=(1, 2)).clamp_min(1e-6)})

    def per_note(self, y: torch.Tensor, gain_iters: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
        """(loss per note (B,), best gain per note in dB (B,)). The gain is shared by all STFT sizes."""
        mags = [stft_mag(y, v["n"], v["hop"]) for v in self.views]
        g = torch.zeros(y.shape[0], device=y.device, dtype=y.dtype)
        for _ in range(gain_iters):                      # the floor makes the best gain implicit: two passes settle it
            num = torch.zeros_like(g)
            den = torch.zeros_like(g)
            for v, S in zip(self.views, mags):
                Sg = S * (10 ** (g / 20)).view(-1, 1, 1)
                live = (v["W"] > 0) & ((Sg > v["floor"]) | (v["Tl"] > 20 * torch.log10(v["floor"]) + 0.01))
                Sl = 20 * torch.log10(torch.maximum(Sg, v["floor"]))
                w = v["W"] * live
                num = num + (w * (v["Tl"] - Sl)).sum(dim=(1, 2))
                den = den + w.sum(dim=(1, 2))
            g = g + num / den.clamp_min(1e-6)
        loss = torch.zeros_like(g)
        for v, S in zip(self.views, mags):
            Sl = 20 * torch.log10(torch.maximum(S * (10 ** (g / 20)).view(-1, 1, 1), v["floor"]))
            loss = loss + (v["W"] * (v["Tl"] - Sl).abs()).sum(dim=(1, 2)) / v["wsum"]
        return loss / len(self.views), g


# ------------------------------------------------------------------------------------------ oscillators

TABLE = 2048
SHAPES = ("saw", "pulse", "triangle", "sine")


def shape_spectrum(k: torch.Tensor, pulse_width: torch.Tensor) -> torch.Tensor:
    """Complex harmonic coefficients c_k (wave = sum Im(c_k e^{2 pi i k x})) of the four classic
    shapes, each at unit peak-ish level: (4, K) for harmonic numbers k (K,). The pulse is two saws
    one `pulse_width` of a cycle apart (0.5 = square)."""
    kf = k.to(torch.float32)
    saw = (2 / math.pi) / kf * (-1.0) ** (k + 1)
    saw_c = torch.complex(saw, torch.zeros_like(saw))
    w = 2 * math.pi * kf * pulse_width
    # saw(x) - saw(x + d): harmonics (1 - e^{i k 2 pi d}) / k
    pulse_c = torch.complex((1 - torch.cos(w)), -torch.sin(w)) * torch.complex((1 / math.pi) / kf, torch.zeros_like(kf))
    odd = (k % 2 == 1).to(torch.float32)
    tri = (8 / math.pi ** 2) * odd / kf ** 2 * (-1.0) ** ((k - 1) // 2)
    tri_c = torch.complex(tri, torch.zeros_like(tri))
    sine = (k == 1).to(torch.float32)
    sine_c = torch.complex(sine, torch.zeros_like(sine))
    return torch.stack([saw_c, pulse_c, tri_c, sine_c])


def harmonic_table(spec: torch.Tensor, size: int = TABLE) -> torch.Tensor:
    """(B, K) complex harmonic coefficients (harmonic 1 first) -> (B, size) one cycle,
    wave(x) = sum_k Im(c_k e^{2 pi i k x})."""
    B, K = spec.shape
    full = torch.zeros(B, size // 2 + 1, dtype=spec.dtype, device=spec.device)
    full[:, 1:K + 1] = spec
    # irfft gives sum Re(X_k e^{...}) * 2 / size; Im(c e^{i t}) = Re(-i c e^{i t})
    return torch.fft.irfft(full * (-1j) * (size / 2), n=size, dim=-1)


def table_read(table: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    """table (B, S) read at phase (B, ..., N) in cycles (any real number): linear interpolation."""
    S = table.shape[-1]
    shp = phase.shape
    p = (phase - torch.floor(phase)).reshape(shp[0], -1) * S
    i0 = p.long().clamp_(0, S - 1)
    fr = p - i0
    i1 = (i0 + 1) % S
    y = torch.gather(table, 1, i0) * (1 - fr) + torch.gather(table, 1, i1) * fr
    return y.reshape(shp)


def noise(shape, seed: int, device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    return (torch.rand(shape, generator=g) * 2 - 1).to(device)


# ------------------------------------------------------------------------------------------ shaping

DIST = ("tanh", "hard clip", "foldback")


def waveshape(x: torch.Tensor, kind: str, drive_db) -> torch.Tensor:
    """A static waveshaper with `drive_db` of gain into it; output peak about 1 whatever the drive."""
    g = 10 ** (drive_db / 20) if not torch.is_tensor(drive_db) else 10 ** (drive_db / 20)
    u = x * g
    if kind == "tanh":
        return torch.tanh(u)
    if kind == "hard clip":
        return torch.clamp(u, -1.0, 1.0)
    if kind == "foldback":                       # triangle fold: identity inside +-1, mirrored beyond
        return 4 * torch.abs((u + 1) / 4 - torch.floor((u + 1) / 4 + 0.5)) - 1
    raise ValueError(kind)


def adsr(t: torch.Tensor, gate: torch.Tensor, a, d, s, r) -> torch.Tensor:
    """Envelope at time t (s since note-on; negative = not started), note held `gate` seconds.
    Attack: straight line to 1 in `a`. Decay: exponential towards `s`, 99% there after `d`.
    Release: exponential from wherever it was, 40 dB down after `r`. All times in seconds."""
    a_ = a + 1e-5
    up = (t / a_).clamp(0.0, 1.0)
    hold = s + (1 - s) * torch.exp(-LN100 * (t - a_).clamp_min(0.0) / (d + 1e-5))
    on = torch.where(t < a_, up, hold)
    tg = torch.minimum(t, gate)
    at_gate = torch.where(tg < a_, (tg / a_).clamp(0.0, 1.0), s + (1 - s) * torch.exp(-LN100 * (tg - a_).clamp_min(0.0) / (d + 1e-5)))
    rel = at_gate * torch.exp(-LN100 * (t - gate).clamp_min(0.0) / (r + 1e-5))
    return torch.where(t <= gate, on, rel) * (t >= 0)


FILTERS = ("lp12", "lp24", "bp12", "hp12")


def filter_response(f: torch.Tensor, fc: torch.Tensor, q, kind: str) -> torch.Tensor:
    """|H(f)| of a resonant filter with cutoff fc and resonance q (0.707 = flat). f and fc broadcast.
    The analogue prototype: what a synth's filter knob means, independent of the sample rate."""
    w = f / fc.clamp_min(1.0)
    den = torch.sqrt((1 - w * w) ** 2 + (w / q) ** 2 + 1e-12)
    if kind == "lp12":
        return 1.0 / den
    if kind == "lp24":
        return 1.0 / (den * den)
    if kind == "bp12":
        return (w / q) / den
    if kind == "hp12":
        return (w * w) / den
    raise ValueError(kind)


def stft_filter(x: torch.Tensor, H_fn, sr: int, n_fft: int = 1024, hop: int = 128) -> torch.Tensor:
    """A filter whose response moves in time: X(f, t) * H(f, t), resynthesised. H_fn(freqs (F,),
    frame_times (T,)) -> (B, F, T) magnitudes. (A zero-phase stand-in for a swept analogue filter.)"""
    X = stft(x, n_fft, hop)
    f = torch.fft.rfftfreq(n_fft, 1.0 / sr).to(x.device)
    ft = torch.arange(X.shape[-1], device=x.device) * hop / sr
    Y = X * H_fn(f, ft)
    return torch.istft(Y, n_fft, hop, window=hann(n_fft, x), center=True, length=x.shape[-1])


def reverb_ir(rt60, sr: int, seconds: float, seed: int, device) -> torch.Tensor:
    """Decaying white noise, 60 dB down after rt60 seconds, unit energy, starting 5 ms after the dry sound."""
    n = int(seconds * sr)
    t = torch.arange(n, device=device) / sr
    ir = noise((n,), seed, device) * torch.exp(-6.908 * t / rt60) * (t >= 0.005)
    return ir / torch.sqrt((ir * ir).sum() + 1e-9)


def convolve(x: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
    """(B, N) * (M,) -> (B, N): FFT convolution, cut to the input length."""
    n = x.shape[-1] + ir.shape[-1] - 1
    m = 1 << (n - 1).bit_length()
    y = torch.fft.irfft(torch.fft.rfft(x, m) * torch.fft.rfft(ir, m), m)
    return y[..., : x.shape[-1]]


def resample(x: torch.Tensor, sr_in: int, sr_out: int) -> torch.Tensor:
    if sr_in == sr_out:
        return x
    import torchaudio
    return torchaudio.functional.resample(x, sr_in, sr_out, lowpass_filter_width=32)
