"""Numpy synthesizers for plumbing tests. Everything is deterministic (seeded) and known by
construction, so a test can say exactly what the right answer is.

These are plumbing tests only: a synthetic song proves the code paths connect and the arithmetic is
right, not that the readers work on real records (that is eval/'s job).
"""

from __future__ import annotations

import numpy as np

SR = 44100

QUALITY = {"maj": (0, 4, 7), "min": (0, 3, 7), "dim": (0, 3, 6), "aug": (0, 4, 8)}

# A minor, 4 chords, one per bar: Am - F - C - G  (i - VI - III - VII)
PROGRESSION_AM = [(9, "min"), (5, "maj"), (0, "maj"), (7, "maj")]


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def midi_hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def tone(hz: float, dur: float, sr: int = SR, harmonics=(1.0, 0.5, 0.25, 0.12), attack: float = 0.01,
         release: float = 0.05) -> np.ndarray:
    """Additive sine with a few harmonics and a short attack/release envelope."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    y = sum(a * np.sin(2 * np.pi * hz * (k + 1) * t) for k, a in enumerate(harmonics) if hz * (k + 1) < sr / 2)
    env = np.ones(n)
    na, nr = min(n, int(attack * sr)), min(n, int(release * sr))
    if na:
        env[:na] = np.linspace(0, 1, na)
    if nr:
        env[n - nr:] *= np.linspace(1, 0, nr)
    return (y * env).astype(np.float64)


def chord_track(progression, bar_s: float, n_bars: int, sr: int = SR, octave_root: int = 57) -> np.ndarray:
    """One chord per bar, cycling through `progression` [(root_pc, quality)]. Close voicing from the
    first root at or above `octave_root` (A3 by default)."""
    out = np.zeros(int(round(n_bars * bar_s * sr)) + sr)
    for i in range(n_bars):
        root_pc, q = progression[i % len(progression)]
        root = octave_root + (root_pc - octave_root) % 12
        a = int(round(i * bar_s * sr))
        for iv in QUALITY[q]:
            seg = tone(midi_hz(root + iv), bar_s, sr)
            out[a:a + len(seg)] += seg
    return out[: int(round(n_bars * bar_s * sr))] / 3.0


def bass_track(progression, bar_s: float, n_bars: int, sr: int = SR, low: int = 33) -> np.ndarray:
    """The chord root, one note per beat-pair (half notes), in the bass register (A1 = 33)."""
    out = np.zeros(int(round(n_bars * bar_s * sr)))
    for i in range(n_bars):
        root_pc, _ = progression[i % len(progression)]
        pitch = low + (root_pc - low) % 12
        for h in range(2):
            a = int(round((i + h / 2) * bar_s * sr))
            seg = tone(midi_hz(pitch), bar_s / 2 * 0.9, sr, harmonics=(1.0, 0.6, 0.3, 0.15), attack=0.005)
            out[a:a + len(seg)] += seg
    return out


def kick(sr: int = SR, dur: float = 0.35, f0: float = 150.0, f1: float = 45.0) -> np.ndarray:
    """Sine with an exponential pitch sweep f0 -> f1 and an exponential amplitude decay."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    f = f1 + (f0 - f1) * np.exp(-t / 0.03)
    ph = 2 * np.pi * np.cumsum(f) / sr
    return np.sin(ph) * np.exp(-t / 0.12)


def snare(sr: int = SR, dur: float = 0.18, seed: int = 1) -> np.ndarray:
    """Noise burst + 200 Hz tone, both decaying."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    noise = _rng(seed).standard_normal(n) * np.exp(-t / 0.05)
    body = np.sin(2 * np.pi * 200 * t) * np.exp(-t / 0.04)
    return 0.5 * noise + 0.6 * body


def hat(sr: int = SR, dur: float = 0.04, seed: int = 2) -> np.ndarray:
    """Closed hat: high-passed (7 kHz) noise, 40 ms."""
    from scipy.signal import butter, sosfilt
    n = int(dur * sr)
    t = np.arange(n) / sr
    sos = butter(6, 7000, btype="high", fs=sr, output="sos")
    x = sosfilt(sos, _rng(seed).standard_normal(n))
    return 0.6 * x * np.exp(-t / 0.012)


def place(buf: np.ndarray, x: np.ndarray, t: float, sr: int = SR, gain: float = 1.0) -> None:
    a = int(round(t * sr))
    if a >= len(buf):
        return
    m = min(len(x), len(buf) - a)
    buf[a:a + m] += gain * x[:m]


def drum_pattern(bpm: float, n_bars: int, sr: int = SR, bpb: int = 4) -> tuple[np.ndarray, dict]:
    """Rock beat: kick on 1 and 3, snare on 2 and 4, closed hat on every 8th.
    Returns (audio, {"kick": [t...], "snare": [...], "hat": [...]})."""
    beat = 60.0 / bpm
    total = n_bars * bpb * beat
    y = np.zeros(int(round(total * sr)) + sr)
    hits = {"kick": [], "snare": [], "hat": []}
    k, s, h = kick(sr), snare(sr), hat(sr)
    for bar in range(n_bars):
        for b in range(bpb):
            t = (bar * bpb + b) * beat
            if b % 2 == 0:
                place(y, k, t, sr, 0.9)
                hits["kick"].append(t)
            else:
                place(y, s, t, sr, 0.7)
                hits["snare"].append(t)
            for e in (0, 0.5):
                place(y, h, t + e * beat, sr, 0.35)
                hits["hat"].append(t + e * beat)
    return y[: int(round(total * sr))], hits


def click_track(bpm: float, n_bars: int, sr: int = SR, bpb: int = 4, start: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A click per beat, louder and higher on downbeats. Returns (audio, beat_times, downbeat_times)."""
    beat = 60.0 / bpm
    n = bpb * n_bars
    beats = start + np.arange(n) * beat
    downs = beats[::bpb]
    y = np.zeros(int(round((start + n * beat) * sr)) + sr)
    for i, t in enumerate(beats):
        acc = i % bpb == 0
        place(y, tone(1760 if acc else 880, 0.03, sr, harmonics=(1.0,), attack=0.001, release=0.02), t, sr,
              1.0 if acc else 0.5)
    return y[: int(round((start + n * beat) * sr))], beats, downs


def white(dur: float, sr: int = SR, seed: int = 3) -> np.ndarray:
    return 0.1 * _rng(seed).standard_normal(int(dur * sr))


def pink(dur: float, sr: int = SR, seed: int = 4) -> np.ndarray:
    """1/f noise by shaping a white spectrum."""
    n = int(dur * sr)
    X = np.fft.rfft(_rng(seed).standard_normal(n))
    f = np.arange(len(X))
    X[1:] /= np.sqrt(f[1:])
    y = np.fft.irfft(X, n)
    return 0.1 * y / (np.abs(y).max() + 1e-12)


def lowpassed_noise(dur: float, cutoff: float = 16000.0, sr: int = SR, seed: int = 5) -> np.ndarray:
    """Pink-ish noise with a brick-wall cut at `cutoff`, the way an MP3 encoder leaves it."""
    n = int(dur * sr)
    X = np.fft.rfft(_rng(seed).standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / sr)
    X[1:] /= np.sqrt(f[1:] / 100.0)
    X[f > cutoff] = 0
    y = np.fft.irfft(X, n)
    return 0.1 * y / (np.abs(y).max() + 1e-12)


def chroma_vec(pcs, weights=None) -> np.ndarray:
    v = np.zeros(12)
    for i, pc in enumerate(pcs):
        v[pc % 12] += 1.0 if weights is None else weights[i]
    return v


def song(bpm: float = 120.0, n_bars: int = 16, sr: int = SR, progression=PROGRESSION_AM) -> dict:
    """A small synthetic song: drums + bass + chords, 4/4. Returns the layers, the mix, and the truth."""
    bar_s = 4 * 60.0 / bpm
    dr, hits = drum_pattern(bpm, n_bars, sr)
    bs = bass_track(progression, bar_s, n_bars, sr)
    ch = chord_track(progression, bar_s, n_bars, sr)
    n = min(len(dr), len(bs), len(ch))
    layers = {"drums": 0.5 * dr[:n], "bass": 0.35 * bs[:n], "other": 0.35 * ch[:n]}
    mixd = sum(layers.values())
    peak = np.abs(mixd).max()
    if peak > 0.95:
        layers = {k: v * 0.95 / peak for k, v in layers.items()}
        mixd = sum(layers.values())
    beats = np.arange(n_bars * 4) * 60.0 / bpm
    return {"sr": sr, "layers": layers, "mix": mixd, "beats": beats, "downbeats": beats[::4],
            "hits": hits, "bar_s": bar_s, "roots": [progression[i % len(progression)][0] for i in range(n_bars)]}
