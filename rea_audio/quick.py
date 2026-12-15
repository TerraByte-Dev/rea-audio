"""Local, model-free first pass for beat-led music. Components add back to the mix.

A shared mask for both stereo channels preserves phase and panorama. The time
axis is blocked with context so a four-minute stereo file fits on a laptop.
"""

from __future__ import annotations

import numpy as np
import soundfile as sf
from scipy import fft, ndimage, signal

from .util import SR, log, r, write_json


def pulse(y, sr=SR):
    """Estimate a steady pulse and bar phase from onsets. Abstain on weak periodicity."""
    fail = {"beats": [], "downbeats": [], "model": "spectral flux"}
    if len(y) < sr * 4:
        return fail
    # 100 frames/s. Positive spectral changes with some compression favour
    # musical attacks over differences in loudness between sections.
    x = signal.resample_poly(y, 8000, sr)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, 160), 320)[::80]
    mag = np.abs(fft.rfft(frames * np.hanning(320).astype("f")))
    delta = np.maximum(0, np.diff(np.log1p(mag * 4), axis=0, prepend=0))
    curve = delta.mean(1)
    bass = delta[:, :7].mean(1)
    curve = np.maximum(0, curve - ndimage.uniform_filter1d(curve, 17) * 0.7)
    centered = curve - curve.mean()
    ac = signal.correlate(centered, centered, method="fft")[len(curve) - 1 :]
    if ac[0] < 1e-7:
        return fail
    ac /= ac[0]
    # Score the fundamental and longer intervals, zooming to fractional frames.
    periods = np.arange(6000 / 190, 6000 / 70, 0.01)
    prior = np.exp(-0.5 * (np.log2(6000 / periods / 119) / 1.35) ** 2)
    indices = np.arange(len(ac))
    score = sum(np.interp(k * periods, indices, ac, right=0) / np.sqrt(k) for k in range(1, min(17, len(ac) // 80)))
    period = periods[np.argmax(score * prior)]
    if np.interp(period, indices, ac) < 0.095 or np.max(score) < 0.35:
        return fail
    # Re-estimate the period across the whole song so a rounded BPM never
    # accumulates several beats of drift. Retain the best supported phase.
    times = signal.find_peaks(curve, distance=9, height=np.percentile(curve, 78))[0]
    if len(times) < 6:
        return fail
    trials = np.arange(period - 0.65, period + 0.65, min(0.02, period / len(curve) * 0.6))
    weights = curve[times] + 0.25 * bass[times]
    strengths = []
    for block in np.array_split(trials, 1 + len(trials) // 100):
        vector = np.exp(2j * np.pi * times / block[:, None])
        strengths.extend(abs((vector * weights).sum(1)) + 0.5 * abs((vector**2 * weights).sum(1)))
    period = trials[np.argmax(strengths)]
    hist = np.bincount(np.rint(times % period).astype(int), weights=weights, minlength=round(period))
    phase = np.argmax(ndimage.gaussian_filter1d(hist, 1.8, mode="wrap"))
    beats = np.arange(phase - period, len(curve), period)
    beats = beats[beats >= -3]
    if len(beats) < 5:
        return fail
    strength = ndimage.maximum_filter1d(curve + 0.8 * bass, 7)
    hit = strength[np.clip(np.rint(beats).astype(int), 0, len(strength) - 1)]
    # Prefer the first attack when successive beats have comparable accents.
    votes = [np.mean(hit[j::4]) for j in range(4)]
    start = 0 if votes[0] > 0.82 * max(votes) or beats[0] <= 3 else int(np.argmax(votes))
    if abs(beats[0]) <= 3:
        beats[0] = 0
    return {
        "beats": (beats / 100).round(6).tolist(),
        "downbeats": (beats[start::4] / 100).round(6).tolist(),
        "model": "spectral flux (steady 4/4 estimate)",
        "periodicity": r(np.interp(period, indices, ac)),
    }


def split(y, folder):
    """Write complementary transient, low harmonic and upper harmonic stereo estimates."""
    import contextlib

    folder.mkdir(parents=True, exist_ok=True)
    size, step = 2048, 512
    block = step * 640
    opts = dict(nperseg=size, noverlap=size - step, fs=SR)
    with contextlib.ExitStack() as stack:
        files = [
            stack.enter_context(
                sf.SoundFile(folder / f"{name}.wav", mode="w", samplerate=SR, channels=2, subtype="FLOAT")
            )
            for name in ("drums", "bass", "other")
        ]
        for i in range(0, len(y), block):
            a, b = max(0, i - 32 * step), min(len(y), i + block + 32 * step)
            f, _, z = signal.stft(y[a:b].T, **opts)
            m = np.mean(abs(z), axis=0)
            # Compare horizontal (sustained) and vertical (transient) medians.
            h = ndimage.median_filter(m, size=(1, 19))
            p = ndimage.median_filter(m, size=(9, 1))
            percussive = p**2 / (p**2 + h**2 + 1e-15)
            # Preserve a pitched line under 160 Hz even when a kick coincides.
            low = (1 / (1 + (f / 165) ** 8)).astype("f")[:, None]
            parts = []
            for mask in (percussive, (1 - percussive) * low):
                _, audio = signal.istft(z * mask, **opts)
                parts.append(audio.T[i - a : min(i + block, b) - a])
            parts.append(y[i : i + block] - parts[0] - parts[1])
            for file, data in zip(files, parts):
                file.write(data)


def note_chroma(bass, lead, length):
    """Vote once per sounding part, so loud kicks and overtones don't swamp the key."""
    dt = 0.04
    n = int(np.ceil(length / dt))
    low, high = np.zeros((2, 12, n))
    for notes, target in ((bass, low), (lead, high)):
        for event in notes["notes"]:
            i, j = round(event["start"] / dt), round(event["end"] / dt)
            target[event["pitch"] % 12, i:j] += event["vel"] / 100
    return low + high, dt, low


def pitches(y, sr, bass=False, tuning=0):
    """Strongest stable spectral ridge, with sub-bin peak interpolation and a silence gate."""
    x = signal.resample_poly(y, 8000, sr)
    size, hop = (1024 if bass else 640), 160
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, size // 2), size)[::hop]
    lo, hi = (8, 46) if bass else (44, 310)
    lines, amps = [], []
    for block in np.array_split(frames, 1 + len(frames) // 512):
        m = abs(fft.rfft(block * np.hanning(size).astype("f"), n=2048))[:, : hi + 1]
        k = lo + np.argmax(m[:, lo:hi], axis=1)
        a, b, c = np.log(np.maximum(1e-8, m[np.arange(len(k)), k + np.arange(-1, 2)[:, None]]))
        peak = k + np.clip(0.5 * (a - c) / np.minimum(a - 2 * b + c, -1e-6), -0.5, 0.5)
        lines.extend(69 + 12 * np.log2(peak * 8000 / 2048 / 440) - tuning / 100)
        amps.extend(np.exp(b))
    pitch = np.rint(ndimage.median_filter(lines, size=3)).astype(int)
    amps = np.array(amps)
    ref = max(0.005, np.percentile(amps, 95))
    pitch[amps < max(0.005, ref * (0.14 if bass else 0.21))] = 0
    events = []
    edges = np.r_[0, np.flatnonzero(np.diff(pitch)) + 1, len(pitch)]
    for i, j in zip(edges, edges[1:]):
        if not pitch[i] or j - i < (5 if bass else 4):
            continue
        start, end = max(0, i - 0.5) * 0.02, min(len(y) / sr, (j - 0.5) * 0.02)
        v = float(np.max(amps[i:j]) / ref)
        event = dict(pitch=int(pitch[i]), start=r(start), end=r(end), vel=min(120, round(40 + 55 * v)))
        if not bass:
            event.update(part="lead")
        events.append(event)
    keys = [n["pitch"] for n in events]
    return {
        "notes": events,
        "n": len(events),
        "by": "dominant spectral peak~",
        "range": [min(keys), max(keys)] if keys else None,
    }


def prepare(work, state, y):
    log("-> quick music pass · estimating pulse and three overlapping sound components")
    beats = pulse(y.mean(1))
    if not beats["beats"]:
        raise ValueError("No clear steady pulse. Quick mode is for beat-led music. Use the full run for this clip.")
    write_json(work / "beats.json", beats)
    split(y, work / "stems")
    state["kind_hint"] = dict(
        kind="song", pulse="steady", why="quick music pass, spectral onset periodicity and a 4/4 assumption"
    )
