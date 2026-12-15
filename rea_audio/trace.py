"""Search a local recording for a pitched phrase at different keys and speeds."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import tempfile

import numpy as np
import soundfile as sf
from scipy import fft, ndimage, signal

from .util import decode, publish_folder, write_json, write_text

RATE = 22050
HOP = 882  # one frame every 40 ms


def chroma(y):
    """Pool interpolated spectral peaks by pitch class, with limited memory."""
    size = 4096
    window = signal.windows.hann(size).astype("f")
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, size // 2), size)[::HOP]
    out = np.zeros((len(frames), 12), "f")
    for start in range(0, len(frames), 256):
        power = abs(fft.rfft(frames[start : start + 256] * window))[:, :690]
        i, k = np.nonzero(
            (power[:, 15:-1] > power[:, 14:-2]) & (power[:, 15:-1] >= power[:, 16:])
        )
        k += 15
        left, peak, right = power[i, k - 1], power[i, k], power[i, k + 1]
        offset = 0.5 * (right - left) / np.maximum(1e-8, 2 * peak - right - left)
        pitch = 69 + 12 * np.log2((k + offset) * RATE / (440 * size))
        key = np.floor(pitch).astype(int)
        # A little compression lets an inner voice survive under the bass.
        weight = peak**0.8
        np.add.at(out, (start + i, key % 12), weight * (1 - (pitch - key)))
        np.add.at(out, (start + i, (key + 1) % 12), weight * (pitch - key))
    out -= out.mean(axis=1, keepdims=True)
    level = np.linalg.norm(out, axis=1, keepdims=True)
    out /= np.maximum(level, max(1e-6, np.percentile(level, 95) * 0.06))
    return ndimage.gaussian_filter1d(out, 0.68, axis=0)


def _energy(features, n):
    # Energy after subtracting each pitch class's own local mean. A static
    # chord by itself is poor evidence of two phrases following one another.
    total = np.vstack((np.zeros(12), np.cumsum(features, 0, dtype=float)))
    square = np.r_[0, np.cumsum((features**2).sum(1), dtype=float)]
    return square[n:] - square[:-n] - ((total[n:] - total[:-n]) ** 2).sum(1) / n


def _pulse(y):
    # Measure transients at about 5 ms resolution without assuming a drum kit.
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, 256), 512)[::110]
    s = abs(fft.rfft(frames * signal.windows.hann(512).astype("f")))[:, 2:162]
    bands = np.sqrt(np.sum(s.reshape(len(s), 32, 5) ** 2, axis=-1))
    energy = np.log1p(bands / max(1e-6, np.percentile(bands, 90) * 0.14))
    flux = np.maximum(0, np.diff(energy, n=1, axis=0, prepend=energy[:1])).sum(1)
    flux = ndimage.gaussian_filter1d(flux, 1.7)
    return flux - ndimage.gaussian_filter1d(flux, 12)


def _timing(pulse, track, a, b, lower, upper):
    """Fine-tune the first and last beats independently within two chroma hops."""
    base = max(a - HOP * 2, lower)
    env = _pulse(track[base : min(b + HOP * 2, upper)])
    shifts = np.arange(-16, 17) * 110
    pairs = np.array(
        [
            (a + x, b + y)
            for x in shifts
            for y in shifts
            if a + x >= lower and b + y <= upper
        ]
    )
    times = (
        np.linspace(pairs[:, 0] - base, pairs[:, 1] - base, len(pulse), axis=1) / 110
    )
    envelopes = np.interp(times, np.arange(len(env)), env)
    norm = np.linalg.norm(envelopes, axis=1) * np.linalg.norm(pulse)
    corr = np.einsum("ij,j->i", envelopes, pulse) / np.maximum(1e-8, norm)
    best = int(np.argmax(corr))
    initial = int(np.argmin(((pairs - [a, b]) ** 2).sum(1)))
    # Many recordings share a beat. Leave the pitch result alone unless a
    # clearer transient alignment is nearby.
    if corr[best] < max(0.28, corr[initial] + 0.04):
        best = initial
    return int(pairs[best, 0]), int(pairs[best, 1]), round(float(corr[best]), 4)


def search(phrase, track, *, exclude=None, count=4):
    """Score all valid offsets. Circular correlation in pitch, linear in time."""
    if not 2 * RATE <= len(phrase) <= 20 * RATE:
        raise ValueError("Choose a phrase between 2 and 20 seconds.")
    if not len(track) or not np.isfinite(phrase).all() or not np.isfinite(track).all():
        raise ValueError("Expected finite audio in both recordings.")
    query = chroma(phrase)
    if _energy(query, len(query))[0] < 0.055 * len(query):
        raise ValueError("Choose a phrase with clearer changes in pitch.")
    features = chroma(track)
    shape = (fft.next_fast_len(len(features)), 12)
    spectrum = fft.rfft2(features, s=shape)
    hits = []
    times = np.arange(len(query))
    # The grid includes a 1:1 comparison rounded to the nearest hop.
    for hops in np.unique(
        np.rint(len(phrase) / HOP * np.linspace(0.72, 1.36, 65)).astype(int)
    ):
        n = hops + 1
        if n > len(features):
            break
        grid = np.linspace(0, len(phrase) / HOP, n)
        q = np.array([np.interp(grid, times, band) for band in query.T], "f").T
        q -= q.mean(0)
        corr = fft.irfft2(spectrum * fft.rfft2(q, s=shape).conj(), s=shape)[
            : len(features) - hops
        ]
        energy = _energy(features, n)
        corr /= np.sqrt(np.maximum(0.035 * n, energy[:, None]) * (q**2).sum())
        peak = corr.max(1)
        candidates = np.where(
            (peak == ndimage.maximum_filter1d(peak, hops)) & (peak > 0.17)
        )[0]
        for i in candidates:
            start, end = int(i) * HOP, (int(i) + int(hops)) * HOP
            if exclude is not None and start < exclude + len(phrase) and end > exclude:
                continue
            shift = (int(corr[i].argmax()) + 6) % 12 - 6
            hits.append((float(peak[i]), start, end, shift))
    found = []
    pulse = _pulse(phrase)
    occupied = [] if exclude is None else [(exclude, exclude + len(phrase))]
    for score, a, b, shift in sorted(hits, reverse=True):
        if any(a < end and b > start for start, end in occupied):
            continue
        lower = max((end for _, end in occupied if end <= a), default=0)
        upper = min((start for start, _ in occupied if start >= b), default=len(track))
        a, b, attack = _timing(pulse, track, a, b, lower, upper)
        occupied.append((a, b))
        found.append((score, a, b, shift, attack))
        if len(found) == count:
            break
    return [
        dict(
            start=round(a / RATE, 3),
            end=round(b / RATE, 3),
            semitones=shift,
            duration_ratio=round((b - a) / len(phrase), 4),
            correlation=round(score, 4),
            attack_correlation=attack,
        )
        for score, a, b, shift, attack in found
    ]


def _align(x, length, shift):
    """Move the cue to the candidate's pitch and duration for listening only."""
    from librosa.effects import time_stretch

    # Compensate the pitch shift's speed change with one time stretch.
    frames = round(length * 2 ** (shift / 12))
    adjusted = (
        time_stretch(x, rate=len(x) / frames, n_fft=1024)
        if abs(frames - len(x)) > HOP // 2
        else x
    )
    return signal.resample(adjusted, length)


def _clip(y):
    """Short fades and preview gain only. Keep the dynamics within the phrase."""
    x = y.copy()
    fade = np.linspace(0, 1, 160)
    x[:160] *= fade
    x[-160:] *= fade[::-1]
    x *= min(0.12 / max(1e-7, np.std(x)), 0.88 / max(1e-7, abs(x).max()))
    raw = io.BytesIO()
    sf.write(raw, x, RATE, format="WAV", subtype="PCM_16")
    return base64.b64encode(raw.getvalue()).decode("ascii")


def write(src, target, folder, *, start=0.0, length=None):
    if folder.exists() or folder.is_symlink():
        raise ValueError("Choose a new output folder for the phrase search.")
    if not src.is_file() or not target.is_file():
        raise ValueError(
            "Choose local audio files for the phrase and search recording."
        )
    if (
        not np.isfinite(start)
        or start < 0
        or (length is not None and not 2 <= length <= 20)
    ):
        raise ValueError("Use a nonnegative start and a duration from 2 to 20 seconds.")
    same = src.samefile(target)
    recording = decode(src, sr=RATE, mono=True)
    at = round(start * RATE)
    stop = at + (
        round(length * RATE)
        if length is not None
        else min(8 * RATE, len(recording) - at)
    )
    if stop > len(recording) or stop <= at:
        raise ValueError("The phrase falls outside the recording.")
    phrase = recording[at:stop]
    track = recording if same else decode(target, sr=RATE, mono=True)
    matches = search(phrase, track, exclude=at if same else None)
    if not matches:
        raise ValueError(
            "No usable comparison found. Try a different phrase or a longer recording."
        )
    report = dict(
        query=src.name,
        target=target.name,
        start=round(at / RATE, 4),
        duration=round(len(phrase) / RATE, 4),
        matches=matches,
        interpretation="Each result is a possible resemblance. Shifts and durations map query to target. "
        "Correlation measures pitch movement, not the probability of sampling.",
    )
    previews = []
    for row in matches:
        y = track[round(row["start"] * RATE) : round(row["end"] * RATE)]
        previews.append([_clip(y), _clip(_align(phrase, len(y), row["semitones"]))])
    data = json.dumps(dict(**report, cue=_clip(phrase), previews=previews)).replace(
        "<", "\\u003c"
    )
    page = Path(__file__).with_name("trace.html").read_text(encoding="utf8")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
        stage = Path(temp) / "trace"
        stage.mkdir()
        write_json(stage / "matches.json", report)
        write_text(stage / "Trace.html", page.replace("__DATA__", data))
        publish_folder(stage, folder)
    return report
