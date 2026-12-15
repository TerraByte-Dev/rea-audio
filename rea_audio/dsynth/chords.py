"""Extract simultaneous chord tones from the part left behind a melody."""

from __future__ import annotations

import numpy as np
from scipy import ndimage, signal

from ..util import SR
from . import native


def _peaks(spec, size, low, high):
    """Accumulate peaks, not individual bins. A broad peak is still one tone."""
    y = spec[:, : round(size * 5600 / SR)]
    bins = ndimage.maximum_filter1d(y, 3, axis=1)
    frames, idx = np.nonzero((y == bins) & (y > y.max(axis=1, keepdims=True) * 0.038))
    ok = (idx > 2) & (idx < y.shape[1] - 1)
    frames, idx = frames[ok], idx[ok]
    a, b, c = np.log(y[frames, idx + np.arange(-1, 2)[:, None]] + 1e-12)
    delta = np.clip(0.5 * (a - c) / np.minimum(a - 2 * b + c, -1e-7), -0.5, 0.5)
    keys = native._key((idx + delta) * SR / size)
    nearest = np.rint(keys).astype(int)
    spectrum = np.zeros((len(y), high - low + 1), np.float32)
    ok = (nearest >= low) & (nearest <= high)
    np.add.at(spectrum, (frames[ok], nearest[ok] - low), y[frames[ok], idx[ok]] ** 2)
    return np.sqrt(spectrum)


def _decompose(spectrum, first, low, count):
    """Learn the overtone stack, then let simultaneous pitches share a peak.

    Multiplicative nonnegative updates explain an overtone with its lower
    fundamental when possible, while leaving unrelated peaks independent.
    """
    offsets = np.rint(12 * np.log2(np.arange(1, 10))).astype(int)
    n, bands = spectrum.shape
    lead = np.clip(np.rint(first).astype(int) - low, 0, count - 1)
    fundamental = spectrum[np.arange(n), lead]
    strongest = fundamental > max(1e-8, np.percentile(fundamental, 68))
    partials = 1 / np.arange(1, 10, dtype=float)
    if strongest.any():
        y = spectrum[np.flatnonzero(strongest)[:, None], lead[strongest, None] + offsets]
        ratios = np.median(y / np.maximum(y[:, :1], 1e-7), axis=0)
        partials = 0.17 * partials + 0.83 * np.minimum(ratios, 1.25)
    basis = np.zeros((bands, count), np.float32)
    for h, v in zip(offsets, partials):
        basis[np.arange(count) + h, np.arange(count)] = v
    surface = ndimage.gaussian_filter1d(spectrum, 0.38, axis=1)
    rhs = surface @ basis
    norm = basis.T @ basis
    active = spectrum[:, :count].copy()
    penalty = 0.035 * spectrum.max(axis=1, keepdims=True)
    for _ in range(6):
        active *= rhs / np.maximum(active @ norm + penalty, 1.0e-9)
    return active


def accompaniment(spec, pitch, rows, bpm, size, step):
    """Return polyphonic backing notes with independent starts and releases.

    The melody already owns all its pitch slides. Chords use plain keys so
    that a MIDI pitch wheel cannot bend an unrelated overlapping note.
    """
    low, high = 40, 86
    count = high - low + 1
    peaks = _peaks(spec, size, low, high + 40)
    active = _decompose(peaks, pitch, low, count)
    duration = step * 60 / (48 * bpm)
    keys = np.arange(low, high + 1)
    owner = np.zeros(len(pitch), bool)
    for t, n, *_ in rows:
        owner[t // step : (t + n) // step] = True
    other = active.copy()
    other[owner[:, None] & (np.abs(pitch[:, None] - keys[None, :]) < 1.65)] = 0
    local = active.max(axis=1, keepdims=True)
    other[other < 0.146 * local] = 0
    # Keep each note as long as the same pitch remains audible, even while
    # a new chord member becomes the loudest pitch.
    longest = max(2, round(0.05 / duration))
    smallest = max(3, round(0.098 / duration))
    amp = ndimage.gaussian_filter1d(other, 0.021 / duration, axis=0)
    top = max(1.0e-6, np.percentile(local, 98))
    threshold = max(0.07 * top, np.percentile(amp, 99.7) * 0.12)
    mask = amp >= np.maximum(threshold, np.partition(amp, -4, axis=1)[:, -4, None])
    mask = ndimage.binary_closing(mask, structure=np.ones((longest, 1)), border_value=0)
    events = []
    for col, k in enumerate(keys):
        delta = np.diff(mask[:, col].astype(int), prepend=0, append=0)
        for begin, end in zip(np.where(delta > 0)[0], np.where(delta < 0)[0]):
            if end - begin < smallest:
                continue
            level = amp[:, col]
            valleys = signal.find_peaks(-level[begin:end], prominence=top * 0.135, distance=smallest)[0] + begin
            cuts = [begin]
            for pos in valleys:
                if (
                    pos - cuts[-1] >= smallest
                    and end - pos >= smallest
                    and level[pos] < 0.46 * level[pos : pos + smallest].max()
                ):
                    cuts.append(pos)
            for a, b in zip(cuts, cuts[1:] + [end]):
                strength = np.sqrt(np.mean(level[a:b] ** 2)) / top
                events.append(
                    (
                        int(a * step),
                        int((b - a) * step),
                        int(k),
                        int(np.clip(round(132 * strength**0.79), 6, 146)),
                        [],
                    )
                )
    return sorted(events), np.linalg.norm(amp, axis=1)
