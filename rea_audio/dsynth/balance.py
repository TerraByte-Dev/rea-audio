"""Fit a moving EQ to generated instruments. Only band energies cross from the reference."""

from functools import lru_cache
import numpy as np
from scipy import fft
from .performance import RATE, _window, _frames, _add


@lru_cache
def _filters(size, bands):
    frequencies = fft.rfftfreq(size, 1 / RATE)
    pos = np.log1p(frequencies / 1450) * ((bands - 1) / np.log1p(RATE / 2900))
    f = np.maximum(0, 1 - abs(np.arange(bands)[:, None] - pos)).astype("f")
    return f


def _energy(x, size, hop, bank):
    waves = _frames(x, size, hop)
    window = _window(size)
    return np.vstack([(abs(fft.rfft(waves[i : i + 256] * window)) ** 2) @ bank.T for i in range(0, len(waves), 256)])


def _apply(x, curves, size, hop, bank):
    waves = _frames(x, size, hop)
    dest = np.empty_like(waves)
    window = _window(size)
    for i in range(0, len(waves), 256):
        sl = slice(i, i + 256)
        z = fft.rfft(waves[sl] * window)
        z *= curves[sl] @ bank
        dest[sl] = fft.irfft(z) * window
    return _add(dest, hop, len(x)) * (8 * hop / (3 * size))


def refine(parts, reference, iterations=2):
    """Match tone on the synth bus before reducing it to a reusable patch bank.
    All instruments share the same stereo-linked EQ. No voice can acquire a
    source waveform through a gain correction.
    """
    size, hop = 3072, 768
    bank = _filters(size, 142)
    power = _energy(reference.mean(1), size, hop, bank)
    floor = max(1e-9, power.max() * 1e-7)
    for _ in range(iterations):
        dry = _energy(sum(parts.values()).mean(1), size, hop, bank)
        target = power * (dry.sum() / max(power.sum(), floor))
        curves = np.sqrt((target + floor) / (dry + floor))
        curves = np.clip(curves, 0.29, 3.5).astype("f")
        for x in parts.values():
            for ch in range(2):
                x[:, ch] = _apply(x[:, ch], curves, size, hop, bank)
    return parts
