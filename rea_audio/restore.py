"""Conservative repairs on an existing performance, separate from LMMS synthesis."""

from pathlib import Path
import tempfile

import numpy as np
import soundfile as sf

from .util import publish_folder, write_json


def _clicks(x):
    """Interpolate only very brief reversals surrounded by much quieter edges."""
    edges = np.diff(x)
    out = x.copy()
    count = 0
    # A click has two abrupt opposite edges. A lasting step or a pick
    # attack normally has an asymmetric edge and a continuing transient.
    for first in range(12, len(edges) - 15, 65536):
        stop = min(len(edges) - 15, first + 65536)
        a = edges[first:stop]
        proposals = np.zeros(len(a), dtype=bool)
        for n in (1, 2, 3):
            b = edges[first + n : stop + n]
            proposals |= (a * b < 0) & (abs(a + b) < 0.25 * abs(a)) & (abs(a) > 0.001)
        i = np.flatnonzero(proposals) + first
        if not len(i):
            continue
        width = 1 + np.argmin(abs(edges[i, None] + edges[i[:, None] + np.arange(1, 4)]), axis=1)
        context = np.column_stack(
            [edges[i[:, None] - np.arange(1, 13)], edges[(i + width)[:, None] + np.arange(1, 13)]]
        )
        peak = abs(edges[i])
        valid = (peak > 5 * abs(context).max(1)) & (peak > 12 * np.sqrt(np.mean(context**2, axis=1)))
        for j, n in zip(i[valid], width[valid]):
            # Preserve a steep but continuous run across the candidate.
            if abs(x[j + n + 1] - x[j]) > 0.22 * abs(edges[j]):
                continue
            out[j + 1 : j + n + 1] = np.linspace(x[j], x[j + n + 1], n + 2)[1:-1]
            count += 1
    return out, count


def _stationary(x, rate):
    """Find a DC bias or mains components with stable amplitude and phase."""
    seconds = len(x) // rate
    if seconds < 4:
        return 0.0, {}
    blocks = x[: seconds * rate].reshape(seconds, rate)
    means = blocks.mean(axis=1, dtype=float)
    dc = float(np.median(means))
    if abs(dc) < max(5e-4, 4 * np.median(abs(means - dc))):
        dc = 0.0
    if seconds < 8:
        return dc, {}
    # One-second blocks make every exact integer Hz bin phase comparable.
    bands = np.empty((seconds, 311), dtype=np.complex128)
    for i in range(0, seconds, 12):
        bands[i : i + 12] = np.fft.rfft(blocks[i : i + 12], axis=1)[:, :311] * (2 / rate)
    steady = np.median(bands.real, axis=0) + 1j * np.median(bands.imag, axis=0)
    lines = {}
    for fundamental in (50, 60):
        family = {}
        for hz in range(fundamental, 5 * fundamental + 1, fundamental):
            parts = bands[:, hz]
            coeff = steady[hz]
            # Repeating attacks can put an equally persistent line at every
            # second or fourth bin. Check the strongest neighbouring line.
            neighbours = hz + np.r_[-9:0, 1:10]
            floor = np.max(abs(steady[neighbours]))
            if abs(coeff) < max(0.00025, 6 * floor):
                continue
            if np.mean(abs(parts - coeff) < 0.35 * abs(coeff)) >= 0.8:
                family[hz] = coeff
        # One sustained note alone is insufficient evidence of electrical hum.
        if fundamental in family and len(family) >= 3:
            lines.update(family)
    return dc, lines


def repair(y, rate):
    if rate < 8000 or y.ndim != 2 or not len(y) or not np.isfinite(y).all():
        raise ValueError("Expected finite audio at 8 kHz or higher.")
    result = np.empty_like(y, dtype=np.float32)
    channels = []
    for i, x in enumerate(y.T):
        cleaned, count = _clicks(x)
        dc, lines = _stationary(cleaned, rate)
        if dc or lines:
            time = np.arange(rate) * (2 * np.pi / rate)
            cycle = np.full(rate, dc)
            for hz, coeff in lines.items():
                cycle += coeff.real * np.cos(hz * time) - coeff.imag * np.sin(hz * time)
            for start in range(0, len(x), rate):
                block = cleaned[start : start + rate]
                block -= cycle[: len(block)]
        result[:, i] = cleaned
        channels.append(dict(channel=i + 1, clicks=count, dc=dc, hum_hz=sorted(lines)))
    return result, channels


def write(src, folder):
    """Leave the source untouched, including when decoding or export fails."""
    src, folder = Path(src).absolute(), Path(folder).absolute()
    if folder.exists() or folder.is_symlink():
        raise ValueError("Choose a new folder for restoration.")
    original, rate = sf.read(src, always_2d=True, dtype="float32")
    cleaned, channels = repair(original, rate)
    removed = original - cleaned
    report = dict(
        sample_rate=rate,
        frames=len(original),
        channels=channels,
        peak_before=float(abs(original).max()),
        peak_after=float(abs(cleaned).max()),
        removed_rms=float(np.sqrt(np.mean(removed**2, dtype=float))),
    )
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
        staged = Path(temp) / "result"
        staged.mkdir()
        sf.write(staged / "Restored.wav", cleaned, rate, subtype="FLOAT")
        sf.write(staged / "Removed.wav", removed, rate, subtype="FLOAT")
        write_json(staged / "repairs.json", report)
        publish_folder(staged, folder)
    return report
