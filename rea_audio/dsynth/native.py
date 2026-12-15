"""Learn controls for native LMMS oscillators. No source samples enter a preset."""

from __future__ import annotations

import base64
import xml.etree.ElementTree as ET

import numpy as np
from scipy import fft, ndimage

from ..remake import lmms_instruments as li
from .performance import RATE

FFT = 4096
STEP = 2


def spectra(x, doc, width=3000):
    """Short-time RMS amplitudes, centered on a two-tick grid."""
    if x.ndim == 2:
        x = x.mean(1)
    tick = RATE * 60 / (48 * doc["bpm"])
    centers = np.arange(0, len(x) - doc["start"] * RATE, tick * STEP) + doc["start"] * RATE
    src = np.pad(x, width // 2)
    windows = np.lib.stride_tricks.sliding_window_view(src, width)
    taper = np.hanning(width).astype("f")
    taper *= (2 / (FFT * np.sum(taper**2))) ** 0.5
    frames = np.rint(centers).astype(int).clip(0, len(x))
    return np.vstack([abs(fft.rfft(windows[frames[i : i + 256]] * taper, FFT)) for i in range(0, len(frames), 256)])


def _hz(m):
    return 440 * 2 ** ((m - 69) / 12)


def _key(f):
    return 69 + 12 * np.log2(f / 440)


def _pitch(spec, key, bass):
    """Follow the harmonic stack within the key's neighborhood. Penalize octave jumps."""
    n = len(key)
    pitch = np.arange(20 if bass else 45, 62 if bass else 98, 0.1)
    hz = _hz(pitch)
    cost = np.zeros((n, len(hz)), "f")
    for h, weight in enumerate(([1, 0.11, 0.13, 0.06, 0.06] if bass else [1, 0.64, 0.46, 0.38, 0.34, 0.27, 0.23]), 1):
        idx = hz * h * FFT / RATE
        i = idx.astype(int).clip(0, spec.shape[1] - 2)
        frac = (idx - i).clip(0, 1).astype("f")
        cost += weight * (spec[:, i] * (1 - frac) + spec[:, i + 1] * frac)
    cost /= np.maximum(cost.max(axis=1, keepdims=True), 0.002)
    cost -= np.minimum(abs(key[:, None] - pitch[None, :]) * (0.039 if bass else 0.108), 0.83)
    best = pitch[np.argmax(cost, axis=1)]
    if bass:
        # Peak interpolation matters in the sub register, where a single
        # analysis bin can cover several neighboring keys.
        i = np.rint(_hz(best) * FFT / RATE).astype(int).clip(2, spec.shape[1] - 3)
        grid = i[:, None] + np.arange(-1, 2)
        j = grid[np.arange(n), np.argmax(np.take_along_axis(spec, grid, axis=1), axis=1)]
        a, b, c = np.log(np.take_along_axis(spec, j[:, None] + np.arange(-1, 2), axis=1) + 1e-9).T
        frac = np.clip(0.5 * (c - a) / np.maximum(0.00001, 2 * b - a - c), -0.5, 0.5)
        precise = _key((j + frac) * RATE / FFT)
        best = np.where(abs(precise - best) < 2.2, precise, best)
    best = ndimage.median_filter(best, 3)
    return best


def _profile(spec, pitch, bass):
    """Fit one harmonic series across strong notes, allowing for detuned unison."""
    f = _hz(pitch)
    h = np.arange(1, min(88, int(15600 / np.median(f))) + 1)
    power = np.cumsum(spec**2, axis=1)
    center = f[:, None] * h
    radius = np.minimum(0.39 * f[:, None], np.maximum(29, center * 0.021))

    def bins(freq):
        return np.take_along_axis(power, np.rint(freq * FFT / RATE).astype(int).clip(0, power.shape[1] - 1), axis=1)

    energy = np.sqrt(np.maximum(0, bins(center + radius) - bins(center - radius)))
    strength = energy[:, 0]
    valid = strength >= np.percentile(strength, 70)
    mag = np.median(energy[valid], axis=0)
    mag /= max(mag[0], 0.00001)
    mag = np.clip(mag, 0, 1.25)
    if bass:
        mag[1:] *= np.minimum(1, 28 / h[1:]) ** 1.6
    else:
        mag[1:] *= np.minimum(1, 12 / h[1:]) ** 0.75
    return mag


def _wave(levels, phase):
    # A harmonic series in the native Watsyn drawing grid, built without sample phase.
    t = np.arange(220) / 220
    k = np.arange(1, len(levels) + 1)
    theta = phase * k * (k - 1) + phase * 2.1
    y = np.sin(2 * np.pi * t[:, None] * k + theta) @ levels
    y /= max(abs(y).max(), 1e-6)
    return base64.b64encode(y.astype("<f").tobytes()).decode("ascii")


def track(name, volume):
    tr = ET.Element("track", type="0", name=name, muted="0", solo="0")
    it = ET.SubElement(
        tr,
        "instrumenttrack",
        vol=li._f(volume),
        basenote="57",
        pitchrange="2",
        pitch="0",
        pan="0",
        usemasterpitch="1",
        fxch="0",
    )
    return tr, it


def oscillator(name, levels, bass):
    tr, it = track(name, 105 if bass else 99)
    synth = ET.SubElement(it, "instrument", name="watsyn")
    w = ET.SubElement(
        synth, "watsyn", amod="0", bmod="0", abmix="0", envAmt="0", xtalk="0", envAtt="0", envHold="0", envDec="130"
    )
    if bass:
        voices = [(92, 0, 0, 8, 0.0), (38, 0, 0, 8, 0.15), (92, 0, 0, 8, 0.0), (38, 0, 0, 8, 0.15)]
    else:
        voices = [(164, 0, 0, 8, 0.052), (75, 13, -9, 8, 0.34), (73, -13, 15, 8, -0.08), (57, 4, -5, 4, 0.73)]
    for i, (k, (vol, left, right, mult, phase)) in enumerate(zip(("a1", "a2", "b1", "b2"), voices)):
        mag = levels.copy()
        if bass and i % 2:
            mag[0] *= 0.38
            mag[1:] *= 1.65
        elif not bass:
            mag[1:] *= 1.15
            mag[5:] *= 1.25
            if i == 3:
                mag = np.array([0.22, 1.0, 0.065, 0.50, 0.055, 0.28, 0.028, 0.23, 0.025, 0.22, 0.03, 0.19])
            elif i:
                mag[0] *= 0.46
        for control, value in dict(
            vol=vol, ltune=left, rtune=right, mult=mult, pan=0, wave=_wave(mag, phase)
        ).items():
            w.set(k + "_" + control, str(value))
    it.append(
        li.patch_envelopes(
            dict(
                attack_ms=2 if bass else 5,
                decay_ms=165,
                sustain=0.86 if bass else 0.82,
                release_ms=36 if bass else 68,
                cutoff_hz=3250 if bass else 12900,
                resonance=0.72,
            )
        )
    )
    return tr


def melody(spec, part, bass=False):
    """Piano-roll keys, velocity, gate and relative pitch. Bends stay on their note."""
    keys = np.zeros(len(spec))
    notes = part["notes"]
    for i, (t, length, key, vel) in enumerate(notes):
        end = notes[i + 1][0] if i + 1 < len(notes) else t + length
        keys[t // STEP : min(t + 48, end) // STEP] = key
    pitch = _pitch(spec, keys, bass)
    active = np.flatnonzero(keys > 0)
    levels = _profile(spec[active], pitch[active], bass)
    amp = np.sqrt(np.sum(spec[:, : 14 if bass else 1200] ** 2, axis=1))
    anchor = max(0.001, np.percentile(amp, 97))
    rows = []
    for i, (t, length, key, vel) in enumerate(notes):
        stop = notes[i + 1][0] if i + 1 < len(notes) else t + length
        gap = min(48, stop - t)
        sl = slice(t // STEP, (t + gap + 1) // STEP)
        a = amp[sl]
        if not len(a) or a.max() < anchor * 0.018:
            continue
        good = np.flatnonzero(a >= max(0.12 * a.max(), 0.012 * anchor))
        n = min(gap, max(length, int(good[-1] * STEP) + (1 if bass else -2)))
        curve = pitch[sl] - key
        onset = good[0]
        curve[:onset] = curve[onset]
        curve[good[-1] + 1 :] = curve[good[-1]]
        curve = np.clip(curve, -11.9, 11.9)
        if bass and abs(np.median(curve)) > 2.5:
            diff = round(float(np.median(curve)))
            key += diff
            curve -= diff
        curve = ndimage.gaussian_filter1d(curve, 0.55)
        points = [(int(j * STEP), float(round(c, 2))) for j, c in enumerate(curve) if j * STEP < n]
        dyn = float(a.max() / anchor)
        volume = int(np.clip(round((116 if bass else 138) * dyn**0.82), 5, 190))
        rows.append((t, n, key, volume, points))
    return levels, rows


def thump(spec, part):
    # Locate the pitched component of each kick independently of the bass.
    peak = spec[:, 3:16].argmax(1) + 3
    a, b, c = np.log(np.take_along_axis(spec, peak[:, None] + np.arange(-1, 2), axis=1) + 1e-8).T
    frac = np.clip(0.5 * (c - a) / np.maximum(0.001, 2 * b - a - c), -0.5, 0.5)
    midi = ndimage.median_filter(_key((peak + frac) * RATE / FFT), 3)
    amp = np.linalg.norm(spec[:, 2:16], axis=1)
    ref = max(np.percentile(amp, 99.8), 0.003)
    rows = []
    for t, n, _, _ in part["notes"]:
        sl = slice(t // STEP, (t + n + 1) // STEP)
        a = amp[sl]
        if not len(a) or a.max() < ref * 0.045:
            continue
        good = np.flatnonzero(a > max(0.045 * ref, a.max() * 0.12))
        k = midi[sl].copy()
        key = round(float(np.median(k[good])))
        k[: good[0]] = k[good[0]]
        length = min(n, int(good[-1] + 1) * STEP)
        bends = [
            (int(j * STEP), float(round(v - key, 2)))
            for j, v in enumerate(ndimage.gaussian_filter1d(k, 0.6))
            if j * STEP < length
        ]
        rows.append((t, length, key, round(min(180, 100 * (a.max() / ref) ** 0.8)), bends))
    return np.array([1, 0.16, 0.083, 0.04, 0.026, 0.015]), rows


def snap(spec, part):
    # The metallic pitched attack in a drum bus. Keep its independent pitch
    # contour on the drum note, never on the main melody.
    low = round(485 * FFT / RATE)
    high = round(945 * FFT / RATE)
    band = spec[:, low:high]
    amp = np.linalg.norm(band, axis=1)
    ref = max(np.percentile(amp, 99.8), 0.008)
    midi = _key((band.argmax(1) + low) * RATE / FFT)
    rows = []
    for t, n, _, _ in part["notes"]:
        sl = slice(t // STEP, (t + n + 1) // STEP)
        a = amp[sl]
        if not len(a) or a.max() < ref * 0.19:
            continue
        good = np.flatnonzero(a > max(0.1 * ref, a.max() * 0.24))
        k = midi[sl].copy()
        key = round(float(np.median(k[good])))
        k[: good[0]] = k[good[0]]
        length = min(n, int(good[-1] + 1) * STEP)
        bends = [
            (int(j * STEP), float(round(v - key, 2)))
            for j, v in enumerate(ndimage.gaussian_filter1d(k, 0.6))
            if j * STEP < length
        ]
        rows.append((t, length, key, round(min(180, 103 * (a.max() / ref) ** 0.8)), bends))
    tr = oscillator("Rim", np.array([1, 0.24, 0.16, 0.20, 0.10, 0.09, 0.07, 0.06, 0.07]), True)
    w = tr.find(".//watsyn")
    w.set("a2_mult", "7")
    w.set("b2_mult", "9")
    w.set("a2_vol", "67")
    w.set("b2_vol", "54")
    tr.find(".//eldata").set("fcut", "8900")
    return tr, rows


# Center (Hz), Q and compensation for correlated parallel returns.
# Higher bands share more input energy as their skirts overlap.
BANDS = (
    (82, 4.5, 0.90),
    (141, 4.7, 0.92),
    (249, 4.5, 0.96),
    (346, 4.4, 0.88),
    (451, 5, 0.75),
    (591, 6, 0.83),
    (735, 5, 0.91),
    (929, 4.5, 0.75),
    (1207, 4, 0.68),
    (1510, 3.8, 0.74),
    (1900, 3.2, 0.80),
    (2640, 2.8, 0.69),
    (3730, 2.7, 0.62),
    (5220, 2.5, 0.57),
    (7030, 2.45, 0.55),
    (9380, 2.3, 0.54),
    (13400, 2.1, 0.58),
)


def bands():
    """Project oscillator and reference energy onto overlapping auditory bands."""
    freq = np.arange(FFT // 2 + 1) * RATE / FFT
    axis = 60 * np.log1p(freq / 2350)
    bank = np.maximum(0, 1 - abs(axis[:, None] - np.arange(130))).astype("f")
    # DC offsets can be loud in the file but should never trigger the sub.
    bank[:3] = 0
    bank[:, 0] = 0
    return bank


def _filters(bank):
    """Analytic bandpass response for the TripleOscillator noise sends."""
    f = np.pi * np.arange(len(bank)) / FFT
    result = []
    for center, q, _ in BANDS:
        h = np.pi * center / RATE
        v = np.sin(2 * h) / (2 * q)
        power = (q * v * np.sin(2 * f)) ** 2 / ((np.cos(2 * f) - np.cos(2 * h)) ** 2 + (v * np.sin(2 * f)) ** 2)
        # Two independent white oscillators, stereo average.
        result.append((power / 6 / (FFT // 2) * 0.9) @ bank)
    return np.array(result, dtype="f")


def _solve(target, tones, guide, sources, eps):
    """Fit positive powers. A soft penalty keeps a real voice on its own line."""
    n = len(target)
    basis = np.concatenate([np.stack(tones, axis=1), np.broadcast_to(sources, (n, *sources.shape))], axis=1)
    prior = np.stack([np.sqrt((g.sum(1) + 1e-8) / (v.sum(1) + 1e-5)) for g, v in zip(guide, tones)], axis=1).clip(
        0.01, 2.5
    )
    gain = np.c_[prior**2, np.full((n, len(sources)), 0.02, "f")]
    weights = (target + eps) ** 0.19
    weights[:, :3] *= 3
    weights[:, 3:21] *= 1.35
    for _ in range(27):
        modeled = np.einsum("nt,ntb->nb", gain, basis) + eps
        ratio = ((target + eps) / modeled).clip(0.01, 40.0)
        w = weights / modeled
        denom = np.einsum("ntb,nb->nt", basis, w)
        update = np.einsum("ntb,nb->nt", basis, np.sqrt(ratio) * w) / np.maximum(denom, 1e-9)
        gain *= np.clip(update, 0.06, 6) ** 1.87
        gain[:, : len(tones)] = gain[:, : len(tones)] ** 0.973 * prior**0.054
        gain = np.minimum(gain, 7)
    return np.sqrt(gain)


def mix_curves(target, tones, guide, names, noise):
    """Return editable fader values for the native synths and parallel filters."""
    basis = _filters(bands()) if noise else np.empty((0, target.shape[1]), dtype="f")
    eps = max(float(target.max()) * 4e-7, 1e-12)
    curves = []
    for start in range(0, len(target), 512):
        s = slice(start, start + 512)
        curves.append(_solve(target[s], [x[s] for x in tones], [x[s] for x in guide], basis, eps))
    gain = np.vstack(curves)
    if noise:
        eq = gain[:, len(tones) :]
        eq *= 1.055
        eq[:, 0] *= 0.84
        eq[:, 1] *= 0.92
        eq[:, 2:4] *= 1.055
        eq[:, 4:7] *= 1.05
        eq[:, -1] *= 1.08
    for i, name in enumerate(names):
        gain[:, i] *= {"Bass": 0.92, "Kick": 1, "Rim": 1.12}.get(name, 1.11)
    # Compensate fader smoothing at sharp edges and the output limiter lookahead.
    gain = gain * 0.44 + gain[np.minimum(np.arange(len(gain)) + 1, len(gain) - 1)] * 0.56
    gain = np.clip(gain * 1.5 - 0.5 * ndimage.gaussian_filter1d(gain, 1.1, axis=0), 0, 2.6)
    for j, tone in enumerate(tones):
        gain[tone.sum(1) < 1e-10, j] = 0
        gain[:, j] *= {"Bass": 1.15, "Kick": 1.12, "Rim": 1.2}.get(names[j], 1.11)
    if noise:
        gain[:, len(tones) :] *= np.array([b[2] for b in BANDS])
    return gain.T


def master_eq(x, y, doc):
    """Regularized fit of stereo bell gains against one actual LMMS bounce.

    The columns of response are the small-signal curves of the biquads.
    Limit boost and correction depth, especially where the kick sweeps.
    """
    centers = np.r_[np.linspace(72, 1100, 21), np.geomspace(1160, 12500, 35)]
    centers[0] = 68
    widths = np.log2(centers[1:] / centers[:-1])
    widths = np.r_[widths, widths[-1]] * 1.09
    widths[0] = 1.29
    widths[1] = 0.66
    freq = np.arange(2049) * RATE / 4096.0
    w = 2 * np.pi * freq / RATE
    w0 = 2 * np.pi * centers / RATE
    phi = np.sin(w0) * np.sinh(np.log(2) * 0.5 * widths * w0 / np.sin(w0))
    power = (phi[None, :] * np.sin(w[:, None])) ** 2
    response = power / ((np.cos(w[:, None]) - np.cos(w0[None, :])) ** 2 + power + 1e-8)
    axis = np.log1p(freq / 1000) * 48
    Q = np.maximum(0, 1 - np.abs(axis[:, None] - np.arange(130))).astype("f")
    Q[:3] = 0
    use = Q.sum(0) > 1e-3
    Q = Q[:, use]
    R = (Q.T @ response) / Q.sum(0)[:, None]
    mat = R @ np.linalg.inv(R.T @ R + np.eye(len(centers)) * 0.115)

    def band(t):
        return spectra(t, doc, 3740) ** 2 @ Q

    a = band(x)
    b = band(y)
    n = min(len(a), len(b))
    a = a[:n]
    b = b[:n]
    level = max(1e-10, np.sum(b) / max(1e-10, np.sum(a)))
    floor = max(1e-12, a.max() * 4.0e-6)
    diff = 10 * np.log10((a + floor) / (b / level + floor))
    gain = (diff @ mat) * 1.16
    gain[:, :3] *= 0.47
    gain[:, 0] -= 0.3
    gain = ndimage.gaussian_filter1d(np.clip(gain, -11, 11), 0.75, axis=0)
    return centers, widths, gain
