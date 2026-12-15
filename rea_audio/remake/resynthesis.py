"""Tune native instruments against their own solo prints, before mixing."""

from __future__ import annotations

import numpy as np
from scipy import signal

from ..dsynth import articulation, drums, standalone
from . import lmms, lmms_instruments as li
from ..util import SR


def _width(y):
    return float(np.linalg.norm(y[:, 0] - y[:, 1]) / (np.linalg.norm(y[:, 0] + y[:, 1]) + 1.0e-9))


def exposed_noise(kit, noise, shell):
    """Estimate the wire level from hits where the snare body is quiet.

    Both Kicker and the short noise patch can account for snare energy in a
    loud section. Only the latter plays on isolated splashes and ghost hits.
    Ignore windows dominated by either the shell or the noise patch's tail.
    """
    frame = round(0.02 * SR)
    size = len(kit) // frame * frame
    if not size:
        return 0.0

    def rms(x):
        return np.sqrt(np.mean(x[:size].reshape(-1, 2 * frame) ** 2, axis=1))

    wire = rms(noise)
    mask = wire > max(1.0e-7, 0.18 * wire.max())
    if shell is not None:
        drum = rms(shell)
        mask &= drum <= 0.085 * drum.max()
    if mask.sum() < 3:
        return 0.0
    band = signal.butter(3, (760, 4750), fs=SR, btype="band", output="sos")
    target = rms(signal.sosfilt(band, kit, axis=0))
    ratio = np.median(target[mask] / wire[mask])
    return 0.78 * min(ratio * np.std(noise), np.std(target) + np.mean(target))


def _panorama(track, amount):
    """Scale mid relative to side in the instrument, keeping both coefficients legal."""
    it = track.find("instrumenttrack")
    chain = it.find("fxchain")
    if chain is None:
        return
    # Existing pan and unison remain part of the patch. Unity side plus
    # reduced mid gives width above 1 without overdriving the matrix.
    mid, side = min(1.0, 1 / amount), min(1.0, amount)
    fx = lmms.width_effect(1.0)
    controls = fx[0]
    for k in ("l-l", "l-r", "r-l", "r-r"):
        controls.set(k, li._f((mid + (side if k[0] == k[-1] else -side)) / 2))
    chain.append(fx)
    chain.set("numofeffects", str(len(chain)))


def _stack(y):
    # Four octaves of useful upper harmonics and a short time step for attacks.
    _, _, z = signal.stft(y.mean(axis=1), SR, nperseg=4096, noverlap=3072)
    return np.abs(z[:1200]).T ** 2


def _harmonic_error(part, expected, printed, other):
    """Measure errors along note-relative harmonics, weighted by how much of
    the local energy came from this part. Ignore collisions and noise floors.
    """
    when, keys = part
    h = np.arange(1, 39)
    centre = 440 * 2 ** ((keys[:, None] - 69.0) / 12) * 4096 / SR
    freq = centre * h
    radius = np.maximum(1, np.minimum(0.37 * centre, 2 + freq * 0.021))
    a = np.rint(freq - radius).astype(int).clip(0, printed.shape[1])
    b = np.rint(freq + radius + 1).astype(int).clip(0, printed.shape[1])

    def bands(power):
        data = np.pad(np.cumsum(power, axis=1, dtype=float), ((0, 0), (1, 0)))
        return data[when[:, None], b] - data[when[:, None], a]

    solo = bands(printed)
    rest = bands(other)
    target = bands(expected)
    floor = max(1.0e-12, solo.max() * 2.0e-5)
    weight = (solo / (solo + rest + floor)) ** 2 * np.sqrt(solo)
    weight[(solo < floor) | (freq > printed.shape[1] - 2)] = 0
    # Compare relative partial levels. A louder take must not change the timbre.
    ratio = np.log((target + floor) / (rest + solo + floor)) * 0.5
    confidence = weight.sum(axis=0)
    error = (np.clip(ratio, -1.5, 1.5) * weight).sum(axis=0) / (confidence + 1e-10)
    error -= np.average(error, weights=confidence + 1e-10)
    support = confidence / (confidence + 0.025 * confidence.max() + 1.0e-10)
    return np.exp(np.clip(error * support, -0.85, 0.73))


def _observations(track, bpm, frames):
    times = []
    pitches = []
    for start, length, key in standalone._events(track, bpm):
        if length < 0.045:
            continue
        for f in (0.23, 0.53, 0.77):
            t = round((start + f * length) * SR / 1024)
            if 0 <= t < frames:
                times.append(t)
                pitches.append(key)
    return np.asarray(times, dtype=int), np.asarray(pitches)


def retune(lines, tracks, bpm, solo, stems, gains):
    """Learn oscillator amplitudes and stereo spread from level-matched prints."""
    for role, target in stems.items():
        if role == "drums":
            for i, line in enumerate(lines):
                if line.name not in ("Kick", "Snare"):
                    continue
                notes = [
                    (int(p.get("pos")) + int(n.get("pos")), int(n.get("len")), 60, int(n.get("vol")), [])
                    for p in tracks[i].findall("pattern")
                    for n in p.findall("note")
                ]
                model = line.track.find(".//kicker")
                guess = {k: float(model.get(k)) for k in drums.KICKER_RANGE}
                settings = articulation.fit_shell(target, notes, bpm, guess, line.name == "Kick")
                for k, v in settings.items():
                    model.set(k, f"{v:.4f}")
            continue
        ids = [i for i, v in enumerate(lines) if v.role == role]
        if not ids:
            continue
        group = sum(solo[i] * gains[i] for i in ids)
        rms = np.std(group)
        if rms < 1e-6 or np.std(target) < 1e-6:
            continue
        desired = _stack(target * (rms / np.std(target)))
        layers = {i: _stack(solo[i] * gains[i]) for i in ids}
        mix = sum(layers.values())
        spread = np.clip((_width(target) + 0.05) / (_width(group) + 0.05), 0.58, 2.5)
        for i in ids:
            tr = lines[i].track
            synth = tr.find(".//watsyn")
            if synth is None:
                continue
            events = _observations(tracks[i], bpm, len(mix))
            if len(events[0]) < 3:
                continue
            correction = _harmonic_error(events, desired, layers[i], np.maximum(0, mix - layers[i]))
            standalone._balance(synth, correction, 0.76)
            if abs(spread - 1) > 0.09:
                _panorama(tr, spread)


def distance(target, estimate):
    """Compare a part across time, spectral shape and stereo width."""

    def power(y):
        y = y / (np.std(y) + 1e-9)
        band = _stack(y)
        bins = np.unique(np.geomspace(3, band.shape[1] - 1, 50).round().astype(int))
        return np.add.reduceat(band, bins, axis=1)

    a, b = power(target), power(estimate)
    floor = max(1e-10, a.max() * 2.0e-6)
    diff = abs(np.log((a + floor) / (b + floor)))
    return float(np.mean(diff) + 0.47 * abs(_width(target) - _width(estimate)))
