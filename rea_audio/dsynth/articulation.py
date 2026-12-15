"""Learn note articulations from spectra without retaining source waveforms."""

from __future__ import annotations
import numpy as np

from ..util import SR
from . import native, standalone as patch


def _partials(magnitudes, pitch, size):
    """Integrate narrow bands around the tracked harmonics at each observation."""
    hz = native._hz(pitch)[:, None]
    center = hz * np.arange(1, 41)
    radius = np.minimum(0.38 * hz, np.maximum(21, center * 0.024))
    result = np.empty(center.shape, np.float32)
    for start in range(0, len(pitch), 256):
        block = slice(start, start + 256)
        power = np.cumsum(magnitudes[block] ** 2, axis=1)

        def integral(x):
            bins = np.rint(x[block] * size / SR).astype(int).clip(0, power.shape[1] - 1)
            return np.take_along_axis(power, bins, axis=1)

        result[block] = np.maximum(0, integral(center + radius) - integral(center - radius))
    return result


def _clusters(features, weights, limit):
    """Split only when another reusable tone explains a distinct set of notes."""
    groups = [np.arange(len(weights))]
    while len(groups) < limit:
        best = None
        for j, index in enumerate(groups):
            if len(index) < 6:
                continue
            x, w = features[index], weights[index]
            mean = np.average(x, axis=0, weights=w)
            scatter = np.sum((x - mean) ** 2, axis=1)
            if np.average(scatter, weights=w) < 0.026:
                continue
            # Weighted principal axis, then two centroids. No random starts.
            cov = (x - mean).T @ ((x - mean) * w[:, None])
            direction = np.linalg.eigh(cov)[1][:, -1]
            assignment = (x - mean) @ direction > 0
            for _ in range(12):
                if not assignment.any() or assignment.all():
                    break
                a = np.average(x[assignment], axis=0, weights=w[assignment])
                b = np.average(x[~assignment], axis=0, weights=w[~assignment])
                revised = (x - 0.5 * (a + b)) @ (a - b) > 0
                if np.array_equal(revised, assignment):
                    break
                assignment = revised
            if min(assignment.sum(), (~assignment).sum()) < 2:
                continue
            benefit = (w @ assignment) * (w @ (~assignment)) / w.sum() * np.sum((a - b) ** 2)
            if benefit > weights.sum() * 0.0045 and (best is None or benefit > best[0]):
                best = (benefit, j, index[assignment], index[~assignment])
        if best is None:
            break
        _, j, a, b = best
        groups[j : j + 1] = [a, b]
    return sorted(groups, key=lambda idx: -weights[idx].sum())


def _wave(profile):
    # Watsyn normalizes by peak. Compensate its sinusoidal interpolation
    # gradually near the top of the drawing grid, never copy sample phase.
    levels = np.sqrt(profile)
    levels *= 1 + np.linspace(0, 0.24, len(levels))
    return levels / max(levels.max(), 1e-8)


def voice(magnitudes, pitch, amp, rows, bpm, width, limit, size, step):
    """Infer a small family of vocal tones. Each event belongs to just one."""
    energy = _partials(magnitudes, pitch, size)
    ms = 60000 / (48 * bpm)
    early, late, levels, tails, attacks = [], [], [], [], []
    for t, n, *_ in rows:
        a = t // step
        x = energy[a : a + n // step]
        rms = np.sqrt(x.sum(axis=1))
        level = np.sqrt(np.mean(rms**2))
        levels.append(level)
        split = min(len(x) - 1, max(1, round(min(0.36 * len(x), 60 / (step * ms)))))
        early.append(x[:split].mean(axis=0))
        late.append(x[split:].mean(axis=0))
        tails.append(rms[-max(1, len(x) // 3) :].mean() / max(1e-7, rms.max()))
        attacks.append(np.argmax(rms >= 0.7 * rms.max()) * step * ms)
    early, late, levels = map(np.array, (early, late, levels))
    body = 0.28 * early + 0.72 * late
    # Distances between normalized spectra respond to vowel colour, not volume.
    color = np.sqrt(body / (body.sum(axis=1, keepdims=True) + 1.0e-12))
    weights = np.maximum(levels, 0.001 * max(1e-5, levels.max())) * np.sqrt([min(n, 60) for _, n, *_ in rows])
    packs = _clusters(color, weights, limit)
    top = max(1.0e-6, np.percentile(levels, 96))
    for number, idx in enumerate(packs):
        name = "Voice" if number == 0 else f"Voice {number + 1}"
        start = _wave(np.average(early[idx], axis=0, weights=weights[idx]))
        end = _wave(np.average(late[idx], axis=0, weights=weights[idx]))
        notes = []
        for i in idx:
            t, n, k, v, bends = rows[i]
            volume = round(0.22 * v + 88 * (levels[i] / top) ** 0.91)
            notes.append((t, n, k, int(np.clip(volume, 4, 165)), bends))
        length = np.median([n * ms for _, n, *_ in notes])
        decay = round(np.clip(0.55 * length, 53, 195))
        attack = np.clip(np.median(np.asarray(attacks)[idx]) * 0.66, 4, 27)
        sustain = np.clip(np.median(np.asarray(tails)[idx]), 0.41, 0.95)
        tr = native.oscillator(name, end, False)
        it = tr.find("instrumenttrack")
        it.set("vol", "78")
        # The mix envelope decays back to the A bank. The B bank is the onset.
        w = patch._voices(it, (163, 32, 163, 32), -85, 170, 1, 14, decay)
        spread = round(np.clip(width * 9, 2, 7))
        for tag, shape, offset, phase in (
            ("a1", end, 0, 0.036),
            ("a2", end, spread, 0.16),
            ("b1", start, 0, 0.036),
            ("b2", start, spread, 0.16),
        ):
            w.set(tag + "_wave", native._wave(shape, phase))
            w.set(tag + "_mult", "8")
            w.set(tag + "_ltune", str(offset))
            w.set(tag + "_rtune", str(-offset))
        patch._envelope(it, attack, 26, max(70, length * 0.8), sustain, 36, 9800, 0.71)
        patch._effects(it, patch._space(float(np.clip(width * 0.25 + 0.044, 0.055, 0.18))))
        yield tr, notes


def _drum_profile(waves, kick):
    """Short windows capture the stick or beater. Long ones resolve the shell."""
    features = []
    for length, hop, edges in [
        (3072, 700, [0, 40, 60, 80, 100, 125, 150, 185, 225, 265, 320, 400, 520, 680, 900]),
        (640, 256, [0, 200, 500, 900, 1500, 2500, 4000, 5800, 8700, 13000]),
    ]:
        frame = np.lib.stride_tricks.sliding_window_view(
            np.pad(waves, ((0, 0), (length // 2, length // 2))), length, axis=1
        )[:, ::hop]
        spec = abs(np.fft.rfft(frame * np.hanning(length), axis=-1)) ** 2
        idx = np.rint(np.array(edges) * length / SR).astype(int)
        bands = np.add.reduceat(spec, idx, axis=-1)[:, :, :-1]
        if kick and hop == 256:
            bands[:, :, 3:] *= 0.12
        if not kick and hop == 700:
            bands[:, :, :5] *= 0.05
        features.append(bands.reshape(len(waves), -1) / length**2)
    p = np.concatenate(features, axis=1)
    return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-10)


def fit_shell(y, notes, bpm, guess, kick):
    """Infer one reusable Kicker from many hits, rejecting unrelated collisions."""
    from .drums import kicker_emulate

    step = SR * 60 / (48 * bpm)
    length = int(SR * (0.178 if kick else 0.152))
    starts = [
        round(t * step)
        for t, _, _, v, _ in sorted(notes, key=lambda row: -row[3])
        if v >= 54 and round(t * step) + length < len(y)
    ][:40]
    if len(starts) < 4:
        return guess
    hits = np.stack([y[t : t + length].mean(axis=1) for t in starts])
    profile = _drum_profile(hits, kick)
    target = np.median(profile, axis=0)
    target /= max(1.0e-8, target.sum())

    # Only a distribution of energy is compared. No phases or audio cycles
    # from the hits are used in the oscillator.
    def cost(k):
        wave = kicker_emulate(k, length)
        p = _drum_profile(wave[None, :], kick)[0]
        return float(np.sum((np.sqrt(p) - np.sqrt(target)) ** 2))

    rng = np.random.default_rng(11)
    bounds = dict(
        startfreq=(95, 780) if kick else (220, 1000),
        endfreq=(32, 125) if kick else (105, 328),
        decay=(70, 365) if kick else (52, 265),
        dist=(1, 9),
        distend=(1, 5),
        env=(0.14, 0.98),
        noise=(0.01, 0.49) if kick else (0.15, 0.77),
        click=(0.0, 0.94),
        slope=(0.002, 0.36),
    )
    pool = [(cost(guess), guess)]
    for spread in (0.39, 0.2, 0.084):
        trial = []
        for j in range(34):
            params = pool[j % len(pool)][1].copy()
            for key, (a, b) in bounds.items():
                if rng.random() < 0.34:
                    continue
                z = rng.normal() * spread
                if key in ("startfreq", "decay", "slope", "dist"):
                    value = params[key] * np.exp(z * (2 if key == "slope" else 1))
                else:
                    value = params[key] + z * (b - a)
                params[key] = float(np.clip(value, a, b))
            params["startfreq"] = max(params["startfreq"], params["endfreq"])
            trial.append((cost(params), params))
        pool = sorted(pool + trial, key=lambda pair: pair[0])[:5]
    return pool[0][1]
