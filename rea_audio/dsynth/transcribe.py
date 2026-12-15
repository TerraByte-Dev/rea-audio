"""Note and patch inference for the mixer-free LMMS export.

Channel separation is only an analysis step. The score data that leave this
module are piano-roll events, oscillator parameters and scalar measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
from xml.etree import ElementTree as ET

import numpy as np
from scipy import fft, ndimage, signal

from . import articulation, chords, native, drums, standalone as patch
from ..remake import lmms, lmms_instruments as li
from ..util import SR

STEP = 2  # LMMS ticks per observation
SIZE = 8192


@dataclass
class Line:
    role: str
    track: ET.Element
    rows: list
    # RMS of the original stem by time, used for selecting calibration passages.
    levels: np.ndarray

    @property
    def name(self):
        return self.track.get("name")


def _frames(y, bpm, size, fft_size, limit):
    hop = SR * 60 * STEP / (48 * bpm)
    mid = y.mean(axis=1)
    # Handle recordings with antiphase or one-sided content.
    if np.std(mid) < 0.32 * np.std(y):
        mid = y[:, np.argmax(np.std(y, axis=0))]
    idx = np.rint(np.arange(0, len(mid), hop)).astype(int)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(mid, size // 2), size)
    win = np.hanning(size).astype("f")
    win *= np.sqrt(2 / (fft_size * np.sum(win**2)))
    spec = np.empty((len(idx), limit), dtype="f")
    for i in range(0, len(idx), 192):
        block = frames[idx[i : i + 192]] * win
        spec[i : i + len(block)] = abs(fft.rfft(block, fft_size))[:, :limit]
    return spec


def _path(score, vocal=False):
    """Follow a coherent voice through competing harmonics.

    Changing notes costs less than moving between overtones every frame.
    A gap in the evidence releases the prior so a returning part can leap.
    """
    count, width = score.shape
    total = score[0].copy()
    prev = np.empty((count, width), np.int16)
    for i in range(1, count):
        best = total.argmax()
        weight = min(1, float(score[i - 1].max()))
        jump = total[best] - (3.15 if vocal else 1.17) * weight
        prev[i] = np.where(total < jump, best, np.arange(width))
        updated = np.maximum(jump, total)
        if vocal:
            # A singer can slide by a few semitones while holding a vowel.
            # Favour that trajectory over a leap to an isolated overtone.
            for distance in range(1, 6):
                cost = (1.16 + 0.16 * distance) * weight
                for step in (-distance, distance):
                    lo, hi = max(0, step), min(width, width + step)
                    alt = total[lo - step : hi - step] - cost
                    bests = alt > updated[lo:hi]
                    prev[i, lo:hi][bests] = np.arange(lo - step, hi - step)[bests]
                    updated[lo:hi] = np.maximum(updated[lo:hi], alt)
        total = updated + score[i]
        total -= total.max()
    line = np.empty(count, int)
    line[-1] = total.argmax()
    for i in range(count - 1, 0, -1):
        line[i - 1] = prev[i, line[i]]
    return line


def _periodicity(spec, keys):
    """Match the repeat period of a monophonic voice even when a vowel
    has more energy in its second harmonic than in its fundamental.
    Search within half a semitone to handle vibrato and slides.
    """
    lags = SR / native._hz(keys)
    grid = np.rint(lags[:, None] * 2 ** (np.linspace(-0.48, 0.48, 9) / 12)).astype(int)
    periodic = np.empty((len(spec), len(keys)), "f")
    tuning = np.empty_like(periodic)
    for offset in range(0, len(spec), 192):
        batch = spec[offset : offset + 192, : round(SIZE * 4550 / SR)]
        corr = fft.irfft(batch**1.58, n=SIZE)
        corr /= np.maximum(1e-14, corr[:, :1])
        values = corr[:, grid]
        best = values.argmax(axis=2)
        lag = grid[np.arange(len(keys)), best]
        a, b, c = corr[np.arange(len(batch))[:, None], lag + np.arange(-1, 2)[:, None, None]]
        fraction = np.clip(0.5 * (a - c) / np.minimum(a - 2 * b + c, -1e-7), -0.5, 0.5)
        tuning[offset : offset + len(batch)] = native._key(SR / (lag + fraction))
        periodic[offset : offset + len(batch)] = np.maximum(b, 0)
    return periodic, tuning


def _harmonics(spec, lo, hi, bass, vocal=False):
    # Gather the strongest bin close to each key and its overtones. Use a
    # tighter search at the fundamental to separate adjacent semitones.
    keys = np.arange(lo, hi + 1)
    centers = native._hz(keys) * SIZE / SR
    n = len(spec)
    score = np.zeros((n, len(keys)), "f")
    peak = ndimage.maximum_filter1d(spec, 3, axis=1)
    base = peak[:, np.rint(centers).astype(int)]
    for h, wt in enumerate([1, 0.28, 0.18] if bass else [1, 0.69, 0.52, 0.36, 0.32, 0.23, 0.16, 0.13], 1):
        if h == 3:
            peak = ndimage.maximum_filter1d(spec, 7, axis=1)
        ix = np.rint(centers * h).astype(int)
        live = ix < spec.shape[1]
        score[:, live] += wt * peak[:, ix[live]]
    score *= 0.45 + 0.55 * np.minimum(1, base * 4 / (score + 1e-8))
    # Slow local normalization retains weak notes while suppressing silence.
    strength = score.max(axis=1)
    gate = max(1.0e-6, np.percentile(strength, 98))
    scaled = score / np.maximum(gate * 0.07, strength[:, None])
    if vocal:
        periodic, tuning = _periodicity(spec, keys)
        # Prefer the shortest good period over multiples of that period.
        # A weak odd harmonic can be the only evidence against an octave up.
        evidence = periodic**2.3 * (0.72 + 0.28 * scaled) + 0.055 * scaled
        scaled = evidence * np.minimum(1, strength[:, None] / (0.07 * gate))
    choice = _path(scaled, vocal)
    k = keys[choice]
    ix = np.arange(n)
    # Estimate sub-semitone tuning from local peaks. Bias toward the tracked
    # key when two spectral peaks share the same bin neighbourhood.
    center = centers[choice]
    offsets = np.arange(-6, 7)
    grid = np.rint(center[:, None]).astype(int) + offsets
    candidates = spec[ix[:, None], grid]
    radius = np.maximum(1.9, center * 0.036)
    peak_bin = grid[ix, np.argmax(candidates * (abs(offsets) <= radius[:, None]), axis=1)]
    peak_bin = np.maximum(peak_bin, 1)
    left, top, right = np.log(spec[ix, peak_bin + np.arange(-1, 2)[:, None]] + 1e-9)
    real_bin = peak_bin + np.clip(0.5 * (left - right) / np.minimum(left - 2 * top + right, -1e-6), -0.5, 0.5)
    pitch = native._key(real_bin * SR / SIZE)
    if vocal:
        pitch = np.where(periodic[ix, choice] > 0.39, tuning[ix, choice], pitch)
    pitch = ndimage.median_filter(np.where(abs(pitch - k) < (2.7 if bass else 1.4), pitch, k), 3)
    # Use total energy as well as the fundamental. Unison cancellation at a
    # single partial is not a fresh key press.
    amp = 0.45 * score[ix, choice] + 0.55 * np.linalg.norm(spec[:, 5:1000], axis=1)
    if vocal:
        amp *= np.clip((periodic[ix, choice] - 0.16) * 2.2, 0.03, 1)
    return k, pitch, amp


def _segments(keys, pitch, amp, bpm, secondary, vocal=False):
    """Combine short pitch fluctuations, rearticulate real repeated attacks."""
    top = max(1.0e-6, np.percentile(amp, 98))
    floor = top * (0.145 if secondary else 0.063)
    energy = ndimage.gaussian_filter1d(amp, 0.64)
    active = ndimage.binary_closing(energy > floor, structure=np.ones(3), border_value=1)
    codes = np.where(active, keys, -1)
    if vocal:
        codes = ndimage.median_filter(codes, 5, mode="nearest")
    boundary = np.flatnonzero(np.diff(codes)) + 1
    starts = [0]
    min_len = max(3, round((0.087 if secondary or vocal else 0.055) * bpm * 48 / (60 * STEP)))
    for q in boundary:
        if codes[q] < 0 or codes[q - 1] < 0 or abs(codes[q] - codes[q - 1]) >= 2 or q - starts[-1] >= min_len:
            starts.append(int(q))
    starts.append(len(energy))
    if vocal:
        # Absorb short approach tones into their neighbours as detuning.
        starts = [
            a for a, b in zip(starts, starts[1:]) if a == 0 or codes[a] < 0 or b - a >= min_len or codes[a - 1] < 0
        ] + [starts[-1]]
    spans = []
    for a, b in zip(starts, starts[1:]):
        if codes[a] < 0 or b - a < min_len:
            continue
        # Split a sustained key only when it falls, then attacks again.
        valleys = signal.find_peaks(-energy[a:b], distance=min_len, prominence=top * 0.115)[0] + a
        cuts = [a]
        for trough in valleys:
            side = max(5, round(bpm * 0.073))
            left = energy[max(cuts[-1], trough - side) : trough]
            right = energy[trough : min(trough + side, b)]
            if (
                len(left) >= min_len
                and len(right) >= min_len
                and energy[trough] < 0.51 * min(left.max(), right.max())
            ):
                cuts.append(int(trough))
        spans.extend(zip(cuts, cuts[1:] + [b]))
    result = []
    for a, b in spans:
        key = round(float(np.median(pitch[a:b])))
        if not 12 <= key <= 119:
            continue
        dyn = float(np.percentile(amp[a:b], 84) / top)
        v = int(np.clip(round(112 * dyn**0.86), 5, 153))
        dev = ndimage.gaussian_filter1d(np.clip(pitch[a:b] - key, -1.1, 1.1), 0.86)
        bends = []
        if np.max(abs(dev)) > 0.055:
            for j in range(len(dev)):
                if j == 0 or j == len(dev) - 1 or abs(bends[-1][1] - dev[j]) > 0.055:
                    bends.append((j * STEP, round(float(dev[j]), 2)))
        result.append((a * STEP, (b - a) * STEP, key, v, bends))
    return result


def _tone(name, role, spec, pitch, amp, rows, bpm, width):
    """Learn a robust partial distribution and amplitude contour from notes."""
    bass = role == "bass"
    strong = np.flatnonzero(amp > np.percentile(amp, 78))
    strong = strong[:: max(1, len(strong) // 1400)]
    if not len(strong):
        strong = np.array([np.argmax(amp)])
    f = native._hz(pitch[strong])
    h = np.arange(1, min(72, int(11500 / np.median(f))) + 1)
    pos = f[:, None] * h
    radius = np.minimum(0.35 * f[:, None], np.maximum(20, pos * 0.019))
    acc = np.cumsum(spec[strong] ** 2, axis=1)

    def integrate(freq):
        idx = np.rint(freq * SIZE / SR).astype(int).clip(0, spec.shape[1] - 1)
        return np.take_along_axis(acc, idx, axis=1)

    mag = np.sqrt(np.maximum(0, integrate(pos + radius) - integrate(pos - radius)))
    levels = np.sqrt(np.mean(mag**2, axis=0))
    levels = levels / max(levels[0], np.max(levels) * 0.49, 1e-7)
    levels[1:] *= 1.36
    levels[0] = max(levels[0], 0.58)
    levels[1:] = np.minimum(levels[1:], 1.5) * np.minimum(1, (26 if bass else 14) / h[1:]) ** 1.2
    # Keep treble contributed by other simultaneous instruments out of a pad.
    if name.endswith(" II") and role != "guitar":
        levels[1:] *= 0.56
    if role == "piano":
        levels[1:] *= np.minimum(1, 3 / h[1:]) ** 0.62
    duration = np.array([r[1] * 60000 / (48 * bpm) for r in rows])
    ratios = []
    for t, n, *_ in rows:
        a = amp[t // STEP : (t + n) // STEP]
        if len(a) >= 5:
            ratios.append(a[-len(a) // 3 :].mean() / max(1.0e-6, a.max()))
    sustain = float(np.clip(np.median(ratios) ** 1.5 if ratios else 0.5, 0.16, 0.91))
    ms = float(np.clip(np.median(duration), 75, 560))
    tr = native.oscillator(name, levels, bass)
    it = tr.find("instrumenttrack")
    it.set("vol", "64" if bass else "76")
    if bass:
        rise = [np.argmax(amp[t // 2 : (t + n) // 2]) * STEP * 60000 / (48 * bpm) for t, n, *_ in rows if n >= 10]
        att = np.clip(np.median(rise) * 0.74 if rise else 4, 3, ms * 0.67)
        patch._envelope(it, att, 19, ms * 0.78, sustain, 24, 2350, 0.73, 1940)
    else:
        w = patch._voices(it, [143, 86, 92, 66], -35, 84, 4, 15, round(ms * 0.86))
        if role in ("piano", "guitar"):
            # Morph between bright and dark oscillator banks.
            w = patch._voices(it, [126, 82, 153, 76], -76, 159, 3, 9, round(min(214, ms * 0.7)))
        spread = int(np.clip(round(3 + width * 11), 4, 14))
        for i, (tag, offset) in enumerate(zip(("a1", "a2", "b1", "b2"), [0, spread, -spread, round(spread * 0.43)])):
            v = levels.copy()
            if i in (1, 2):
                v[1:] *= 1.49
            if role == "guitar":
                v[2:] *= 1.88 if i < 2 else 1.27
                v[0] *= 0.76
            if role == "piano":
                v[1:] *= 1.34 if i < 2 else 0.51
            if i == 3:
                v[1:] *= 0.72
            w.set(tag + "_wave", native._wave(v, [0.004, 0.074, 0.015, 0.041][i]))
            w.set(tag + "_mult", "16" if role == "guitar" and i == 1 else "8")
            w.set(tag + "_ltune", str(offset))
            w.set(tag + "_rtune", str(-offset))
        attack = 3
        cutoff = {"guitar": 4530, "piano": 3120}.get(role, 7400)
        patch._envelope(it, attack, 25, ms * 0.79, sustain, round(np.clip(ms * 0.25, 26, 118)), cutoff, 0.77, 4400)
        patch._effects(
            it,
            patch._saturation(2.2, 0.38),
            patch._space(0.104 + min(0.134, width * 0.16)),
        )
    return tr


def pitched(y, role, name, bpm, *, voice_limit=1):
    bass = role == "bass"
    vocal = role == "vocals"
    lo, hi = (25, 54) if bass else (42, 84) if vocal else (40, 91)
    width = np.std(y[:, 0] - y[:, 1]) / (np.std(y[:, 0] + y[:, 1]) + 1e-8)
    stereo = role == "guitar" and width > 0.48 and min(np.std(y, axis=0)) > 0.22 * np.std(y)
    if role == "guitar":
        from . import guitar

        electric = guitar.electric(y, name, bpm, stereo)
        if electric:
            yield from electric
            return
    main = None
    for layer in range(1 if bass or vocal else 2):
        if stereo or not layer:
            spec = _frames(
                y[:, layer : layer + 1] if stereo else y,
                bpm,
                5376 if bass else 3584,
                SIZE,
                round(SIZE * (5700 if bass else 12500) / SR),
            )
        k, pitch, amp = _harmonics(spec, lo, hi, bass, vocal)
        if main is not None:
            if np.linalg.norm(amp) < 0.26 * np.linalg.norm(main):
                break
            amp[amp < main * 0.22] = 0
        rows = _segments(k, pitch, amp, bpm, layer > 0, vocal)
        if not rows:
            break
        if vocal:
            for instrument, events in articulation.voice(spec, pitch, amp, rows, bpm, width, voice_limit, SIZE, STEP):
                yield Line(role, instrument, events, amp)
            yield from _texture(spec, role, amp, bpm)
            break
        title = name + (" II" if layer else "")
        tr = _tone(title, role, spec, pitch, amp, rows, bpm, width)
        if stereo:
            tr.find("instrumenttrack").set("pan", str(56 if layer else -56))
        yield Line(role, tr, rows, amp)
        if not layer and role in ("guitar", "other"):
            yield from _texture(spec, role, amp, bpm)
        if bass or layer:
            break
        # Preserve chord members confined to the other stereo channel.
        if stereo:
            right = _frames(y[:, 1:], bpm, 3584, SIZE, spec.shape[1])
            spec = np.hypot(spec * 0.54, right * 0.84)
            del right
        backing, levels = chords.accompaniment(spec, pitch, rows, bpm, SIZE, STEP)
        if backing and np.linalg.norm(levels) > 0.078 * np.linalg.norm(amp):
            if stereo:
                tr.find("instrumenttrack").set("pan", "-38")
            title = name + " II"
            # A quiet backing patch carries all the simultaneous chord members.
            bed = _tone(title, role, spec, pitch, amp, backing, bpm, width)
            if stereo:
                bed.find("instrumenttrack").set("pan", "42")
            yield Line(role, bed, backing, levels)
            break
        if stereo:
            continue
        # A second pass can find a chord voice or a counterline. Remove the
        # main note's harmonic stack before tracking it, never subtract PCM.
        main = amp
        f = native._hz(pitch) * SIZE / SR
        for h in range(1, 13):
            center = np.rint(f * h).astype(int)
            ok = np.flatnonzero(center < spec.shape[1] - 12)
            if not len(ok):
                break
            spread = min(10, 5 + h)
            spec[ok[:, None], center[ok, None] + np.arange(-spread, spread + 1)] *= 0.04


def _hits(amp, bpm, span, threshold):
    """Locate attacks independently for the body, wire and top of the kit."""
    step = 60 * STEP / (48 * bpm)
    peak = max(1e-7, np.percentile(amp, 99.7))
    x = np.pad(amp / peak, (5, 5))
    prev = ndimage.minimum_filter1d(x, 5, origin=2)
    flux = np.maximum(0, x - prev)
    rise = flux * 0.72 + x * 0.28
    peaks = signal.find_peaks(rise, height=threshold, distance=max(2, round(span / step)), prominence=0.075)[0]
    for i in peaks:
        j = i
        while j > i - 4 and x[j - 1] > 0.26 * x[i] and x[j - 1] < x[j]:
            j -= 1
        a = max(0, j - 5)
        b = i - 5
        if 0 <= b < len(amp):
            yield a, b, int(np.clip(round(105 * x[i] ** 0.8), 8, 145))


def _noise(title, hz, env, mode):
    tr, it = native.track(title, 65)
    inst = li.triple_osc(dict(wave=2, voices=1), None)
    inst[0].set("wavetype0", "6")
    it.append(inst)
    it.append(li.eldata())
    patch._envelope(it, *env, hz, 1.06)
    it.find("eldata").set("ftype", str(mode))
    patch._effects(it, lmms.width_effect(0.61), patch._space(0.087))
    return tr


def _texture(spec, role, amp, bpm):
    """Track broad-band attacks that a harmonic oscillator cannot play.

    Median energy within each small band rejects isolated overtones. Give
    noisy consonants or strums their own envelopes on a filtered noise voice.
    """
    lo, hi = (3800, 10900) if role == "vocals" else (2300, 7600)
    band = spec[:, round(lo * SIZE / SR) : round(hi * SIZE / SR) : 3]
    n = band.shape[1] // 10
    diffuse = np.median(band[:, : n * 10].reshape(len(spec), 10, n), axis=-1)
    level = np.linalg.norm(diffuse, axis=1) * np.sqrt(3 * n)
    if np.linalg.norm(level) < 0.029 * np.linalg.norm(amp):
        return
    scale = np.percentile(level, 99.6)
    if scale < 1e-6:
        return
    # One note per syllable or noise burst, including sustained rasps.
    step = 60 * STEP / (48 * bpm)
    peaks = (
        signal.find_peaks(
            np.pad(level / scale, 1), height=0.11, prominence=0.074, distance=max(2, round(0.076 / step))
        )[0]
        - 1
    )
    events = []
    for q in peaks:
        a = q
        while a > 0 and q - a < 0.072 / step and level[a - 1] > 0.31 * level[q] and level[a - 1] <= level[a]:
            a -= 1
        b = q + 1
        while b < len(level) and b - q < 0.34 / step and level[b] > 0.38 * level[q]:
            b += 1
        if events:
            t, n, k, v, p = events[-1]
            events[-1] = (t, min(n, a * STEP - t), k, v, p)
        events.append((int(a * STEP), int((b - a) * STEP), 60, int(np.clip(level[q] / scale * 126, 8, 165)), []))
    rows = [r for r in events if r[1] >= 3]
    if len(rows) < 2:
        return
    freq = np.arange(10) * (hi - lo) / 10 + lo
    centroid = float(np.average(freq, weights=np.mean(diffuse**2, axis=0)))
    name = {"vocals": "Breath", "guitar": "Drive", "other": "Air"}[role]
    tr = _noise(name, round(centroid), (5, 15, 147, 0.25, 58), 2)
    yield Line(role, tr, rows, level)


def _time_hits(y, rows, name, bpm):
    """Locate the leading edge inside the coarse spectrogram attack.

    A sustained cymbal or bass swell need not have a distinct rising edge.
    Keep the original onset if the increase is weak or ambiguous.
    """
    lo, hi = {"Kick": (34, 145), "Snare": (140, 410), "Clap": (710, 5300), "Hats": (6800, 17000)}[name]
    sos = signal.butter(3, (lo, hi), fs=SR, btype="band", output="sos")
    step = SR * 60 / (48 * bpm)
    frame = round(SR * 0.004)
    mono = y.mean(axis=1)
    wave = signal.sosfiltfilt(sos, mono)
    level = np.sqrt(np.mean(wave[: len(wave) // frame * frame].reshape(-1, frame) ** 2, axis=1))
    slope = np.diff(ndimage.gaussian_filter1d(level, 1.1), prepend=0)
    radius = round(0.026 * SR / frame)
    adjusted = []
    for t, n, k, v, b in rows:
        a = round(t * step / frame)
        start = max(0, a - radius)
        end = min(len(level), a + radius + 1)
        pos = start + np.argmax(slope[start:end])
        if slope[pos] > 0.135 * max(1.0e-8, level[start:end].max()):
            t = int(round(pos * frame / step))
        if adjusted:
            pt, pn, pk, pv, pb = adjusted[-1]
            t = max(pt + 1, t)
            adjusted[-1] = (pt, min(pn, t - pt), pk, pv, pb)
        adjusted.append((t, n, k, v, b))
    return adjusted


def _cymbal_tail(hits, amp, bpm):
    """Measure the body 120 ms after a hit, before the next strike."""
    delay = round(0.12 * 48 * bpm / (60 * STEP))
    levels = []
    for i, (_, peak, _) in enumerate(hits):
        end = hits[i + 1][0] if i + 1 < len(hits) else len(amp)
        start = peak + max(1, delay)
        if start + 2 <= end:
            levels.append(np.mean(amp[start : start + 2]) / max(1.0e-8, amp[peak]))
    return float(np.clip(np.median(levels) * 0.68, 0.034, 0.43)) if levels else 0.034


def percussion(y, bpm):
    spec = _frames(y, bpm, 1536, 2048, 980)

    def energy(lo, hi):
        return np.linalg.norm(spec[:, max(1, round(2048 * lo / SR)) : round(2048 * hi / SR)], axis=1)

    low = energy(28, 136)
    mid = energy(145, 388)
    mid_peak = mid.max()
    crack = energy(760, 4750)
    top = energy(5900, 17500)
    ref = max(1e-7, np.percentile(np.linalg.norm(spec, axis=1), 99))
    for name, amp, span, threshold, ms in [
        ("Kick", low, 0.124, 0.195, 190),
        ("Snare", np.sqrt(mid * crack), 0.11, 0.18, 159),
        ("Clap", crack, 0.078, 0.175, 121),
        ("Hats", top, 0.054, 0.12, 135),
    ]:
        if np.percentile(amp, 99.7) < 0.012 * ref:
            continue
        hits = list(_hits(amp, bpm, span, threshold))
        if not hits:
            continue
        ticks = 48 * bpm / 60000
        sustain = _cymbal_tail(hits, amp, bpm) if name == "Hats" else 0.034
        cap = max(ms * 1.6, 1250 * sustain) if name == "Hats" else ms * 1.6
        rows = []
        lengths = []
        pitches = []
        for j, (a, b, v) in enumerate(hits):
            nxt = hits[j + 1][0] * STEP if j + 1 < len(hits) else len(amp) * STEP
            n = min(nxt - a * STEP, round(cap * ticks))
            if n < 2:
                continue
            if name in ("Snare", "Clap"):
                near = slice(max(0, b - 1), b + 4)
                # Ignore mid-band leakage from a beater on the kick.
                if mid[near].max() < low[near].max() * 0.62 and crack[b] < low[near].max() * 0.34:
                    continue
                if name == "Snare" and mid[b] < 0.19 * mid_peak:
                    continue
            tail = amp[b : b + max(2, n // STEP)]
            decay = np.flatnonzero(tail < amp[b] * 0.26)
            length = min(n, max(3, (int(decay[0]) if len(decay) else len(tail)) * STEP + (b - a) * STEP))
            lengths.append(length / ticks)
            rows.append((a * STEP, length, 60, v, []))
            if v > 55 and name in ("Snare", "Kick"):
                lo, hi = (2, 6) if name == "Kick" else (6, 15)
                center = np.mean(spec[b : b + 3], axis=0)
                k = np.argmax(center[lo:hi]) + lo
                u, r, s = center[k - 1 : k + 2]
                pitches.append((k + 0.5 * (u - s) / min(-1e-8, u - 2 * r + s)) * SR / 2048)
        if not rows:
            continue
        decay = float(np.clip(np.percentile(lengths, 65) * 1.32, ms * 0.49, ms * 1.57))
        if name == "Kick":
            rows = [(max(0, t - 1), n if t > 0 else max(1, n - 1), key, v, b) for t, n, key, v, b in rows]
        if name in ("Kick", "Snare"):
            kick = name == "Kick"
            center = float(np.median(pitches)) if pitches else (64 if kick else 203)
            tr, it = native.track(name, 49)
            it.append(
                drums.kicker_xml(
                    dict(
                        startfreq=361 if kick else 529,
                        endfreq=np.clip(center * (0.77 if kick else 0.89), 36, 285),
                        decay=decay,
                        dist=3.45 if kick else 3.92,
                        distend=1.26,
                        gain=1,
                        env=0.47,
                        noise=0.045 if kick else 0.49,
                        click=0.31,
                        slope=0.023 if kick else 0.063,
                    )
                )
            )
            it.append(li.eldata())
        else:
            hat = name == "Hats"
            release = 43 + 210 * sustain if hat else 43
            tr = _noise(name, 7390 if hat else 2330, (0.38, 5, decay, sustain, release), 1 if hat else 2)
        yield Line("drums", tr, _time_hits(y, rows, name, bpm), amp)
