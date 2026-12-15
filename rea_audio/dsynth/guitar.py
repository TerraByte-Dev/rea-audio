"""Overdriven guitars, inferred from separate pick and pitch observations."""

from __future__ import annotations

from xml.etree import ElementTree as ET

import numpy as np
from scipy import ndimage, signal

from ..remake import lmms, lmms_instruments as li
from ..util import SR
from . import native, standalone as patch, transcribe as tr


def _drive(y):
    """Broad energy through the midrange is evidence of an overdriven amp.

    Look only at active frames. Use the median across the band to reject
    isolated clean harmonics, and require a rolloff above the speaker range.
    """
    if len(y) < 2048:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(y, 2048)[::1536]
    # Even coverage of the recording at bounded cost.
    frames = frames[:: max(1, len(frames) // 1800)]
    spec = np.abs(np.fft.rfft(frames * np.hanning(2048), axis=1))
    rms = np.linalg.norm(spec, axis=1)
    active = rms > max(1e-7, np.percentile(rms, 90) * 0.36)
    if active.sum() < 8:
        return None
    unit = spec[active] / rms[active, None]
    grit = float(np.median(np.median(unit[:, 40:160], axis=1)) * np.sqrt(120))
    power = np.mean(unit**2, axis=0)
    bite = power[58:154].sum()
    if grit < 0.21 or bite < 0.14 or power[265:].sum() > 0.07:
        return None
    # Estimate the speaker's upper resonance and edge independently.
    hz = np.fft.rfftfreq(2048, 1 / SR)
    edge = np.average(hz[80:165], weights=power[80:165] + 1e-10)
    top = hz[np.searchsorted(np.cumsum(power), 0.996)]
    return grit, float(edge), float(np.clip(top, 3300, 4900))


def _cabinet(cut1, cut2, gain1, gain2, q1, q2, mode):
    controls = ET.Element(
        "DualFilterControls",
        enabled1="1",
        enabled2="1",
        filter1=str(mode),
        filter2=str(mode),
        mix="0",
        gain1=str(gain1),
        gain2=str(gain2),
        cut1=li._f(cut1),
        cut2=li._f(cut2),
        res1=str(q1),
        res2=str(q2),
    )
    return lmms._effect("dualfilter", controls)


def _instrument(name, profile, pan):
    """A bright pick fading into a pair of independently vibrating strings."""
    grit, edge, top = profile
    h = np.arange(1, 97)
    # Different pick and pickup locations put nulls in different harmonics.
    pluck = np.sin(h * np.pi * 0.145) * np.sin(h * np.pi * 0.225) / h**1.35
    body = np.sin(h * np.pi * 0.18) * np.sin(h * np.pi * 0.24) / h**1.5
    body[1] *= 1.15
    body[2:] *= 1.42
    ring = np.clip(0.42 * grit, 0.08, 0.19)
    body[7] = body[0] * ring

    # One cycle spans eight string periods. Most of the scrape lives only
    # in the attack bank. Retain quiet sympathetic modes on the second string.
    scrape = np.cos(h * 10.853 + 0.793 * h * h) * np.minimum(h / 14, 1) * np.exp(-h / 51)
    string = np.clip(0.5 * grit, 0.08, 0.22) * scrape
    # With A2 at one eighth speed only every eighth bin is a string
    # harmonic. Suppress the low, regularly repeating rasp between them.
    between = h % 8 != 0
    string[between] *= 0.68 * np.minimum(1, 0.32 + 0.68 * h[between] / 27)
    modes = pluck[: len(h) // 8] * np.exp(-h[: len(h) // 8] / 6)
    modes[1] = modes[0] * 0.74
    modes[2:] *= 1.28
    modes[4] -= modes[0] * 0.07
    string[7::8] += modes
    string[7] *= 0.842
    string[15] *= 1.015
    string[23] += 0.06
    string[31] = ring * 0.43
    string[39] -= 0.045
    string[47] += 0.054
    string[63] = ring

    pick = pluck * h**0.68 * np.exp(-h / 20)
    pick[3] -= 0.116
    pick[7] = 0.178
    pick[9] = -0.112
    scrape[[7, 15, 39, 63]] += [0.47, -0.4, -0.4, 0.59]
    track = native.oscillator(name, body, False)
    it = track.find("instrumenttrack")
    it.set("vol", "55")
    it.set("pan", li._f(pan))
    w = patch._voices(it, [134, 111, 135, 177], -100, 200, 0, 6, 102)
    for tag, levels, offset, phase, mul in (
        ("a1", body, 0, 0.016, 8),
        ("a2", string, 12, 0.093, 1),
        ("b1", pick, -4, 0.017, 8),
        ("b2", scrape, -27, 0.437, 1),
    ):
        w.set(tag + "_wave", native._wave(levels, phase))
        w.set(tag + "_mult", str(mul))
        w.set(tag + "_ltune", str(offset))
        w.set(tag + "_rtune", str(-offset))
    # The pick opens the filter, then the top of the note decays while
    # the string rings. Every new MIDI key triggers its own envelope.
    patch._envelope(it, 0.26, 4, 226, 0.56, 24, edge * 1.12, 0.76, 4800)
    drive = float(np.clip(4.5 + 12.5 * grit, 7, 12))
    distortion = patch._saturation(drive, 0.967)
    distortion[0].set("inputGain", "2.68")
    distortion[0].set("outputGain", li._f(0.22 * drive))
    cutoff = top * 1.085
    patch._effects(
        it,
        distortion,
        _cabinet(edge * 0.354, edge, 111, 199, 1.25, 1.44, 2),
        _cabinet(cutoff, cutoff, 100, 100, 0.76, 0.76, 0),
        patch._space(0.103),
    )
    return track


def _frets(s):
    fft_size = tr.SIZE
    # Estimate local fundamentals and their partials; limit to plausible fretboard.
    keys = np.arange(36, 77)
    L = len(s)
    spec = s[:, : round(5100 * fft_size / SR)]
    # Interpolate spectral peaks onto a quarter-semitone grid.
    ix = np.where((spec > 0) & (spec == ndimage.maximum_filter1d(spec, 3, axis=1)))
    t, p = ix
    live = (p > 4) & (p < spec.shape[1] - 1)
    t, p = t[live], p[live]
    left, v, right = np.log(spec[t, p + np.arange(-1, 2)[:, None]] + 1.0e-9)
    hz = (p + 0.5 * (left - right) / np.minimum(-1.0e-7, left - 2 * v + right)) * SR / fft_size
    pitch = native._key(hz)
    grid = np.zeros((L, 120 * 4), np.float32)
    loc = np.rint(pitch * 4).astype(int)
    valid = (loc >= 0) & (loc < grid.shape[1])
    np.maximum.at(grid, (t[valid], loc[valid]), spec[t[valid], p[valid]])
    # Peak support includes slight tuning offsets.
    grid = ndimage.maximum_filter1d(grid, 5, axis=1)
    for _ in range(3):
        grid = np.maximum(grid, np.maximum(np.roll(grid, -1, axis=1), np.roll(grid, 1, axis=1)) * 0.58)
    k = np.arange(1, 12)
    bins = np.rint(4 * (np.arange(36, 89)[:, None] + 12 * np.log2(k))).astype(int)
    bands = grid[:, np.minimum(bins, grid.shape[1] - 1)]
    amp = np.linalg.norm(spec, axis=1)
    strength = bands / np.maximum(1e-8, grid.max(1))[:, None, None]
    h = strength**0.76
    base = h[:, :, 0]
    harmonic = h @ np.array([1, 0.93, 0.92, 0.71, 0.65, 0.51, 0.53, 0.38, 0.33, 0.23, 0.21])
    # Keep evidence of a low root even where a guitar amp suppresses the fundamental
    root = (
        harmonic
        * (0.47 + 0.53 * np.minimum(1, base * 2.8))
        * (0.5 + 0.5 * np.minimum(1, (h[:, :, 1] + h[:, :, 2]) * 1.8))
    )
    five = root[:, 7 : 7 + len(keys)]
    pair = np.minimum(root[:, : len(keys)], five)
    score = root[:, : len(keys)] + 0.35 * pair
    score *= np.interp(keys, [36, 39, 51, 59, 67, 76], [0.71, 1, 1.13, 1.02, 0.92, 0.80])
    # A distorted fifth can generate a difference tone an octave below
    # the played root. Prefer the upper pair if both strings are strong
    # and there is little independent support for the lower voicing.
    bottom = base[:, : len(keys)]
    support = base[:, 7 : 7 + len(keys)]
    upper = np.minimum(base[:, 12:-7], base[:, 19:])
    low = score[:, : upper.shape[1]]
    weak = (bottom[:, : low.shape[1]] < 0.63) & (support[:, : low.shape[1]] < 0.2)
    low[(upper > 0.72) & weak] *= 0.34
    score[(bottom < 0.10) & (support < 0.24)] *= 0.43
    scale = score.max(1, keepdims=True)
    choice = tr._path(score / np.maximum(0.05, scale))
    j = np.arange(L)
    ratio = five[j, choice] / np.maximum(root[j, choice], 0.01)
    return keys[choice], ratio, base[j, choice + 7], base[j, choice + 12], amp


def _movement(s, k):
    # Sub-semitone tuning of the first five partials.
    pitch = native._hz(k)[:, None] * np.arange(1, 6)
    center = pitch * tr.SIZE / SR
    idx = np.arange(len(k))[:, None, None]
    bins = center.round().astype(int)[:, :, None] + np.arange(-8, 9)
    width = np.maximum(1.1, center * 0.042)[:, :, None]
    peaks = np.argmax(s[idx, bins] * (np.abs(bins - center[:, :, None]) < width), 2)
    loc = center.round().astype(int) + peaks - 8
    band = s[np.arange(len(k))[:, None], loc]
    h = band**1.5
    left, v, right = np.log(s[np.arange(len(k))[:, None], loc + np.arange(-1, 2)[:, None, None]] + 1.0e-9)
    pos = loc + 0.5 * (left - right) / np.minimum(-1e-7, left - 2 * v + right)
    offset = 12 * np.log2(np.maximum(0.1, pos / center))
    confidence = h * np.exp(-1.15 * offset**2)
    return ndimage.gaussian_filter1d((confidence * offset).sum(1) / (confidence.sum(1) + 1.0e-9), 0.72)


def _rearticulate(t, bright, amp, step):
    """A new pick normally raises either the upper partials or the whole note."""
    i = min(len(amp) - 1, round(t / 2))
    if i < 2:
        return True
    before = slice(max(0, i - max(2, round(0.071 / step))), i)
    after = slice(i, i + max(2, round(0.043 / step)))
    return (
        np.mean(bright[after]) > 1.34 * np.mean(bright[before]) + 1e-8
        or np.mean(amp[after]) > 1.19 * np.mean(amp[before]) + 1e-8
    )


def _connect(gestures, step):
    """Keep one held key through changes of colour, except on fresh attacks."""
    previous = None
    for attack in gestures:
        t, n, key, intervals, muted, picked = attack
        if previous:
            start, length, last, chord, damped, _ = previous
            single = len(chord) == len(intervals) == 1
            if single and not (muted or damped) and t == start + length and length + n <= 192:
                # The octave can briefly overtake its fundamental on a ringing string.
                flip = abs(key - last) == 12 and min(n, length) * step / 2 < 0.17
                if not picked and (flip or key == last):
                    previous[1] = length + n
                    if flip and length < n:
                        previous[2] = key
                    continue
            yield previous
        previous = attack
    if previous:
        yield previous


def _bends(t, n, key, pitch, step, following):
    # Sustain through weak frames and retain vibrato in the measured contour.
    frames = np.arange((t + 1) // 2, (t + n) // 2)
    drift = (pitch[frames] - key + 6) % 12 - 6
    good = np.abs(drift) < 0.88
    if not np.any(good):
        return []
    contour = np.interp(frames, frames[good], drift[good])
    contour = ndimage.gaussian_filter1d(contour, 0.62)
    # Only approach a neighbouring fret where a pitch transition was heard
    # without a new attack. Do not bend a chord through a shared MIDI wheel.
    if following and len(contour) >= 6:
        pos, _, next_key, intervals, muted, picked = following
        delta = next_key - key
        if pos == t + n and len(intervals) == 1 and not (muted or picked) and 0 < abs(delta) <= 3:
            span = min(len(contour) // 2, max(2, round(0.044 / step)))
            contour[-span:] += np.linspace(0.1, 0.67, span) * delta
    points = []
    for frame, value in zip(frames, contour):
        amount = round(float(np.clip(value, -2.5, 2.5)), 2)
        if not points or abs(amount - points[-1][1]) >= 0.036:
            points.append((int(2 * frame - t), amount))
    return points


def _velocity(level, key, strings, muted):
    # Compensate for the shared amp compressing loud strums. Low notes and
    # short pick strokes have less power through the cabinet.
    strength = 65 * (level / 0.55) ** 1.78
    strength *= np.exp(np.clip((57 - key) * 0.021, -0.28, 0.20))
    strength *= 0.62 ** ((strings - 1) * 0.5)
    floor = (97 if muted else 67) * level
    return int(np.clip(round(max(floor, strength)), 4, 166))


def _upper_string(s, t, n, key, velocity, step):
    """Voice a short octave accent where the upper string swells over a held note."""
    if n * step / 2 < 0.14 or not 46 <= key <= 66:
        return None
    frames = np.arange((t + 1) // 2, (t + n) // 2)
    # Look for the octave and several of its partials. Avoid doubling
    # ordinary bright notes throughout their duration.
    center = native._hz(key) * tr.SIZE / SR
    harmonics = []
    for multiple in (1, 2, 4, 6, 8, 10):
        c = multiple * center
        harmonics.append(s[frames, round(c * 0.958) : round(c * 1.042) + 1].max(1))
    root, octave, *upper = harmonics
    high = np.linalg.norm(upper, axis=0)
    loudest = np.maximum(s[frames, :650].max(1), 1e-8)
    prominence = (0.44 * octave + 0.8 * high - 0.42 * root) / loudest
    level = ndimage.gaussian_filter1d(prominence, max(0.5, 0.025 / step))
    peak = np.argmax(level)
    if level[peak] < 0.74:
        return None
    groups, _ = ndimage.label(level > max(0.49, 0.68 * level[peak]))
    span = frames[groups == groups[peak]]
    if len(span) * step < 0.07 or len(span) == len(frames):
        return None
    start = max(1, 2 * int(span[0]) - t - 1)
    end = min(n, 2 * int(span[-1]) - t + 2)
    strength = min(0.56, 0.46 * (level[peak] - 0.28))
    return t + start, end - start, key + 12, max(3, round(velocity * strength)), []


def _perform(gestures, k, drift, amp, scale, step, s):
    groups = list(_connect(gestures, step))
    pitch = k + drift
    strokes = []
    for j, (t, n, key, intervals, muted, _) in enumerate(groups):
        a, b = (t + 1) // 2, (t + n) // 2
        level = float(np.sqrt(np.mean(amp[a:b] ** 2)) / scale)
        velocity = _velocity(level, key, len(intervals), muted)
        if muted:
            n = max(4, min(n - 1, round(0.084 * 2 / step)))
        # Leave a little space for a mute. A ringing note reaches the next
        # string's attack, even if the amp has grown quieter.
        length = n - 1 if muted else n
        bends = []
        if not muted and len(intervals) == 1:
            following = groups[j + 1] if j + 1 < len(groups) else None
            bends = _bends(t, length, key, pitch, step, following)
        for i, off in enumerate(intervals):
            strokes.append(
                (int(t + i), int(length - i), key + off, max(2, round(velocity * [1, 0.83, 0.76][i])), bends)
            )
        if bends:
            accent = _upper_string(s, t, length, key, velocity, step)
            if accent:
                strokes.append(accent)
    return strokes


def _strokes(s, y, bpm):
    """Locate short pick strokes independently of the ringing pitches."""
    k, ratio, fifth, octave_level, amp = _frets(s)
    # Muted strokes lose coherence between adjacent analysis frames.
    low = s[:, :650]
    units = low / (np.linalg.norm(low, axis=1, keepdims=True) + 1e-9)
    stable = (ndimage.gaussian_filter1d(units, 1.25, axis=0) ** 2).sum(1)
    drift = _movement(s, k)
    scale = max(np.percentile(amp, 96), 1e-7)
    step = 60 * 2 / (bpm * 48)
    strong = amp > 0.126 * scale
    # Locate pick noise with shorter windows than pitch tracking.
    _, t, z = signal.stft(y, fs=SR, nperseg=1024, noverlap=848)
    a = np.abs(z[6:118]).T
    flux = np.maximum(0, np.diff((a.reshape(len(a), 28, 4) ** 2).sum(2) ** 0.39, prepend=0, axis=0)).sum(1)
    flux = ndimage.gaussian_filter1d(flux, 1.6)
    mx = max(1e-7, np.percentile(flux, 99.5))
    ix = signal.find_peaks(flux / mx, distance=22, height=0.46, prominence=0.22)[0]
    picks = np.rint(t[ix] * 2 / step).astype(int)
    starts = np.r_[0, np.where(np.diff(np.where(strong, k, -1)) != 0)[0] + 1, len(k)]
    stop = 2 * len(k)
    onset = {0, stop}
    onset.update(int(pos) for pos in picks if 0 < pos < stop)
    for j in starts[1:-1]:
        if np.min(abs(picks - j * 2), initial=stop) > max(4, round(0.082 * 2 / step)):
            onset.add(j * 2)
    gestures = []
    bright = np.linalg.norm(s[:, 240:715], axis=1)
    sample = np.minimum(len(y), np.rint(np.arange(stop + 1) * step * SR / 2).astype(int))
    power = np.diff(np.cumsum(np.r_[0.0, y * y], dtype=float)[sample]) / np.maximum(1, np.diff(sample))
    edges = sorted(onset)
    for t, u in zip(edges, edges[1:]):
        a = (t + 1) // 2
        b = u // 2
        n = u - t
        if n < 5 or np.mean(strong[a:b]) < 0.55:
            continue
        key = int(np.argmax(np.bincount(k[a:b], weights=amp[a:b])))
        use = np.flatnonzero(k[a:b] == key) + a
        fifth_level = np.mean(fifth[use])
        chord = fifth_level > 0.36 and np.mean(ratio[use]) > (0.35 if fifth_level > 0.76 else 0.62) and key < 64
        octave = np.mean(octave_level[use]) > 0.45
        # Mutes decay before the next stroke. A changing spectrum on its
        # own is insufficient, especially under sustained distortion.
        region = power[t:u]
        edge = max(1, len(region) // 3)
        drops = np.mean(region[-edge:]) < 0.60 * np.mean(region[:edge])
        mute = n * step * 0.5 < 0.171 and drops and np.mean(stable[a:b]) < 0.894
        base = [0]
        if chord:
            base.append(7)
            if octave:
                base.append(12)
        gestures.append([int(t), int(n), key, base, mute, _rearticulate(t, bright, amp, step)])
    return _perform(gestures, k, drift, amp, scale, step, s), amp


def electric(y, name, bpm, stereo):
    """Use separate performances for wide guitars. Keep the standard
    chord tracker for clean recordings or inconclusive evidence."""
    primary = y[:, 0] if stereo else y.mean(1)
    profile = _drive(primary)
    if profile is None:
        return []
    parts = []
    for i, channel in enumerate((primary, y[:, 1]) if stereo else (primary,)):
        settings = profile if i == 0 else _drive(channel) or profile
        spec = tr._frames(channel[:, None], bpm, 4608, tr.SIZE, 1400)
        rows, levels = _strokes(spec, channel, bpm)
        if rows:
            pan = (-61 if i == 0 else 61) if stereo else 0
            track = _instrument(name + (" II" if i else ""), settings, pan)
            parts.append(tr.Line("guitar", track, rows, levels))
    if len(parts) != (2 if stereo else 1):
        return []
    return parts
