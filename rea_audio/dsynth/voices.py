"""Learn playable instruments from a generated performance, one attack at a time."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import cdist
from .performance import RATE, HOP
from . import sf2, balance


@dataclass
class Event:
    tick: int
    length: int
    key: int
    wave: np.ndarray
    feature: np.ndarray
    level: float
    vel: int = 0


def _db(x):
    return 10 * np.log10(np.maximum(1e-10, x))


def _envelope(x, hop=128):
    n = len(x) // hop
    return _db(np.mean(x[: n * hop].reshape(n, hop, -1) ** 2, axis=(1, 2)))


def _beats(track):
    beats = []
    for bar in track["bars"]:
        beats.extend(np.linspace(bar["t0"], bar["t1"], bar.get("beats", 4), endpoint=False))
    if not beats:
        raise ValueError("A beat grid is required for playable instruments.")
    return np.array(beats + [track["bars"][-1]["t1"]])


def timing(track, drums):
    # Refine the beat reader's offset with the sharpest recurring drum edges.
    b = _beats(track)
    bpm = round(track["rhythm"]["bpm"])
    step = 60 / bpm
    if len(b) > 5 and np.max(abs(b[:-1] - b[0] - np.arange(len(b) - 1) * step)) < 0.04:
        b = b[0] + np.arange(len(b)) * step
    if drums is not None:
        d = _envelope(drums, 64)
        offsets = np.arange(-0.04, 0.041, 0.001)
        k = np.clip(np.rint((b[:-1, None] + offsets) * RATE / 64).astype(int), 4, len(d) - 5)
        scores = np.maximum(d[k + 3] - d[k - 3], 0).mean(0)
        shift = offsets[scores.argmax()] if max(scores) > 1 else 0.0
    else:
        shift = 0.0
    # Include the start of the attack inside its instrument, even on the first key.
    b += max(-b[0], shift - 0.012)
    ticks = np.rint((b - b[0]) * 48 / step).astype(int)
    return b, ticks, bpm


def _pitch(bank, a, b, bass):
    start = max(0, round(a / HOP))
    end = min(len(bank["mid_pitch"]), max(start + 1, round(b / HOP)))
    f = bank["mid_pitch"][start:end].astype(float) / 4
    db = bank["mid_level"][start:end].astype(float) / 2 - 96
    if not len(f):
        return None
    # Vote for a harmonic series across the sounding portion. A loud overtone
    # shouldn't move the lead an octave up or turn the bass into the kick.
    m = 69 + 12 * np.log2(np.maximum(f, 1) / 440)
    lo, hi = (25, 53) if bass else (48, 91)
    fundamental = (m >= lo - 0.5) & (m < hi + 0.5)
    if not fundamental.any():
        return None
    w = np.where(f > 0, 10 ** ((db - db.max()) / 15), 0)
    k = np.rint(m).astype(int)
    score = np.bincount(k[fundamental] - lo, weights=w[fundamental], minlength=hi - lo + 1)
    for h in range(2, 7):
        v = np.rint(m - 12 * np.log2(h)).astype(int)
        mask = (v >= lo) & (v <= hi)
        add = np.bincount(v[mask] - lo, weights=w[mask], minlength=len(score))
        score += add * (0.55 / np.sqrt(h)) * (score > 0)
    return int(np.argmax(score)) + lo


def _texture(y):
    # Coarse shape and spectral balance, insensitive to oscillator phase.
    edges = 1100 * np.expm1(np.linspace(0, np.log1p(16000 / 1100), 42))
    win = 2688
    v = np.pad(y, ((win // 2, win // 2), (0, 0)))
    idx = np.rint(np.linspace(0, len(y), 12)).astype(int)
    frames = v[idx[:, None] + np.arange(win), :]
    z = np.fft.rfft(frames * np.hanning(win)[None, :, None], axis=1)
    power = (abs(z) ** 2).mean(2)
    bands = np.add.reduceat(power, np.rint(edges[:-1] * win / RATE).astype(int), axis=1)
    db = _db(bands)
    return np.maximum(db - db.max(), -52).ravel()


def _clusters(x, k):
    if len(x) <= 1 or k <= 1:
        return [np.arange(len(x))]
    labels = fcluster(linkage(x, method="ward"), t=min(k, len(x)), criterion="maxclust")
    return [np.flatnonzero(labels == i) for i in np.unique(labels)]


def _segments(wave, times, ticks, role):
    # Measure attacks at sixteenth-note resolution within each beat.
    drums = role == "drums"
    bass = role == "bass"
    d = _envelope(wave)
    peak = np.percentile(d, 99.5)
    for a, b, u, v in zip(times, times[1:], ticks, ticks[1:]):
        if v - u < 4 or b - a < 0.075:
            continue
        # The reverse bass often decays a few ms over the next downbeat.
        offset = 0.017 if bass and times[0] > 0.01 else 0
        points = (a + offset + (b - a) * np.arange(33) / 32) * RATE
        energy = np.array(
            [
                d[max(0, round(s / 128)) : max(1, round(e / 128))].mean() if s / 128 < len(d) - 1 else -100
                for s, e in zip(points, points[1:])
            ]
        )
        cuts = [0]
        for j in (8, 16, 24):
            before = energy[j - 4 : j].min()
            after = energy[j : j + 5].max()
            if after < peak - 30:
                continue
            rise = after - before
            if drums:
                retrigger = rise > 6.5 and after > energy[j - 5 : j].mean() + 3
            elif bass:
                retrigger = j == 16 and rise > 7.5 and after > energy[j - 4 : j].mean() + 3
            else:
                retrigger = (
                    rise > (4.5 if j == 16 else 11.0)
                    and after > energy[j - 4 : j].mean() + 2.5
                    and after > energy[:j].max() - 4
                )
            if retrigger:
                cuts.append(j)
        cuts.append(32)
        for i, j in zip(cuts, cuts[1:]):
            start = int(round(points[i]))
            end = min(len(wave), round(points[j]))
            if end - start < 0.035 * RATE:
                continue
            x = wave[start:end]
            rms = np.sqrt(np.mean(x * x))
            if rms < max(0.0004, 10 ** ((peak - 37) / 20)):
                continue
            if not drums and i == 0 and len(cuts) > 2 and energy[i:j].max() < peak - 31:
                continue
            tick = round(u + (v - u) * i / 32)
            length = round(u + (v - u) * j / 32) - tick
            yield start, end, int(tick), int(length), float(rms)


def events(wave, bank, times, ticks, role):
    notes = []
    for start, end, tick, length, rms in _segments(wave, times, ticks, role):
        n = end - start
        if role == "drums":
            key = 36
        elif role == "bass":
            key = _pitch(bank, start + n * 0.43, start + n * 0.9, True)
        else:
            key = _pitch(bank, start + n * 0.20, start + n * 0.51, False)
        if key is None:
            continue
        x = wave[start:end]
        feature = _texture(x)
        notes.append(Event(tick, length, key, x, feature, rms))
    if not notes:
        return []
    if role != "drums":
        counts = np.bincount([e.key for e in notes], minlength=128)
        for e in notes:
            if counts[e.key] < 0.14 * counts[e.key - 12]:
                e.key -= 12
            elif counts[e.key] < 0.06 * counts[e.key + 12]:
                e.key += 12
        if role != "bass":
            counts = np.bincount([e.key for e in notes], minlength=128)
            for e in notes:
                neighbors = counts[e.key - 1 : e.key + 2]
                if counts[e.key] < 0.07 * max(neighbors):
                    e.key += int(np.argmax(neighbors)) - 1
    if role == "drums":
        # Map distinct percussive articulations to separate piano keys.
        matrix = np.array([e.feature for e in notes])
        groups = _clusters(matrix, min(18, max(2, len(notes) // 6)))
        order = sorted(groups, key=lambda g: -np.median([notes[i].level for i in g]))
        for k, group in enumerate(order):
            for i in group:
                notes[i].key = 36 + k
    return notes


def _loop(x, key, gate):
    # Equal-power crossfade to a pitch-synchronous sustain. The attack plays
    # once. Holding or shortening the MIDI note controls the sustained sound.
    period = RATE / (440 * 2 ** ((key - 69) / 12))
    end = min(len(x) - 3, round(gate))
    span = round(max(1, round(0.48 * end / period)) * period)
    start = end - span
    if start < 64 or span < 64:
        return None
    n = min(start - 8, span // 2, round(0.004 * RATE))
    t = np.linspace(0, np.pi * 0.5, n, dtype="f")[:, None]
    x[end - n : end] = np.cos(t) * x[end - n : end] + np.sin(t) * x[start - n : start]
    return start, end - 1


def _shape(note, group, role):
    x = note.wave.copy()
    same = [e.wave * (note.level / e.level) for e in group if abs(len(e.wave) - len(x)) < 16]
    if len(same) > 1:
        # Learn a common timbre from repeats without averaging conflicting phases.
        size, hop = 2048, 512
        eq = balance._filters(size, 78)

        def power(y):
            return balance._energy(y.mean(1), size, hop, eq)

        base = power(x)
        floor = max(float(base.max()) * 1e-6, 1e-6)
        stack = np.stack([np.log(power(np.resize(y, x.shape)) + floor) for y in same])
        target = 0.55 * stack.mean(0) + 0.45 * np.median(stack, axis=0)
        curves = np.clip(np.exp((target - np.log(base + floor)) * 0.47), 0.4, 2.5).astype("f")
        for c in range(2):
            x[:, c] = balance._apply(x[:, c], curves, size, hop, eq)
    attack = min(74, len(x) // 6)
    x[:attack] *= np.linspace(0, 1, attack)[:, None]
    x[-attack:] *= np.linspace(1, 0, attack)[:, None]
    loop = None
    ratio = 1.0
    if role != "drums":
        d = _envelope(x)
        active = np.where(d >= d.max() - 7)[0]
        ratio = np.clip((active[-1] + 1) * 128 / len(x) - 0.025, 0.32, 0.98)
        if role != "bass":
            ratio = np.clip(ratio, 0.43, 0.88)
            delay = np.maximum(0, np.arange(len(x)) / RATE - ratio * len(x) / RATE)
            x *= np.minimum(2.4, 10 ** (delay * 2.45))[:, None]
        loop = _loop(x, note.key, ratio * len(x) + round(0.017 * RATE))
    return x, loop, float(ratio)


def _layers(notes, drums):
    # Independent pitch and attack families. Keep a small, reusable set of
    # representative sounds in place of one sample per MIDI event.
    features = np.array(
        [np.r_[e.feature, np.full(35, 23 * np.log2(e.length)), np.full(48, 20 * np.log10(e.level))] for e in notes]
    )
    groups = _clusters(features, min(10 if drums else 21, max(1, round(len(notes) ** 0.65))))
    rows = []
    for g in groups:
        f = features[g]
        exemplar = g[cdist(f, np.mean(f, axis=0, keepdims=True)).argmin()]
        rows.append((notes[exemplar], [notes[i] for i in g]))
    return sorted(rows, key=lambda pair: pair[0].level)


def _keyboard(notes, role):
    """Pick stable, in-tune attacks for writing new lines at normal velocity.

    A slide can be the right gesture in a phrase but a poor sustain for a new
    key. Rank the attack and sustain separately and prefer accurate roots.
    """
    best = {}
    bass = role == "bass"
    threshold = np.percentile([e.level for e in notes], 60) * 0.45
    for e in notes:
        if e.level < threshold:
            continue
        f = 440 * 2 ** ((e.key - 69) / 12)
        x = e.wave
        if len(x) * f / RATE < 5:
            continue
        stop = min(round((0.318 if bass else 0.164) * RATE), round(0.87 * len(x)))
        if stop * f / RATE < 4:
            continue

        def confidence(z):
            y = z.mean(1)
            n = 2 ** int(np.ceil(np.log2(len(y) * 4)))
            v = abs(np.fft.rfft(y * np.hanning(len(y)), n))
            peak = np.max(v)
            i = round(f * n / RATE)
            k = np.argmax(v[max(1, round(i * 0.7)) : int(i * 1.32)]) + max(1, round(i * 0.7))
            ratio = v[k] / max(1e-8, peak)
            return ratio * max(0, 1 - abs(k * RATE / n / f - 1) * 15)

        c = confidence(x[:stop])
        s = confidence(x[round(stop * 0.4) : stop])
        merit = 0.5 * c + 0.5 * s + 0.09 * min(stop / 7000, 1)
        if merit > best.get(e.key, (0, None))[0]:
            best[e.key] = (merit, e, stop)
    roots = sorted(k for k, (score, _, _) in best.items() if score > 0.69)
    zones = []
    for i, key in enumerate(roots):
        _, e, stop = best[key]
        x = e.wave[: stop + 32].copy()
        loop = _loop(x, key, stop)
        if not loop:
            continue
        x[:64] *= np.linspace(0, 1, 64)[:, None]
        x *= min(0.8 / abs(x).max(), (0.24 if bass else 0.2) / np.std(x))
        zones.append(
            dict(
                key=key,
                lokey=(roots[i - 1] + key) // 2 + 1 if i else 0,
                hikey=(roots[i + 1] + key) // 2 if i + 1 < len(roots) else 127,
                lovel=0,
                hivel=67,
                loop=loop,
                wav=(x, RATE),
                release_s=0.19 if bass else 0.72,
            )
        )
    return zones


def instrument(name, notes, role, dest):
    drums = role == "drums"
    keys = sorted(set(e.key for e in notes))
    zones = [] if drums else _keyboard(notes, role)
    anchors = [z["key"] for z in zones]
    if anchors:
        sf2.write(
            dest.with_name(name + " Keys.sf2"),
            name + " Keys",
            [dict(z, hivel=127) for z in zones],
            release_s=0.19 if role == "bass" else 0.72,
        )
    gain = 4.0
    # A stereo zone at LMMS volume 100 and SF2 gain 1 outputs about
    # 0.73 * (MIDI velocity / 127)^2. Leave room for louder notes.
    for i, key in enumerate(keys):
        items = [e for e in notes if e.key == key]
        layers = _layers(items, drums)
        centers = []
        sounds = []
        for model, group in layers:
            x, loop, ratio = _shape(model, group, role)
            transfer = 0.73 if abs(x[:, 0] - x[:, 1]).max() > 0.001 else 0.515
            minimum = np.sqrt(np.max(abs(x)) / (gain * transfer * 0.94)) * 127
            center = max(round(minimum) + 2, round(108 * np.sqrt(model.level / max(n.level for n in notes))))
            centers.append(max(45, min(center, 113)))
            sounds.append((group, x, loop, ratio, transfer, model.level))
        for j in range(len(centers) - 2, -1, -1):
            centers[j] = min(centers[j], centers[j + 1] - 2)
        if anchors:
            centers[0] = max(69, centers[0])
        for j in range(1, len(centers)):
            centers[j] = max(centers[j], centers[j - 1] + 2)
        for j, (group, x, loop, ratio, transfer, level) in enumerate(sounds):
            lv = (68 if anchors else 0) if j == 0 else (centers[j - 1] + centers[j]) // 2 + 1
            hv = 127 if j + 1 == len(centers) else (centers[j] + centers[j + 1]) // 2
            root = centers[j]
            x /= max(gain * transfer * (root / 127) ** 2, np.max(abs(x)) / 0.97)
            zones.append(
                dict(
                    key=key,
                    lokey=key if drums else ((keys[i - 1] + key) // 2 + 1 if i else 0),
                    hikey=key if drums else ((keys[i + 1] + key) // 2 if i + 1 < len(keys) else 127),
                    lovel=lv,
                    hivel=hv,
                    wav=(x, RATE),
                    loop=loop,
                    loop_until_release=True,
                )
            )
            for e in group:
                e.vel = int(np.clip(round(root * np.sqrt(e.level / level)), max(1, lv), min(hv, 126)))
                e.length = max(1, round(e.length * ratio))
    release = 0.055 if drums else 0.55 if role == "bass" else 2.0
    stats = sf2.write(dest, name, zones, release_s=release)
    return dict(stats, keys=keys, gain=gain, release=release, anchors=anchors)


def oscillator(name, notes, role, dest):
    """Distill stable note bodies to a single period for native TripleOscillator."""
    from . import pitched
    import soundfile as sf

    bass = role == "bass"
    anchors = _keyboard(notes, role)
    if not anchors:
        return None
    top = 440 * 2 ** ((max(z["key"] for z in anchors) - 69) / 12)
    harmonics = np.arange(1, min(96, int(15500 / top)) + 1)
    amps = []
    for zone in anchors:
        f = 440 * 2 ** ((zone["key"] - 69) / 12)
        x = zone["wav"][0]
        x = x[len(x) // 4 :]
        spec = abs(np.fft.rfft(x * np.hanning(len(x))[:, None], n=RATE, axis=0)).mean(1)
        mag = []
        for h in harmonics:
            width = max(5, min(0.3 * f, 0.015 * f * h))
            mag.append(np.linalg.norm(spec[int(h * f - width) : int(h * f + width) + 1]))
        amps.append(np.array(mag) / max(mag[0], 1e-8))
    levels = np.clip(np.median(amps, axis=0), 0, 2)
    phase = np.arange(2048) / 2048
    table = (np.sin(2 * np.pi * phase[:, None] * harmonics) * levels).sum(1)
    table *= 0.96 / max(abs(table))
    cycle = dest / (name + " cycle.wav")
    sf.write(cycle, table, RATE, subtype="PCM_24")
    params = pitched.default_params()
    params.update(
        voices=1 if bass else 3,
        attack_ms=4,
        decay_ms=125,
        sustain=0.84,
        release_ms=28 if bass else 104,
        cutoff_hz=min(17000.0, top * len(harmonics)),
        detune_cents=0 if bass else 10,
        stereo_spread=0.0 if bass else 0.78,
        unison_blend=0.68,
    )
    track, _ = pitched.lmms_track(params, dest, name + " Synth", level=0.55 if bass else 0.94, cycle=cycle)
    return track
