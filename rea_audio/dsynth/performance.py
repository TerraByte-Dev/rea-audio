"""A score for a bank of oscillators with a dynamic graphic equalizer.

The analyzer keeps peak frequencies, amplitudes and energy per EQ band. The
renderer takes just those controls and a seed. There are no samples, impulse
responses, complex spectra or measured phases in a score.
"""

from __future__ import annotations

from functools import lru_cache
import numpy as np
from scipy import fft, signal

RATE = 44100
HOP = 384
BANDS = 64
VOICES = 48
EQ_SIZE = 1536
EQ_STEP = HOP // 2


def _frames(x, size, hop):
    pad = size // 2
    return np.lib.stride_tricks.sliding_window_view(np.pad(x, pad), size)[::hop]


def _add(frames, hop, length):
    size = frames.shape[1]
    y = np.zeros((len(frames) - 1) * hop + size, np.float32)
    for i in range(0, size, hop):
        y[i : i + len(frames) * hop] += frames[:, i : i + hop].ravel()
    return y[size // 2 : size // 2 + length]


@lru_cache
def _window(size):
    return signal.windows.hann(size, sym=False).astype("f")


@lru_cache
def _filters():
    # Log spacing above 900 Hz, approximately linear near DC.
    f = fft.rfftfreq(EQ_SIZE, 1 / RATE)
    pos = np.log1p(f / 900) * ((BANDS - 1) / np.log1p((RATE / 2) / 900))
    k = np.clip(np.floor(pos).astype(int), 0, BANDS - 2)
    frac = (pos - k).astype("f")
    bank = np.maximum(0.0, 1 - abs(np.arange(BANDS)[:, None] - pos)).astype("f")
    bank /= bank.sum(1, keepdims=True)
    return k, frac, bank


def _analyze_channel(x, drum):
    size = 1536 if drum else 3072
    window = _window(size)
    frames = _frames(x, size, HOP)
    freq, amp = [], []
    for start in range(0, len(frames), 256):
        chunk = frames[start : start + 256] * window
        m = abs(fft.rfft(chunk, n=size * 2)) * (2 / window.sum())
        # A detected peak is one oscillator. Ignore tiny upper partials.
        peaks = (m[:, 1:-1] > m[:, :-2]) & (m[:, 1:-1] >= m[:, 2:])
        strength = np.where(peaks, m[:, 1:-1], 0)
        ix = 1 + np.argpartition(strength, -VOICES, axis=1)[:, -VOICES:]
        ix.sort(axis=1)
        rows = np.arange(len(ix))[:, None]
        a, b, c = [np.log(m[rows, ix + d] + 1e-10) for d in (-1, 0, 1)]
        offset = np.clip(0.5 * (a - c) / np.minimum(a - 2 * b + c, -1e-8), -0.5, 0.5)
        hz = (ix + offset) * RATE / (2 * size)
        db = (b - 0.25 * (a - c) * offset) * (20 / np.log(10))
        good = peaks[rows, ix - 1] & (db > -78) & (db > db.max(1, keepdims=True) - 52) & (hz > 26) & (hz < 15500)
        freq.append(np.where(good, np.rint(hz * 4), 0).astype("<u2"))
        amp.append(np.where(good, np.clip(np.rint(2 * (db + 96)), 1, 255), 0).astype("u1"))
    # Per-band RMS with no individual FFT bins or phase measurements retained.
    curves = []
    bank = _filters()[2]
    frames = _frames(x, EQ_SIZE, EQ_STEP)
    for start in range(0, len(frames), 384):
        z = fft.rfft(frames[start : start + 384] * _window(EQ_SIZE))
        power = (abs(z) ** 2) @ bank.T
        db = 10 * np.log10(np.maximum(power, 1e-10))
        curves.append(np.clip(np.rint(1.5 * (db + 100)), 0, 255).astype("u1"))
    return np.vstack(freq), np.vstack(amp), np.vstack(curves)


def analyze(y, drum=False):
    """Analyze stereo mid and side separately. Remove DC from separated parts."""
    y = np.asarray(y, dtype="f")
    if y.ndim == 1:
        y = y[:, None]
    x = signal.sosfilt(signal.butter(2, 22, fs=RATE, btype="highpass", output="sos"), y - y.mean(0), axis=0).astype(
        "f"
    )
    result = {}
    for ch, v in (("mid", x.mean(1)), ("side", 0.5 * (x[:, 0] - x[:, -1]))):
        if np.std(v) < 0.00005 and np.max(abs(v)) < 0.002:
            continue
        values = _analyze_channel(v, drum)
        for k, data in zip(("pitch", "level", "eq"), values):
            result[ch + "_" + k] = data
    return result


def _oscillators(freq, amp, n, rng):
    """Continue matching partials with integrated pitch and smooth births/deaths.
    Place a short Hann lobe at each moving frequency to sum many oscillators via FFT.
    """
    order = np.argsort(freq, axis=1)
    freq = np.take_along_axis(freq, order, axis=1)
    amp = np.take_along_axis(amp, order, axis=1)
    # Find closest previous peak by frequency. Keep vibrato and portamento.
    dim = freq.shape[1]
    idx = np.arange(len(freq))[:, None]
    stride = max(40000.0, float(freq.max()) + 1)
    grid = freq + idx * stride
    near = np.searchsorted(grid.ravel(), grid - stride)
    left = np.clip(near - 1, np.maximum(0, idx - 1) * dim, np.maximum(0, idx - 1) * dim + dim - 1)
    right = np.minimum(left + 1, np.maximum(0, idx - 1) * dim + dim - 1)
    closest = np.where(abs(freq - freq.ravel()[left]) < abs(freq - freq.ravel()[right]), left, right)
    prev = freq.ravel()[closest]
    same = (abs(prev - freq) < np.maximum(32.0, 0.03 * freq)) & (prev > 0) & (freq > 0)
    angles = rng.uniform(0, 2 * np.pi, freq.shape).astype("f")
    step = (prev + freq) * (np.pi * HOP / RATE)
    js = closest % dim
    for i in range(1, len(freq)):
        angles[i] = np.where(same[i], angles[i - 1, js[i]] + step[i], angles[i]) % (2 * np.pi)
    size = 4 * HOP
    bins = freq * (size / RATE)
    # The fractional-bin interpolation kernel is the transform of a centred Hann.
    frames = np.empty((len(freq), size), "f")
    for start in range(0, len(freq), 512):
        rows = slice(start, start + 512)
        p = bins[rows]
        k = np.rint(p).astype("i")[:, :, None] + np.arange(-2, 3, dtype="i")
        d = k - p[:, :, None]
        weights = 0.5 * np.sinc(d) + 0.25 * (np.sinc(d - 1) + np.sinc(d + 1))
        coeff = amp[rows] * np.exp(1j * angles[rows]) * size / 8
        z = np.zeros((len(p), size // 2 + 1), np.complex64)
        np.add.at(z, (np.arange(len(p))[:, None, None], np.clip(k, 0, size // 2)), coeff[:, :, None] * weights)
        frames[rows] = np.roll(fft.irfft(z), size // 2, axis=1)
    return _add(frames, HOP, n)


def _shape(x, curves, colour=0.0):
    """Dynamic EQ on newly generated sound. Overlap and add with no joins."""
    k, f, bank = _filters()
    window = _window(EQ_SIZE)
    frames = _frames(x, EQ_SIZE, EQ_STEP)
    processed = np.empty(frames.shape, "f")
    for start in range(0, len(frames), 384):
        rows = slice(start, start + 384)
        z = fft.rfft(frames[rows] * window)
        incoming = (abs(z) ** 2) @ bank.T
        db = curves[rows].astype("f") / 1.5 - 100 + colour
        target = np.where(db <= -99, 0.0, 10 ** (db * 0.1))
        gain = np.sqrt(target / np.maximum(incoming, 1e-14))
        z *= gain[:, k] * (1 - f) + gain[:, k + 1] * f
        processed[rows] = fft.irfft(z) * window
    return _add(processed, EQ_STEP, len(x)) * (2 / 3 * EQ_STEP / (EQ_SIZE / 4))


def _retune(freq, eq, semitones):
    """Move both the oscillator pitches and their filter envelopes. Keep the clock."""
    shift = np.broadcast_to(np.asarray(semitones, dtype="f"), (len(freq),))
    ratio = 2 ** (shift / 12)
    freq *= ratio[:, None]
    centers = 900 * np.expm1(np.linspace(0, np.log1p((RATE / 2) / 900), BANDS, dtype="f"))
    frame_ratio = np.interp(np.arange(len(eq)) / 2, np.arange(len(freq)), ratio)
    pos = np.log1p(centers[None, :] / frame_ratio[:, None] / 900) * ((BANDS - 1) / np.log1p((RATE / 2) / 900))
    i = np.clip(pos.astype(int), 0, BANDS - 2)
    frac = np.clip(pos - i, 0, 1)
    j = np.arange(len(eq))[:, None]
    return np.where(pos > BANDS - 1, 0, eq[j, i] * (1 - frac) + eq[j, i + 1] * frac).astype("f")


def render(score, n, seed=37, semitones=0.0, colour=0.0, width=1.0, noise=1.0):
    """Render stereo from the controls alone. A different seed produces a new take."""
    rng = np.random.default_rng(seed)
    channels = []
    for ch in ("mid", "side"):
        if ch + "_pitch" not in score:
            channels.append(np.zeros(n, "f"))
            continue
        freq = score[ch + "_pitch"].astype("f") * 0.25
        amp = score[ch + "_level"].astype("f")
        amp = np.where(freq > 0, 10 ** ((amp * 0.5 - 96) * 0.05), 0)
        eq = score[ch + "_eq"]
        if np.any(semitones):
            eq = _retune(freq, eq, semitones)
            amp[freq > RATE * 0.46] = 0
        y = _oscillators(freq, amp, n, rng)
        # The EQ opens space for high hats, breath and the diffuse reverb tail.
        y += rng.standard_normal(n, dtype="f") * (0.0002 * noise)
        if isinstance(colour, (int, float)):
            colour = np.linspace(-1, 1, BANDS, dtype="f") * colour
        for _ in range(2):
            y = _shape(y, eq, colour)
        channels.append(y)
    m, s = channels
    return np.column_stack((m + s * width, m - s * width))


# The mastering pass stores gain settings, never a reference or a synthesis target.
# The same linked mastering chain is printed to all stems so they sum to the master.
BUS_SIZE, BUS_STEP, BUS_BANDS = 3072, 768, 24


@lru_cache
def _bus_bank():
    f = fft.rfftfreq(BUS_SIZE, 1 / RATE)
    pos = np.log1p(f / 120) * ((BUS_BANDS - 1) / np.log1p((RATE / 2) / 120))
    return np.maximum(0.0, 1 - abs(np.arange(BUS_BANDS)[:, None] - pos)).astype("f")


def _ms(x, side):
    return (x[:, 0] - x[:, 1]) * 0.5 if side else (x[:, 0] + x[:, 1]) * 0.5


def _bus_power(x):
    window = _window(BUS_SIZE)
    frames = _frames(x, BUS_SIZE, BUS_STEP)
    return np.vstack(
        [(abs(fft.rfft(frames[i : i + 256] * window)) ** 2) @ _bus_bank().T for i in range(0, len(frames), 256)]
    )


def calibrate(reference, dry):
    """Set 24 broad EQ faders in mid and side, sampled every 70 ms.
    A separated tone may live in two stems. Their new oscillator phases are
    independent, so simply adding the same nominal gains can lose several dB.
    """
    from scipy.ndimage import gaussian_filter1d

    result = []
    for side in (False, True):

        def power(x):
            return gaussian_filter1d(_bus_power(_ms(x, side)), 2.0, axis=0)[::4]

        a, b = power(reference), power(dry)
        floor = max(1e-7, float(a.max()) * 1e-7)
        db = 10 * np.log10((a + floor) / (b + floor))
        db = gaussian_filter1d(db, 0.55, axis=1)
        result.append(np.rint(np.clip(db, -9, 9) * 4).astype("i1"))
    return np.array(result)


def _bus_eq(x, gains):
    window = _window(BUS_SIZE)
    frames = _frames(x, BUS_SIZE, BUS_STEP)
    dest = np.empty_like(frames)
    for i in range(0, len(frames), 256):
        piece = frames[i : i + 256]
        pos = np.arange(i, i + len(piece))
        j = pos // 4
        balance = (pos % 4).astype("f")[:, None] / 4
        db = gains[j] * (1 - balance) + gains[np.minimum(j + 1, len(gains) - 1)] * balance
        response = 10 ** ((db @ _bus_bank()) / 80)
        dest[i : i + 256] = fft.irfft(fft.rfft(piece * window) * response) * window
    return _add(dest, BUS_STEP, len(x)) * (2 / 3)


def _crossover(x):
    """Three complementary bands with no phase shift. The bands add back to x."""
    from scipy.ndimage import uniform_filter1d

    def low(n):
        return uniform_filter1d(uniform_filter1d(x, n, axis=0), n, axis=0)

    a, b = low(61), low(11)
    return a, b - a, x - b


def dynamics(reference, dry):
    """Measure three linked compressor curves, limiting corrections to 9 dB.
    Keep the detector slow in the bass so it doesn't follow individual cycles.
    """
    from scipy.ndimage import uniform_filter1d

    result = []
    for a, b, n in zip(_crossover(reference), _crossover(dry), (1377, 513, 213)):

        def envelope(x):
            p = uniform_filter1d((x * x).mean(1), n)[::EQ_STEP]
            return uniform_filter1d(p, max(1, n // 400))

        ea, eb = envelope(a), envelope(b)
        eps = max(1e-9, float(ea.max()) * 1e-6)
        db = 10 * np.log10((ea + eps) / (eb + eps))
        result.append(np.clip(np.rint(4 * db), -36, 36).astype("i1"))
    return np.stack(result)


def attacks(parts, curves, amount):
    """Reinforce fast attacks softened by the oscillator windows."""
    n = len(next(iter(parts.values())))
    positions = np.arange(n) / EQ_STEP
    gains = [np.interp(positions, np.arange(len(g)), 10 ** (amount * g.astype("f") / 80)).astype("f") for g in curves]
    for x in parts.values():
        bands = _crossover(x)
        x.fill(0)
        for band, gain in zip(bands, gains):
            x += gain[:, None] * band
    return master(parts)


def master(parts, eq=None, level_db=0.0):
    """Return a generated stereo bus and tracks with common headroom, in place."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    for x in parts.values():
        if eq is not None:
            mid = _bus_eq(_ms(x, False), eq[0])
            side = _bus_eq(_ms(x, True), eq[1])
            x[:, 0] = mid + side
            x[:, 1] = mid - side
    mix = sum(parts.values())
    peak = np.max(abs(mix), axis=1)
    for x in parts.values():
        np.maximum(peak, np.max(abs(x), axis=1), out=peak)
    # Store headroom consistently across the drum bus and the pitched buses.
    ceiling = 0.93
    drive = 10 ** (level_db / 20)
    local_peak = maximum_filter1d(peak, 353)
    limit = ceiling / np.maximum(ceiling / drive, local_peak)
    gain = uniform_filter1d(limit, 321)
    for x in parts.values():
        x *= gain[:, None]
    return sum(parts.values())
