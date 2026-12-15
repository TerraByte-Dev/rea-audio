"""A playable six-part sampler built from one short sound. No external sound bank."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

import mido
import numpy as np
import soundfile as sf
from scipy import signal

from . import config
from .util import publish_folder, write_json, write_text

RATE = 48000
ROLES = ("kick", "snare", "hat", "bass", "keys", "lead")
ROOTS = dict(zip(ROLES, (36, 38, 42, 29, 65, 72)))
LAYERS = (*ROLES, "source")
LIMIT = 12


def read_clip(src: Path):
    if not src.is_file():
        raise ValueError(f"Missing recording: {src}")
    # Bound decoded audio even when the container has no duration.
    result = subprocess.run(
        [
            config.ffmpeg(),
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(src.resolve()),
            "-map",
            "0:a:0",
            "-t",
            str(LIMIT + 1),
            "-ar",
            str(RATE),
            "-ac",
            "1",
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(result.stdout, "<f4")


def _peak(x):
    return x / max(1.0e-12, abs(x).max())


def _filter(x, hz, kind="lowpass", n=2):
    return signal.sosfilt(signal.butter(n, hz, fs=RATE, btype=kind, output="sos"), x)


def _pitch(frames):
    # Normalized autocorrelation corrected for the number of overlapping samples.
    frames = frames - frames.mean(1, keepdims=True)
    power = abs(np.fft.rfft(frames, 2 * frames.shape[1])) ** 2
    ac = np.fft.irfft(power)[:, :181]
    e = np.cumsum(np.pad(frames**2, ((0, 0), (1, 0))), axis=1)
    r = 2 * ac / np.maximum(1.0e-12, e[:, :-182:-1] + e[:, -1:] - e[:, :181])
    peaks = (r[:, 1:-1] > r[:, :-2]) & (r[:, 1:-1] >= r[:, 2:])
    peaks[:, :6] = False
    # Prefer the first strong period over octave errors on a near-sinusoid.
    lags = (
        np.argmax(np.where(peaks, r[:, 1:-1] - np.arange(179) * 0.0007, -3), axis=1) + 1
    )
    rows = np.arange(len(lags))
    a, b, c = (r[rows, lags + off] for off in (-1, 0, 1))
    shift = 0.5 * (c - a) / np.maximum(2 * b - a - c, 1.0e-10)
    return 12000 / (lags + np.clip(shift, -0.5, 0.5)), np.where(lags >= 7, b, 0)


def analyze(audio):
    """Return sample-accurate regions and the evidence used to choose them."""
    if not RATE // 10 <= len(audio) <= LIMIT * RATE or not np.isfinite(audio).all():
        raise ValueError(
            "Use 0.1 to 12 seconds of finite audio. Try rea-audio cut first."
        )
    y = audio.astype(float) - np.mean(audio)
    if abs(y).max() < 1.0e-6:
        raise ValueError("Choose an audible sound. This clip is silent or constant.")
    y = _peak(y)
    n, hop = 2400, 240
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(y, (0, (-len(y)) % hop)), n
    )[::hop]
    rms = np.sqrt(np.mean(frames**2, axis=1))
    freq, corr = _pitch(signal.resample_poly(frames, 1, 4, axis=1))
    spectra = abs(np.fft.rfft(frames * np.hanning(n)))[:, 1:]
    high = np.linalg.norm(spectra[:, 280:], axis=1)
    flatness = np.exp(np.log(spectra + 1.0e-10).mean(1)) / (spectra.mean(1) + 1.0e-10)
    bright = np.argmax(_peak(high) ** 0.65 * np.sqrt(flatness))
    attack = np.argmax(np.diff(np.r_[0.0, rms]) + 0.03 * rms)
    tone = np.argmax(np.clip(corr, 0, 1) ** 2 * _peak(rms) ** 0.55)
    pitched = corr[tone] >= 0.62 and rms[tone] >= 0.025 * rms.max()
    if not pitched:
        tone = rms.argmax()
    # For percussive material a loop is a design choice, never a pitch reading.
    size = round(RATE / freq[tone]) if pitched else 384
    mid = int(tone * hop + n // 2)
    peak = int(abs(y).argmax())
    cycle = (mid if pitched else peak) - size // 2
    hot = np.where(rms > rms.max() * 0.13)[0]
    start = max(0, int(hot[0] * hop) - 480)
    end = min(len(y), int(hot[-1] * hop) + n + 1440)

    def span(i, length):
        i, length = int(i), min(len(y), int(length))
        i = max(0, min(i, len(y) - length))
        return [i, i + length]

    def audible_span(i, length):
        a, b = span(i, length)
        if np.ptp(y[a:b]) < 1.0e-5:
            return span(peak - length // 2, length)
        return [a, b]

    return dict(
        rate=RATE,
        samples=len(y),
        pitch_hz_estimate=round(float(freq[tone]), 2) if pitched else None,
        periodicity=round(float(corr[tone]), 4),
        regions=dict(
            cycle=audible_span(cycle, size),
            tone=span(tone * hop, n),
            attack=audible_span(attack * hop + n - 960, 2880),
            air=audible_span(bright * hop - 960, 4320),
            phrase=span(start, end - start),
            source=[0, len(y)],
        ),
    )


def _time(duration):
    return np.arange(round(duration * RATE)) / RATE


def _fade(x, attack=0.002, release=0.008):
    t = np.arange(len(x)) / RATE
    return x * (np.minimum(1, t / attack) * np.minimum(1, t[::-1] / release)).reshape(
        (-1,) + (1,) * (x.ndim - 1)
    )


def _tune(midi):
    return 440 * 2 ** ((midi - 69) / 12)


def _cycle(x):
    """Periodize a real slice, removing the seam and aligning the first partial."""
    detrended = x - np.linspace(x[0], x[-1], len(x))
    if np.ptp(detrended) > 1.0e-6:
        x = detrended
    bins = np.fft.rfft(x)
    bins[0] = 0
    if abs(bins[1]) < np.max(abs(bins)) * 0.08:
        # An unvoiced hit can have all its energy in high partials.
        bins[1] = bins[1 + abs(bins[1:]).argmax()]
    bins *= np.exp(-1j * np.arange(len(bins)) * (np.angle(bins[1]) + np.pi / 2))
    return _peak(np.fft.irfft(bins, 2048))


def _play(table, phase):
    p = phase % 1 * len(table)
    i = p.astype(int)
    return table[i % len(table)] * (1 - (p - i)) + table[(i + 1) % len(table)] * (p - i)


def _sample(x, pos):
    return np.interp(pos, np.arange(len(x)), x, left=0.0, right=0.0)


def _stereo(x):
    return np.column_stack((x, x)) if x.ndim == 1 else x


def _scatter(x, t):
    # Overlap forward and backward grains of the same source. No synthesized noise.
    out = np.zeros(len(t))
    for i, base in enumerate(np.arange(-0.02, t[-1], 0.017)):
        a = max(0, round(base * RATE))
        b = min(len(t), a + 2200)
        pos = np.arange(b - a) * (1.03 + (0.237 * i) % 0.76)
        out[a:b] += _sample(x[:: (-1) ** i], pos) * np.hanning(2 * (b - a))[b - a :]
    return _peak(_filter(out, 1250, "highpass"))


RECIPES = {
    "kick": (
        "cycle attack",
        "Loop with falling pitch, add the transient and soft clip",
    ),
    "snare": ("cycle air", "Tune the body and layer four offset grains of treble"),
    "hat": ("air", "Scatter bright grains, high-pass and shorten"),
    "bass": ("cycle", "Loop at note pitch with sub and octave drive"),
    "keys": ("cycle", "Detune three copies, spread in stereo and damp the attack"),
    "lead": ("phrase cycle", "Pitch the phrase over a short loop"),
    "source": ("source", "Mono recording with DC removal, gain and edge fades"),
}


class Sampler:
    def __init__(self, audio, report, expressive=False):
        self.expressive = expressive
        self.parts = {
            name: _peak(audio[a:b].astype(float) - audio[a:b].mean())
            for name, (a, b) in report["regions"].items()
        }
        self.table = _cycle(self.parts["cycle"])
        self.pitch = report["pitch_hz_estimate"] or _tune(ROOTS["lead"])
        # Flatten the loudest peaks of the air slice while retaining its phases.
        air = self.parts["air"]
        spec = np.fft.rfft(air * np.hanning(len(air)))
        spread = spec / (abs(spec) + 0.003 * abs(spec).max() + 1.0e-12) ** 0.91
        self.air = _peak(_filter(np.fft.irfft(spread, len(air)), 1450, "highpass"))
        harmonics = np.fft.rfft(self.table)
        harmonics[2:] *= 0.085 / np.arange(1, len(harmonics) - 1) ** 1.4
        self.body = _peak(np.fft.irfft(harmonics))
        self.click = _peak(_filter(self.parts["attack"], 1600, "highpass"))

    def note(self, role, key, length):
        f = _tune(key)
        loop = self.table
        if role == "kick":
            t = _time(0.42)
            phase = (
                50 * t
                + 0.92 * (1 - np.exp(-t / 0.021))
                + 1.95 * (1 - np.exp(-t / 0.0024))
            )
            body = _play(self.body, phase)
            click = _sample(self.click, t * RATE * 1.68) * np.exp(-t * 150)
            x = np.tanh(2.05 * body * np.exp(-t * 10.8) + 1.7 * click)
            return 0.85 * _fade(x, 0.0002, 0.03)
        if role == "snare":
            t = _time(0.35)
            body = _play(self.body, 194 * t + 0.74 * (1 - np.exp(-t / 0.008)))
            air = _scatter(self.air, t)
            s = _filter(air, 8200) + 0.25 * air
            s = s / (s.std() + 1.0e-8)
            env = sum(
                np.where(t > d, np.exp(-(t - d) * k), 0)
                for d, k in [(0, 155), (0.009, 205), (0.017, 230), (0.027, 19)]
            )
            return 0.51 * _fade(
                np.tanh(body * 0.9 * np.exp(-t * 31) + 0.78 * s * env), 0.0004
            )
        if role == "hat":
            t = _time(min(0.42, length + 0.05))
            s = _peak(_filter(_scatter(self.air[::-1], t), 7300, "highpass"))
            return 0.98 * _fade(s * np.exp(-t * (2.1 / max(0.045, length))), 0.00035)
        if role == "source":
            return 0.72 * _fade(self.parts["source"][: round(length * RATE)])
        t = _time(length + 0.08)
        env = np.exp(-np.maximum(0, t - length) * 46)
        p = f * (t + 0.002 * (1 - np.exp(-t / 0.013)))
        if role == "bass":
            low = _peak(_filter(_play(loop, p), min(12000, f * 1.38), n=4))
            edge = _play(loop, 2 * p) + 0.55 * _play(loop, 3 * p)
            tone = np.tanh(1.58 * low + 0.83 * edge * np.exp(-t * 5))
            return 0.71 * _fade(env * _filter(tone, 1050), 0.004)
        if role == "keys":
            mid = _play(self.body, p) + 0.53 * _play(loop, 2 * p) * np.exp(-t * 19)
            sides = [_play(loop, p * ratio + 0.13) for ratio in (0.989, 1.011)]
            x = np.column_stack([_filter(mid + 0.77 * s, 4900) for s in sides])
            return 0.245 * _fade(
                x * (env * (0.43 + 0.57 * np.exp(-t * 10)))[:, None], 0.004
            )
        if self.expressive:
            # A fast scoop into pitch, a shallow vibrato and a release fall.
            # Integrate instantaneous frequency to keep phase continuous.
            ratio = (
                0.999
                - 0.148 * np.exp(-t / 0.016)
                - 0.094 * np.clip((t / length - 0.69) / 0.34, 0, 1) ** 2
                + 0.009 * np.sin(31 * t)
            )
            p = np.cumsum(ratio) * f / RATE
            phrase = self.parts["phrase"]
            onset = min(0.135, 0.17 * len(phrase) / RATE)
            raw = _sample(phrase, RATE * (onset + p / self.pitch))
            vowel = _filter(_play(loop, p), 5600)
            lower = _play(self.body, p / 2)
            color = _filter(np.tanh(1.48 * raw + 0.49 * vowel + 0.34 * lower), 4950)
            return 0.48 * _fade(env * color, 0.004)
        pos = t * RATE * f / self.pitch
        phrase = self.parts["phrase"]
        pos += 0.046 * RATE
        x = _sample(phrase, pos)
        layer = _filter(_play(loop, p), 4200)
        return 0.56 * _fade(env * (1.02 * x + 0.65 * layer * np.exp(-t * 3.1)), 0.005)


def score(bpm=128):
    """A written twelve-bar demonstration. Positions below are sixteenth notes."""
    midi = mido.MidiFile(ticks_per_beat=480)
    grid = midi.add_track("One sound")
    grid.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
    grid.append(mido.MetaMessage("end_of_track", time=12 * 16 * 120))
    tracks = {role: [] for role in LAYERS}

    def note(role, step, length, key=None, velocity=110):
        swing = 0.115 if int(step) % 2 else 0
        offset = round((bar * 16 + step + swing) * 120)
        pitch = ROOTS[role] if key is None else key
        tracks[role].extend(
            [(offset, pitch, velocity), (offset + round(length * 120), pitch, 0)]
        )

    # F minor, Db major, Ab major, Eb major. The opening previews the drop.
    roots = [29, 25, 32, 27]
    chords = [(56, 60, 63, 67), (53, 56, 60, 63), (55, 60, 63, 70), (55, 58, 62, 65)]
    motifs = [
        [(0, 3, 72), (3, 1.65, 75), (6, 2.8, 77), (10, 1.6, 75), (13, 2.4, 72)],
        [(0, 4, 68), (6, 1.75, 72), (9, 2.5, 70), (12, 3, 68)],
        [(2, 3, 72), (6, 2, 75), (8, 2, 77), (11, 1.6, 79), (14, 1.6, 77)],
        [(0, 3.2, 75), (4, 1, 72), (6, 4, 70), (12, 1.6, 67), (14, 1.4, 68)],
    ]
    for bar in range(12):
        if bar == 1:
            note("source", 0, 16, 60, 122)
            continue
        idx = max(0, bar - 6) % 4
        if bar == 5:
            idx = 3
        fill = bar in (5, 9, 11)
        for step in (
            [0, 3, 6, 10] if bar == 2 else [0, 6, 10] if fill else [0, 6, 8, 11]
        ):
            note("kick", step, 0.8, velocity=126 if step == 0 else 116)
        for step in [8, 12, 14] if bar == 2 else [4, 12]:
            note("snare", step, 0.9, velocity=116)
        if bar == 2:
            continue
        for step in range(0, 16, 2):
            if fill and step >= 12:
                break
            note(
                "hat",
                step,
                1.09 if step % 4 else 0.45,
                velocity=122 if step % 4 else 72,
            )
        for step in [3, 7, 13, 15] if not fill else [3, 7, 9]:
            note("hat", step, 0.42, velocity=78 if step == 15 else 57)
        if fill:
            for j in range(3 if bar != 11 else 1):
                note("snare", 13 + j * 0.5, 0.36, velocity=56 + j * 19)
        if bar == 3:
            continue
        if bar in (7, 8, 10):
            note("snare", 7, 0.4, velocity=44)
            note("kick", 14, 0.45, velocity=91)
        root = roots[idx]
        for step, dur, offset in [
            (0, 2.55, 0),
            (3, 1, 12),
            (6, 1.8, 0),
            (8, 2.5, 0),
            (11, 0.79, 12),
            (13, 2.5, 7 if idx in (0, 2) else 0),
        ]:
            if fill and step >= 11:
                continue
            if bar in (7, 8, 10) and step == 8:
                note("bass", step, 1.6, root - 2 if bar == 8 else root, 110)
                note("bass", 10, 0.8, root + 7, 98)
            else:
                note("bass", step, dur, root + offset, 97 if offset else 113)
        if bar == 4:
            continue
        for step, dur in [(0, 3.85), (6, 1.65), (9, 2.7), (14, 1.5)]:
            if fill and step >= 12:
                continue
            for j, key in enumerate(chords[idx]):
                note("keys", step + j * 0.035, dur, key, 91 if step else 114)
        if bar == 5:
            continue
        if bar == 11:
            note("lead", 0, 5.3, 72, 112)
            note("lead", 6, 1.85, 68)
            note("lead", 8, 6.85, 65, 117)
            continue
        for step, dur, key in motifs[idx]:
            if bar == 10 and step in (0, 3):
                key += 5
            note("lead", step, dur, key, 118 if dur > 2 else 97)

    for ch, (role, events) in enumerate(tracks.items()):
        tr = midi.add_track(role)
        prev = 0
        for tick, key, vel in sorted(events):
            tr.append(
                mido.Message(
                    "note_on" if vel else "note_off",
                    note=key,
                    channel=ch,
                    time=tick - prev,
                    velocity=vel,
                )
            )
            prev = tick
    return midi


def read_score(midi):
    """Track names assign roles. Merge tempo changes with note events in tick order."""
    if midi.type == 2 or midi.ticks_per_beat <= 0:
        raise ValueError("Use synchronous MIDI with ticks per beat.")
    timeline = []
    for i, track in enumerate(midi.tracks):
        tick, role = 0, track.name.strip().lower()
        for msg in track:
            tick += msg.time
            if msg.type in ("note_on", "note_off") and role not in LAYERS:
                raise ValueError("Name each playing track " + ", ".join(LAYERS))
            if msg.type in ("set_tempo", "note_on", "note_off", "end_of_track"):
                timeline.append((tick, i, role, msg))
    t, last, tempo = 0.0, 0, 500000
    active, events = {}, []
    for tick, i, role, msg in sorted(timeline, key=lambda e: e[0]):
        t += mido.tick2second(tick - last, midi.ticks_per_beat, tempo)
        last = tick
        if msg.type == "set_tempo":
            tempo = msg.tempo
            if tempo <= 0:
                raise ValueError("Invalid tempo.")
        elif msg.type in ("note_on", "note_off"):
            key = (i, msg.channel, msg.note)
            if msg.type == "note_on" and msg.velocity:
                if key in active:
                    raise ValueError(f"Overlapping note {msg.note} in {role}.")
                active[key] = (t, msg.velocity)
            elif key in active:
                start, velocity = active.pop(key)
                if not 0.001 <= t - start <= LIMIT:
                    raise ValueError("Use notes between 1 ms and 12 seconds.")
                events.append(
                    dict(
                        role=role,
                        start=round(start * RATE),
                        end=round(t * RATE),
                        key=msg.note,
                        velocity=velocity,
                    )
                )
    if active or not events:
        raise ValueError("Use complete MIDI notes with matching note offs.")
    if (
        t > 60
        or len(events) > 2500
        or sum(e["end"] - e["start"] for e in events) > 360 * RATE
    ):
        raise ValueError(
            "Use a score up to 60 s, 2500 notes and 360 combined note seconds."
        )
    return sorted(events, key=lambda e: e["start"]), round(t * RATE)


def _space(a, amount):
    # Early reflections with unequal stereo delays, then a quiet diffuse tail.
    b = a.copy()
    for i, dt in enumerate(
        [0.019, 0.032, 0.049, 0.071, 0.093, 0.118, 0.151, 0.201, 0.239, 0.352]
    ):
        d = round(dt * RATE)
        ch = i % 2
        b[d:, ch] += amount * np.exp(-dt * 6.3) * b[:-d, 1 - ch]
    return b


def render(sampler, midi):
    events, size = read_score(midi)
    stems = {r: np.zeros((size, 2), np.float32) for r in LAYERS}
    duck = np.ones(size)
    for e in events:
        r, a = e["role"], e["start"]
        x = _stereo(sampler.note(r, e["key"], (e["end"] - a) / RATE))
        n = min(len(x), size - a)
        stems[r][a : a + n] += x[:n] * (e["velocity"] / 127) ** 1.3
        if r == "kick":
            env = 1 - 0.89 * np.exp(-((_time(0.31) / 0.118) ** 2))
            n = min(len(env), size - a)
            duck[a : a + n] = np.minimum(duck[a : a + n], env[:n])
    for role, depth in [("bass", 1.0), ("keys", 0.9), ("lead", 0.32)]:
        stems[role] *= (1 - depth * (1 - duck))[:, None]
    for dt, side, gain in [(0.352, 0, 0.23), (0.703, 1, 0.16), (1.055, 0, 0.09)]:
        d = round(dt * RATE)
        stems["lead"][d:, side] += gain * stems["lead"][:-d, 1 - side]
    for role, send in [("keys", 0.32), ("lead", 0.34), ("hat", 0.15), ("snare", 0.24)]:
        stems[role] = _space(stems[role], send)
    for event in events:
        if event["role"] == "source":
            # Cut the FX tails for a clean comparison when the source plays alone.
            a, b = event["start"], event["end"]
            if not any(
                e["role"] != "source" and e["start"] < b and e["end"] > a
                for e in events
            ):
                for role in ROLES:
                    n = min(a, 720)
                    stems[role][a - n : a] *= np.linspace(1, 0, n)[:, None]
                    stems[role][a:b] = 0
    for stem in stems.values():
        n = min(size, 1440)
        stem[-n:] *= np.linspace(1, 0, n)[:, None]
    # A shared gain envelope lets the exported floating-point stems sum to Mix.wav.
    mix = sum(stems.values())
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    pk = maximum_filter1d(abs(mix).max(1), size=1921)
    gain = uniform_filter1d(0.86 / np.maximum(0.69, pk), 961)
    # Attenuate loud mixes once, by a constant gain. Preserve the relationships
    # between hits, the original-sound break and all exported stems.
    import pyloudnorm as pyln

    ref = mix * gain[:, None]
    if len(ref) < RATE:
        ref = np.pad(ref, ((0, RATE - len(ref)), (0, 0)))
    if np.max(abs(ref)) > 1e-5:
        loudness = pyln.Meter(RATE).integrated_loudness(ref)
        if np.isfinite(loudness) and loudness > -16:
            gain *= 10 ** ((-16 - loudness) / 20)
    for stem in stems.values():
        stem *= gain[:, None]
    return events, stems


def _player(dest, audio, doc):
    def encode(path):
        target = dest.parent / "preview.mp3"
        subprocess.run(
            [
                config.ffmpeg(),
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-i",
                str(path),
                "-c:a",
                "libmp3lame",
                "-b:a",
                "128k",
                str(target),
            ],
            check=True,
        )
        return base64.b64encode(target.read_bytes()).decode("ascii")

    def peaks(a, bins):
        return [round(float(abs(p).max()), 4) for p in np.array_split(a, bins)]

    bundle = dest.parent / "Kit.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in [
            dest / "Score.mid",
            dest / "flip.json",
            *sorted((dest / "Kit").iterdir()),
        ]:
            z.write(path, path.relative_to(dest).as_posix())
    data = dict(
        download=base64.b64encode(bundle.read_bytes()).decode("ascii"),
        samples=len(audio),
        rate=RATE,
        regions=doc["regions"],
        pitch=doc["pitch_hz_estimate"],
        roles=list(ROLES),
        recipes=doc["instruments"],
        waveform=peaks(_peak(audio), 480),
        # Lossless mono PCM for sample-accurate fragment playback in Web Audio.
        dry=base64.b64encode((dest / "Source.wav").read_bytes()).decode("ascii"),
        hits={r: encode(dest / "Kit" / f"{r}.wav") for r in ROLES},
        tracks={
            r: encode(dest / "Stems" / f"{r}.wav")
            for r in LAYERS
            if any(e["role"] == r for e in doc["events"])
        },
        events=doc["events"],
        length=doc["length"],
    )
    template = Path(__file__).with_name("flip.html").read_text(encoding="utf8")
    write_text(
        dest / "Play.html",
        template.replace(
            "__DATA__", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
        ),
    )


def write(
    src: Path, folder: Path, custom=None, bpm=None, player=True, expressive=False
):
    if folder.exists() or folder.is_symlink():
        raise ValueError("Use a new folder for the instrument pack.")
    if bpm is not None and (custom is not None or not 70 <= bpm <= 180):
        raise ValueError("Use a demo tempo between 70 and 180 or supply MIDI.")
    if custom is None:
        midi = score(bpm or 128)
    else:
        try:
            midi = mido.MidiFile(custom)
        except (EOFError, IndexError, KeyError, ValueError, OSError) as exc:
            raise ValueError(f"Cannot open MIDI score: {custom}") from exc
    audio = read_clip(src)
    report = analyze(audio)
    sampler = Sampler(audio, report, expressive=expressive)
    events, stems = render(sampler, midi)
    mix = sum(stems.values())
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
        dest = Path(temp) / "flip"
        kit = dest / "Kit"
        kit.mkdir(parents=True)
        (dest / "Stems").mkdir()
        sf.write(dest / "Source.wav", audio, RATE, subtype="FLOAT")
        sf.write(dest / "Mix.wav", mix, RATE, subtype="FLOAT")
        midi.save(dest / "Score.mid")
        instruments = {}
        for role in LAYERS:
            sf.write(dest / "Stems" / f"{role}.wav", stems[role], RATE, subtype="FLOAT")
            regions, method = RECIPES[role]
            instruments[role] = dict(regions=regions.split(), method=method)
            if role == "lead" and expressive:
                instruments[role]["method"] = (
                    "Layer the phrase with octave loops, slide into pitch and bend the release"
                )
            if role == "source":
                continue
            root = ROOTS[role]
            instruments[role]["root"] = root
            transient = role in ROLES[:3]
            hit = sampler.note(role, root, 0.18 if transient else 1.5)
            sf.write(kit / f"{role}.wav", _peak(hit) * 0.85, RATE, subtype="PCM_24")
            mapping = (
                f"key={root} loop_mode=one_shot"
                if transient
                else (f"lokey=0 hikey=127 pitch_keycenter={root} ampeg_release=0.06")
            )
            write_text(kit / f"{role}.sfz", f"<region> sample={role}.wav {mapping}\n")
        with src.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        doc = dict(
            schema="rea-audio/flip/1",
            **report,
            input_sha256=digest,
            length=len(mix),
            expressive=expressive,
            arrangement="user MIDI" if custom else "written demo",
            instruments=instruments,
            events=events,
        )
        write_json(dest / "flip.json", doc)
        if player:
            _player(dest, audio, doc)
        publish_folder(dest, folder)
    return dict(
        folder=str(folder),
        seconds=len(mix) / RATE,
        notes=len(events),
        pitch_hz_estimate=report["pitch_hz_estimate"],
        instruments=list(ROLES),
        player="Play.html" if player else None,
        manifest="flip.json",
    )
