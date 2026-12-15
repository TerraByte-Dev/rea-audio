"""Fit reusable stereo synth voices to repeated notes. No source waveform or phase is retained."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from . import sf2


def _hz(key):
    return 440.0 * 2 ** ((key - 69) / 12)


def _profile(y, sr, note):
    """Identify the main octave, then measure mid and side powers at half-harmonic intervals.
    A stack of two octaves has a strong fundamental AND strong even harmonics. Intervening
    energy can be a second instrument, so never tune an oscillator to a non-harmonic peak.
    """
    a, b = max(0, round(sr * note["start"])), min(len(y), round(sr * note["end"]))
    n = min(round(0.16 * sr), b - a)
    if n < 0.045 * sr:
        return None
    i = (a + b - n) // 2
    x = y[i:i+n, :2].astype(float)
    x -= x.mean(0)
    mid = x.mean(1)
    ms = np.column_stack((mid, x[:, 0] - mid))
    size = 1 << int(np.ceil(np.log2(sr * 0.25)))
    spec = abs(np.fft.rfft(ms * np.hanning(n)[:, None], size, axis=0)) ** 2
    power = spec.sum(1)
    if power.sum() < 1e-8:
        return None
    f = np.fft.rfftfreq(size, 1 / sr)
    # Enough tolerance for a detuned unison and the width of the analysis window.
    def energy(hz):
        delta = np.maximum(1.35 * sr / n, 0.027 * hz)
        lo = np.searchsorted(f, hz - delta)
        hi = np.searchsorted(f, hz + delta)
        return cumulative[hi] - cumulative[lo]

    cumulative = np.vstack((np.zeros(2), spec.cumsum(0)))
    key = int(note["pitch"])
    keys = np.array([k for k in (key - 12, key, key + 12) if 125 <= _hz(k) <= min(2100, sr / 6)])
    if not len(keys):
        return None
    ranks = energy(_hz(keys[:, None]) * np.arange(1, 6)).sum(-1)
    best = np.argmax(ranks @ [1, 0.32, 0.24, 0.14, 0.10])
    # Two loud even harmonics alone are poor evidence of an octave jump.
    original = np.flatnonzero(keys == key)
    if len(original) and keys[best] > key and ranks[original[0], 0] > 0.6 * ranks[best, 0]:
        best = original[0]
    if ranks[best, 0] < 0.045 * power.sum() or ranks[best].sum() < 0.24 * power.sum():
        return None
    k = int(keys[best])
    freqs = _hz(k) * np.arange(1, 81) / 2
    # Non-overlapping bins even in the top octave.
    width = np.minimum(0.245 * _hz(k), np.maximum(1.5 * sr / n, 0.03 * freqs))
    p = cumulative[np.searchsorted(f, freqs + width)] - cumulative[np.searchsorted(f, freqs - width)]
    p[freqs > sr * 0.47] = 0
    return k, p / max(p.sum(), 1e-12), float(np.sqrt(np.mean(x*x)))


def _voice(key, p, sr):
    """Sustain a bank of partials. A centre voice keeps pitch defined, the surrounding
    detuned voices beat independently in mid and side. Use a periodic buffer for looping."""
    rng = np.random.default_rng(key)
    n = 2 * sr
    z = np.zeros((n // 2 + 1, 2), complex)
    for i, levels in enumerate(p, 1):
        hz = _hz(key) * i / 2
        if hz > sr * 0.47 or levels.sum() < 1e-6:
            continue
        # Keep low bass centred and stable instead of introducing a slow beat.
        spread = 0 if hz < 150 else 22
        bins = np.rint(hz * n / sr * 2 ** (np.linspace(-spread, spread, 17) / 1200)).astype(int)
        shape = np.ones((len(bins), 2))
        shape[len(bins) // 2] = [3.6, 0.0]
        amp = shape * np.sqrt(levels / (shape ** 2).sum(0))
        if not spread:
            amp[:] = 0
            amp[0] = np.sqrt(levels)
        np.add.at(z, bins, amp * np.exp(2j * np.pi * rng.random(amp.shape)))
    mid, side = np.fft.irfft(z, n, axis=0).T
    x = np.column_stack((mid + side, mid - side))
    return x * (0.92 / max(np.abs(x).max(), 1e-12))


def _bass_profile(y, sr, note):
    """Vote with a harmonic series above the sub band. A lone rumble or kick tail
    can be louder than the played note, but it won't explain a stack of overtones."""
    start = int(sr * note["start"])
    stop = min(round(sr * note["end"]), start + round(sr * 0.155))
    x = y[start:stop].mean(1)
    if len(x) < sr * 0.11:
        return None
    x = x - x.mean()
    spectrum = abs(np.fft.rfft(x * np.hanning(len(x)), sr))
    keys = np.arange(27, 49)
    hz = _hz(keys)
    partials = np.rint(hz[:, None] * np.arange(1, 33)).astype(int)
    amplitudes = spectrum[partials]
    upper = amplitudes[:, :12] * (partials[:, :12] > 85)
    votes = np.sqrt(upper).sum(1)
    best = np.argmax(votes)
    bands = upper[best]
    # A harmonic series must explain several distinct peaks, and a substantial
    # fraction of the energy above 85 Hz. Reject noise and unresolved dyads.
    strength = (bands**2).sum() / max((spectrum[86:1400]**2).sum(), 1e-12)
    if strength < 0.045 or (bands > 0.12 * bands.max()).sum() < 3:
        return None
    power = np.zeros((64, 2))
    power[1::2, 0] = amplitudes[best] ** 2
    return int(keys[best]), power / max(1e-12, power.sum()), float(np.linalg.norm(bands))


def _release(y, sr, note, bass):
    """End a held note where the sound actually drops away. The grid often marks
    the next onset, leaving the synth playing right across the gap."""
    a = max(0, round((note["start"] - (0.02 if bass else 0)) * sr))
    b = min(len(y), a + round((note["end"] - note["start"]) * sr))
    hop = round(sr * 0.012)
    frames = (b - a) // hop
    if frames < 10:
        return note
    x = y[a:a + frames*hop].mean(1).reshape(frames, hop)
    power = np.mean(np.diff(x, axis=1)**2, axis=1) if bass else np.var(x, axis=1)
    peak = np.percentile(power[:max(8, frames//2)], 80)
    quiet = power < 0.105 * peak
    ends = np.where(quiet[:-1] & quiet[1:])[0]
    ends = ends[ends >= 6]
    if len(ends):
        return dict(note, bar=None, step=None, end=note["start"] + int(ends[0]) * hop/sr)
    return note


def pitched(path: Path, notes: list[dict], dest: Path, bass: bool = False):
    """Return a SoundFont and its performance only for a well-supported line."""
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    by_key = defaultdict(list)
    profile = _bass_profile if bass else _profile
    # Silent stem intervals sometimes acquire a full line of placeholder melody notes.
    # Measure AC energy so a DC offset cannot make these pass.
    spans = [y[max(0, round(sr * n["start"])):round(sr * n["end"])] for n in notes]
    levels = np.array([np.std(x, axis=0).mean() if len(x) else 0 for x in spans])
    silent = levels < max(1e-5, levels.max(initial=0) * 0.01)
    frames = [None if quiet else profile(y, sr, n) for n, quiet in zip(notes, silent)]
    for row in frames:
        if row is not None:
            by_key[row[0]].append(row[1])
    keys = sorted(k for k in by_key if len(by_key[k]) >= 3)
    support = sum(len(by_key[k]) for k in keys)
    if support < max(12, 0.65 * sum(~silent)):
        return None
    zones = []
    for j, k in enumerate(keys):
        power = np.median(by_key[k], axis=0)
        wave = _voice(k, power, sr)
        zones.append({"key": k, "lokey": (keys[j-1]+k)//2+1 if j else 0,
                      "hikey": (keys[j+1]+k)//2 if j+1 < len(keys) else 127,
                      "wav": (wave, sr), "loop": (0, len(wave)-1)})
    # SF2 release is the time down to silence, not the time down to half level.
    sf2.write(dest, "Spectral bass" if bass else "Spectral lead", zones, release_s=0.09 if bass else 0.65)
    level = np.percentile([r[2] for r in frames if r], 90)
    ref_level = np.percentile(levels, 90)
    played = []
    active = [n for n, quiet in zip(notes, silent) if not quiet]
    for n, row, quiet, loudness in zip(notes, frames, silent, levels):
        if quiet:
            continue
        n = _release(y, sr, n, bass)
        # Respect fades even where the pitch tracker has no answer. A velocity floor
        # alone would bring every echo back at the volume of the opening note.
        k = row[0] if row else int(n["pitch"])
        vel = np.clip(110 * np.sqrt(row[2] / level), 70 if bass else 88, 112) if row else n.get("vel", 100)
        vel = int(min(vel, 130 * np.sqrt(loudness / ref_level)))
        if not bass and k not in keys:
            same = [j for j in keys if j % 12 == k % 12]
            if same and (not row or loudness < 0.4 * ref_level):
                k = min(same, key=lambda j: abs(j-k))
        played.append(dict(n, pitch=k, vel=vel))
    return played, {"keys": keys, "supported": support, "notes": len(notes), "silent": int(silent.sum()),
                    "pitch_changes": sum(a["pitch"] != b["pitch"] for a, b in zip(active, played)),
                    "shortened": sum(a["end"] > b["end"] for a, b in zip(active, played))}


def drum(path: Path, notes: list[dict], dest: Path, role: str):
    """Fit a shared pitch sweep and a time-varying noise spectrum across isolated hits."""
    from scipy.signal import stft, istft
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    ns = sorted(notes, key=lambda n: n["start"])
    times = np.array([n["start"] for n in ns])
    gaps = np.diff(times)
    if len(gaps) < 8:
        return None
    pre = 0.034
    length = min(0.19 if role == "hat" else 0.45, float(np.percentile(gaps, 75)) - 0.008)
    n = round(length * sr)
    # Don't average a second stroke into the decay.
    starts = [round((t - pre) * sr) for t, gap in zip(times, gaps) if gap >= length]
    starts = [i for i in starts if 0 <= i <= len(y) - n]
    if len(starts) < 8 or length < 0.12:
        return None
    starts = np.array(starts)[np.linspace(0, len(starts)-1, min(48, len(starts)), dtype=int)]
    hits = np.stack([y[i:i+n, :2] for i in starts])
    hits -= hits.mean(axis=1, keepdims=True)
    mid = hits.mean(2)
    size = 2 ** round(np.log2(sr * 0.032))
    f, frames, spectra = stft(np.stack([mid, hits[:, :, 0] - mid], axis=1), sr,
                              nperseg=size, noverlap=size*7//8)
    power = np.median(abs(spectra)**2, axis=0)
    # Only keep the high end typical of a kick on its own. A snare or hat may
    # coincide with some kicks but should not become part of every kick.
    if role == "kick":
        power[:, f > 400] = np.percentile(abs(spectra[:, :, f > 400])**2, 35, axis=0)
    energy = power.sum(axis=(0, 1))
    if energy.max() < 1e-8 or energy.max() < 3 * np.median(energy):
        return None
    # The kick's body is a continuous oscillator. Randomizing its phase frame by frame
    # turns a pitch slide into a succession of little thumps.
    t = np.arange(n) / sr
    body = np.zeros(n)
    if role == "hat":
        power[:, f < 3500] = 0
        if power.sum() < 1e-8:
            return None
    if role == "accent":
        power[:, f < 320] = 0
        if power.sum() < 1e-8:
            return None
    if role == "kick":
        band = f < 310
        low = power[0, band]
        freq = (f[band] @ low) / np.maximum(low.sum(0), 1e-12)
        hz = np.interp(t, frames, np.clip(freq, 30, 300))
        amp = np.interp(t, frames, np.sqrt(low.sum(0) * 8/3))
        body = amp * np.sin(2*np.pi/sr * hz.cumsum())
        power[:, band] = 0
    zones = []
    for key in range(60, 63):
        rng = np.random.default_rng(key)
        # Project fresh noise onto the common magnitude envelope, keeping its own phases.
        noise = rng.normal(size=(2, n))
        for _ in range(4):
            z = stft(noise, sr, nperseg=size, noverlap=size*7//8)[2]
            z = np.sqrt(power) * z / np.maximum(abs(z), 1e-12)
            noise = istft(z, sr, nperseg=size, noverlap=size*7//8)[1][:, :n]
        m, side = noise
        wave = np.column_stack((body + m + side, body + m - side))
        wave *= np.minimum(1, np.minimum(t / 0.002, (t[-1]-t) / 0.015))[:, None]
        wave *= 0.94 / max(np.abs(wave).max(), 1e-12)
        zones.append({"key": key, "wav": (wave, sr)})
    sf2.write(dest, "Spectral drum", zones, release_s=0.02)
    return {"seconds": length, "hits": len(starts), "advance": pre}


def _accents(path, notes):
    """A second noise hit can share a kick's onset. Only split two distinct
    populations with a wide gap in high-frequency energy, never by beat number."""
    if len(notes) < 16:
        return []
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    levels = []
    for n in notes:
        a = max(0, round((n["start"] - 0.025) * sr))
        x = y[a:a+round(0.11 * sr)]
        levels.append(float(np.std(np.diff(x, axis=0))) if len(x) > 1 else 0.)
    db = 20 * np.log10(np.maximum(levels, 1e-8))
    lo, hi = np.percentile(db, [25, 75])
    if hi - lo < 14 or hi < -50:
        return []
    return [n for n, v in zip(notes, db) if v > (lo + hi)/2]


def _first_kick(path, notes):
    """Onset detection has no previous frame at t=0. Recover a missing opening
    stroke only if its bass spectrum and level both match repeated kicks."""
    if not notes or min(n["start"] for n in notes) < 0.2:
        return False
    with sf.SoundFile(path) as f:
        sr = f.samplerate

        def low(t):
            f.seek(min(len(f), round(t * sr)))
            x = f.read(round(.13 * sr), always_2d=True).mean(1)
            if len(x) < .1 * sr:
                return np.zeros(130)
            return abs(np.fft.rfft((x-x.mean()) * np.hanning(len(x)), sr))[30:160]

        start = low(0)
        ref = np.median([low(n["start"]) for n in notes[:24]], axis=0)
    strength = np.linalg.norm(start)
    typical = np.linalg.norm(ref)
    return bool(0.65 * typical < strength < 1.6 * typical and start @ ref > .95 * strength * typical)


def refit(out: Path, plan: list[dict], folder: Path, roles: dict[str, str]):
    """Return a separate LMMS arrangement. Keep human picks, muted alternatives,
    voice tracks, live pump automation and unsupported parts exactly as they are."""
    changed, tracks = {}, []
    has_snare = any(roles.get(t.get("part")) in ("snare", "snare-clap") and not t["muted"] for t in plan)
    for original in plan:
        t = original.copy()
        tracks.append(t)
        role = roles.get(t.get("part"))
        if t["muted"] or t.get("frozen") or role not in ("lead", "screech", "bass", "kick", "snare", "snare-clap", "hat"):
            continue
        stem = t["stem"]
        if stem not in ("other", "bass", "drums"):
            continue
        src = out / "work" / "stems" / f"{stem}.wav"
        if not src.is_file():
            continue
        dest = folder / f"{len(tracks):02d}-{role}.sf2"
        if role in ("lead", "screech", "bass"):
            bass = role == "bass"
            if (bass and (stem != "bass" or t["ducks"])) or (not bass and t["key"] != "melody"):
                continue
            result = pitched(src, t["notes"], dest, bass)
            if not result:
                continue
            notes, stats = result
            t.update(notes=notes, sound={"how": "rebuilt-sampler", "sf2": dest}, law="sf2",
                     gain=1.5 if bass else 2.0, trim=0.52 if bass else (0.38 if t["ducks"] else 0.27),
                     shift_s=0.020 if bass else -0.018)
        elif stem == "drums":
            stats = drum(src, t["notes"], dest, role)
            if not stats:
                continue
            kit = {"keys": [48, 49, 50], "seconds": stats["seconds"]}
            t.update(sound={"how": "rebuilt-kit", "sf2": dest, "kit": kit},
                     gain=1.25, trim=0.10 if role == "hat" else 0.27, shift_s=stats["advance"])
            if role == "kick" and not has_snare:
                accents = _accents(src, t["notes"])
                extra = dest.with_name(dest.stem + "-accent.sf2")
                fit = drum(src, accents, extra, "accent") if accents else None
                if fit:
                    key = t["key"] + "-accent"
                    sound = dict(t["sound"], sf2=extra, kit=dict(kit, seconds=fit["seconds"]))
                    tracks.append(dict(t, key=key, name="Bright accent (spectral rebuild)", notes=accents,
                                       sound=sound, spectral=True, trim=0.134))
                    changed[key] = dict(fit, soundfont=extra.name)
            if role == "kick" and _first_kick(src, t["notes"]):
                first = dict(t["notes"][0], start=0., end=0.1, bar=None, step=None)
                t["notes"] = [first, *t["notes"]]
                stats["opening_hit"] = True
        else:
            continue
        t.update(name=t["name"].split(" (")[0] + " (spectral rebuild)", width=None, spectral=True)
        changed[t["key"]] = dict(stats, soundfont=dest.name)
    # A single lead split into multiple timbre clusters can trigger the same notes twice.
    # Keep overlaps available, muted, only if the melody already plays that pitch class.
    melody = next((t for t in tracks if t["key"] == "melody" and t.get("spectral")), None)
    if melody:
        for t in tracks:
            if (t["muted"] or t.get("frozen") or t is melody or t["stem"] != melody["stem"]
                    or roles.get(t.get("part")) != roles.get(melody.get("part"))):
                continue
            same = sum(any(m["start"] - 0.04 <= n["start"] < m["end"]
                           and (n["pitch"] - m["pitch"]) % 12 == 0 for m in melody["notes"]) for n in t["notes"])
            if same >= 0.8 * len(t["notes"]):
                t["muted"] = True
                changed[t["key"]] = {"muted_duplicate": same, "notes": len(t["notes"])}
    return tracks, changed
