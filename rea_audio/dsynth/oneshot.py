"""Resynthesize a drum from a compressed spectrogram with independent random phase.

A second kit alongside the knob-based patches. Only drum hits are eligible.
Each audio file is generated from a saved set of quantized envelope parameters.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal
from scipy.ndimage import gaussian_filter

from .. import synth
from ..util import read_json, write_json, write_text, write_wav


def _opts(size, sr):
    return dict(fs=sr, nperseg=size, noverlap=size * 3 // 4)


def analyse(wave, sr):
    """Two time scales. Store integer dB below peak, never phase or samples."""
    data = {"rate": sr, "length": len(wave), "bands": []}
    for size in (2048, 256):
        size = min(size, 2 ** int(np.log2(len(wave))))
        s = abs(signal.stft(wave, **_opts(size, sr))[2])
        s = np.sqrt(gaussian_filter(s * s, (0.38, 0.25)))
        peak = max(1e-10, float(s.max()))
        db = np.round(np.clip(20 * np.log10(np.maximum(s / peak, 0.0001)), -72, 0))
        data["bands"].append(dict(fft=size, peak=peak, db=db.astype(int).tolist()))
    return data


def render(params, seed, *, pitch=0.0, brightness=0.0, decay=1.0):
    """Alternate long and short projections to resolve a sweep and its attack."""
    n, sr = params["length"], params["rate"]
    x = np.random.default_rng(seed).normal(size=n).astype("f")
    targets = []
    for band in params["bands"]:
        size = band["fft"]
        db = np.asarray(band["db"], dtype="f")
        tilt = np.clip(np.log2(np.maximum(np.arange(len(db)) * sr / size, 90) / 1000), -3, 3)
        mag = np.where(db <= -72, 0, band["peak"] * 10 ** ((db + tilt[:, None] * brightness) / 20))
        targets.append((_opts(size, sr), mag.astype("f")))
    for j in (0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0):
        opts, target = targets[j]
        z = signal.stft(x, **opts)[2]
        z *= target / np.maximum(abs(z), 1e-12)
        x = signal.istft(z, **opts)[1][:n]
    t = np.arange(n) / sr
    x *= np.minimum(1, np.minimum(t / 0.0004, (t[-1] - t) / 0.006))
    x *= np.exp(np.clip((1 - 1 / max(0.05, decay)) * t * 10, -10, 2))
    if pitch:
        x = signal.resample(x, max(8, round(n * 2 ** (-pitch / 12))))
    return x * (0.94 / max(1e-8, np.max(abs(x))))


def write(out: Path, dest: Path):
    """Export reproducible JSON recipes, one-shots and round-robin SFZ. Score both
    methods against the same isolated target. Do not overwrite hand-tuned patches."""
    doc = read_json(out / "work/instruments.json") or {}
    hits = []
    lines = ["// Spectral percussion. Each key rotates through three synthetic hits."]
    for item in doc.get("instruments", []):
        if item["stem"] != "drums" or item["role"] not in (
            "kick",
            "snare-clap",
            "snare",
            "hat",
            "tom",
            "perc",
            "clap",
            "crash",
        ):
            continue
        sample = out / item["sample"]["sample"]
        if not sample.is_file():
            continue
        wave, sr = sf.read(sample, dtype="float32", always_2d=True)
        wave = wave.mean(1)
        wave -= wave.mean()
        if len(wave) < 512 or np.max(abs(wave)) < 0.00001:
            continue
        params = analyse(wave, sr)
        iid, key = item["id"], item["sfz_key"]
        write_json(dest / f"{iid}.json", params, compact=True)
        kick = item["role"] == "kick"

        def score(x):
            return round(synth.score(wave, x, sr, pitch_view=kick), 3)

        old = sample.with_name("recreated.wav")
        baseline = None
        if old.is_file():
            prev, rate = sf.read(old, dtype="float32", always_2d=True)
            if rate == sr:
                baseline = score(np.pad(prev.mean(1), (0, max(0, len(wave) - len(prev)))))
        scores = []
        lines.append(f"<group> key={key} pitch_keycenter={key} loop_mode=one_shot seq_length=3")
        for seed in range(1, 4):
            x = render(params, seed)
            scores.append(score(x))
            name = f"{iid}-{seed}.wav"
            write_wav(dest / name, x, sr)
            lines.append(f"<region> seq_position={seed} sample={name}")
        hits.append(dict(id=iid, midi=key, patch_match=baseline, spectral_match=scores))
    if hits:
        write_text(dest / "drums.sfz", "\n".join(lines) + "\n")
        write_json(dest / "comparison.json", hits)
    return hits
