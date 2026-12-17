"""Does the diff still find a hidden line when the background is not the same loop twice?

A controlled, synthetic test (no recordings, nothing to license). A four-bar band loop is rendered twice:
A carries a voice-like line 21 dB under the loop, B does not. Each case changes how B's loop was made:

  identical      the same render (the case the exact diff is built for)
  drift          the same loop on a clock 0.15% fast (two devices, two sample clocks)
  replayed       played again: every hit up to ±8 ms off, velocities ±2 dB, new noise in the hats and snare,
                 a brighter EQ, a short room and 3 dB quieter
  replayed+mp3   replayed, plus 0.1% drift and a 128 kbps MP3 round trip (needs ffmpeg)
  other-song     a different chord progression and drum pattern (a control: neither method should succeed)

Score: SI-SDR in dB of each output against the known line (higher is better; the A mix itself is the floor).

    uv run --python 3.11 python scripts/background_change.py -o bg-test
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from rea_audio import difference, robust_diff
from rea_audio.util import SR

BPM, BARS, SECONDS = 100.0, 4, 16.0


def _voice(seconds=2.6, seed=3):
    """Voice-like syllables: a glottal buzz with a gliding pitch through five vowel formants."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    f0 = 135 + 25 * np.sin(2 * np.pi * 0.7 * t) + 10 * np.sin(2 * np.pi * 3.1 * t)
    phase = np.cumsum(f0) / SR
    buzz = ((phase % 1.0) < 0.35).astype(float) - 0.35
    out = np.zeros(n)
    vowels = [(730, 1090, 2440), (270, 2290, 3010), (570, 840, 2410), (530, 1840, 2480), (300, 870, 2240)]
    syl = int(0.21 * SR)
    for k, s in enumerate(range(0, n - syl, int(0.27 * SR))):
        seg = buzz[s:s + syl] + 0.03 * rng.normal(size=syl)
        y = np.zeros(syl)
        for f in vowels[k % 5]:
            b, a = signal.iirpeak(f, 6, SR)
            y += signal.lfilter(b, a, seg)
        out[s:s + syl] += y * np.hanning(syl)
    return out / np.abs(out).max()


def _hit(kind, rng, vel):
    if kind == "kick":
        t = np.arange(int(0.35 * SR)) / SR
        return vel * np.sin(2 * np.pi * (50 * t + 90 * (1 - np.exp(-t * 30)) / 30)) * np.exp(-t * 9)
    if kind == "snare":
        t = np.arange(int(0.2 * SR)) / SR
        return vel * (0.6 * rng.normal(size=len(t)) * np.exp(-t * 22) + 0.4 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 30))
    t = np.arange(int(0.06 * SR)) / SR
    b, a = signal.butter(2, 7000, "high", fs=SR)
    return vel * 0.35 * signal.lfilter(b, a, rng.normal(size=len(t))) * np.exp(-t * 70)


def band(seed=0, jitter_ms=0.0, vel_db=0.0, chords=((45, 48, 52), (41, 45, 48), (43, 47, 50), (40, 43, 47)),
         pattern="four"):
    rng = np.random.default_rng(seed)
    beat = 60 / BPM
    n = int(SECONDS * SR)
    y = np.zeros(n)
    loops = int(SECONDS / (BARS * 4 * beat)) + 1
    for L in range(loops):
        for bar in range(BARS):
            b0 = (L * BARS + bar) * 4 * beat
            hits = [("kick", 0), ("snare", 1), ("kick", 2), ("snare", 3)] if pattern == "four" else \
                   [("kick", 0), ("kick", 1.5), ("snare", 2), ("kick", 3.25)]
            hits += [("hat", h / 2) for h in range(8)]
            for kind, pos in hits:
                t = b0 + pos * beat + rng.uniform(-jitter_ms, jitter_ms) / 1000
                v = 10 ** (rng.uniform(-vel_db, vel_db) / 20)
                s = int(t * SR)
                h = _hit(kind, rng, v)
                if 0 <= s < n:
                    y[s:s + len(h)] += h[: n - s]
            root, third, fifth = chords[bar % len(chords)]
            s, e = int(b0 * SR), min(n, int((b0 + 4 * beat) * SR))
            if s >= n:
                continue
            t = np.arange(e - s) / SR
            env = np.minimum(1, t / 0.02) * np.exp(-t * 0.4)
            bass = 0.5 * signal.sawtooth(2 * np.pi * 440 * 2 ** ((root - 12 - 69) / 12) * t) * env
            pad = sum(0.12 * np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * t) for p in (root + 12, third + 12, fifth + 12))
            bb, ba = signal.butter(2, 900, fs=SR)
            y[s:e] += signal.lfilter(bb, ba, bass) + pad * env
    return y / np.abs(y).max() * 0.5


def _room(y, seed):
    rng = np.random.default_rng(seed)
    ir = rng.normal(size=int(0.12 * SR)) * np.exp(-np.arange(int(0.12 * SR)) / SR * 40)
    ir[0] = 6.0
    return signal.fftconvolve(y, ir / np.abs(ir).sum() * 4)[: len(y)]


def _bright(y):
    b, a = signal.butter(1, 3000, "high", fs=SR)
    return y + 0.5 * signal.lfilter(b, a, y)


def _drift(y, ratio):
    return signal.resample(y, int(len(y) / ratio))[: len(y)]


def _mp3(y):
    if not shutil.which("ffmpeg"):
        return None
    with tempfile.TemporaryDirectory() as d:
        w, m, back = Path(d) / "in.wav", Path(d) / "x.mp3", Path(d) / "back.wav"
        sf.write(w, y, SR, subtype="FLOAT")
        subprocess.run(["ffmpeg", "-v", "error", "-i", w, "-b:a", "128k", m], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-i", m, "-ar", str(SR), "-ac", "1", back], check=True)
        z, _ = sf.read(back)
    # the MP3 decoder adds a fixed delay; the methods have to find it, so it stays
    return np.pad(z, (0, max(0, len(y) - len(z))))[: len(y)]


def si_sdr(est, ref):
    est, ref = est - est.mean(), ref - ref.mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    t = a * ref
    return float(10 * np.log10(np.dot(t, t) / (np.dot(est - t, est - t) + 1e-12)))


def cases():
    base = band(seed=0)
    replayed = 0.7 * _room(_bright(band(seed=11, jitter_ms=8, vel_db=2)), 5)
    other = band(seed=7, chords=((50, 53, 57), (48, 52, 55), (46, 50, 53), (45, 48, 52)), pattern="broken")
    out = {"identical": base, "drift": _drift(base, 1.0015), "replayed": replayed, "other-song": other}
    m = _mp3(_drift(replayed, 1.001))
    if m is not None:
        out["replayed+mp3"] = m
    return base, out


def run(out: Path):
    out.mkdir(parents=True, exist_ok=False)
    base, bs = cases()
    v = _voice()
    line = np.zeros_like(base)
    at = int(6.0 * SR)
    rms = lambda x: np.sqrt(np.mean(x ** 2))
    v = v * rms(base) / rms(v) * 10 ** (-21 / 20)
    line[at:at + len(v)] = v
    a = base + line
    sf.write(out / "line.wav", line, SR, subtype="FLOAT")
    window = slice(at, at + len(v))
    rows = {}
    for name, b in bs.items():
        d = out / name
        d.mkdir()
        A, B = np.stack([a, a], 1).astype(np.float32), np.stack([b, b], 1).astype(np.float32)
        sf.write(d / "A.wav", A, SR, subtype="FLOAT")
        sf.write(d / "B.wav", B, SR, subtype="FLOAT")
        row = {"mix_floor_db": round(si_sdr(a[window], line[window]), 1)}
        try:
            (_, _, ex), info = difference.compare(A, B, match=True)
            est = np.zeros(len(a))
            est[info["start_a"]:info["start_a"] + len(ex)] = ex.mean(1)
            row["exact_db"] = round(si_sdr(est[window], line[window]), 1)
        except ValueError as e:
            row["exact_db"] = None
            row["exact_refused"] = str(e)
        (_, _, oa, _), info = robust_diff.compare(A, B)
        row["robust_db"] = round(si_sdr(oa.mean(1)[window], line[window]), 1)
        # how far the line stands out: the line's share of the output (projection) against what the same
        # method lets through from the background alone in the same seconds (A without the line)
        (_, _, bg_only, _), _ = robust_diff.compare(np.stack([base, base], 1).astype(np.float32), B)
        o, ref = oa.mean(1)[window], line[window]
        kept = np.dot(o, ref) / np.dot(ref, ref) * ref
        leak = bg_only.mean(1)[window]
        row["line_vs_background_in_db"] = round(float(10 * np.log10(np.sum(line[window] ** 2) / np.sum(base[window] ** 2))), 1)
        row["line_vs_background_out_db"] = round(float(10 * np.log10(np.sum(kept ** 2) / (np.sum(leak ** 2) + 1e-20))), 1)
        row["line_kept_db"] = round(float(10 * np.log10(np.sum(kept ** 2) / np.sum(ref ** 2))), 1)
        row["time_map"] = info["time_map"]
        sf.write(d / "Robust-only-in-A.wav", oa, SR, subtype="FLOAT")
        rows[name] = row
    (out / "results.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(rows, indent=1))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-o", "--out", type=Path, required=True)
    run(p.parse_args().out)
