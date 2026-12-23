"""How close `declip` gets to the recording before it was clipped.

    python scripts/eval_declip.py FILE... [--start 30] [--seconds 6]

Each clean file is clipped so that a known share of its samples is lost, rebuilt, and compared with the original on
the lost samples (SDRc, dB; higher is better). It measures waveform distance only; ears are the judge of the rest.
ffmpeg's own adeclip runs on the same input as the baseline.
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from rea_audio import declip

SHARES = (0.001, 0.005, 0.02, 0.05)


def sdr(ref, est):
    return 10 * np.log10(np.sum(ref ** 2) / (np.sum((ref - est) ** 2) + 1e-20))


def adeclip(y, sr):
    with tempfile.TemporaryDirectory() as tmp:
        a, b = f"{tmp}/a.wav", f"{tmp}/b.wav"
        sf.write(a, y, sr, subtype="DOUBLE")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a, "-af", "adeclip", "-c:a", "pcm_f64le", b], check=True)
        z = sf.read(b)[0][: len(y)]
    return np.r_[z, y[len(z):]]


def one(job):
    p, start, seconds = job
    i = sf.info(p)
    x, sr = sf.read(p, start=int(min(start, max(0, i.frames / i.samplerate - seconds)) * i.samplerate),
                    frames=int(seconds * i.samplerate), always_2d=True)
    x = x[:, 0] / (np.abs(x[:, 0]).max() + 1e-12)
    rows = []
    for s in SHARES:
        c = float(np.quantile(np.abs(x), 1 - s))
        y = np.clip(x, -c, c)
        bad = np.abs(x) > c
        t = time.time()
        z, info = declip.restore(y, sr)
        lost = bad & (y != 0)
        rows.append((s, info["clipped_samples"], int(bad.sum()), sdr(x[lost], y[lost]), sdr(x[lost], z[lost]),
                     sdr(x, y), sdr(x, z), float(np.abs(x).max() / c), float(np.abs(z).max() / c), time.time() - t,
                     sdr(x[lost], adeclip(y, sr)[lost])))
    return p.name, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", type=Path, nargs="+")
    ap.add_argument("--start", type=float, default=30)
    ap.add_argument("--seconds", type=float, default=6)
    a = ap.parse_args()
    with ProcessPoolExecutor(4) as pool:
        res = list(pool.map(one, [(p, a.start, a.seconds) for p in a.files]))
    print(f"{'file':34} lost   found/true  SDRc in->out    gain (ffmpeg adeclip)   SDR in->out     peak over ceiling true/rebuilt   s")
    for name, rows in res:
        for s, f, n, ci, co, wi, wo, pt, pz, dt, ff in rows:
            print(f"{name[:33]:34} {100 * s:4.1f}% {f:6}/{n:<6} {ci:5.1f} ->{co:5.1f} {co - ci:+6.1f} (ffmpeg {ff - ci:+5.1f})   {wi:5.1f} ->{wo:5.1f}"
                  f"   {20 * np.log10(pt):4.1f}/{20 * np.log10(pz):4.1f} dB   {dt:4.1f}")
    for k, s in enumerate(SHARES):
        g = [r[k][4] - r[k][3] for _, r in res]
        print(f"{100 * s:4.1f}% lost: gain on the lost samples, median {np.median(g):+.1f} dB, worst {min(g):+.1f}, "
              f"best {max(g):+.1f}; ffmpeg adeclip median {np.median([r[k][10] - r[k][3] for _, r in res]):+.1f} dB")


if __name__ == "__main__":
    main()
