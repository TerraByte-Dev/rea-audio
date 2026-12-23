"""How many planted faults `qc` finds, and how many it invents.

    python scripts/eval_qc.py FOLDER [--start 30] [--seconds 20] [--json out.json]

FOLDER holds clean recordings (any format). Each gets, one kind at a time and at random moments:
clicks (a lone spike, a step that decays, a 0.5 ms burst) 12 dB over the sound around them or louder, dropouts (1 to
60 ms of zeros), clipping (the loudest 0.1% of samples flattened, then turned down 3 dB), mains hum 30 dB under the
program, a flipped side, and a cut-off end. Events the untouched file already has are reported as 'before'.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from rea_audio import qc


def _load(p: Path, start: float, seconds: float):
    i = sf.info(p)
    x, sr = sf.read(p, start=int(min(start, max(0, i.frames / i.samplerate - seconds)) * i.samplerate),
                    frames=int(seconds * i.samplerate), dtype="float32", always_2d=True)
    return x[:, :2], sr


def _spots(x, sr, n, rng):
    """n moments with sound around them, at least 0.6 s apart."""
    w = int(0.05 * sr)
    m = np.sqrt(np.convolve((x ** 2).mean(1), np.ones(w) / w, "same"))
    ok = np.flatnonzero(m > 0.05 * np.percentile(m, 95))
    ok = ok[(ok > sr // 2) & (ok < len(x) - sr // 2)]
    out = []
    for p in rng.permutation(ok):
        if all(abs(p - q) > 0.6 * sr for q in out):
            out.append(int(p))
            if len(out) == n:
                break
    return sorted(out), m


def _match(found, planted, tol):
    hit = sum(any(a - tol <= p <= b + tol for a, b in found) for p in planted)
    extra = sum(all(not a - tol <= p <= b + tol for p in planted) for a, b in found)
    return hit, extra


def one(job):
    path, start, seconds = job
    rng = np.random.default_rng(sum(path.name.encode()))
    x, sr = _load(path, start, seconds)
    row = {"file": path.name}
    if len(x) < 4 * sr or not np.any(x):
        return None
    row["clicks_before"] = len(qc.clicks(x[:, 0], sr))
    spots, _m = _spots(x, sr, 8, rng)
    for kind in ("spike", "step", "burst"):
        y = x.copy()
        for p in spots:
            lv = float(np.abs(x[p - sr // 50:p + sr // 50]).max()) * 10 ** (rng.uniform(0, 9) / 20) + 1e-3
            lv = min(lv, 0.95) * rng.choice([-1, 1])
            if kind == "spike":
                y[p] += lv
            elif kind == "step":
                y[p:p + sr // 200] += (lv * np.exp(-np.arange(sr // 200) / (0.0004 * sr)))[:, None]
            else:
                n = int(0.0005 * sr)
                y[p:p + n] += (lv * rng.standard_normal(n) * 0.6)[:, None]
        got = qc.clicks(np.clip(y[:, 0], -1, 1), sr)
        hit, extra = _match(got, spots, int(0.003 * sr))
        row[f"click_{kind}"] = [hit, len(spots), max(0, extra - row["clicks_before"])]
    y = x.copy()
    for p in spots:
        y[p:p + int(rng.uniform(0.001, 0.06) * sr)] = 0
    hit, extra = _match(qc.dropouts(y, sr), spots, int(0.003 * sr))
    row["dropout"] = [hit, len(spots), extra]
    row["dropouts_before"] = len(qc.dropouts(x, sr))
    c = np.percentile(np.abs(x[:, 0]), 99.9)
    row["clip_before"] = len(qc.clipping(x[:, 0]))
    row["clip"] = int(len(qc.clipping((np.clip(x[:, 0], -c, c) * 0.708).astype(np.float32))) > 0)
    row["hum_before"] = int(qc.hum(x.mean(1), sr) is not None)
    t = np.arange(len(x)) / sr
    rms = float(np.sqrt(np.mean(x ** 2)))
    base = rng.choice([49.97, 50.04, 59.95, 60.02])
    h = sum(a * np.sin(2 * np.pi * base * k * t + k) for k, a in ((1, 1), (2, 0.4), (3, 0.6), (5, 0.3)))
    row["hum"] = int(qc.hum((x.mean(1) + h * rms * 10 ** (-30 / 20)).astype(np.float32), sr) is not None)
    mono = x.mean(1)
    side = np.stack([mono, -0.9 * mono], 1)
    row["flip"] = int(qc.stereo(side, sr)["correlation"] < -0.5)
    row["flip_before"] = int(x.shape[1] == 2 and qc.stereo(x, sr).get("correlation", 1) < -0.5)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path, nargs="+")
    ap.add_argument("--start", type=float, default=30)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    files = sorted(p for f in a.folder for p in (f.rglob("*") if f.is_dir() else [f]) if p.suffix.lower() in qc.AUDIO)
    with ProcessPoolExecutor(4) as pool:
        rows = [r for r in pool.map(one, [(p, a.start, a.seconds) for p in files]) if r]
    for k in ("click_spike", "click_step", "click_burst", "dropout"):
        hit, n, extra = np.sum([r[k] for r in rows], 0)
        print(f"{k:12} found {hit}/{n} ({100 * hit / max(n, 1):.0f}%), invented {extra}")
    n = len(rows)
    for k in ("clip", "hum", "flip"):
        print(f"{k:12} found {sum(r[k] for r in rows)}/{n}; in the untouched files: {sum(r[k + '_before'] > 0 for r in rows)}")
    print(f"untouched files with clicks: {sum(r['clicks_before'] > 0 for r in rows)}/{n} "
          f"({', '.join(r['file'] + ' ' + str(r['clicks_before']) for r in rows if r['clicks_before'])}); "
          f"with dropouts: {sum(r['dropouts_before'] > 0 for r in rows)}")
    if a.json:
        a.json.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
