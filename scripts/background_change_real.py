"""diff --robust on real songs: separated stems stand in for a multitrack.

Give it folders that each hold one song's stems (vocals plus any of drums, bass, guitar, piano, other, as
WAV or FLAC; a rea-audio breakdown's work/stems is one). The background is the sum of the other stems.
A is background + vocals, at the vocals' own level or buried 20 dB under the background. B never has the
vocals, and each case changes how B's background was made:

  same           the same stems summed (the exact diff's case)
  device         another clock (0.1% fast) and a 128 kbps MP3 round trip
  remix          a new balance: drums +3 dB, bass -3 dB, guitar -2 dB, piano +2 dB, other +1.5 dB,
                 then a brighter master and a soft limiter
  rubato         the background follows a tempo that wanders +-0.6% over ~8 s (a live, unquantized take)
  room           a short room on the background and 2 dB quieter
  other-song     the next folder's background (a control: no method that only compares A and B can do this)
  other+stems    the same pair through diff --stems, given these stems as the separation of both files
                 (so it measures the part-by-part logic, not a separator's leakage)

Scores, all against the known vocals:
  line_vs_background_out_db  the vocals' share of 'only in A' against what the same call lets through when
                             A has no vocals (how far the vocals stand out of what is left of the background)
  si_sdr_db                  SI-SDR of 'only in A' (A itself is the floor, reported as mix_db)

    python scripts/background_change_real.py STEMS_DIR [STEMS_DIR ...] -o real-test [--seconds 30]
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

from rea_audio import difference, robust_diff, stem_diff
from rea_audio.util import SR

BG = ("drums", "bass", "guitar", "piano", "other")
REMIX_DB = {"drums": 3, "bass": -3, "guitar": -2, "piano": 2, "other": 1.5}


def load(d: Path, seconds: float) -> dict[str, np.ndarray]:
    out = {}
    for f in sorted(d.iterdir()):
        if f.suffix.lower() not in (".wav", ".flac") or f.stem not in BG + ("vocals",):
            continue
        y, sr = sf.read(f, dtype="float32", always_2d=True)
        if sr != SR:
            y = signal.resample_poly(y, SR, sr, axis=0).astype(np.float32)
        y = y[:, :2] if y.shape[1] > 1 else np.repeat(y, 2, 1)
        out[f.stem] = y[: int(seconds * SR)]
    n = min(len(v) for v in out.values())
    return {k: v[:n] for k, v in out.items()}


def background(st, gains_db=None):
    g = gains_db or {}
    return sum(st[k] * 10 ** (g.get(k, 0) / 20) for k in BG if k in st)


def _drift(y, ratio):
    return signal.resample(y, int(len(y) / ratio), axis=0)[: len(y)].astype(np.float32)


def _mp3(y):
    if not shutil.which("ffmpeg"):
        return None
    with tempfile.TemporaryDirectory() as d:
        w, m, back = Path(d) / "in.wav", Path(d) / "x.mp3", Path(d) / "back.wav"
        sf.write(w, y, SR, subtype="FLOAT")
        subprocess.run(["ffmpeg", "-v", "error", "-i", w, "-b:a", "128k", m], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-i", m, "-ar", str(SR), "-ac", "2", back], check=True)
        z, _ = sf.read(back, dtype="float32", always_2d=True)
    return np.pad(z, ((0, max(0, len(y) - len(z))), (0, 0)))[: len(y)]


def _master(y):
    b, a = signal.butter(1, 4000, "high", fs=SR)
    y = y + 0.4 * signal.lfilter(b, a, y, axis=0)
    peak = np.abs(y).max() or 1.0
    return (np.tanh(1.6 * y / peak) / np.tanh(1.6) * peak * 0.9).astype(np.float32)


def _rubato(y, depth=0.006, period_s=8.0, seed=1):
    """Read y on a clock whose rate wanders: position(t) = t + integral of depth*sin."""
    rng = np.random.default_rng(seed)
    n = len(y)
    t = np.arange(n) / SR
    ph = rng.uniform(0, 2 * np.pi)
    rate = 1 + depth * (0.7 * np.sin(2 * np.pi * t / period_s + ph) + 0.3 * np.sin(2 * np.pi * t / (period_s * 0.37)))
    pos = np.cumsum(rate) - rate[0]
    pos = np.clip(pos, 0, n - 1)
    i = np.floor(pos).astype(int)
    f = (pos - i)[:, None]
    j = np.minimum(i + 1, n - 1)
    return (y[i] * (1 - f) + y[j] * f).astype(np.float32)


def _room(y, seed=5):
    rng = np.random.default_rng(seed)
    n = int(0.25 * SR)
    out = np.zeros_like(y)
    for c in range(y.shape[1]):
        ir = rng.normal(size=n) * np.exp(-np.arange(n) / SR * 22)
        ir[0] = 8.0
        out[:, c] = signal.fftconvolve(y[:, c], ir / np.abs(ir).sum() * 5)[: len(y)]
    return (out * 10 ** (-2 / 20)).astype(np.float32)


def si_sdr(est, ref):
    est, ref = est - est.mean(), ref - ref.mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    t = a * ref
    return float(10 * np.log10(np.dot(t, t) / (np.dot(est - t, est - t) + 1e-12)))


def score(a_bg, v, b, *, strength=1.0):
    """The vocals' standing in 'only in A', with the background-only run as the leak."""
    a = a_bg + v
    (_, _, oa, _), info = robust_diff.compare(a, b, strength=strength)
    (_, _, leak, _), _ = robust_diff.compare(a_bg, b, strength=strength)
    o, ref, lk = oa.mean(1).astype(np.float64), v.mean(1).astype(np.float64), leak.mean(1).astype(np.float64)
    kept = np.dot(o, ref) / np.dot(ref, ref) * ref
    bgm = a_bg.mean(1).astype(np.float64)
    row = {"in_db": round(10 * np.log10(np.sum(ref ** 2) / np.sum(bgm ** 2)), 1),
           "out_db": round(10 * np.log10(np.sum(kept ** 2) / (np.sum(lk ** 2) + 1e-20)), 1),
           "kept_db": round(10 * np.log10(np.sum(kept ** 2) / np.sum(ref ** 2)), 1),
           "si_sdr_db": round(si_sdr(o, ref), 1),
           "mix_db": round(si_sdr(a.mean(1).astype(np.float64), ref), 1),
           "warnings": len(info["warnings"]),
           "drift_ppm": info["time_map"]["drift_ppm"],
           "confidence": info["time_map"]["median_confidence"]}
    try:
        difference.compare(a, b, match=True)
        row["exact"] = "runs"
    except ValueError:
        row["exact"] = "refuses"
    return row, oa


def run(dirs, out: Path, seconds: float, strength: float):
    out.mkdir(parents=True, exist_ok=True)
    songs = [(d.name if d.name != "stems" else d.parent.parent.name, load(d, seconds)) for d in dirs]
    rows = {}
    for k, (name, st) in enumerate(songs):
        bg, v = background(st), st["vocals"]
        other = background(songs[(k + 1) % len(songs)][1]) if len(songs) > 1 else None
        bcases = {"same": bg, "device": _mp3(_drift(bg, 1.001)), "remix": _master(background(st, REMIX_DB)),
                  "rubato": _rubato(bg), "room": _room(bg)}
        if other is not None:
            n = min(len(bg), len(other))
            bcases["other-song"] = np.pad(other[:n], ((0, len(bg) - n), (0, 0)))
        for level in ("natural", "buried"):
            vv = v if level == "natural" else v * (np.sqrt(np.mean(bg ** 2)) / np.sqrt(np.mean(v ** 2))
                                                     * 10 ** (-20 / 20))
            for cname, b in bcases.items():
                if b is None:
                    continue
                row, oa = score(bg, vv, b, strength=strength)
                rows[f"{name}/{level}/{cname}"] = row
                print(f"{name:16s} {level:8s} {cname:11s} in {row['in_db']:6.1f}  out {row['out_db']:6.1f}  "
                      f"kept {row['kept_db']:6.1f}  sdr {row['si_sdr_db']:6.1f}  exact {row['exact']}", flush=True)
                if level == "natural":
                    sf.write(out / f"{name}-{cname}-only-in-A.flac", oa, SR)
            if len(songs) > 1:
                # the same other-song pair through diff --stems, with these stems as the separation
                ob = {k: v for k, v in songs[(k + 1) % len(songs)][1].items() if k in BG}
                n = len(bg)
                ob = {k: np.pad(x[:n], ((0, n - min(n, len(x))), (0, 0))) for k, x in ob.items()}
                sa = {**{k: x for k, x in st.items() if k in BG}, "vocals": vv}
                res, _ = stem_diff.compare(sa, ob)
                res0, _ = stem_diff.compare({**sa, "vocals": np.zeros_like(vv)}, ob)
                o, ref = res["difference"].mean(1).astype(np.float64), vv.mean(1).astype(np.float64)
                lk = res0["difference"].mean(1).astype(np.float64)
                kept = np.dot(o, ref) / np.dot(ref, ref) * ref
                bgm = bg.mean(1).astype(np.float64)
                row = {"in_db": round(10 * np.log10(np.sum(ref ** 2) / np.sum(bgm ** 2)), 1),
                       "out_db": round(10 * np.log10(np.sum(kept ** 2) / (np.sum(lk ** 2) + 1e-20)), 1),
                       "kept_db": round(10 * np.log10(np.sum(kept ** 2) / np.sum(ref ** 2)), 1),
                       "si_sdr_db": round(si_sdr(o, ref), 1), "verdicts": {k: r["verdict"] for k, r in res["rows"].items()}}
                rows[f"{name}/{level}/other-song+stems"] = row
                print(f"{name:16s} {level:8s} {'other+stems':11s} in {row['in_db']:6.1f}  out {row['out_db']:6.1f}  "
                      f"kept {row['kept_db']:6.1f}  sdr {row['si_sdr_db']:6.1f}  {row['verdicts']}", flush=True)
    summary = {}
    for key, row in rows.items():
        _, level, cname = key.split("/")
        summary.setdefault(f"{level}/{cname}", []).append(row["out_db"] - row["in_db"])
    summary = {k: {"median_gain_db": round(float(np.median(v)), 1), "min_gain_db": round(float(np.min(v)), 1)}
               for k, v in summary.items()}
    (out / "results.json").write_text(json.dumps({"rows": rows, "summary": summary}, indent=1))
    print(json.dumps(summary, indent=1))
    return rows, summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dirs", type=Path, nargs="+")
    p.add_argument("-o", "--out", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--strength", type=float, default=1.0)
    a = p.parse_args()
    run(a.dirs, a.out, a.seconds, a.strength)
