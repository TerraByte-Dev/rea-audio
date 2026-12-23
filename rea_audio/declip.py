"""rea-audio declip: rebuild the peaks a converter, a preamp or a limiter cut off.

Where the waveform was flattened, what is left still says a lot: the true sample was at or beyond the ceiling, every
sample around it is intact, and music and speech are sparse in frequency. The peaks are rebuilt by A-SPADE (Kitic,
Bertin, Gribonval 2015): in each short window, find the signal with the fewest spectral components that agrees with
every intact sample and stays at or beyond the ceiling at every clipped one.

  - only clipped samples change: everything else is bit-identical to the file you gave it
  - the ceiling is found per channel and per side, at full scale or below it (recorded hot, turned down later)
  - rebuilt peaks rise above the old ceiling, so Declipped.wav is 32-bit float at the original level and usually
    peaks over 0 dBFS: turn it down before you write it to 24 bits (--fit does, to a -1 dBFS peak)

It works best on short, occasional clipping. A file that sits on its ceiling most of the time (a crushed master) has
lost more than a method can guess, and the report says so.

    rea-audio declip take.wav -o fixed
    rea-audio declip take.wav --threshold -1.5 -o fixed      (soft or converted clipping: say where it starts)
"""

from __future__ import annotations

import math
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .util import decode_native, publish_folder, save_wav, write_json, write_text

WIN_S = 0.046                      # 2048 samples at 44.1 kHz
REDUNDANCY = 2
ITERATIONS = 400
EPS = 0.05
BATCH = 24


def ceilings(x: np.ndarray, threshold_db: float | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Which samples of one channel are clipped, on the top and on the bottom, and the ceiling of each side."""
    from . import qc
    none = np.zeros(len(x), bool)
    if threshold_db is not None:
        t = 10 ** (threshold_db / 20)
        return x >= t, x <= -t, {"top_dbfs": threshold_db, "bottom_dbfs": threshold_db}
    runs = qc.clipping(x)
    if not len(runs):
        return none, none.copy(), {}
    hi, lo = none, none.copy()
    info = {}
    for side, mask, name in ((x, hi, "top"), (-x, lo, "bottom")):
        mine = [(a, b) for a, b in runs if side[a] > 0]
        if not mine:
            continue
        for a, b in mine:
            mask[a:b] = True
        ceil = float(np.median([side[a:b].max() for a, b in mine]))
        # the odd one or two samples that touched the same ceiling without staying there
        mask |= side >= ceil * (1 - 1e-4)
        info[f"{name}_dbfs"] = round(20 * math.log10(ceil), 2) + 0.0
    return hi, lo, info


def _spade(y: np.ndarray, hi: np.ndarray, lo: np.ndarray, *, step: int = 1, every: int = 1) -> np.ndarray:
    """A-SPADE on a batch of windowed frames (frames, n). hi/lo: the clipped samples, whose value is the bound."""
    from scipy import fft
    n = y.shape[1]
    nfft = REDUNDANCY * n
    keep = ~(hi | lo)
    bins = nfft // 2 + 1
    x = y.copy()
    u = np.zeros((len(y), bins), np.complex64)
    out = y.copy()
    live = np.arange(len(y))
    k = step
    tol = EPS * np.sqrt((y ** 2).sum(1))
    for it in range(1, ITERATIONS + 1):
        ax = fft.rfft(x, nfft, norm="ortho")
        z = ax + u
        mag = np.abs(z)
        if k < bins:
            cut = np.partition(mag, bins - k, axis=1)[:, bins - k]
            z = np.where(mag >= cut[:, None], z, 0)
        v = fft.irfft(z - u, nfft, norm="ortho")[:, :n]
        yl, h, w, kp = y[live], hi[live], lo[live], keep[live]
        x = np.where(kp, yl, v)
        x = np.where(h, np.maximum(x, yl), np.where(w, np.minimum(x, yl), x))
        d = fft.rfft(x, nfft, norm="ortho") - z
        done = np.sqrt(2 * (np.abs(d) ** 2).sum(1)) <= tol[live]
        u = u + d
        if done.any() or it == ITERATIONS or k >= bins:
            stop = done if it < ITERATIONS and k < bins else np.ones(len(live), bool)
            out[live[stop]] = x[stop]
            live, x, u = live[~stop], x[~stop], u[~stop]
            if not len(live):
                break
        if it % every == 0:
            k += step
    return out


def restore(x: np.ndarray, sr: int, threshold_db: float | None = None) -> tuple[np.ndarray, dict]:
    """One channel with its clipped samples rebuilt."""
    x = x.astype(np.float64)
    hi, lo, info = ceilings(x, threshold_db)
    bad = hi | lo
    info["clipped_samples"] = int(bad.sum())
    if not bad.any():
        return x, info
    n = 1 << round(math.log2(WIN_S * sr))
    hop = n // 4
    win = np.hanning(n + 1)[:-1]
    pad = np.zeros(n)
    xp, hp, lp = np.r_[pad, x, pad], np.r_[pad > 0, hi, pad > 0], np.r_[pad > 0, lo, pad > 0]
    starts = np.arange(0, len(xp) - n + 1, hop)
    cum = np.r_[0, np.cumsum(hp | lp)]
    starts = starts[cum[starts + n] > cum[starts]]                  # only windows that hold clipped samples
    num, den = np.zeros(len(xp)), np.zeros(len(xp))
    idx = np.arange(n)

    def batch(i: int):
        at = starts[i:i + BATCH, None] + idx
        return at, _spade((xp[at] * win).astype(np.float32), hp[at], lp[at])

    with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
        for at, got in pool.map(batch, range(0, len(starts), BATCH)):
            for row, frame in zip(at[:, 0], got, strict=True):
                num[row:row + n] += frame * win
                den[row:row + n] += win ** 2
    bad_p = hp | lp
    y = xp.copy()
    y[bad_p] = num[bad_p] / np.maximum(den[bad_p], 1e-9)
    y = y[n:-n]
    y[hi], y[lo] = np.maximum(y[hi], x[hi]), np.minimum(y[lo], x[lo])
    return y, info


# ------------------------------------------------------------------------------------------------ command
def write(src: Path, out: Path, *, threshold_db: float | None = None, fit: bool = False, at=None) -> dict:
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output folder: {out}")
    if not src.is_file():
        raise ValueError(f"Provide a local audio file: {src}")
    if threshold_db is not None and not -60 < threshold_db <= 0:
        raise ValueError("--threshold is a level in dBFS between -60 and 0")
    from . import difference, robust_diff
    x, sr = decode_native(src.resolve())
    same = x.shape[1] == 2 and np.array_equal(x[:, 0], x[:, 1])
    done = [restore(x[:, c], sr, threshold_db) for c in range(1 if same else x.shape[1])]
    done = done * 2 if same else done
    y = np.stack([v for v, _ in done], 1)
    channels = [i for _, i in done]
    total = sum(i["clipped_samples"] for i in channels)
    share = total / x.size
    peak = 20 * math.log10(float(np.abs(y).max()) + 1e-12)
    gain = min(0.0, -1.0 - peak) if fit else 0.0
    info = {"format": "audio-declip/1", "source": src.name, "rate_hz": sr, "clipped_samples": total,
            "clipped_share_pct": round(100 * share, 3), "channels": channels, "peak_dbfs": round(peak, 2),
            "gain_db": round(gain, 2), "warnings": []}
    if not total:
        info["warnings"].append("No clipping found: Declipped.wav is the file you gave. If it was clipped before a "
                                "resampler, a codec or an EQ, the flat tops are gone: say where they start with "
                                "--threshold, in dBFS.")
    elif share > 0.03:
        info["warnings"].append(f"{100 * share:.1f}% of the samples were clipped. That much can't be rebuilt, only "
                                "softened: compare by ear, and look for a better source.")
    if peak + gain > 0:
        info["warnings"].append(f"The rebuilt peaks reach {peak:+.1f} dBFS. The file is 32-bit float, so nothing is "
                                "lost, but turn it down before writing 16 or 24 bits (or use --fit).")
    y32 = y.astype(np.float32)
    intact = np.stack([~(h | l) for h, l, _ in (ceilings(x[:, c].astype(np.float64), threshold_db)
                                                for c in range(x.shape[1]))], 1)
    y32[intact] = x[intact]                                          # bit-identical, not merely equal in double
    info["loudest_moments"] = moments = robust_diff.events(x - y32, top=5, sr=sr) if total else []
    pinfo = {"changes": moments, "time_map": {"global_offset_samples": 0},
             "warnings": info["warnings"]}
    ear = max(1.0, float(np.abs(y32).max()))                         # the page plays 16-bit audio: keep the peaks
    player = difference._robust_preview((x / ear, y32 / ear, (y32 - x) / ear), pinfo, at, sr)
    player = player.replace("Robust estimate: B is shown on A\\'s clock; A − B plays what is only in A.",
                            "Declip: A is the clipped file, B is the rebuilt one, A − B plays the peaks put back.")
    md = ["# Declip", "", (f"{src.name}: {total} clipped samples ({100 * share:.2f}%) rebuilt; every other sample is "
          "untouched."), ""]
    for i, c in enumerate(channels, 1):
        sides = ", ".join(f"{k.split('_')[0]} at {v:g} dBFS" for k, v in c.items() if k.endswith("_dbfs"))
        md.append(f"- Channel {i}: {c['clipped_samples']} samples" + (f", ceiling: {sides}" if sides else ""))
    md += [f"- Peak after: {peak:+.1f} dBFS" + (f", turned down {-gain:.1f} dB to -1 dBFS (--fit)" if gain else ""),
           *(["- Most was put back at " + ", ".join(f"{m['seconds_a']:.2f} s" for m in moments)] if total else []), "",
           *[f"{w}\n" for w in info["warnings"]]]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        save_wav(stage / "Declipped.wav", y32 * np.float32(10 ** (gain / 20)) if gain else y32, sr, like=src)
        save_wav(stage / "Added.wav", y32 - x, sr, like=src)
        write_json(stage / "declip.json", info)
        write_text(stage / "DECLIP.md", "\n".join(md).rstrip() + "\n")
        write_text(stage / "Listen.html", player)
        publish_folder(stage, out)
    return {"folder": str(out), **info}
