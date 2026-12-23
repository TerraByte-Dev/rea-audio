"""rea-audio master: reference-matched mastering with a delivery report.

    rea-audio master mix.wav --reference record.wav -o mastered
    rea-audio master mix.wav --lufs -14 -o mastered            # no reference: loudness and peaks only

Steps, each written down in master.json and MASTER.md:

  tone       the reference's long-term tonal balance (1/3-octave smoothed, loudness-matched) minus the mix's,
             capped at +-max_eq_db, applied as one linear-phase EQ (no phase smear, same on both sides)
  width      the side-to-mid balance above 150 Hz moved toward the reference's (capped at +-3 dB); the low end
             is left as it is, so bass mono compatibility doesn't change
  loudness   gain to the target: the reference's integrated loudness, or --lufs
  limiter    a look-ahead true-peak limiter (4x oversampled detection, 5 ms look-ahead, smooth release), run
             with the gain until the master sits within 0.5 LU of the target under the ceiling
  codecs     the master is encoded to AAC 256k and MP3 320k and decoded again; if the decoded peaks pass the
             ceiling, the ceiling is lowered by the overshoot and the limiter runs again

The delivery report says what Spotify, Apple Music, YouTube, Amazon, EBU R128 and ATSC A/85 would do with the
master: how far they turn it down, and whether its true peak meets their spec. No GPL code is used: matchering's
idea (match a reference) is reimplemented from the standards (BS.1770, EBU Tech 3342) with scipy.
"""

from __future__ import annotations

import math
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import ndimage, signal

from . import config, proof
from .util import decode, decode_native, publish_folder, resample, save_wav, write_json, write_text

SR = 48000

# integrated loudness target, true-peak ceiling, and whether the service turns quiet masters up
PLATFORMS = {
    "Spotify": (-14.0, -1.0, "down; up only as far as -1 dBTP allows"),
    "Apple Music": (-16.0, -1.0, "down only"),
    "YouTube": (-14.0, -1.0, "down only"),
    "Amazon Music": (-14.0, -2.0, "down only"),
    "EBU R128 (broadcast)": (-23.0, -1.0, "deliver at target"),
    "ATSC A/85 (US TV)": (-24.0, -2.0, "deliver at target"),
}


# ---------------------------------------------------------------- tone

def _third_octaves(lo: float = 25.0, hi: float = 20000.0) -> np.ndarray:
    n = math.floor(3 * math.log2(hi / lo)) + 1
    return lo * 2 ** (np.arange(n) / 3)


def spectrum_curve(x: np.ndarray, sr: int = SR) -> tuple[np.ndarray, np.ndarray]:
    """Long-term average spectrum of the mid, in dB per 1/3 octave, with loud moments weighted as a listener
    weighs them: frames more than 20 dB under the loudest are left out (fades and silences don't count)."""
    mid = x.mean(1) if x.ndim == 2 else x
    k = max(1, round(sr / 46050))                           # the same resolution in Hz at 88.2/96 kHz
    f, _t, z = signal.stft(mid.astype(np.float64), sr, nperseg=8192 * k, noverlap=6144 * k)
    p = np.abs(z) ** 2
    e = 10 * np.log10(p.sum(0) + 1e-20)
    keep = e > np.percentile(e, 95) - 20
    avg = p[:, keep].mean(1)
    centres = _third_octaves()
    centres = centres[centres < sr / 2 * 0.9]
    out = np.empty(len(centres))
    for i, c in enumerate(centres):
        band = (f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))
        out[i] = 10 * np.log10(avg[band].mean() + 1e-20) if band.any() else np.nan
    good = np.isfinite(out)
    out = np.interp(np.log(centres), np.log(centres[good]), out[good])
    return centres, out


def tone_curve(x: np.ndarray, ref: np.ndarray, sr: int = SR, *, max_db: float = 6.0) -> dict:
    """The EQ (dB per 1/3 octave) that moves x's balance to ref's, with both at the same overall level."""
    fc, a = spectrum_curve(x, sr)
    _, b = spectrum_curve(ref, sr)
    d = b - a
    mid = (fc >= 200) & (fc <= 5000)
    d = d - np.median(d[mid])                              # a tilt and shape, not a level change
    d = ndimage.uniform_filter1d(d, 3, mode="nearest")    # no single band moves alone
    d = np.clip(d, -max_db, max_db)
    # fade the EQ to nothing at the extremes, where a long-term average says little
    w = np.clip((np.log2(fc / 30.0)) / 1.0, 0, 1) * np.clip(np.log2(16000.0 / fc) / 0.5, 0, 1)
    return {"hz": fc, "db": d * w}


def apply_eq(x: np.ndarray, hz: np.ndarray, gains_db: np.ndarray, sr: int = SR, taps: int = 8191) -> np.ndarray:
    """One linear-phase FIR through the curve; the delay is removed, so the output lines up with the input."""
    taps = (taps - 1) * max(1, round(sr / 46050)) + 1       # the same length in seconds at 88.2/96 kHz
    freq = np.r_[0.0, hz, sr / 2] / (sr / 2)
    g = 10 ** (np.r_[gains_db[0], gains_db, gains_db[-1]] / 20)
    keep = np.r_[True, np.diff(freq) > 0]
    h = signal.firwin2(taps, freq[keep], g[keep], window="blackmanharris")
    y = signal.fftconvolve(x, h[:, None] if x.ndim == 2 else h, axes=0)
    d = taps // 2
    return y[d: d + len(x)]


# ---------------------------------------------------------------- width

def side_ratio_db(x: np.ndarray, sr: int = SR, lo: float = 150.0) -> float | None:
    if x.ndim != 2 or x.shape[1] != 2:
        return None
    b, a = signal.butter(2, lo, "high", fs=sr)
    m = signal.filtfilt(b, a, (x[:, 0] + x[:, 1]) / 2)
    s = signal.filtfilt(b, a, (x[:, 0] - x[:, 1]) / 2)
    em, es = float(np.mean(m ** 2)), float(np.mean(s ** 2))
    return 10 * math.log10(es / em) if em > 0 and es > 0 else None


def match_width(x: np.ndarray, ref: np.ndarray, sr: int = SR, *, max_db: float = 3.0, lo: float = 150.0
                ) -> tuple[np.ndarray, dict]:
    a, b = side_ratio_db(x, sr, lo), side_ratio_db(ref, sr, lo)
    if a is None or b is None:
        return x, {"skipped": "needs two stereo files with a side signal"}
    change = float(np.clip(b - a, -max_db, max_db))
    m = (x[:, 0] + x[:, 1]) / 2
    s = (x[:, 0] - x[:, 1]) / 2
    bb, ba = signal.butter(2, lo, "high", fs=sr)
    s_hi = signal.filtfilt(bb, ba, s)
    s = s + s_hi * (10 ** (change / 20) - 1)               # only the side above lo moves
    return np.stack([m + s, m - s], 1), {"side_to_mid_db_before": round(a, 2), "reference": round(b, 2),
                                         "change_db": round(change, 2), "above_hz": lo}


# ---------------------------------------------------------------- limiter

def sample_peaks(x: np.ndarray) -> np.ndarray:
    """The 4x oversampled peak of all channels together around each sample."""
    x = np.atleast_2d(x.T).T.astype(np.float64)
    over = np.abs(signal.resample_poly(x, 4, 1, axis=0)).max(1)
    peak = over.reshape(-1, 4).max(1)[: len(x)]
    return np.pad(peak, (0, len(x) - len(peak)), mode="edge")


def limit(x: np.ndarray, sr: int = SR, *, ceiling_db: float = -1.0, lookahead_ms: float = 5.0,
          release_ms: float = 60.0, peak: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Look-ahead limiter on the 4x oversampled peak of all channels together (linked, so the image holds).
    `peak` is sample_peaks(x) when the caller already has it (it scales with gain, so it is worth keeping)."""
    x = np.atleast_2d(x.T).T.astype(np.float64)
    ceil = 10 ** (ceiling_db / 20) * 0.995               # a hair under, for the resampler's own ripple
    peak = sample_peaks(x) if peak is None else peak
    need = np.minimum(1.0, ceil / np.maximum(peak, 1e-12))
    la = max(1, int(lookahead_ms / 1000 * sr))
    # the gain has reached its floor by the time the peak arrives: a minimum over the look-ahead...
    g = ndimage.minimum_filter1d(need, 2 * la + 1, mode="nearest", origin=0)
    # ...then a smooth attack (a moving average as long as the look-ahead) and an exponential release
    g = ndimage.uniform_filter1d(g, la, mode="nearest")
    g = np.minimum(g, ndimage.minimum_filter1d(need, la, mode="nearest"))
    a = math.exp(-1 / (release_ms / 1000 * sr))
    g = _release(g, a)
    y = x * g[:, None]
    gr = -20 * np.log10(np.maximum(g, 1e-9))
    return y, {"ceiling_dbtp": ceiling_db, "max_gain_reduction_db": round(float(gr.max()), 2),
               "time_limiting_pct": round(100 * float(np.mean(gr > 0.1)), 2),
               "mean_gain_reduction_db": round(float(gr[gr > 0.1].mean()) if (gr > 0.1).any() else 0.0, 2)}


def _release_exact(g: np.ndarray, a: float) -> np.ndarray:
    """Instant down, exponential up: y[n] = min(g[n], a*y[n-1] + (1-a)*g[n])."""
    out = g.copy()
    y = out[0]
    for i in range(1, len(out)):
        v = g[i]
        y = a * y + (1 - a) * v
        y = min(y, v)
        out[i] = y
    return out


def _release(g: np.ndarray, a: float) -> np.ndarray:
    if _fast is not None:
        return _fast(g, a)
    # without numba: a one-pole follower of the gain, never above the gain itself (close to the exact form)
    return np.minimum(g, signal.lfilter([1 - a], [1, -a], g, zi=[a * g[0]])[0])


try:                                       # librosa brings numba; the exact loop then costs nothing
    from numba import njit

    _fast = njit(cache=False)(_release_exact)
except Exception:                          # noqa: BLE001 - numba is optional
    _fast = None


# ---------------------------------------------------------------- codecs

def codec_peaks(x: np.ndarray, sr: int = SR) -> dict:
    """Encode to AAC 256k and MP3 320k with ffmpeg, decode, and measure the true peak each one comes back with."""
    codecs = {"aac_256k": (["-c:a", "aac", "-b:a", "256k"], "m4a"),
              "mp3_320k": (["-c:a", "libmp3lame", "-b:a", "320k"], "mp3")}
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "m.wav"
        sf.write(src, x, sr, subtype="FLOAT")

        def one(name):
            args, ext = codecs[name]
            enc = Path(tmp) / f"e.{ext}"
            r = subprocess.run([config.ffmpeg(), "-v", "error", "-y", "-i", str(src), *args, str(enc)],
                               capture_output=True, check=False)
            return None if r.returncode else proof.true_peak_db(decode(enc, sr=sr), sr)

        with ThreadPoolExecutor(2) as pool:
            return dict(zip(codecs, pool.map(one, codecs)))


# ---------------------------------------------------------------- the chain

def _lufs(x, sr):
    return proof.integrated_lufs(x, sr)


def master(x: np.ndarray, sr: int = SR, *, ref: np.ndarray | None = None, lufs: float | None = None,
           ceiling_db: float = -1.0, max_eq_db: float = 6.0, codecs: bool = True,
           skip=(), max_limit_db: float = 6.0) -> tuple[np.ndarray, dict]:
    if x.ndim == 1:
        x = x[:, None]
    steps = {}
    y = x.astype(np.float64)
    if ref is not None and "tone" not in skip:
        c = tone_curve(y, ref, sr, max_db=max_eq_db)
        y = apply_eq(y, c["hz"], c["db"], sr)
        steps["tone"] = {"eq_db_by_hz": {f"{h:.0f}": round(float(d), 2) for h, d in zip(c["hz"], c["db"])},
                         "largest_move_db": round(float(np.abs(c["db"]).max()), 2), "max_eq_db": max_eq_db}
    if ref is not None and "width" not in skip:
        y, steps["width"] = match_width(y, ref, sr)
    target = lufs if lufs is not None else (_lufs(ref, sr) if ref is not None else -14.0)
    if target is None:
        raise ValueError("The reference is too quiet or too short to measure its loudness.")
    steps["loudness"] = {"target_lufs": round(float(target), 2),
                         "from": "--lufs" if lufs is not None else ("reference" if ref is not None else "default -14")}
    ceil = ceiling_db
    lu, peak = _lufs(y, sr), sample_peaks(y)
    for _round in range(3):                 # a codec over lowers the ceiling once or twice
        out, lim = _loud_and_limited(y, sr, target, ceil, max_limit_db, lu, peak)
        steps["limiter"] = lim
        if not codecs:
            break
        cp = codec_peaks(out, sr)
        steps["codecs"] = {"true_peak_dbtp_after_decode": cp, "ceiling_dbtp": round(ceil, 2)}
        worst = max((v for v in cp.values() if v is not None), default=None)
        if worst is None or worst <= ceiling_db + 0.05:
            break
        ceil = ceil - (worst - ceiling_db) - 0.1
    return out.astype(np.float32), steps


def _loud_and_limited(y, sr, target, ceil, max_limit_db, lu=None, peak=None):
    lu = _lufs(y, sr) if lu is None else lu
    if lu is None:
        raise ValueError("The mix is too quiet or too short to measure its loudness.")
    gain = target - lu
    capped = False
    peak = sample_peaks(y) if peak is None else peak
    for _ in range(6):                       # limiting costs loudness; push the gain until the master is there
        out, lim = limit(y * 10 ** (gain / 20), sr, ceiling_db=ceil, peak=peak * 10 ** (gain / 20))
        got = _lufs(out, sr)
        if lim["max_gain_reduction_db"] > max_limit_db + 0.25:
            # never squash past the cap to hit a number: back the gain off by the excess and say so
            gain -= lim["max_gain_reduction_db"] - max_limit_db
            capped = True
            continue
        if capped or got is None or abs(got - target) <= 0.2:
            break
        gain += target - got
    lim.update(gain_db=round(float(gain), 2), achieved_lufs=got, max_limit_db=max_limit_db,
               target_reached=got is not None and abs(got - target) <= 0.5)
    if not lim["target_reached"] and got is not None:
        lim["note"] = (f"Stopped {round(target - got, 1)} LU short of the target: reaching it would take more than "
                       f"{max_limit_db} dB of limiting. Raise --max-limit only if the transients can take it.")
    return out, lim


def delivery(m: dict) -> list[dict]:
    rows = []
    for name, (target, tp, policy) in PLATFORMS.items():
        lu, peak = m["integrated_lufs"], m["true_peak_dbtp"]
        if lu is None:
            continue
        change = target - lu
        if policy.startswith("down only"):
            change = min(0.0, change)
        elif policy.startswith("down;"):
            change = min(change, (tp - peak) if peak is not None else 0.0) if change > 0 else change
        rows.append({"platform": name, "target_lufs": target, "max_true_peak_dbtp": tp,
                     "plays_at_lufs": round(lu + change, 1), "turned_db": round(change, 1),
                     "peak_ok": peak is not None and peak <= tp, "policy": policy})
    return rows


def write(src: Path, out: Path, *, ref: Path | None = None, lufs: float | None = None, ceiling_db: float = -1.0,
          max_eq_db: float = 6.0, codecs: bool = True, skip=(), at=None, max_limit_db: float = 6.0) -> dict:
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output folder: {out}")
    for p in (src, ref):
        if p is not None and not p.is_file():
            raise ValueError(f"Provide a local audio file: {p}")
    if lufs is not None and not -40 <= lufs <= -5:
        raise ValueError("--lufs must be between -40 and -5.")
    if not 0 < max_limit_db <= 20:
        raise ValueError("--max-limit must be between 0 and 20 dB.")
    if not -6 <= ceiling_db <= 0:
        raise ValueError("--ceiling must be between -6 and 0 dBTP.")
    bad = set(skip) - {"tone", "width"}
    if bad:
        raise ValueError(f"Only tone and width can be skipped (got {', '.join(sorted(bad))}).")
    x, sr = decode_native(src.resolve())
    r = None
    if ref:
        r, sr_ref = decode_native(ref.resolve())
        r = resample(r, sr_ref, sr)
    y, steps = master(x, sr, ref=r, lufs=lufs, ceiling_db=ceiling_db, max_eq_db=max_eq_db, codecs=codecs, skip=skip,
                      max_limit_db=max_limit_db)
    p = proof.measure(x, y, sr=sr)
    after = p["after"]
    report = {"format": "audio-master/1", "rate_hz": sr, "source": src.name, "reference": ref.name if ref else None,
              "steps": steps, "master": after, "delivery": delivery(after),
              "crest_loss_db": round((p["before"]["crest_db"] or 0) - (after["crest_db"] or 0), 2)}
    if r is not None:
        fc, a = spectrum_curve(y, sr)
        _, b = spectrum_curve(r, sr)
        band = (fc >= 60) & (fc <= 12000)
        d = (b - a)[band]
        report["tone_error_db_rms"] = {"before": _curve_err(x, r, sr), "after": round(float(np.sqrt(np.mean((d - d.mean()) ** 2))), 2)}
    from . import difference
    pinfo = {"changes": p["removed"]["loudest_moments"], "time_map": {"global_offset_samples": 0}, "warnings": p["flags"]}
    player = difference._robust_preview((x, y, (x - y).astype(np.float32)), pinfo, at, sr)
    player = player.replace("Robust estimate: B is shown on A\\'s clock; A − B plays what is only in A.",
                            "Master: A is the mix, B is the master. Level-match before judging tone.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        save_wav(stage / "Master.wav", y, sr, like=src)
        write_json(stage / "master.json", report)
        write_text(stage / "MASTER.md", _markdown(report, p))
        write_text(stage / "Listen.html", player)
        publish_folder(stage, out)
    return {"folder": str(out), **report}


def _curve_err(x, r, sr=SR):
    fc, a = spectrum_curve(x, sr)
    _, b = spectrum_curve(r, sr)
    band = (fc >= 60) & (fc <= 12000)
    d = (b - a)[band]
    return round(float(np.sqrt(np.mean((d - d.mean()) ** 2))), 2)


def _markdown(rep: dict, p: dict) -> str:
    m, s = rep["master"], rep["steps"]
    lim = s["limiter"]
    lines = ["# Master", "", f"Mix: {rep['source']}  ", f"Reference: {rep['reference'] or 'none'}", "",
             "| | Mix | Master |", "|---|---|---|",
             f"| Integrated loudness (LUFS) | {p['before']['integrated_lufs']} | {m['integrated_lufs']} |",
             f"| True peak (dBTP) | {p['before']['true_peak_dbtp']} | {m['true_peak_dbtp']} |",
             f"| Loudness range (LU) | {p['before']['loudness_range_lu']} | {m['loudness_range_lu']} |",
             f"| Crest factor (dB) | {p['before']['crest_db']} | {m['crest_db']} |", ""]
    if "tone_error_db_rms" in rep:
        t = rep["tone_error_db_rms"]
        lines += [(f"Tone against the reference (60 Hz-12 kHz, RMS of the 1/3-octave difference): {t['before']} dB "
                  f"-> {t['after']} dB. Largest EQ move: {s['tone']['largest_move_db']} dB."), ""]
    if "width" in s and "change_db" in s["width"]:
        lines += [f"Width: side-to-mid above 150 Hz moved {s['width']['change_db']} dB toward the reference.", ""]
    lines += [(f"Limiter: gain {lim['gain_db']} dB, ceiling {lim['ceiling_dbtp']} dBTP, deepest gain reduction "
              f"{lim['max_gain_reduction_db']} dB, limiting {lim['time_limiting_pct']}% of the time "
              f"(average {lim['mean_gain_reduction_db']} dB when it does). Crest factor lost: {rep['crest_loss_db']} dB."), ""]
    if lim.get("note"):
        lines += [lim["note"], ""]
    if "codecs" in s:
        c = s["codecs"]["true_peak_dbtp_after_decode"]
        lines += ["After a codec round trip, true peak: " + ", ".join(f"{k} {v} dBTP" for k, v in c.items()) + ".", ""]
    lines += ["## Delivery", "", "| Service | Target | Plays at | Turned | Peak spec | Peak OK |", "|---|---|---|---|---|---|"]
    for d in rep["delivery"]:
        lines.append(f"| {d['platform']} | {d['target_lufs']} LUFS | {d['plays_at_lufs']} LUFS | {d['turned_db']:+} dB | "
                     f"{d['max_true_peak_dbtp']} dBTP | {'yes' if d['peak_ok'] else 'no'} |")
    lines += ["", ("A master louder than a service's target is turned down there, so extra loudness buys nothing but "
              "lost dynamics. Listen to Listen.html level-matched before judging."), ""]
    return "\n".join(lines)
