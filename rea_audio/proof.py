"""rea-audio proof: numbers behind every before/after claim.

Any processor (repair, isolate, a mix move, someone else's plug-in) changes audio. `proof` measures the change
instead of describing it:

  loudness       integrated LUFS (BS.1770 via pyloudnorm), loudness range (EBU 3342 style), true peak (4x
                 oversampled), sample peak, crest factor and DC, for both files and the delta
  tone           level change per octave band, 31.5 Hz to 16 kHz
  distance       multi-resolution STFT distance (spectral convergence + log-magnitude, 3 window sizes), the
                 loss family audio ML papers report (auraloss), computed in numpy
  removed        Before - After on one clock: its level against Before, where it peaks and its tone. A repair
                 that took words or transients shows them here, which is the check an engineer trusts
  reference      with --ref (a clean original), SI-SDR of Before and After against it, and the improvement
  flags          plain statements when a number crosses a line (new clipping, a loudness jump, latency, a
                 removed layer loud enough to hold program material)

It never calls a model, so it runs anywhere and gives the same numbers twice.

    rea-audio proof noisy.wav cleaned.wav -o proof
    rea-audio proof noisy.wav cleaned.wav --ref studio.wav -o proof
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
from scipy import signal

from .util import SR, decode_native, publish_folder, resample, save_wav, write_json, write_text

OCTAVES = (31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000)
MRSTFT = (512, 1024, 2048)


def _db(x: float) -> float | None:
    return round(10 * math.log10(x), 2) if x > 0 and math.isfinite(x) else None


def true_peak_db(x: np.ndarray, sr: int = SR) -> float | None:
    """BS.1770-4 true peak: 4x oversampled, 10 s at a time with a small overlap."""
    tp = float(np.max(np.abs(x))) if len(x) else 0.0
    step = sr * 10
    for s0 in range(0, len(x), step):
        seg = x[max(0, s0 - 64): s0 + step + 64].astype(np.float64)
        if len(seg) > 8:
            tp = max(tp, float(np.max(np.abs(signal.resample_poly(seg, 4, 1, axis=0)))))
    return round(20 * math.log10(tp), 2) if tp > 0 else None


def loudness_range(x: np.ndarray, sr: int = SR) -> float | None:
    """EBU Tech 3342 style LRA: short-term (3 s, 10 Hz) loudness, absolute gate -70 LUFS, relative gate -20 LU,
    then the 10th to 95th percentile spread."""
    win, hop = int(3 * sr), int(0.1 * sr)
    if len(x) < win:
        return None
    filt = (x if x.ndim == 2 else x[:, None]).astype(np.float64).copy()
    for f in pyln.Meter(sr)._filters.values():          # K-weighting, once over the whole signal, per channel
        for c in range(filt.shape[1]):
            filt[:, c] = f.apply_filter(filt[:, c])
    sq = filt ** 2
    g = np.array([1.0, 1.0, 1.0, 1.41, 1.41])[: sq.shape[1]]
    cum = np.vstack([np.zeros((1, sq.shape[1])), np.cumsum(sq, 0)])
    starts = np.arange(0, len(x) - win + 1, hop)
    ms = (cum[starts + win] - cum[starts]) / win
    z = ms @ g
    vals = -0.691 + 10 * np.log10(np.maximum(z, 1e-30))
    v = vals[vals > -70]
    if len(v) < 2:
        return None
    rel = 10 * math.log10(np.mean(10 ** (v / 10))) - 20
    v = v[v > rel]
    if len(v) < 2:
        return None
    return round(float(np.percentile(v, 95) - np.percentile(v, 10)), 2)


def integrated_lufs(x: np.ndarray, sr: int = SR) -> float | None:
    try:
        lufs = float(pyln.Meter(sr).integrated_loudness(x.astype(np.float64)))
    except ValueError:
        return None
    return round(lufs, 2) if math.isfinite(lufs) else None


def loudness(x: np.ndarray, sr: int = SR) -> dict:
    x64 = x.astype(np.float64)
    lufs = integrated_lufs(x64, sr)
    peak = float(np.max(np.abs(x64))) if len(x64) else 0.0
    rms = float(np.sqrt(np.mean(x64 ** 2))) if len(x64) else 0.0
    return {"integrated_lufs": lufs, "loudness_range_lu": loudness_range(x64, sr), "true_peak_dbtp": true_peak_db(x64, sr),
            "sample_peak_dbfs": round(20 * math.log10(peak), 2) if peak > 0 else None,
            "crest_db": round(20 * math.log10(peak / rms), 2) if rms > 0 and peak > 0 else None,
            "dc_offset": [round(float(c), 6) for c in np.atleast_2d(x64.mean(0)).ravel()],
            "clipped_samples": int(np.sum(np.abs(x64) >= 0.9999))}


def bands(x: np.ndarray, sr: int = SR) -> dict[str, float | None]:
    """Power per octave band (dBFS), from a Welch spectrum of the mono sum. None where the file holds nothing: above
    its own bandwidth (16 kHz speech has no 16 kHz octave) or under -120 dBFS, below any converter's noise. A change
    between two such floors is arithmetic, not sound."""
    m = x.mean(1) if x.ndim == 2 else x
    f, p = signal.welch(m.astype(np.float64), sr, nperseg=min(len(m), 8192))
    out = {}
    for c in OCTAVES:
        sel = (f >= c / math.sqrt(2)) & (f < c * math.sqrt(2))
        v = _db(float(np.sum(p[sel])) * float(f[1] - f[0])) if sel.any() else None
        out[f"{c:g} Hz"] = v if v is not None and v > -120 else None
    return out


def mrstft(a: np.ndarray, b: np.ndarray) -> float:
    """Multi-resolution STFT distance (spectral convergence + L1 log magnitude, averaged over window sizes)."""
    ma, mb = (a.mean(1) if a.ndim == 2 else a), (b.mean(1) if b.ndim == 2 else b)
    n = min(len(ma), len(mb))
    ma, mb = ma[:n].astype(np.float64), mb[:n].astype(np.float64)
    tot = []
    for w in MRSTFT:
        if n < w:
            continue
        A = np.abs(signal.stft(ma, nperseg=w, noverlap=w * 3 // 4)[2])
        B = np.abs(signal.stft(mb, nperseg=w, noverlap=w * 3 // 4)[2])
        sc = np.linalg.norm(A - B) / max(np.linalg.norm(A), 1e-12)
        lm = float(np.mean(np.abs(np.log(A + 1e-7) - np.log(B + 1e-7))))
        tot.append(sc + lm)
    return round(float(np.mean(tot)), 4) if tot else float("nan")


def si_sdr(est: np.ndarray, ref: np.ndarray) -> float | None:
    e, r = (est.mean(1) if est.ndim == 2 else est), (ref.mean(1) if ref.ndim == 2 else ref)
    n = min(len(e), len(r))
    e, r = e[:n].astype(np.float64), r[:n].astype(np.float64)
    e, r = e - e.mean(), r - r.mean()
    rr = float(np.dot(r, r))
    if rr == 0:
        return None
    t = float(np.dot(e, r)) / rr * r
    err = float(np.dot(e - t, e - t))
    return round(10 * math.log10(float(np.dot(t, t)) / err), 2) if err > 0 else 200.0


def align(before: np.ndarray, after: np.ndarray, sr: int = SR) -> tuple[np.ndarray, int, slice]:
    """After on Before's clock: a processor may add latency (a lookahead, a linear-phase filter)."""
    from . import robust_diff
    m = before.mean(1) if before.ndim == 2 else before
    k = after.mean(1) if after.ndim == 2 else after
    n = min(len(m), len(k), 30 * sr)
    lag = 0
    if n >= sr:
        c = signal.correlate(k[:n], m[:n], mode="full", method="fft")
        bound = min(sr // 2, n - 1)
        mid = n - 1
        seg = c[mid - bound: mid + bound + 1]
        lag = int(np.argmax(np.abs(seg))) - bound
        lag = round(robust_diff._refine(before, after, float(lag)))
    out = np.zeros_like(before)
    src = after[max(0, lag):]
    dst0 = max(0, -lag)
    m_ = max(0, min(len(out) - dst0, len(src)))
    if m_ > 0:
        out[dst0:dst0 + m_] = src[:m_]
    return out, lag, slice(dst0, dst0 + m_)


def measure(before: np.ndarray, after: np.ndarray, *, ref: np.ndarray | None = None, sr: int = SR) -> dict:
    """The proof for one change. Arrays are float (n,) or (n, 2) at sr."""
    if not (np.isfinite(before).all() and np.isfinite(after).all()):
        raise ValueError("Both inputs must be finite audio.")
    if min(len(before), len(after)) < sr // 2:
        raise ValueError("Use at least half a second of audio in each input.")
    aligned, lag, both = align(before, after, sr)
    removed = np.zeros(before.shape, np.float64)          # only where both files have audio
    removed[both] = before[both].astype(np.float64) - aligned[both]
    lb, la = loudness(before, sr), loudness(aligned, sr)
    bb, ba, br = bands(before, sr), bands(aligned, sr), bands(removed, sr)
    eb = float(np.sum(before.astype(np.float64) ** 2)) or 1.0
    er = float(np.sum(removed ** 2))

    def delta(k):
        x, y = lb[k], la[k]
        return round(y - x, 2) if x is not None and y is not None else None

    from . import robust_diff
    out = {"format": "audio-proof/1", "rate_hz": sr, "latency_samples": lag,
           "unmatched_samples": int(len(before) - (both.stop - both.start)),
           "before": lb, "after": la,
           "change": {"loudness_lu": delta("integrated_lufs"), "loudness_range_lu": delta("loudness_range_lu"),
                      "true_peak_db": delta("true_peak_dbtp"), "crest_db": delta("crest_db"),
                      "bands_db": {k: (round(ba[k] - bb[k], 2) if ba[k] is not None and bb[k] is not None else None)
                                   for k in bb},
                      "mrstft_distance": mrstft(before, aligned)},
           "removed": {"relative_db": _db(er / eb), "bands_db": br,
                       "loudest_moments": robust_diff.events(removed.astype(np.float32), top=5, sr=sr)}}
    if ref is not None:
        sb, sa = si_sdr(before, ref), si_sdr(aligned, ref)
        out["reference"] = {"si_sdr_before_db": sb, "si_sdr_after_db": sa,
                            "improvement_db": round(sa - sb, 2) if sa is not None and sb is not None else None,
                            "mrstft_before": mrstft(before, ref), "mrstft_after": mrstft(aligned, ref)}
    out["flags"] = flags(out)
    return out


def flags(p: dict) -> list[str]:
    f = []
    b, a, c = p["before"], p["after"], p["change"]
    if a["true_peak_dbtp"] is not None and a["true_peak_dbtp"] > -1.0 and (b["true_peak_dbtp"] or -99) <= -1.0:
        f.append(f"After's true peak is {a['true_peak_dbtp']} dBTP: over the -1 dBTP streaming ceiling, Before was not.")
    if a["clipped_samples"] > b["clipped_samples"]:
        f.append(f"After has {a['clipped_samples'] - b['clipped_samples']} more samples at full scale.")
    if c["loudness_lu"] is not None and abs(c["loudness_lu"]) >= 1.0:
        f.append(f"Loudness moved {c['loudness_lu']:+.1f} LU. Level-match before judging by ear.")
    if p["latency_samples"]:
        f.append(f"After is {p['latency_samples']} samples late; the comparison was aligned.")
    rd = p["removed"]["relative_db"]
    if rd is not None and rd > -20:
        f.append(f"The removed layer is {rd:.1f} dB of Before. At that level it can hold program material; "
                 "listen to Removed.wav before trusting the change.")
    ref = p.get("reference")
    if ref and ref["improvement_db"] is not None and ref["improvement_db"] < 0:
        f.append(f"Against the reference, After is {-ref['improvement_db']:.1f} dB worse than Before (SI-SDR).")
    return f


def write(before: Path, after: Path, out: Path, *, ref: Path | None = None, at=None):
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output folder: {out}")
    for p in (before, after, *([ref] if ref else [])):
        if not p.is_file():
            raise ValueError(f"Provide a local audio file: {p}")
    x, sr = decode_native(before.resolve())
    (y, sr_after), (r, sr_ref) = decode_native(after.resolve()), decode_native(ref.resolve()) if ref else (None, sr)
    ch = max(x.shape[1], y.shape[1])
    x, y = (np.repeat(v, ch // v.shape[1], 1) for v in (x, y))
    y = resample(y, sr_after, sr)
    r = resample(r, sr_ref, sr) if ref else None
    info = measure(x, y, ref=r, sr=sr)
    if sr_after != sr:
        info["flags"].append(f"After is {sr_after} Hz, Before is {sr} Hz: After was converted for the comparison, so "
                             "a small residual at the very top is the conversion.")
    info.update(before_file=before.name, after_file=after.name, reference_file=ref.name if ref else None)
    aligned, _, both = align(x, y, sr)
    removed = np.zeros(x.shape, np.float32)
    removed[both] = x[both] - aligned[both]
    from . import difference
    pinfo = {"changes": info["removed"]["loudest_moments"], "time_map": {"global_offset_samples": info["latency_samples"]},
             "warnings": info["flags"]}
    player = difference._robust_preview((x, aligned, removed), pinfo, at, sr)
    player = player.replace("Robust estimate: B is shown on A\\'s clock; A − B plays what is only in A.",
                            "Proof: B is After on Before\\'s clock; A − B plays what the change removed.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        save_wav(stage / "Removed.wav", removed, sr, like=before)
        write_text(stage / "Listen.html", player)
        write_json(stage / "proof.json", info)
        write_text(stage / "PROOF.md", summary(info))
        publish_folder(stage, out)
    return dict(folder=str(out), **info)


def summary(p: dict) -> str:
    b, a, c = p["before"], p["after"], p["change"]
    rows = [("Integrated loudness (LUFS)", b["integrated_lufs"], a["integrated_lufs"], c["loudness_lu"]),
            ("Loudness range (LU)", b["loudness_range_lu"], a["loudness_range_lu"], c["loudness_range_lu"]),
            ("True peak (dBTP)", b["true_peak_dbtp"], a["true_peak_dbtp"], c["true_peak_db"]),
            ("Crest factor (dB)", b["crest_db"], a["crest_db"], c["crest_db"])]
    fmt = lambda v: "n/a" if v is None else f"{v:g}"
    lines = ["# Proof", "", f"Before: {p.get('before_file')}  ", f"After: {p.get('after_file')}", "",
             "| Measure | Before | After | Change |", "|---|---|---|---|"]
    lines += [f"| {n} | {fmt(x)} | {fmt(y)} | {fmt(d)} |" for n, x, y, d in rows]
    lines += ["", "| Octave band | Change (dB) |", "|---|---|"]
    lines += [f"| {k} | {fmt(v)} |" for k, v in c["bands_db"].items()]
    lines += ["", f"Multi-resolution STFT distance: {fmt(c['mrstft_distance'])}",
              f"Removed layer: {fmt(p['removed']['relative_db'])} dB of Before (Removed.wav)."]
    if p.get("reference"):
        r = p["reference"]
        lines += [(f"SI-SDR against {p.get('reference_file')}: {fmt(r['si_sdr_before_db'])} -> "
                   f"{fmt(r['si_sdr_after_db'])} dB ({fmt(r['improvement_db'])} dB).")]
    lines += ["", "## Flags", ""] + ([f"- {x}" for x in p["flags"]] or ["- None."])
    return "\n".join(lines) + "\n"
