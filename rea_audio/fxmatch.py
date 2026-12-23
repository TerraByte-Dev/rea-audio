"""rea-audio fxmatch: what was done to a sound, read from a dry take and its processed version - and the same chain
applied to something new.

Give it the dry recording and the processed one (a vocal before and after its chain, a stem before and after a
plug-in). It estimates, in this order:

  compressor   a feed-forward compressor: threshold, ratio, knee, attack, release and make-up gain. The gain it
               applied is measured frame by frame as the level of the processed take against the level a purely
               linear chain would give (so EQ and reverb do not read as compression). The static curve is fitted
               on frames whose level holds still, then the attack and release on the gain's movement, then the
               curve again around the best ballistics (Giannoulis, Massberg & Reiss, JAES 2012, for the model)
  saturation   a tanh drive before the linear part, kept only if it explains the result at least 1 dB better
  linear part  one impulse response from the (compressed, saturated) dry take to each processed channel, by
               Welch cross-spectra (H = Sxy / Sxx). It holds the EQ and the reverb together; they are then read
               off it separately:
                 eq       the direct sound (the first 2.5 ms after the IR's peak) per 1/3 octave
                 reverb   the tail: RT60 from the Schroeder backward integral (T20 x 3), per octave band too,
                          pre-delay (direct peak to the tail's onset) and wet level against the direct sound
  width        side/mid above 150 Hz, dry against processed

Then it re-renders the dry take through the estimated chain (Model.wav) and says how close that is to the real
processed take: `fit_db` is the level of (processed - model) against processed. Around -20 dB and below the chain
is well explained; around -10 dB something important is not in the model (a modulation effect, a gate, a pitch
shift, a non-linear reverb). It always reports this number, so a match is never claimed without it.

    rea-audio fxmatch dry.wav processed.wav -o fx
    rea-audio fxmatch dry.wav processed.wav --apply other-take.wav -o fx

It runs no model, only signal processing.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
from scipy import signal

from .util import SR, decode, file_rate, publish_folder, resample, save_wav, write_json, write_text

HOP = 44                         # ~1 ms detector frames at SR
FRAME = 441                      # 10 ms measurement frames
IR_N = 2 ** 17                   # ~3 s impulse response
FIT_S = 60.0                     # fit on at most this much audio
RATIOS = (1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0)
KNEES = (0.0, 6.0, 12.0)
ATTACKS_MS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 80.0)
RELEASES_MS = (10.0, 30.0, 60.0, 100.0, 200.0, 400.0, 800.0, 1600.0)
DRIVES = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)
OCT = (125, 250, 500, 1000, 2000, 4000, 8000)


def _db(x):
    return 10 * np.log10(np.maximum(x, 1e-20))


def _r(x, n=1):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


# ------------------------------------------------------------------------------------------------ compressor
def static_gain(level_db: np.ndarray, t: float, ratio: float, knee: float) -> np.ndarray:
    """Gain change (dB, <= 0) of a compressor's static curve at these input levels (soft knee, Giannoulis 2012)."""
    over = level_db - t
    slope = 1.0 / ratio - 1.0
    g = np.where(over > knee / 2, slope * over, 0.0)
    if knee > 0:
        inside = np.abs(over) <= knee / 2
        g = np.where(inside, slope * (over + knee / 2) ** 2 / (2 * knee), g)
    return g


def _ballistics_exact(gs: np.ndarray, aa: float, ar: float) -> np.ndarray:
    """Smooth a gain change (dB, <= 0): attack when it goes down, release when it comes back up."""
    out = np.empty_like(gs)
    y = 0.0
    for i in range(len(gs)):
        v = gs[i]
        y = aa * y + (1 - aa) * v if v < y else ar * y + (1 - ar) * v
        out[i] = y
    return out


try:
    from numba import njit

    _ballistics = njit(cache=False)(_ballistics_exact)
except Exception:                                                    # noqa: BLE001 - numba is optional
    _ballistics = _ballistics_exact


def _coef(ms: float, hop: int = HOP) -> float:
    return math.exp(-hop / (SR * ms / 1000.0))


def detector_db(x: np.ndarray) -> np.ndarray:
    """~1 ms RMS level of the mono input, dBFS (one value per HOP samples)."""
    m = x.mean(1) if x.ndim == 2 else x
    n = len(m) // HOP
    p = (m[: n * HOP].astype(np.float64) ** 2).reshape(n, HOP).mean(1)
    return _db(p)


def compressor_gain(x: np.ndarray, p: dict) -> np.ndarray:
    """Per-sample linear gain of the compressor p (threshold_db, ratio, knee_db, attack_ms, release_ms,
    makeup_db) on x."""
    lvl = detector_db(x)
    g = _ballistics(static_gain(lvl, p["threshold_db"], p["ratio"], p["knee_db"]),
                    _coef(p["attack_ms"]), _coef(p["release_ms"])) + p["makeup_db"]
    t = (np.arange(len(g)) + 0.5) * HOP
    gs = np.interp(np.arange(len(x)), t, g) if len(g) else np.zeros(len(x))
    return 10 ** (gs / 20)


def _frames_db(x: np.ndarray, frame: int = FRAME) -> np.ndarray:
    m = x.mean(1) if x.ndim == 2 else x
    n = len(m) // frame
    return _db((m[: n * frame].astype(np.float64) ** 2).reshape(n, frame).mean(1))


def fit_compressor(x: np.ndarray, measured_db: np.ndarray, valid: np.ndarray) -> dict:
    """measured_db: the gain the processed take shows over a linear chain, per FRAME; valid: frames to trust."""
    lvl = detector_db(x)
    per = FRAME // HOP
    nf = min(len(measured_db), len(lvl) // per)
    lvl_f = _db((10 ** (lvl[: nf * per] / 10)).reshape(nf, per).mean(1))
    meas, ok = measured_db[:nf], valid[:nf] & np.isfinite(measured_db[:nf])
    if ok.sum() < 50:
        return _no_comp(float(np.median(meas[ok])) if ok.any() else 0.0)
    # 1) static curve on frames whose level holds still for ~200 ms (ballistics matter little there)
    k = 20
    sm = np.convolve(lvl_f, np.ones(k) / k, mode="same")
    steady = ok & (np.abs(lvl_f - sm) < 1.5)
    if steady.sum() < 50:
        steady = ok
    lv, gm = lvl_f[steady], meas[steady]
    hi = float(np.percentile(lv, 99))
    best = None
    for t in np.arange(max(-70.0, hi - 50), hi + 1.0, 1.0):
        for ratio in RATIOS[1:]:
            for knee in KNEES:
                g = static_gain(lv, t, ratio, knee)
                mk = float(np.median(gm - g))
                err = float(np.mean(np.abs(gm - g - mk)))
                if best is None or err < best[0]:
                    best = (err, t, ratio, knee, mk)
    flat_mk = float(np.median(gm))
    flat_err = float(np.mean(np.abs(gm - flat_mk)))
    if best is None or best[0] > flat_err:                           # the waveform test in estimate() decides
        return _no_comp(flat_mk, flat_err)
    _, t, ratio, knee, mk = best
    # 2) ballistics on the gain's movement over all trusted frames, at the 1 ms rate
    lvl_d = lvl[: nf * per]

    def score(t_, ratio_, knee_, a, r):
        g = _ballistics(static_gain(lvl_d, t_, ratio_, knee_), _coef(a), _coef(r))
        gf = g.reshape(nf, per).mean(1)                              # what a 10 ms frame would measure
        mk_ = float(np.median(meas[ok] - gf[ok]))
        return float(np.mean(np.abs(meas[ok] - gf[ok] - mk_))), mk_

    bal = min((score(t, ratio, knee, a, r)[0], a, r) for a in ATTACKS_MS for r in RELEASES_MS)
    _, att, rel = bal
    # 3) the curve again around the best ballistics
    final = None
    for t_ in np.arange(t - 3, t + 3.5, 1.0):
        for ratio_ in sorted({ratio, *[q for q in RATIOS[1:] if 0.6 * ratio <= q <= 1.7 * ratio]}):
            for knee_ in KNEES:
                e, mk_ = score(t_, ratio_, knee_, att, rel)
                if final is None or e < final[0]:
                    final = (e, t_, ratio_, knee_, mk_)
    err, t, ratio, knee, mk = final
    gr = -static_gain(np.array([hi]), t, ratio, knee)[0]
    return {"present": True, "threshold_db": round(float(t), 1), "ratio": float(ratio), "knee_db": float(knee),
            "attack_ms": float(att), "release_ms": float(rel), "makeup_db": round(mk, 2),
            "max_reduction_db": round(float(gr), 1), "fit_error_db": round(err, 2)}


POLISH_S = 20.0


def _polish(x, y, comp, irs, pre, srcs) -> dict:
    """Coordinate descent on the real objective: the waveform residual of the whole model, with the linear part held
    fixed and the make-up solved in closed form. Frame levels pick the region; this picks the point."""
    n = min(len(x), int(POLISH_S * SR))
    xs, ys = x[:n], y[:n]

    def cost(p):
        g = compressor_gain(xs, {**p, "makeup_db": 0.0})
        xc = xs * (g[:, None] if xs.ndim == 2 else g)
        outs = []
        for h, src in zip(irs, srcs):
            s = xc[:, src] if (xc.ndim == 2 and src is not None) else _mono(xc)
            outs.append(_conv(s, h, pre))
        m = np.stack(outs, 1) if len(outs) > 1 else outs[0]
        a = float(np.sum(ys * m)) / (float(np.sum(m * m)) + 1e-20)
        return _resid_db(ys, a * m), 20 * math.log10(max(a, 1e-9))

    grids = {"attack_ms": ATTACKS_MS, "release_ms": RELEASES_MS, "ratio": RATIOS[1:], "knee_db": KNEES}
    cur = dict(comp)
    best, gain = cost(cur)
    for _ in range(4):
        moved = False
        for key in ("attack_ms", "release_ms", "threshold_db", "ratio", "knee_db"):
            if key == "threshold_db":
                options = [cur[key] - 1.0, cur[key] + 1.0]
            else:
                grid = list(grids[key])
                i = min(range(len(grid)), key=lambda j: abs(grid[j] - cur[key]))
                options = [grid[j] for j in (i - 1, i + 1) if 0 <= j < len(grid)]
            for v in options:
                c, gdb = cost({**cur, key: v})
                if c < best - 0.05:
                    best, gain, cur, moved = c, gdb, {**cur, key: v}, True
        if not moved:
            break
    cur["makeup_db"] = round(gain, 2)          # relative to the fixed IR; the overall level is settled later
    cur["polished_residual_db"] = round(best, 1)
    return cur


def _no_comp(makeup, err=None):
    return {"present": False, "threshold_db": 0.0, "ratio": 1.0, "knee_db": 0.0, "attack_ms": 1.0,
            "release_ms": 100.0, "makeup_db": round(makeup, 2), "max_reduction_db": 0.0,
            "fit_error_db": None if err is None else round(err, 2)}


# ------------------------------------------------------------------------------------------------ linear part
def fit_ir(x: np.ndarray, y: np.ndarray, n: int = IR_N) -> np.ndarray:
    """Impulse response from mono x to mono y by Welch cross-spectra; length n, small negative delays wrapped."""
    n = min(n, 2 ** int(math.log2(max(len(x) // 4, 2048))))
    _f, sxy = signal.csd(x, y, fs=SR, nperseg=n, noverlap=n // 2, window="hann", detrend=False)
    _, sxx = signal.welch(x, fs=SR, nperseg=n, noverlap=n // 2, window="hann", detrend=False)
    reg = 1e-4 * float(np.median(sxx)) + 1e-20
    h = np.fft.irfft(sxy / (sxx + reg), n)                           # scipy's csd is conj(X) Y: H = Sxy / Sxx
    pre = int(0.010 * SR)                                            # keep 10 ms before zero (alignment slack)
    h = np.r_[h[-pre:], h[: n - pre]]
    fade = int(0.1 * len(h))
    h[-fade:] *= np.hanning(2 * fade)[fade:]
    return h, pre


def _conv(x: np.ndarray, h: np.ndarray, pre: int) -> np.ndarray:
    y = signal.fftconvolve(x, h)
    return y[pre: pre + len(x)]


def read_ir(h: np.ndarray, pre: int) -> dict:
    """EQ from the direct sound, reverb from the tail."""
    a = np.abs(h)
    pk = int(np.argmax(a))
    d_end = pk + int(0.0025 * SR)
    direct = np.zeros(4096)
    seg = h[max(0, pk - 64): d_end]
    direct[: len(seg)] = seg * np.r_[np.ones(len(seg) - 32), np.hanning(64)[32:]] if len(seg) > 64 else seg
    spec = np.abs(np.fft.rfft(direct))
    f = np.fft.rfftfreq(4096, 1 / SR)
    centres = 31.5 * 2 ** (np.arange(30) / 3)
    centres = centres[centres < 18000]
    eq = []
    for c in centres:
        band = (f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))
        eq.append(_r(20 * np.log10(spec[band].mean() + 1e-12) if band.any() else np.nan, 1))
    tail = h[d_end:]
    e_dir = float(np.sum(h[max(0, pk - 64): d_end] ** 2))
    e_tail = float(np.sum(tail ** 2))
    wet = 10 * math.log10(e_tail / (e_dir + 1e-20) + 1e-12)
    rev = {"present": False, "wet_db": _r(wet, 1), "rt60_s": None, "predelay_ms": None, "rt60_by_octave_s": {}}
    if wet > -30 and len(tail) > SR // 10:
        rev["present"] = True
        rev["rt60_s"] = _rt60(tail)
        env = np.convolve(tail ** 2, np.ones(44) / 44, mode="same")
        cum = np.cumsum(tail ** 2) / (e_tail + 1e-20)
        onset = int(np.argmax(cum >= 0.02))
        on2 = int(np.argmax(env >= 0.1 * env.max()))
        rev["predelay_ms"] = _r((min(onset, on2) + d_end - pk) / SR * 1000, 1)
        for c in OCT:
            sos = signal.butter(4, [c / math.sqrt(2), min(c * math.sqrt(2), SR / 2 * 0.95)], "bandpass", fs=SR,
                                output="sos")
            rev["rt60_by_octave_s"][str(c)] = _rt60(signal.sosfiltfilt(sos, tail))
    return {"eq": {"hz": [round(float(c), 1) for c in centres], "db": eq}, "reverb": rev,
            "direct_peak_ms": _r((pk - pre) / SR * 1000, 2)}


def _above_floor(tail: np.ndarray) -> np.ndarray | None:
    """Cut the tail where its 10 ms envelope meets the estimate's own noise floor (Lundeby-style), and take that
    floor out of the energy, so an IR estimated from music does not read as an endless reverb."""
    w = int(0.01 * SR)
    n = len(tail) // w
    if n < 10:
        return None
    env = _db((tail[: n * w] ** 2).reshape(n, w).mean(1))
    floor = float(np.median(env[int(0.6 * n): int(0.85 * n)]))
    smooth = np.convolve(env, np.ones(3) / 3, mode="same")
    pk = int(np.argmax(smooth))
    below = np.flatnonzero(smooth[pk:] < floor + 5)
    end = (pk + int(below[0])) * w if len(below) else n * w
    if end < 5 * w:
        return None
    cut = tail[:end].copy()
    p_floor = 10 ** (floor / 10)
    e = cut ** 2 - p_floor
    return np.sign(cut) * np.sqrt(np.maximum(e, 0))


def _rt60(tail: np.ndarray) -> float | None:
    tail = _above_floor(tail)
    if tail is None:
        return None
    e = np.cumsum((tail ** 2)[::-1])[::-1]
    if e[0] <= 0:
        return None
    edc = 10 * np.log10(e / e[0] + 1e-30)
    i5, i25 = np.argmax(edc <= -5), np.argmax(edc <= -25)
    if i25 <= i5 or edc[-1] > -25:
        i25 = np.argmax(edc <= -15)                                  # short or noisy tail: T10
        if i25 <= i5:
            return None
    t = np.arange(i5, i25) / SR
    slope = np.polyfit(t, edc[i5:i25], 1)[0]
    return _r(-60.0 / slope, 2) if slope < 0 else None


# ------------------------------------------------------------------------------------------------ the chain
def _sat(x: np.ndarray, drive: float) -> np.ndarray:
    return x if drive <= 0 else np.tanh(drive * x) / drive


def _mono(x):
    return x.mean(1) if x.ndim == 2 else x


def render(x: np.ndarray, chain: dict) -> np.ndarray:
    """x (mono or stereo) through compressor -> saturation -> per-output-channel impulse responses."""
    g = compressor_gain(x, chain["compressor"]) if chain["compressor"]["present"] or \
        chain["compressor"]["makeup_db"] else np.ones(len(x))
    xc = x * (g[:, None] if x.ndim == 2 else g)
    xc = _sat(xc, chain["saturation"]["drive"])
    outs = []
    for c, (h, src) in enumerate(zip(chain["_irs"], chain["_src"])):
        s = xc[:, src] if (xc.ndim == 2 and src is not None) else _mono(xc)
        outs.append(_conv(s, h, chain["_pre"]))
    return np.stack(outs, 1) if len(outs) > 1 else outs[0]


def _fit_linear(xc: np.ndarray, y: np.ndarray, srcs) -> tuple[list, int, np.ndarray]:
    irs, pre, outs = [], 0, []
    for c, src in enumerate(srcs):
        s = xc[:, src] if (xc.ndim == 2 and src is not None) else _mono(xc)
        t = y[:, c] if y.ndim == 2 else y
        h, pre = fit_ir(s, t)
        irs.append(h)
        outs.append(_conv(s, h, pre))
    return irs, pre, (np.stack(outs, 1) if len(outs) > 1 else outs[0])


def _resid_db(y, m):
    return 10 * math.log10(float(np.sum((y - m) ** 2)) / (float(np.sum(y ** 2)) + 1e-20) + 1e-20)


def estimate(x: np.ndarray, y: np.ndarray) -> dict:
    """x dry, y processed, same rate, y on x's clock. Mono or stereo each."""
    n = min(len(x), len(y), int(FIT_S * SR))
    x, y = x[:n].astype(np.float64), y[:n].astype(np.float64)
    dual = x.ndim == 2 and y.ndim == 2 and _side_db(x) > -30          # a real stereo dry: channel to channel
    srcs = [0, 1] if dual else ([None, None] if y.ndim == 2 else [None])
    # 1) a linear chain alone, as the reference for "what compression did"
    irs, pre, lin = _fit_linear(x, y, srcs)
    linear_only = _resid_db(y, lin)
    irs0, pre0, lin0 = irs, pre, lin
    comp = _no_comp(0.0)
    for _ in range(2):
        g_now = compressor_gain(x, comp) if comp["present"] else np.full(len(x), 10 ** (comp["makeup_db"] / 20))
        meas = _frames_db(y) - _frames_db(lin) + 20 * np.log10(np.maximum(_frames(g_now), 1e-9))
        ly = _frames_db(y)
        valid = ly > np.percentile(ly, 95) - 35
        comp = fit_compressor(x, meas, valid)
        g = compressor_gain(x, comp) if comp["present"] else np.full(len(x), 10 ** (comp["makeup_db"] / 20))
        xc = x * (g[:, None] if x.ndim == 2 else g)
        irs, pre, lin = _fit_linear(xc, y, srcs)
        if not comp["present"]:
            break
    if comp["present"]:
        comp = _polish(x, y, comp, irs, pre, srcs)
        g = compressor_gain(x, comp)
        xc = x * (g[:, None] if x.ndim == 2 else g)
        irs, pre, lin = _fit_linear(xc, y, srcs)
        if _resid_db(y, lin) > linear_only - 1.0:                    # a compressor must explain at least 1 dB more
            comp, xc, irs, pre, lin = _no_comp(0.0), x, irs0, pre0, lin0
    # 2) saturation, kept only if it pays
    base = _resid_db(y, lin)
    drive, best = 0.0, base
    peak = float(np.abs(xc).max()) + 1e-12
    for d in DRIVES[1:]:
        dd = d / peak                                                # drive relative to the signal's own peak
        irs_d, pre_d, lin_d = _fit_linear(_sat(xc, dd), y, srcs)
        r = _resid_db(y, lin_d)
        if r < best - 1.0:
            drive, best, irs, pre, lin = dd, r, irs_d, pre_d, lin_d
    sat = {"present": drive > 0, "drive": float(f"{drive:.4g}"),
           "thd_percent_at_peak": _r(_thd(drive, peak), 1) if drive > 0 else 0.0}
    # 3) the chain's overall level belongs to the make-up gain, not the EQ: move the IRs' level at 200 Hz-2 kHz out
    lvl0 = _band_gain_db(irs, pre)
    irs = [h * 10 ** (-lvl0 / 20) for h in irs]
    comp["makeup_db"] = round(comp["makeup_db"] + lvl0, 2)
    # 4) read the IRs
    reads = [read_ir(h, pre) for h in irs]
    eq_db = np.nanmean([[np.nan if v is None else v for v in r["eq"]["db"]] for r in reads], 0)
    rev = reads[0]["reverb"]
    if len(reads) > 1 and reads[1]["reverb"]["present"] and not rev["present"]:
        rev = reads[1]["reverb"]
    width = None
    if y.ndim == 2:
        width = {"dry_side_db": _r(_side_db(x), 1) if x.ndim == 2 else None, "wet_side_db": _r(_side_db(y), 1)}
    chain = {"compressor": comp, "saturation": sat,
             "eq": {"hz": reads[0]["eq"]["hz"], "db": [_r(v, 1) for v in eq_db]}, "reverb": rev, "width": width,
             "latency_ms": reads[0]["direct_peak_ms"], "_irs": irs, "_pre": pre, "_src": srcs}
    model = render(x, chain)
    chain["fit_db"] = _r(_resid_db(y, model), 1)
    chain["fit_linear_only_db"] = _r(linear_only, 1)
    chain["_model"] = model
    return chain


def _band_gain_db(irs, pre) -> float:
    vals = []
    for h in irs:
        H = np.abs(np.fft.rfft(h))
        f = np.fft.rfftfreq(len(h), 1 / SR)
        band = (f >= 200) & (f <= 2000)
        vals.append(10 * np.log10(np.mean(H[band] ** 2) + 1e-20))
    return float(np.mean(vals))


def _frames(g):
    n = len(g) // FRAME
    return g[: n * FRAME].reshape(n, FRAME).mean(1)


def _thd(drive, peak):
    """THD (%) the tanh stage adds on a sine at the signal's peak level."""
    t = np.arange(4096) / 4096
    s = peak * np.sin(2 * np.pi * 8 * t)
    o = np.fft.rfft(_sat(s, drive))
    h1 = np.abs(o[8])
    hs = np.sqrt(sum(np.abs(o[8 * k]) ** 2 for k in range(2, 10)))
    return 100 * hs / (h1 + 1e-20)


def _side_db(x: np.ndarray) -> float:
    if x.ndim != 2:
        return -120.0
    s, m = (x[:, 0] - x[:, 1]) / 2, (x[:, 0] + x[:, 1]) / 2
    return 10 * math.log10(float(np.sum(s ** 2)) / (float(np.sum(m ** 2)) + 1e-20) + 1e-12)


# ------------------------------------------------------------------------------------------------ words
def words(c: dict) -> list[str]:
    out = []
    comp = c["compressor"]
    if comp["present"]:
        out.append(f"Compressor: threshold {comp['threshold_db']:g} dBFS, ratio {comp['ratio']:g}:1, knee "
                   f"{comp['knee_db']:g} dB, attack {comp['attack_ms']:g} ms, release {comp['release_ms']:g} ms, "
                   f"make-up {comp['makeup_db']:+.1f} dB (up to {comp['max_reduction_db']:g} dB of reduction).")
    else:
        out.append(f"No compression found; overall gain {comp['makeup_db']:+.1f} dB.")
    s = c["saturation"]
    out.append(f"Saturation: about {s['thd_percent_at_peak']:g}% distortion at the peaks." if s["present"]
               else "No saturation found.")
    hz, db = np.array(c["eq"]["hz"]), np.array([np.nan if v is None else v for v in c["eq"]["db"]], float)
    ok = np.isfinite(db) & (hz >= 40) & (hz <= 16000)
    if ok.any():
        ref = float(np.median(db[ok & (hz >= 200) & (hz <= 2000)])) if (ok & (hz >= 200) & (hz <= 2000)).any() \
            else float(np.median(db[ok]))
        rel = db - ref
        moves = [(float(hz[i]), float(rel[i])) for i in np.flatnonzero(ok) if abs(rel[i]) >= 2.0]
        if moves:
            up = max(moves, key=lambda m: m[1])
            down = min(moves, key=lambda m: m[1])
            parts = []
            if up[1] >= 2:
                parts.append(f"{up[1]:+.1f} dB around {_hz(up[0])}")
            if down[1] <= -2:
                parts.append(f"{down[1]:+.1f} dB around {_hz(down[0])}")
            out.append("EQ (against the 200 Hz-2 kHz level): " + ", ".join(parts) + ".")
        else:
            out.append("EQ: flat within 2 dB.")
    r = c["reverb"]
    if r["present"]:
        bits = [f"RT60 {r['rt60_s']:g} s" if r["rt60_s"] else "RT60 unclear",
                f"pre-delay {r['predelay_ms']:g} ms" if r["predelay_ms"] is not None else None,
                f"wet {r['wet_db']:+g} dB against the direct sound"]
        lo, hi = r["rt60_by_octave_s"].get("500"), r["rt60_by_octave_s"].get("4000")
        if lo and hi and abs(hi - lo) > 0.2 * lo:
            bits.append("darker tail (highs die first)" if hi < lo else "brighter tail (highs last longer)")
        out.append("Reverb: " + ", ".join(b for b in bits if b) + ".")
    else:
        out.append("No reverb found.")
    if c["width"] and c["width"]["wet_side_db"] is not None:
        w = c["width"]
        out.append(f"Stereo: side {w['wet_side_db']:g} dB against mid" +
                   (f" (dry {w['dry_side_db']:g} dB)." if w["dry_side_db"] is not None else " (dry was mono)."))
    f = c["fit_db"]
    verdict = "well explained" if f <= -20 else "mostly explained" if f <= -12 else "only partly explained"
    out.append(f"Fit: the model is {f:g} dB from the real processed take ({verdict}; a linear chain alone: "
               f"{c['fit_linear_only_db']:g} dB).")
    return out


def _hz(f):
    return f"{f / 1000:.1f} kHz" if f >= 1000 else f"{f:.0f} Hz"


# ------------------------------------------------------------------------------------------------ command
def write(dry: Path, wet: Path, out: Path, *, apply: Path | None = None):
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output folder: {out}")
    for p in (dry, wet, *([apply] if apply else [])):
        if not p.is_file():
            raise ValueError(f"Provide a local audio file: {p}")
    from . import proof
    x, y = decode(dry.resolve()), decode(wet.resolve())
    rate = file_rate(dry)                       # the chain is fitted at 44.1 kHz; files come back at the session's rate
    if np.allclose(x[:, 0], x[:, 1], atol=1e-6):
        x = x[:, 0]
    if np.allclose(y[:, 0], y[:, 1], atol=1e-6):
        y = y[:, 0]
    xs = np.stack([x, x], 1) if x.ndim == 1 else x
    ys = np.stack([y, y], 1) if y.ndim == 1 else y
    yal, lag, _ = proof.align(xs, ys)
    y = yal if y.ndim == 2 else yal[:, 0]
    chain = estimate(x, y)
    model = chain.pop("_model")
    irs = chain.pop("_irs")
    pre = chain.pop("_pre")
    srcs = chain.pop("_src")
    n = len(model)
    info = {"format": "audio-fxmatch/1", "rate_hz": rate, "dry_file": dry.name, "wet_file": wet.name,
            "alignment_samples": lag, "fitted_seconds": _r(n / SR, 2), **chain}
    applied = None
    if apply:
        z = decode(apply.resolve())
        if np.allclose(z[:, 0], z[:, 1], atol=1e-6):
            z = z[:, 0]
        if x.ndim == 2 and z.ndim == 1:
            z = np.stack([z, z], 1)
        if x.ndim == 1 and z.ndim == 2:
            z = z.mean(1)
        full = {**chain, "_irs": irs, "_pre": pre, "_src": srcs}
        applied = render(z.astype(np.float64), full)
        pk = float(np.abs(applied).max())
        info["applied"] = {"file": apply.name, "peak_dbfs": _r(20 * math.log10(pk + 1e-12), 1)}
        if pk > 1.0:
            applied = applied / pk * 10 ** (-1 / 20)
            info["applied"]["note"] = "the chain clipped this source; Applied.wav was turned down to a -1 dBFS peak"
    md = ["# FX match", "", f"Dry: {dry.name}  ", f"Processed: {wet.name}", "", *[f"- {w}" for w in words(chain)],
          "", ("Model.wav is the dry take through this chain; Residual.wav is processed minus model (listen to it: "
               "what the model missed). IR*.wav hold the EQ and reverb together, ready for any convolution plug-in.")]
    if applied is not None:
        md += ["", f"Applied.wav is {apply.name} through the same chain."]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        save_wav(stage / "Model.wav", resample(model, SR, rate), rate, like=dry)
        save_wav(stage / "Residual.wav", resample(y[: len(model)] - model, SR, rate), rate, like=dry)
        names = ["IR.wav"] if len(irs) == 1 else ["IR-L.wav", "IR-R.wav"]
        for nm, h in zip(names, irs):
            save_wav(stage / nm, resample(h[pre:] / (np.abs(h).max() + 1e-12) * 0.9, SR, rate), rate)
        if applied is not None:
            out_rate = file_rate(apply)
            save_wav(stage / "Applied.wav", resample(applied, SR, out_rate), out_rate, like=apply)
        write_json(stage / "fx.json", info)
        write_text(stage / "FX.md", "\n".join(md) + "\n")
        publish_folder(stage, out)
    return dict(folder=str(out), **info)
