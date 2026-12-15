"""The medium layer: what the recording was captured on and carried through, read off the audio.

Every recording carries the sound of its carrier: a 1925 acoustic 78 has a 200 Hz - 3 kHz programme
under shellac hiss and crackle; a 1937 radio report has a telephone-like band, mains hum and a
transcription disc's surface; a modern master reaches 16-20 kHz over a floor too low to measure.
`analyse()` measures that layer the way `instruments.py` measures a sound, and `read_medium()` turns
the numbers into a reading with its evidence. `rea_audio/remake/chain.py` rebuilds the layer on a
clean recording.

Rules (the same as the rest of rea-audio):
- Everything in the descriptor blocks is MEASURED, with its method and unit in `METHODS` and in
  docs/MEDIUM.md. A block that could not be measured says `measurable: false` and `why`.
- The reading (`reading`) is INFERRED: every candidate carries `~`, the evidence for and against,
  and a share, never a verdict. An era is a range, and it is the era of the carrier, not the upload.
- Levels are dBFS RMS re full scale 1.0 (a full-scale sine reads -3.0). Spectra are long-term
  averages of a Hann STFT (8192 points at 44.1 kHz = 5.4 Hz bins) summed into third-octave bands.
- No model, no GPU: numpy + scipy only, about 10-20 s for a 4-minute file on 4 threads.

What cannot be read from audio alone is said, not guessed: a lossy delivery codec erases bit-depth
traces; solo vibrato and tape flutter share the 4-8 Hz band; a programme that never pauses hides
its floor (the floor is then an upper bound and is flagged).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .util import SR, r

VERSION = 3          # 2: sprocket, colour, speed~, context~, origin / last generation, wide hum search
#                      3: clipping + true peak on the float decode, speed~ names both keys, stated date rules carriers out
FORMAT = "medium/1"

NFFT = 8192
HOP = 4096
# The 3rd percentile over time of a 3-frame moving average of |STFT|^2 of stationary Gaussian noise
# sits this far under the true mean (measured on white noise, tests/test_medium.py::test_floor_white_noise).
FLOOR_BIAS_DB = 6.6
FLOOR_PCT = 3
# A floor made of noise is smooth from one 5.4 Hz bin to the next; the quietest moments of a programme
# that never pauses still follow its notes. Median |floor - its 31-bin median| over 300-3000 Hz, dB:
# white noise 0.33; the six noisy carriers in the corpus 0.22-0.48; nine music-limited "floors" 0.81-1.74.
FLOOR_ROUGH_MAX_DB = 0.65

THIRD_FC = [round(1000.0 * 2 ** (i / 3), 1) for i in range(-19, 14)]     # 12.4 Hz .. 20.2 kHz

ROTATION = {0.5556: "33 1/3 rpm", 0.75: "45 rpm", 1.3: "78 rpm"}
KNOWN_TONES = [(15734.0, "525-line colour video line whistle (NTSC)"),
               (15750.0, "525-line black-and-white video line whistle"),
               (15625.0, "625-line video line whistle (PAL / SECAM)"),
               (19000.0, "FM stereo pilot (came off FM radio)"),
               (10000.0, "AM adjacent-carrier whistle (10 kHz channel spacing)"),
               (9000.0, "AM adjacent-carrier whistle (9 kHz channel spacing)"),
               (1000.0, "1 kHz line-up tone")]
PRIOR_RATES = [8000, 11025, 16000, 22050, 24000]     # 32 kHz and up are left out: 15-20 kHz cliffs are codec low-passes
TONE_EXACT = 0.0003           # a known tone is named only within 0.03% (crystal-derived rates are exact)
TONE_NEAR = 0.003             # within 0.3% it is "near" one, and says so
HUM_NARROW = 0.018            # hum within 1.8% of 50 / 60 Hz is accepted as before
HUM_WIDE = 0.06               # off-speed transfers move it up to 6%: accepted only when steady and persistent
HUM_STD_MAX_PCT = 0.2         # ... window-to-window frequency std under 0.2% (a bass note moves)
HUM_PERSIST_MIN = 0.7         # ... and 6 dB clear in 70% of 1 s windows (a bass note comes and goes)
HUM_LEVEL_SPREAD_MAX_DB = 20.0  # ... and its level steady-ish: P90 - P10 over 1 s windows. radio-hindenburg's real
#                                 hum under speech: 14.6 dB; a recurring bass note (A1 / A#1, test): 33.8 dB
SPROCKET_STD_MAX_PCT = 0.1    # a film transport's perforation line is crystal-steady to 0.1%
FILM_RATES = [(24.0, "24 fps (sound film at speed)"), (23.976, "23.976 fps (NTSC film-rate transfer: 0.1% slow)"),
              (25.0, "25 fps (PAL telecine: 24 fps film run 4.2% fast~)")]
# ANSI S3.5-1997 Table 3, standard speech spectrum level at normal vocal effort (dB per Hz), third-octave
# centres 160 Hz - 8 kHz: the reference long-term average speech spectrum (LTASS) a speech target's own
# long-term spectrum is compared with to estimate its carrier's colour.
LTASS_SPECTRUM_DB = {160: 32.41, 200: 34.48, 250: 34.75, 315: 33.98, 400: 34.59, 500: 34.27, 630: 32.06,
                     800: 28.30, 1000: 25.01, 1250: 23.00, 1600: 20.15, 2000: 17.32, 2500: 13.18, 3150: 11.55,
                     4000: 9.33, 5000: 5.31, 6300: 2.59, 8000: 1.13}
DEMUCS_STEMS = ("vocals", "drums", "bass", "other", "piano", "guitar")
STEEP_DB_PER_OCT = 15.0       # a disc / 78 edge: at least this steep (between the edges, or over the next octave)

METHODS = {
    "level": "programme_rms_dbfs = RMS of the frames within 20 dB of the mean frame power (pauses left out); "
             "peak_dbfs = largest sample. dBFS. lead_silence_s / tail_silence_s = digital silence (frames under "
             "-90 dBFS) before and after the programme.",
    "bandwidth": "programme spectrum = mean spectrum of the programme frames minus the noise-floor spectrum, in "
                 "third-octave bands; reference = mean of its five strongest bands; low/high edges = where it "
                 "falls 3 and 20 dB under the reference walking outward from the strongest band (Hz); slope = "
                 "17 dB / octaves between the two edges (dB/oct). `floor_limited` = the programme sank into "
                 "the noise before it had fallen 20 dB. top_octave_drop_db = programme level at the -20 dB edge "
                 "minus one octave higher (top_into_floor = it sank under the noise within that octave).",
    "floor": "per frequency bin, the 3rd percentile over time of a 3-frame (0.28 s) average of the STFT power, "
             "corrected by +6.6 dB (the bias of that percentile on stationary noise) = basis 'between partials' "
             "(reads up to 4 dB high when the gaps are short). When whole frames sit within 1.5 dB of that "
             "level for >= 1% of the time, the floor is instead the mean spectrum of those frames = basis "
             "'pauses' (+-1.5 dB). level_dbfs = its sum 20 Hz-20 kHz; tilt_db_per_oct = line fit of its density over log2(f) (white 0, pink -3); "
             "roughness_db = median |floor - its 31-bin median| over 300-3000 Hz: noise is smooth (<= 0.65), "
             "a programme that never pauses leaves its notes in the 'floor' (exposed = false, and the level is "
             "then only an upper bound); spread_db = median over bins of (P3 - P1).",
    "hum": "signal decimated to 2205 Hz, 3.7 s Hann spectra (0.27 Hz bins), median over time per bin; a mains "
           "harmonic counts when a peak stands >= 10 dB over the median of its +-3..12 Hz neighbourhood. Within "
           "1.8% of k*50 / k*60 a series is accepted as is; an off-speed transfer moves the hum further, so up to "
           "6% off a series is accepted only when its strongest line holds its frequency over 10 s windows (std < "
           "0.2%, `track`), stands 6 dB clear in 70% of 1 s windows and keeps its level within 20 dB "
           "(P90 - P10; a bass note comes and goes, mains does not); a series on a detected film frame rate's multiples is "
           "left to `sprocket`. Present = two harmonics, or the fundamental alone >= 20 dB. level_dbfs = summed "
           "line power; offset_pct = how far the series sits off nominal, with both readings~ of it.",
    "sprocket": "the same 0.27 Hz spectra: a base rate F in 22-26.5 Hz whose multiples 1-4 F stand >= 6 dB over their "
                "+-1.2..6 Hz neighbourhood (three of them, the strongest >= 15 dB, at least one odd multiple, which "
                "50 / 60 Hz hum lacks), and whose strongest line holds its frequency to 0.1% std over 10 s windows. "
                "35 mm sound film at 24 fps has 4 perforations a frame (96 Hz), 16 mm one (24 Hz). frame_rate_hz is "
                "read from the tracked line: 24.000 = at speed, 23.976 = NTSC film-rate transfer, 25 = PAL telecine.",
    "rumble": "10th percentile over time of the same 0.27 Hz spectra, summed 8-40 Hz with mains lines removed "
              "(dBFS); rise_db = its density over the floor density at 200-1000 Hz.",
    "tones": "steady narrow lines above 4 kHz: a bin of the time-median 5.4 Hz spectrum standing >= 15 dB over "
             "its neighbourhood, at most 3 bins wide; frequency interpolated on the dB peak. A known rate is "
             "named (`label~`) only within 0.03% (line rates are crystal-derived); within 0.3% it is `near~` one.",
    "clicks": "mono, high-passed at 1.5 kHz; a click is a sample whose magnitude is >= 10x the mean magnitude of "
              "BOTH the 4 ms before and the 4 ms after it (0.7 ms guard), no wider than 1 ms and no more than 40 dB "
              "under the programme level; in a clipped or "
              "limited master the corners of clipped waves are left out. rate_per_s over the non-silent time is "
              "a LOWER bound (a click quieter than the programme around it is not counted); sizes are the "
              "click peaks in dBFS and in dB over the local level. detectable_share = share of the time a click "
              "of the median size would have been counted; rate_est_per_s~ = rate / that share (inferred: "
              "assumes clicks fall evenly in time). bandwidth_hz = highest frequency where the mean spectrum of "
              "2.9 ms around the clicks stands 6 dB over that of the 2.9 ms 9 ms before them; quiet_vs_loud_rate "
              "= click rate in the quietest 30% of the active frames over the rate in the rest (surface crackle "
              "falls anywhere; a performer's transients come with the playing).",
    "rotation": "(a) spectrum of the noise envelope (20 ms medians, in dB, of the band that holds noise and no "
                "programme), 41 s segments; (b) autocorrelation of the click train (needs 40 clicks). A rate "
                "counts when its line stands >= 12 dB over the 0.3-5 Hz median or its click-lag z-score is "
                ">= 8. 78 rpm = 1.30 Hz, 45 = 0.75 Hz, 33 1/3 = 0.556 Hz. Not tried inside the programme "
                "band; the swing must be >= 0.5 dB deep and the band's level must not follow the programme's "
                "(correlation < 0.5): a tempo would read as a turning disc.",
    "wow_flutter": "sustained partials (150-2500 Hz, held >= 0.5 s within +-2 bins) are followed with a phase "
                   "vocoder (11.6 ms hop at 11025 Hz); the frame-to-frame pitch step common to all of them "
                   "(median, cents) is summed into a drift curve. wow = 0.5-4 Hz, flutter = 4-12 Hz (faster "
                   "flutter is averaged away by the 93 ms analysis window). "
                   "rms_pct = all pitch movement in the band (includes the performer); line_depth_pct = the "
                   "zero-to-peak depth of the strongest single rate, which is what a turning or running "
                   "mechanism adds; it counts when it stands 15 dB over its neighbourhood, is >= 0.1% deep, and the "
                   "loudness does not pulse at the same rate (a line >= 6 dB clear and >= 0.5 dB deep in the "
                   "level: a player's rhythm bends pitch too). Also read "
                   "from a hum line or steady tone when one is strong enough.",
    "dynamics": "lufs_i / lra_lu after ITU-R BS.1770 K-weighting and EBU gating (computed here, not by ffmpeg); "
                "true_peak_dbtp = peak of a 4x oversampled copy (of this decode); plr_db = true peak - lufs_i; "
                "crest_db = peak - RMS; crest_short_db = median over 0.4 s blocks of block peak - block RMS; "
                "noise_mod_db = P90 - P10 over time of the level of the noise-only band; noise_vs_programme "
                "= its correlation with the programme level (negative = gain rides up in pauses).",
    "clipping": "clipped_samples = samples at >= 0.999 of full scale; flat_runs = runs of >= 3 equal samples at "
                "the file's extreme value; near_peak_share = share of samples within 1 dB of the peak.",
    "stereo": "corr = L/R correlation; side_mid_db = side over mid power; coherence = magnitude-squared "
              "coherence (4096-point Welch) weighted by side power: >= 0.8 with corr < 0.97 means R is close "
              "to a filtered copy of L (widened mono, or one source on a stereo pair); lag_ms = cross-"
              "correlation peak. mono = side <= -35 dB under mid.",
    "digital": "bits_used = 16 minus the zero low bits shared by every sample; levels_used = distinct sample "
               "values in 30 s (under 5% of the span used -> bits_effective~); ceiling_hz = probe.lowpass_cutoff(); a cliff within 8% under a standard "
               "Nyquist suggests an earlier stage at that sample rate.",
    "codec": "codec / bitrate from the stored probe of the SOURCE file; hole_share = share of time-frequency "
             "cells in the top two octaves of the programme more than 25 dB under their frame's band median (stationary "
             "noise: ~0.3%).",
    "denoise": "gate_drop_db = floor between the partials minus floor in the pauses (steady noise: 0-5 dB; "
               ">= 10 dB = the floor is pushed down when the programme stops); gate_depth_db = floor spread (P3 - P1); swirl_excess_db = how much more the noise-only band's "
               "cells move over time than stationary noise does; missing_floor = a narrow programme band "
               "with no measurable hiss around it.",
    "colour": "the carrier's colour inside its band. Songs: per Demucs stem holding >= 3% of the stem energy, the "
              "sixth-octave long-term spectrum of its loud frames, its own straight-line tilt removed; the median over "
              "stems (>= 2 per band), mean removed, 3-point smoothed. Speech: the speech track's third-octave long-term "
              "spectrum minus the ANSI S3.5-1997 standard speech spectrum (normal effort), mean removed. Only inside "
              "the programme's -20 dB edges (1/4 octave in).",
    "speed~": "inferred: every speed reference the copy carries, each with its assumption - the music's tuning offset "
              "from A440 (songs only; +-50 cents read both ways round), off-frequency mains hum, the film frame rate, "
              "the disc rotation - and whether they agree within 0.6%.",
    "context~": "inferred, zero weight: years in the title, in the description next to 'recorded / filmed / "
                "performed / broadcast / live / speech', or (speech) in the transcript; uploader; upload year.",
    "room": "500-2500 Hz energy envelope (10 ms) of the speech/vocal stem (or the master); straight decays "
            "(r2 >= 0.9, >= 12 dB, clear of the floor) fitted over 150/300/600 ms; rt60_s = 60 / slope at the "
            "steepest quartile: an upper bound on the room, since a note's own decay is slower.",
}


# ------------------------------------------------------------------------------------- helpers

def _db(p) -> float:
    return float(10 * math.log10(max(float(p), 1e-20)))


def _dbv(p: np.ndarray) -> np.ndarray:
    return 10 * np.log10(np.maximum(p, 1e-20))


def _load(path: Path | str, sr: int) -> tuple[np.ndarray, int]:
    """(n, 2) float32 at `sr`, plus the channel count the file had."""
    p = Path(path)
    if p.suffix.lower() in (".wav", ".flac", ".aiff", ".aif"):
        import soundfile as sf
        y, fs = sf.read(str(p), dtype="float32", always_2d=True)
        ch = y.shape[1]
        y = y[:, :2] if ch >= 2 else np.repeat(y, 2, axis=1)
        if fs != sr:
            from scipy.signal import resample_poly
            g = math.gcd(int(fs), int(sr))
            y = resample_poly(y, sr // g, fs // g, axis=0).astype(np.float32)
        return np.ascontiguousarray(y), ch
    from .util import decode
    return decode(p, sr), 2


def _stft_power(x: np.ndarray, nfft: int, hop: int) -> np.ndarray:
    """(frames, bins) power; the sum over bins of a frame is that frame's mean square."""
    from scipy.signal import get_window
    if len(x) < nfft:
        x = np.pad(x, (0, nfft - len(x)))
    w = get_window("hann", nfft).astype(np.float32)
    v = np.lib.stride_tricks.sliding_window_view(x, nfft)[::hop]
    scale = 2.0 / (nfft * float((w ** 2).sum()))
    out = np.empty((len(v), nfft // 2 + 1), np.float32)
    for i in range(0, len(v), 128):
        X = np.fft.rfft(v[i:i + 128] * w, axis=1)
        out[i:i + 128] = (X.real ** 2 + X.imag ** 2) * scale
    return out


def third_octave(freqs: np.ndarray, spec: np.ndarray, fmin: float = 35.0) -> tuple[np.ndarray, np.ndarray]:
    """Sum a power spectrum into third-octave bands. Returns (centres, band power); bands with no
    bin, or below fmin, are left out."""
    fc, out = [], []
    cs = np.concatenate([[0.0], np.cumsum(spec, dtype=np.float64)])
    for c in THIRD_FC:
        lo, hi = c * 2 ** (-1 / 6), c * 2 ** (1 / 6)
        if c < fmin or lo >= freqs[-1]:
            continue
        a, b = np.searchsorted(freqs, [lo, hi])
        if b <= a:
            continue
        fc.append(c)
        out.append(cs[b] - cs[a])
    return np.array(fc), np.array(out)


def _edge(fc: np.ndarray, t_db: np.ndarray, ref: float, drop: float, up: bool) -> float | None:
    """Walk outward from the strongest band; the edge is where the level goes under ref - drop and
    stays there for three bands. None = it never does (the spectrum reaches the end of the range)."""
    thr = ref - drop
    n = len(fc)
    i = int(np.argmax(t_db))
    step = 1 if up else -1
    j = i
    while 0 <= j + step < n:
        nxt = j + step
        look = t_db[nxt: nxt + 3] if up else t_db[max(0, nxt - 2): nxt + 1]
        if np.all(look < thr):
            a, b = t_db[j], t_db[nxt]
            frac = 0.0 if a == b else float(np.clip((a - thr) / (a - b), 0, 1))
            return float(fc[j] * (fc[nxt] / fc[j]) ** frac)
        j = nxt
    return None


def _kweight_sos(sr: int) -> np.ndarray:
    f0, g, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / sr)
    vh = 10 ** (g / 20)
    vb = vh ** 0.4996667741545416
    a0 = 1 + k / q + k * k
    s1 = [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0,
          1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    f0, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f0 / sr)
    a0 = 1 + k / q + k * k
    s2 = [1.0, -2.0, 1.0, 1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    return np.array([s1, s2])


def _line_spectrum(runs: list[np.ndarray], fs: float, nfft: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """Length-weighted mean of the squared amplitude spectra of several stretches of one curve. A
    sinusoid of zero-to-peak amplitude A present in all of them gives a peak of A^2."""
    acc = np.zeros(nfft // 2 + 1)
    wsum = 0.0
    for s in runs:
        n = len(s)
        if n < 8:
            continue
        t = np.arange(n)
        s = s - np.polyval(np.polyfit(t, s, 1), t)
        w = np.hanning(n)
        X = np.fft.rfft(s[:nfft] * w[:nfft], nfft)
        acc += n * (2 * np.abs(X) / w[:nfft].sum()) ** 2
        wsum += n
    return np.fft.rfftfreq(nfft, 1 / fs), acc / max(wsum, 1e-9)


def _band_line(f: np.ndarray, a2: np.ndarray, lo: float, hi: float) -> dict | None:
    """The strongest single rate in a band of a drift spectrum, judged against its own neighbourhood
    (0.35-1.2 Hz or 12-60% away on either side): pitch that wanders gives a smooth spectrum, a
    mechanism gives a line."""
    m = (f >= lo) & (f <= hi)
    if not m.any() or not np.any(a2[m] > 0):
        return None
    idx = np.where(m)[0]
    # a drift curve is a sum of steps, so its spectrum falls as 1/f^2 whatever made it: judge peaks on
    # the spectrum of the steps (x f^2), or the lowest rate in the band always looks like a line
    a2 = a2 * np.maximum(f, 1e-6) ** 2
    seg = a2[idx]
    pk = idx[1:-1][(seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:])]
    if not len(pk):
        return None
    pk = pk[np.argsort(a2[pk])[-12:]]
    best = None
    for i in pk:
        fi = f[i]
        g, w = max(0.35, 0.12 * fi), max(1.2, 0.6 * fi)
        nb = ((f >= fi - w) & (f <= fi - g) & (f >= 0.25)) | ((f >= fi + g) & (f <= fi + w))
        if nb.sum() < 8:
            continue
        bg = float(np.median(a2[nb]))
        prom = _db(a2[i] / max(bg, 1e-20))
        if best is None or prom > best["prominence_db"]:
            best = {"hz": float(fi), "amp": float(math.sqrt(max(a2[i] - bg, 0.0)) / fi), "prominence_db": prom}
    return best


def _pct(cents: float) -> float:
    return (2 ** (cents / 1200) - 1) * 100


# ------------------------------------------------------------------------------- measurements

def _levels(P: np.ndarray, x: np.ndarray) -> dict:
    lev = _dbv(P.sum(axis=1))
    active = lev > -80
    if active.sum() >= 4:
        idx = np.where(active)[0]
        active[:] = False
        active[idx[0]: idx[-1] + 1] = True                  # the body: leading/trailing silence left out
    body = lev[active] if active.any() else lev
    mean_db = _db(np.mean(10 ** (body / 10)))
    prog = active & (lev >= mean_db - 20)
    if prog.sum() < 4:
        prog = active.copy()
    dig = lev <= -90
    lead = int(np.argmin(dig)) if not dig.all() else len(lev)
    tail = int(np.argmin(dig[::-1])) if not dig.all() else 0
    return {"lev": lev, "active": active, "prog": prog, "lead_silence_s": lead * HOP / SR, "tail_silence_s": tail * HOP / SR,
            "programme_rms_dbfs": _db(np.mean(10 ** (lev[prog] / 10))) if prog.any() else -120.0,
            "peak_dbfs": _db(float(np.max(np.abs(x))) ** 2) if len(x) else -120.0}


def _floor(P: np.ndarray, lv: dict) -> dict:
    from scipy.ndimage import uniform_filter1d
    sm = uniform_filter1d(P, size=3, axis=0, mode="nearest")
    lev = lv["lev"]
    use = lv["active"] & (lev > -95)                        # digital black is not a floor
    if use.sum() < 20:
        use = np.ones(len(P), bool)
    sm = sm[use]
    k1 = max(0, int(0.01 * len(sm)))
    k10 = max(0, int(FLOOR_PCT / 100 * len(sm)))
    part = np.partition(sm, [k1, k10], axis=0)
    p1, p10 = part[k1], part[k10]
    from scipy.ndimage import median_filter
    d = _dbv(p10)
    freqs = np.fft.rfftfreq(2 * (P.shape[1] - 1), 1 / SR)
    band = (freqs >= 300) & (freqs <= 3000)
    rough = float(np.median(np.abs(d - median_filter(d, 31, mode="nearest"))[band]))
    level = _db(p10.sum()) + FLOOR_BIAS_DB
    spec = p10 * 10 ** (FLOOR_BIAS_DB / 10)
    basis, n_pause, level_partials = "between partials", 0, level
    # If the programme really pauses, whole frames sit at the floor: their mean spectrum is the floor
    # with no percentile bias (the percentile reads up to ~4 dB high when pauses are short and rare).
    lev_u, thr = lev[use], level + 1.5
    for _ in range(3):
        sel = lev_u <= thr
        if sel.sum() < max(8, int(0.01 * len(lev_u))):
            sel = None
            break
        thr = _db(np.mean(10 ** (lev_u[sel] / 10))) + 1.5
    if sel is not None and rough <= FLOOR_ROUGH_MAX_DB:
        spec = P[use][sel].mean(axis=0)
        level = _db(spec.sum())
        basis, n_pause = "pauses", int(sel.sum())
    return {"spec": spec, "p1": p1 * 10 ** (FLOOR_BIAS_DB / 10), "p3": p10, "basis": basis,
            "between_partials_dbfs": level_partials, "level": level, "pause_frames": n_pause,
            "roughness_db": rough, "exposed": bool(rough <= FLOOR_ROUGH_MAX_DB and level > -100),
            "silent_share": float(np.mean(lev[lv["active"]] <= -95)) if lv["active"].any() else 0.0}


def _plateau_edge(fc: np.ndarray, t_db: np.ndarray, ref: float, drop: float, up: bool) -> float | None:
    """Outermost band still within `drop` dB of the reference, interpolated to the crossing."""
    ok = np.where(t_db >= ref - drop)[0]
    if not len(ok):
        return None
    i = int(ok[-1] if up else ok[0])
    j = i + (1 if up else -1)
    if j < 0 or j >= len(fc):
        return None
    a, b = t_db[i], t_db[j]
    frac = 0.0 if a == b else float(np.clip((a - (ref - drop)) / (a - b), 0, 1))
    return float(fc[i] * (fc[j] / fc[i]) ** frac)


def spectrum_edges(fc: np.ndarray, tdb: np.ndarray) -> dict:
    """The four edges of a third-octave programme spectrum (dB). Shared with remake/chain.py, which
    solves its filters against the same definition."""
    ref0 = float(np.mean(np.sort(tdb)[-5:]))
    lo0 = _edge(fc, tdb, ref0, 20, False) or fc[0]
    hi0 = _edge(fc, tdb, ref0, 20, True) or fc[-1]
    span = (fc >= lo0) & (fc <= hi0)
    ref = float(np.percentile(tdb[span], 75)) if span.sum() >= 3 else ref0
    e = {"low_20db_hz": _edge(fc, tdb, ref, 20, False), "high_20db_hz": _edge(fc, tdb, ref, 20, True)}
    lo, hi = e["low_20db_hz"] or fc[0], e["high_20db_hz"] or fc[-1]
    inner = (fc >= lo) & (fc <= hi)
    e["low_3db_hz"] = _plateau_edge(fc[inner], tdb[inner], ref, 3, False) if inner.sum() >= 2 else None
    e["high_3db_hz"] = _plateau_edge(fc[inner], tdb[inner], ref, 3, True) if inner.sum() >= 2 else None
    if e["low_3db_hz"] is None and e["low_20db_hz"]:
        e["low_3db_hz"] = float(fc[inner][0]) if inner.any() else None
    if e["high_3db_hz"] is None and e["high_20db_hz"]:
        e["high_3db_hz"] = float(fc[inner][-1]) if inner.any() else None
    e["reference_db"] = ref
    return e


def _bandwidth(freqs: np.ndarray, s_loud: np.ndarray, s_floor: np.ndarray | None) -> dict:
    fc, tl = third_octave(freqs, s_loud)
    if s_floor is not None:
        _, tf = third_octave(freqs, s_floor)
        tp = np.where(tl > 1.5 * tf, tl - tf, 1e-20)
    else:
        tf = np.full_like(tl, 1e-20)
        tp = tl
    tdb = _dbv(tp)
    e = spectrum_edges(fc, tdb)
    ref = e.pop("reference_db")

    def slope(a, b):
        if not a or not b or a == b:
            return None
        return r(17.0 / abs(math.log2(b / a)), 1)

    # did the programme reach -20 dB, or sink into the noise first?
    snr_at = {}
    for k in ("low_20db_hz", "high_20db_hz"):
        if e[k]:
            i = int(np.argmin(np.abs(np.log(fc / e[k]))))
            snr_at[k] = ref - _db(tf[i])
    out = {k: (r(v, 0) if v else None) for k, v in e.items()}
    out.update({
        "low_slope_db_per_oct": slope(e["low_20db_hz"], e["low_3db_hz"]),
        "high_slope_db_per_oct": slope(e["high_3db_hz"], e["high_20db_hz"]),
        "reference_db": r(ref, 1),
        "floor_limited": {k.split("_")[0]: bool(v < 23) for k, v in snr_at.items()},
        "floor_subtracted": s_floor is not None,
        "reaches_top": e["high_20db_hz"] is None,
        "reaches_bottom": e["low_20db_hz"] is None,
        "octaves_20db": r(math.log2((e["high_20db_hz"] or fc[-1]) / (e["low_20db_hz"] or fc[0])), 2),
        "third_octave_db": [[float(c), r(v, 1)] for c, v in zip(fc, tdb) if v > -150],
    })
    # how far the programme falls over the octave above its -20 dB edge: a cutter, a line or a horn keeps
    # falling (steep); a voice or an instrument that is just quiet up there levels off (gentle)
    out["top_octave_drop_db"], out["top_into_floor"] = None, False
    if e["high_20db_hz"]:
        h = e["high_20db_hz"]
        a = (fc >= h / 1.12) & (fc <= h * 1.12)
        b = (fc >= h * 2 / 1.12) & (fc <= h * 2 * 1.12)
        if a.any() and b.any() and h * 2 <= fc[-1]:
            la, lb = float(np.max(tdb[a])), float(np.max(tdb[b]))
            if lb <= -149:
                out["top_into_floor"] = True                 # the programme sank under the noise within the octave
            else:
                out["top_octave_drop_db"] = r(la - lb, 1)
    # tilt across the programme passband (third-octave levels, so pink noise reads 0 dB/oct)
    lo, hi = e["low_20db_hz"] or fc[0], e["high_20db_hz"] or fc[-1]
    m = (fc >= lo * 1.26) & (fc <= hi / 1.26) & (tdb > -150)
    out["passband_tilt_db_per_oct"] = r(np.polyfit(np.log2(fc[m]), tdb[m], 1)[0], 2) if m.sum() >= 4 else None
    return out


def _floor_block(freqs: np.ndarray, fl: dict, lv: dict, low_bands: list) -> dict:
    spec = fl["spec"]
    band = (freqs >= 20) & (freqs <= 20000)
    level = _db(spec[band].sum())
    fc, tf = third_octave(freqs, spec)
    bw = fc * (2 ** (1 / 6) - 2 ** (-1 / 6))
    dens = _dbv(tf / bw)
    core = (fc >= 500) & (fc <= 4000)
    ref = float(np.median(dens[core]))
    hi = _edge(fc[fc >= 500], dens[fc >= 500] - 0.0, ref, 20, True)
    top = hi or float(fc[-1])
    m = (fc >= 200) & (fc <= min(top, 10000) / 1.2)
    tilt = float(np.polyfit(np.log2(fc[m]), dens[m], 1)[0]) if m.sum() >= 4 else None
    use = (freqs >= 200) & (freqs <= min(top, 10000))
    spread = float(np.median(FLOOR_BIAS_DB + _dbv(fl["p3"][use]) - _dbv(fl["p1"][use]))) if use.any() else None
    measurable = level > -100
    exposed = bool(fl["exposed"])
    # under 35 Hz the bands come from the slow 0.27 Hz spectra, which a programme that never rests for
    # 3.7 s still fills: never let them stand above the density of the lowest band measured here
    cap = _db(tf[0]) - 10 * math.log10(fc[0])
    table = [[float(c), r(min(v, cap + 10 * math.log10(c)), 1)] for c, v in low_bands] + \
        [[float(c), r(_db(v), 1)] for c, v in zip(fc, tf)]
    out = {"measurable": bool(measurable), "level_dbfs": r(level, 1),
           "snr_db": r(lv["programme_rms_dbfs"] - level, 1),
           "tilt_db_per_oct": r(tilt, 2) if tilt is not None else None,
           "noise_ceiling_hz": r(hi, 0) if hi else None,
           "spread_db": r(spread, 1) if spread is not None else None,
           "roughness_db": r(fl["roughness_db"], 2), "exposed": exposed,
           "basis": fl["basis"], "pause_s": r(fl["pause_frames"] * HOP / SR, 1),
           "between_partials_dbfs": r(fl["between_partials_dbfs"], 1),
           "silent_share": r(fl["silent_share"], 3),
           "third_octave_dbfs": table}
    if not measurable:
        out["why"] = "floor under -100 dBFS: below what a 16-bit file can hold, so nothing to shape"
    elif not exposed:
        out["upper_bound"] = True
        out["note"] = ("the programme never gets out of the way: what is left in its quietest moments still has "
                       "its notes in it, so the level is an upper bound on the noise, not the noise")
    return out


def _lowrate(m: np.ndarray, sr: int) -> dict:
    """0.27 Hz spectra at 2205 Hz: mains hum, rumble, the sub-40 Hz floor bands."""
    from scipy.signal import resample_poly
    q = sr // 2205
    fs = sr / q
    d = resample_poly(m, 1, q).astype(np.float32)
    P = _stft_power(d, 8192, 4096)
    lev = P.sum(axis=1)
    keep = lev > 1e-10
    if keep.sum() >= 4:
        P = P[keep]
    return {"fs": fs, "sig": d, "f": np.fft.rfftfreq(8192, 1 / fs), "med": np.median(P, axis=0),
            "p10": np.percentile(P, 10, axis=0) * 10 ** (1.0 / 10)}


def _prominence(f: np.ndarray, spec: np.ndarray, i: int, near: float = 3.0, far: float = 12.0) -> float:
    nb = np.r_[spec[np.searchsorted(f, f[i] - far): np.searchsorted(f, f[i] - near)],
               spec[np.searchsorted(f, f[i] + near): np.searchsorted(f, f[i] + far)]]
    return _db(spec[i] / max(float(np.median(nb)) if len(nb) else 1e-20, 1e-20))


def _track_line(lr: dict, hz: float, seg_s: float = 10.0) -> dict:
    """Follow one low line over time: 10 s Hann windows (5 s hop), zero-padded to 0.008 Hz bins, the peak
    within +-max(0.5 Hz, 1%) of `hz`. std_pct = window-to-window std of the peak frequency where it
    stands >= 6 dB over its 1.5-6 Hz neighbourhood; persistence = share of 1 s windows in which a line
    within 0.6 Hz still stands >= 6 dB clear (a held note comes and goes, even when it recurs; mains stays)."""
    sig, fs = lr["sig"], lr["fs"]
    n = min(len(sig), int(seg_s * fs))
    N = 1 << 18
    fr = np.fft.rfftfreq(N, 1 / fs)
    half = max(0.5, 0.01 * hz)
    sel = np.where((fr >= hz - half) & (fr <= hz + half))[0]
    nb = ((fr >= hz - 6) & (fr <= hz - 1.5)) | ((fr >= hz + 1.5) & (fr <= hz + 6))
    w = np.hanning(n)
    freqs, proms = [], []
    for s0 in range(0, max(1, len(sig) - n + 1), max(1, n // 2)):
        Y = np.abs(np.fft.rfft(sig[s0:s0 + n] * w, N)) ** 2
        k = sel[int(np.argmax(Y[sel]))]
        freqs.append(float(fr[k]))
        proms.append(_db(Y[k] / max(float(np.median(Y[nb])), 1e-30)))
    freqs, proms = np.array(freqs), np.array(proms)
    ok = proms >= 6
    out = {"windows": int(len(freqs)), "clear_share": r(float(ok.mean()) if len(ok) else 0.0, 2)}
    if ok.sum() >= 2:
        med = float(np.median(freqs[ok]))
        out.update({"hz": r(med, 3), "std_pct": r(float(np.std(freqs[ok])) / med * 100, 3),
                    "range_hz": [r(float(freqs[ok].min()), 3), r(float(freqs[ok].max()), 3)]})
    elif ok.sum() == 1:
        out.update({"hz": r(float(freqs[ok][0]), 3), "std_pct": None})
    h0 = out.get("hz") or hz
    n1, N1 = int(fs), 8192
    if len(sig) >= 4 * n1:
        fr1 = np.fft.rfftfreq(N1, 1 / fs)
        s1 = (fr1 >= h0 - 0.6) & (fr1 <= h0 + 0.6)
        nb1 = ((fr1 >= h0 - 6) & (fr1 <= h0 - 1.5)) | ((fr1 >= h0 + 1.5) & (fr1 <= h0 + 6))
        v = np.lib.stride_tricks.sliding_window_view(sig, n1)[::n1] * np.hanning(n1)
        Y = np.abs(np.fft.rfft(v, N1, axis=1)) ** 2
        lvl = _dbv(Y[:, s1].max(axis=1))
        clear = lvl - _dbv(np.median(Y[:, nb1], axis=1)) >= 6
        out["persistence"] = r(float(np.mean(clear)), 2)
        out["level_spread_db"] = r(float(np.percentile(lvl, 90) - np.percentile(lvl, 10)), 1)
    return out


def _series_lines(f: np.ndarray, med: np.ndarray, f0: float, scale: float, kmax: int = 8) -> list:
    """The harmonics k * f0 * scale that stand >= 10 dB clear and are at most 5 bins wide."""
    lines = []
    for k in range(1, kmax + 1):
        fk = f0 * k * scale
        win = 0.4 + 0.002 * fk
        a, b = np.searchsorted(f, [fk - win, fk + win])
        if b <= a or b >= len(f):
            continue
        i = a + int(np.argmax(med[a:b]))
        nb = np.r_[med[np.searchsorted(f, fk - 12): np.searchsorted(f, fk - 3)],
                   med[np.searchsorted(f, fk + 3): np.searchsorted(f, fk + 12)]]
        base = float(np.median(nb))
        prom = _db(med[i] / max(base, 1e-20))
        half = med[i] / 4
        width = 1
        j = i - 1
        while j > 0 and med[j] > half:
            width += 1
            j -= 1
        j = i + 1
        while j < len(med) - 1 and med[j] > half:
            width += 1
            j += 1
        power = float(med[max(0, i - 2): i + 3].sum() - 5 * base)
        if prom >= 10 and width <= 5 and power > 0:
            lines.append({"k": k, "hz": r(f[i], 2), "dbfs": r(_db(power), 1), "prominence_db": r(prom, 1)})
    return lines


def _hum(lr: dict, film_hz: float | None = None) -> dict:
    """Mains hum. Within +-1.8% of 50 / 60 Hz a series is accepted as before. A disc or tape played off-speed
    moves the hum further, up to +-6%, where bass notes also live: such a series is accepted only when its
    strongest line is steady over time (std < 0.2%) and still there in the quietest frames. `film_hz`: the
    frame rate of a detected film sprocket series; an off-nominal "hum" sitting on its multiples is that."""
    f, med = lr["f"], lr["med"]
    df = f[1] - f[0]
    cands = []
    for f0 in (50.0, 60.0):
        for k in (1, 2, 3):
            a, b = np.searchsorted(f, [f0 * k * (1 - HUM_WIDE), f0 * k * (1 + HUM_WIDE)])
            seg = med[a:b]
            pk = a + 1 + np.where((seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:]))[0]
            for i in pk:
                sc = float(f[i]) / (f0 * k)
                narrow = abs(sc - 1) <= HUM_NARROW
                pr = _prominence(f, med, int(i))
                if pr >= 10 or narrow:
                    cands.append((pr, f0, sc, narrow))
    best, scores = None, {50: 0.0, 60: 0.0}
    for f0 in (50.0, 60.0):
        # nominal window: the strongest of the first three harmonics within +-1.8%, as it always was
        nar = [c for c in cands if c[1] == f0 and c[3]]
        trial = [max(nar)] if nar else []
        trial += sorted([c for c in cands if c[1] == f0 and not c[3] and c[0] >= 10], reverse=True)[:3]
        for pr, _, sc, narrow in trial:
            if film_hz and not narrow:
                m = f0 * sc / film_hz
                if abs(m - round(m)) <= 0.003 * max(1, round(m)):
                    continue                                 # the film's perforation series, read in sprocket
            lines = _series_lines(f, med, f0, sc)
            score = sum(x["prominence_db"] for x in lines)
            fund = next((x for x in lines if x["k"] == 1), None)
            present = len(lines) >= 2 or bool(fund and fund["prominence_db"] >= 20)
            trk = None
            if present and not narrow:
                top = max(lines, key=lambda q: q["prominence_db"])
                trk = _track_line(lr, float(top["hz"]))
                steady = (trk.get("std_pct") is not None and trk["std_pct"] < HUM_STD_MAX_PCT
                          and (trk.get("level_spread_db") or 0) <= HUM_LEVEL_SPREAD_MAX_DB)
                if not (steady and trk.get("persistence", 0) >= HUM_PERSIST_MIN):
                    continue
            cand = {"mains_hz": int(f0), "lines": lines, "score": score, "scale": sc, "present": present, "track": trk}
            scores[int(f0)] = max(scores[int(f0)], score)
            if best is None or (present, score) > (best["present"], best["score"]):
                best = cand
    out = {"present": False, "resolution_hz": r(df, 2), "searched_pct": r(HUM_WIDE * 100, 1)}
    if best is None or not best["present"]:
        out["why"] = ("fewer than two mains harmonics stand 10 dB clear near 50 or 60 Hz (an off-nominal series "
                      "must also hold its frequency and level and stay clear in 70% of 1 s windows)")
        return out
    lines = best["lines"]
    out.update({"present": True, "mains_hz": best["mains_hz"], "harmonics": len(lines),
                "level_dbfs": r(_db(sum(10 ** (x["dbfs"] / 10) for x in lines)), 1),
                "lines": lines, "other_mains_score": r(scores[60 if best["mains_hz"] == 50 else 50], 1),
                "score": r(best["score"], 1),
                "fundamental_hz": r(best["mains_hz"] * best["scale"], 2),
                "offset_pct": r((best["scale"] - 1) * 100, 2)})
    if best["track"]:
        out["track"] = best["track"]
    if abs(best["scale"] - 1) >= 0.004:
        out["speed_error_pct~"] = out["offset_pct"]
        sp = out["offset_pct"]
        out["readings~"] = [
            f"the hum came from {best['mains_hz']} Hz mains during the recording: this copy runs {abs(sp):.1f}% "
            f"{'fast' if sp > 0 else 'slow'} (every pitch {abs(1200 * math.log2(1 + sp / 100)):.0f} cents "
            f"{'sharp' if sp > 0 else 'flat'})",
            f"the recorder ran from a supply at {out['fundamental_hz']} Hz (a field generator or inverter): a synchronous "
            "motor would then have cut the disc off-speed by the same amount, and this copy plays at true speed"]
        out["note"] = (f"the hum sits {sp:+.1f}% off {best['mains_hz']} Hz: consistent with an off-speed transfer IF the hum "
                       "came from mains during the recording; it says nothing if a later transfer added it")
    return out


def _sprocket(lr: dict) -> dict:
    """A film transport's perforation series: lines at k x the frame rate (24 / 48 / 72 / 96 Hz for 35 mm
    sound film at 24 fps, whose 4 perforations a frame give the strong 96 Hz line; 16 mm has 1 a frame).
    Detected when a base rate F in 22-26.5 Hz has >= 3 of its first four multiples 6 dB clear, the
    strongest 15 dB clear, at least one ODD multiple (F or 3F: 50 / 60 Hz hum has none), and the strongest
    line holds its frequency to 0.1% over time. The exact rate is a speed reference."""
    f, med = lr["f"], lr["med"]
    out: dict = {"detected": False}
    seen, best = [], None
    for k_main, lo, hi in ((4, 88.0, 106.0), (1, 22.0, 26.5), (2, 44.0, 53.0), (3, 66.0, 79.5)):
        a, b = np.searchsorted(f, [lo, hi])
        seg = med[a:b]
        pk = a + 1 + np.where((seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:]))[0]
        pk = sorted(pk, key=lambda i: -_prominence(f, med, int(i), 1.2, 6.0))[:3]
        for i in pk:
            F = float(f[i]) / k_main
            if any(abs(F / s - 1) < 0.004 for s in seen):
                continue
            seen.append(F)
            lines = []
            for k in (1, 2, 3, 4):
                c0, c1 = np.searchsorted(f, [k * F - 0.4, k * F + 0.4])
                if c1 <= c0:
                    continue
                j = c0 + int(np.argmax(med[c0:c1]))
                pr = _prominence(f, med, j, 1.2, 6.0)
                base = float(np.median(np.r_[med[np.searchsorted(f, f[j] - 6): np.searchsorted(f, f[j] - 1.2)],
                                             med[np.searchsorted(f, f[j] + 1.2): np.searchsorted(f, f[j] + 6)]]))
                lines.append({"k": k, "hz": r(f[j], 2), "prominence_db": r(pr, 1),
                              "dbfs": r(_db(max(float(med[max(0, j - 2): j + 3].sum()) - 5 * base, 1e-20)), 1)})
            clear = [x for x in lines if x["prominence_db"] >= 6]
            if not lines:
                continue
            top = max(lines, key=lambda x: x["prominence_db"])
            ok = (len(clear) >= 3 and top["prominence_db"] >= 15
                  and any(x["k"] in (1, 3) for x in clear))
            score = sum(x["prominence_db"] for x in clear)
            if ok and (best is None or score > best["score"]):
                best = {"F": F, "lines": lines, "top": top, "score": score}
    if best is None:
        out["why"] = "no 22-26.5 Hz series with three clear multiples, one of them odd (a film transport's perforations)"
        return out
    trk = _track_line(lr, float(best["top"]["hz"]))
    if trk.get("std_pct") is None or trk["std_pct"] >= SPROCKET_STD_MAX_PCT:
        out.update({"why": f"a {best['F']:.2f} Hz series stands clear but its frequency wanders "
                           f"({trk.get('std_pct')}% std): a performance, not a transport", "candidate_hz": r(best["F"], 3)})
        return out
    fps = trk["hz"] / best["top"]["k"]
    k_top = best["top"]["k"]
    name, nominal = min(((lab, fr) for fr, lab in FILM_RATES), key=lambda q: abs(fps / q[1] - 1))
    off = (fps / nominal - 1) * 100
    if k_top not in (1, 4) or abs(off) > 0.5:
        # a steady series that is no film: its strongest line is not the perforation line, or its rate is no
        # film rate (a motor, a turntable drive, a held drone)
        out.update({"why": f"a steady {fps:.3f} Hz series stands clear, but its strongest line is k={k_top} and its rate is "
                           f"{off:+.1f}% off {nominal:g} fps: a mechanical line or a held note, not a film's perforations",
                    "candidate_hz": r(fps, 3), "lines": best["lines"]})
        return out
    gauge = "35 mm (4 perforations a frame)~" if k_top == 4 else "16 mm (1 perforation a frame)~"
    out.update({"detected": True, "frame_rate_hz": r(fps, 3), "gauge~": gauge, "lines": best["lines"],
                "track": trk, "level_dbfs": r(_db(sum(10 ** (x["dbfs"] / 10) for x in best["lines"]
                                                         if x["prominence_db"] >= 6)), 1)})
    out["speed_vs_24fps_pct~"] = r((fps / 24.0 - 1) * 100, 2)
    out["matches~"] = name if abs(off) <= 0.06 else None
    if abs(off) > 0.06:
        out["note"] = f"{fps:.3f} fps matches no standard rate within 0.06%: an off-speed transfer of a {nominal:g} fps film~"
    return out


def _rumble(lr: dict, hum: dict) -> dict:
    f, p10 = lr["f"], lr["p10"].copy()
    for f0 in (50.0, 60.0):
        for k in range(1, 20):
            a, b = np.searchsorted(f, [f0 * k - 1.2, f0 * k + 1.2])
            if b > a and b < len(p10):
                p10[a:b] = np.median(np.r_[p10[max(0, a - 12): a], p10[b: b + 12]])
    m = (f >= 8) & (f <= 40)
    ref = (f >= 200) & (f <= 1000)
    level = _db(p10[m].sum())
    rise = _db(np.mean(p10[m]) / max(float(np.mean(p10[ref])), 1e-20))
    low_bands = []
    for c in THIRD_FC:
        if c >= 35:
            break
        a, b = np.searchsorted(f, [c * 2 ** (-1 / 6), c * 2 ** (1 / 6)])
        if b > a:
            low_bands.append((c, _db(p10[a:b].sum())))
    return {"level_dbfs": r(level, 1), "rise_db": r(rise, 1), "present": bool(level > -75 and rise > 6),
            "_low_bands": low_bands}


def _tones(freqs: np.ndarray, med: np.ndarray) -> list:
    from scipy.ndimage import median_filter
    d = _dbv(med)
    base = median_filter(d, size=81, mode="nearest")
    prom = d - base
    out = []
    idx = np.where((prom >= 15) & (freqs >= 4000) & (freqs <= 20500) & (d > -110))[0]
    last = -99
    for i in idx:
        if i - last <= 3:
            last = i
            continue
        last = i
        j = i + int(np.argmax(d[i: i + 4]))
        width = int(np.sum(prom[max(0, j - 6): j + 7] >= prom[j] - 6))
        if width > 3:
            continue
        hz = float(freqs[j])
        if 0 < j < len(d) - 1:                              # parabolic interpolation on the dB peak: ~0.1-bin accuracy
            a_, b_, c_ = d[j - 1], d[j], d[j + 1]
            den = a_ - 2 * b_ + c_
            if den < 0:
                hz += float(0.5 * (a_ - c_) / den) * float(freqs[1] - freqs[0])
        label = next((lab for f0, lab in KNOWN_TONES if abs(hz - f0) <= TONE_EXACT * f0), None)
        near = None if label else next((f"near the {lab} rate ({f0:.0f} Hz) but not exact ({(hz / f0 - 1) * 100:+.2f}%)"
                                        for f0, lab in KNOWN_TONES if abs(hz - f0) <= TONE_NEAR * f0), None)
        out.append({"hz": r(hz, 1), "dbfs": r(float(_db(med[max(0, j - 1): j + 2].sum())), 1),
                    "prominence_db": r(float(prom[j]), 1), "label~": label, "near~": near})
    out.sort(key=lambda t: -t["prominence_db"])
    kept: list = []
    for t in out:                                            # sidebands within 150 Hz fold into the strongest
        near = next((q for q in kept if abs(q["hz"] - t["hz"]) <= 150), None)
        if near:
            near.setdefault("sidebands_hz", []).append(t["hz"])
        else:
            kept.append(t)
    return kept[:6]


def _clicks(m: np.ndarray, sr: int, lv: dict, k: float = 10.0, clip_level: float | None = None,
            top: np.ndarray | None = None) -> dict:
    from scipy.signal import butter, sosfiltfilt
    h = sosfiltfilt(butter(4, 1500, "hp", fs=sr, output="sos"), m).astype(np.float32)
    a = np.abs(h)
    cs = np.concatenate([[0.0], np.cumsum(a, dtype=np.float64)])
    w, g = int(0.004 * sr), int(0.0007 * sr)
    n = len(a)
    i = np.arange(n)
    b0, b1 = np.clip(i - g - w, 0, n), np.clip(i - g, 0, n)
    a0, a1 = np.clip(i + g + 1, 0, n), np.clip(i + g + 1 + w, 0, n)
    before = (cs[b1] - cs[b0]) / w
    after = (cs[a1] - cs[a0]) / w
    local = np.maximum(before, after).astype(np.float32)
    hit = (a > k * local + 1e-4) & (i > w + g) & (i < n - w - g - 1)
    idx = np.where(hit)[0]
    times, peaks, ratios, widths = [], [], [], []
    min_peak = 10 ** ((lv["programme_rms_dbfs"] - 40) / 20)   # specks 40 dB under the programme are not a crackle layer
    if len(idx):
        gap = int(0.001 * sr)
        starts = np.r_[0, np.where(np.diff(idx) > gap)[0] + 1]
        ends = np.r_[starts[1:], len(idx)]
        maxw = int(0.001 * sr)
        for s, e in zip(starts, ends):
            seg = idx[s:e]
            j = seg[int(np.argmax(a[seg]))]
            pk = float(a[j])
            lo, hi = max(0, j - maxw), min(n, j + maxw + 1)
            wd = int(np.sum(a[lo:hi] > 0.5 * pk))
            if wd > maxw or pk < min_peak:
                continue
            if clip_level and float(np.max((top if top is not None else np.abs(m))[lo:hi])) >= clip_level:
                continue                                      # the corner of a clipped wave, not a click
            times.append(j / sr)
            peaks.append(pk)
            ratios.append(pk / max(float(local[j]), 1e-6))
            widths.append(wd / sr * 1000)
    dur = max(1e-6, float(lv["active"].sum()) * HOP / sr)
    times = np.array(times)
    pk_db = 20 * np.log10(np.maximum(np.array(peaks), 1e-9)) if peaks else np.array([])
    out = {"count": int(len(times)), "rate_per_s": r(len(times) / dur, 3), "threshold_x": k, "_times": times}
    if len(times) >= 5:
        q = np.percentile(pk_db, [10, 50, 90])
        big = pk_db > lv["programme_rms_dbfs"] + 6
        out.update({
            "peak_dbfs": {"p10": r(q[0], 1), "p50": r(q[1], 1), "p90": r(q[2], 1), "max": r(float(pk_db.max()), 1)},
            "over_local_db": {"p50": r(20 * math.log10(float(np.median(ratios))), 1),
                              "p90": r(20 * math.log10(float(np.percentile(ratios, 90))), 1)},
            "width_ms_p50": r(float(np.median(widths)), 2),
            "pops_per_s": r(float(big.sum()) / dur, 3),
        })
        # A click only counts where it is 10x over its surroundings. Share of the non-silent time in which
        # a click of the median size would have been counted -> an estimate of the true rate of such clicks.
        act = np.repeat(lv["active"], HOP)[:n:64]
        loc = local[::64][: len(act)]
        vis = float(np.mean(k * loc[act[: len(loc)]] + 1e-4 < float(np.median(peaks)))) if act.any() else 0.0
        out["detectable_share"] = r(vis, 2)
        out["rate_est_per_s~"] = r(len(times) / dur / max(vis, 0.1), 3)
        # how far up a click reaches: mean spectrum of 2.9 ms around each click over that of the 2.9 ms
        # 6-9 ms before it; the top is the highest frequency still 6 dB over its surroundings
        L = 128
        js = (times * sr).astype(np.int64)[:400]
        js = js[(js > 0.01 * sr) & (js < n - L)]
        if len(js) >= 5:
            win = np.hanning(L)
            seg_c = np.stack([m[j - L // 2: j + L // 2] for j in js]) * win
            seg_l = np.stack([m[j - int(0.009 * sr): j - int(0.009 * sr) + L] for j in js]) * win
            pc = (np.abs(np.fft.rfft(seg_c, axis=1)) ** 2).mean(axis=0)
            pl = (np.abs(np.fft.rfft(seg_l, axis=1)) ** 2).mean(axis=0)
            fr = np.fft.rfftfreq(L, 1 / sr)
            ex = _dbv(pc) - _dbv(pl)
            hi_ok = np.where((ex >= 6) & (fr >= 1500))[0]
            out["bandwidth_hz"] = r(float(fr[hi_ok[-1]]), 0) if len(hi_ok) else None
        # surface crackle falls anywhere, and is easier to see when the music is quiet; a performer's own
        # transients (a stick, a pick, a gravel step) come with the programme. Rate in the quietest 30% of
        # the active frames over the rate in the rest.
        fr_t = (times * sr / HOP).astype(int)
        lev = lv["lev"]
        act = np.where(lv["active"])[0]
        if len(act) >= 20:
            thr = np.percentile(lev[act], 30)
            qmask = np.zeros(len(lev), bool)
            qmask[act[lev[act] <= thr]] = True
            fr_t = np.clip(fr_t, 0, len(lev) - 1)
            nq = int(qmask[fr_t].sum())
            tq = max(1, int(qmask.sum()))
            tl = max(1, len(act) - tq)
            out["quiet_vs_loud_rate"] = r((nq / tq) / max((len(times) - nq) / tl, 1e-9), 2) if len(times) > nq else 99.0
    return out


def _rotation(m: np.ndarray, sr: int, band: tuple[float, float] | None, click_times: np.ndarray, dur: float,
              follows_programme: float | None = None) -> dict:
    from scipy.signal import butter, sosfilt, welch
    out: dict = {"detected": False, "measurable": False}
    cands = []
    if band is not None and min(band[1], sr / 2 * 0.95) > band[0] * 1.2:
        lo, hi = band[0], min(band[1], sr / 2 * 0.95)
        out["band_hz"] = [r(lo, 0), r(hi, 0)]
        h = sosfilt(butter(4, [lo, hi], "bp", fs=sr, output="sos"), m)
        blk = int(0.02 * sr)
        nb = len(h) // blk
        env = np.median(np.abs(h[: nb * blk]).reshape(nb, blk), axis=1)
        env = 20 * np.log10(np.maximum(env, 1e-7))
        ok = env > -110
        if ok.sum() > 2048:
            out["measurable"] = True
            env = np.clip(env - np.median(env[ok]), -12, 12)
            f, p = welch(env, fs=50.0, nperseg=2048, noverlap=1024, detrend="linear")
            mband = (f >= 0.3) & (f <= 5.0)
            med = float(np.median(p[mband]))
            search = (f >= 0.4) & (f <= 2.0)
            i = int(np.argmax(np.where(search, p, 0)))
            prom = _db(p[i] / max(med, 1e-20))
            j = int(np.argmin(np.abs(f - 2 * f[i])))
            h2 = _db(float(p[max(0, j - 1): j + 2].max()) / max(med, 1e-20))
            line = float(p[max(0, i - 1): i + 2].sum() * (f[1] - f[0]))        # dB^2 in the line
            out["envelope"] = {"hz": r(f[i], 3), "prominence_db": r(prom, 1), "second_harmonic_db": r(h2, 1),
                               "depth_db": r(math.sqrt(2 * line), 2)}
            depth = math.sqrt(2 * line)
            # a little programme always leaks into the band and brings its tempo with it: the swing must
            # be at least 0.5 dB deep, and the band's level must not follow the programme's
            if prom >= 12 and depth >= 0.5 and (follows_programme is None or follows_programme < 0.5):
                cands.append((prom, float(f[i]), "noise envelope"))
            elif prom >= 12:
                out["envelope"]["rejected"] = ("shallower than 0.5 dB" if depth < 0.5 else
                                               "the band's level follows the programme: its pulse, not a disc's")
    if len(click_times) >= 40:
        out["measurable"] = True
        bins = int(dur / 0.01) + 1
        s = np.bincount((click_times / 0.01).astype(int), minlength=bins).astype(np.float64)
        s -= s.mean()
        nf = 1 << int(math.ceil(math.log2(2 * bins)))
        ac = np.fft.irfft(np.abs(np.fft.rfft(s, nf)) ** 2)[: int(3.0 / 0.01)]
        ac = np.convolve(ac, np.ones(3) / 3, mode="same")
        lag = np.arange(len(ac)) * 0.01
        rng = (lag >= 0.5) & (lag <= 2.5)
        z = (ac - np.median(ac[rng])) / max(float(np.std(ac[rng])), 1e-12)
        i = int(np.argmax(np.where(rng, z, -1e9)))
        out["click_train"] = {"lag_s": r(lag[i], 3), "hz": r(1 / lag[i], 3), "z": r(float(z[i]), 1)}
        if z[i] >= 8:
            cands.append((float(z[i]) + 4, 1 / float(lag[i]), "click train"))
    if cands:
        cands.sort(reverse=True)
        _, hz, src = cands[0]
        out.update({"detected": True, "hz": r(hz, 3), "rpm": r(hz * 60, 1), "from": src})
        name = min(ROTATION, key=lambda f0: abs(math.log(hz / f0)))
        if abs(hz / name - 1) <= 0.08:
            out["matches~"] = ROTATION[name]
    elif not out["measurable"]:
        out["why"] = ("no band holds surface noise without programme and there are fewer than 40 clicks: in the "
                      "programme band the music's own pulse would be read as the disc turning, so it is not tried")
    else:
        out["why"] = "no rate between 0.4 and 2 Hz stands 12 dB clear in the noise envelope, nor 8 sigma in the click train"
    return out


def _wow(m: np.ndarray, sr: int) -> dict:
    """Pitch drift common to the sustained partials. See METHODS['wow_flutter']."""
    from scipy.signal import butter, get_window, resample_poly, sosfiltfilt
    q = max(1, sr // 11025)
    fs = sr / q
    d = resample_poly(m, 1, q).astype(np.float32) if q > 1 else m
    nfft, hop = 1024, 128
    if len(d) < nfft * 4:
        return {"measurable": False, "why": "shorter than 0.4 s"}
    w = get_window("hann", nfft).astype(np.float32)
    k0, k1 = int(150 * nfft / fs), int(2500 * nfft / fs)
    v = np.lib.stride_tricks.sliding_window_view(d, nfft)[::hop]
    X = np.empty((len(v), k1 - k0), np.complex64)
    for i in range(0, len(v), 512):
        X[i:i + 512] = np.fft.rfft(v[i:i + 512] * w, axis=1)[:, k0:k1]
    mag = np.abs(X)
    frame_power = (mag.astype(np.float64) ** 2).sum(axis=1)
    nfr, nb = mag.shape
    frate = fs / hop
    fmax = mag.max(axis=1, keepdims=True)
    pk = np.zeros_like(mag, bool)
    pk[:, 1:-1] = (mag[:, 1:-1] > mag[:, :-2]) & (mag[:, 1:-1] >= mag[:, 2:]) & \
                  (mag[:, 1:-1] >= fmax * 10 ** (-25 / 20)) & (fmax > 1e-3 * nfft / 4)
    dil = pk.copy()
    for s in (1, 2):
        dil[:, s:] |= pk[:, :-s]
        dil[:, :-s] |= pk[:, s:]
    fwd = np.zeros((nfr, nb), np.int32)
    run = np.zeros(nb, np.int32)
    for t in range(nfr):
        run = (run + 1) * dil[t]
        fwd[t] = run
    bwd = np.zeros((nfr, nb), np.int32)
    run[:] = 0
    for t in range(nfr - 1, -1, -1):
        run = (run + 1) * dil[t]
        bwd[t] = run
    stable = pk & (fwd + bwd - 1 >= int(0.5 * frate))
    del fwd, bwd, dil
    ph = np.angle(X)
    kk = np.arange(k0, k1, dtype=np.float32)
    dphi = ph[1:] - ph[:-1] - 2 * np.pi * kk * hop / nfft
    dphi = (dphi + np.pi) % (2 * np.pi) - np.pi
    F = np.zeros((nfr, nb), np.float32)
    F[1:] = (kk + dphi * nfft / (2 * np.pi * hop)) * fs / nfft
    del ph, dphi, X
    D = np.full((nfr - 1, nb), np.nan, np.float32)
    for s in (0, -1, 1):
        a = stable[1:-1]
        if s == 0:
            b, f1, m1 = stable[2:], F[2:], mag[2:]
        elif s == 1:
            b = np.zeros_like(a); b[:, :-1] = stable[2:, 1:]
            f1 = np.zeros_like(F[2:]); f1[:, :-1] = F[2:, 1:]
            m1 = np.zeros_like(mag[2:]); m1[:, :-1] = mag[2:, 1:]
        else:
            b = np.zeros_like(a); b[:, 1:] = stable[2:, :-1]
            f1 = np.zeros_like(F[2:]); f1[:, 1:] = F[2:, :-1]
            m1 = np.zeros_like(mag[2:]); m1[:, 1:] = mag[2:, :-1]
        f0 = F[1:-1]
        with np.errstate(divide="ignore", invalid="ignore"):
            c = 1200 * np.log2(f1 / f0)
            ok = a & b & (f0 > 50) & (f1 > 50) & (np.abs(c) < 20) & (m1 < mag[1:-1] * 1.26) & (m1 > mag[1:-1] / 1.26)
        tgt = D[1:]
        put = ok & np.isnan(tgt)
        tgt[put] = c[put]
    cnt = np.sum(~np.isnan(D), axis=1)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            delta = np.nanmedian(D, axis=1)
    valid = cnt >= 1
    # bridge holes of up to 3 frames (35 ms) with no step
    idx = np.where(valid)[0]
    if len(idx) < int(frate):
        return {"measurable": False, "why": "no partial held steady for half a second (speech, noise or percussion only)",
                "coverage_s": 0.0}
    gaps = np.diff(idx)
    for i in np.where((gaps > 1) & (gaps <= 4))[0]:
        delta[idx[i] + 1: idx[i + 1]] = 0.0
        valid[idx[i] + 1: idx[i + 1]] = True
    edges = np.diff(np.r_[0, valid.astype(np.int8), 0])
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    runs = [np.cumsum(np.nan_to_num(delta[s:e])).astype(np.float64) for s, e in zip(starts, ends)]
    long_runs = [x for x in runs if len(x) >= 3 * frate]
    short_runs = [x for x in runs if len(x) >= 1 * frate]
    cov = sum(len(x) for x in long_runs) / frate
    out: dict = {"coverage_s": r(cov, 1), "tracks_median": int(np.median(cnt[valid])) if valid.any() else 0,
                 "source": "sustained partials"}
    if cov < 15:
        out.update({"measurable": False, "why": f"only {cov:.0f} s of tone held steady for 3 s or more (need 15 s): "
                                                 "the pitch here moves too much to tell the carrier from the performer"})
        return out
    out["measurable"] = True

    def band(rs, lo, hi, name):
        sos = butter(2, [lo, hi], "bp", fs=frate, output="sos")
        sq, n = 0.0, 0
        for x in rs:
            if len(x) > 30:
                y = sosfiltfilt(sos, x - x.mean())
                trim = int(0.25 * frate)
                y = y[trim:-trim] if len(y) > 4 * trim else y
                sq += float(np.sum(y ** 2)); n += len(y)
        rms = math.sqrt(sq / max(n, 1))
        f, a2 = _line_spectrum(rs, frate)
        ln = _band_line(f, a2, lo, hi) or {"hz": 0.0, "amp": 0.0, "prominence_db": 0.0}
        # a frame's frequency is an average over its Hann window (93 ms) and one hop: a fast wobble is
        # read shallow by sinc(fT) / (1 - (fT)^2) * sinc(f hop). Undo that for the line's depth.
        ft = ln["hz"] * nfft / fs
        resp = abs(float(np.sinc(ft) / (1 - ft ** 2) * np.sinc(ln["hz"] * hop / fs))) if abs(ft - 1) > 1e-3 else 0.5
        ln["amp"] = ln["amp"] / max(resp, 0.3)
        det = bool(ln["prominence_db"] >= WOW_LINE_DB and _pct(ln["amp"]) >= WOW_MIN_PCT)
        res = {"rms_pct": r(_pct(rms), 3), "line_hz": r(ln["hz"], 2), "line_depth_pct": r(_pct(ln["amp"]), 3),
               "line_prominence_db": r(ln["prominence_db"], 1), "detected": det}
        if det:
            # a player's pulse bends pitch in time with the playing (bow strokes, tongued notes): if the
            # LOUDNESS also pulses at this rate, the line is the performance, not the carrier
            fl_, f0 = env_f, ln["hz"]
            pk_ = float(env_p[(fl_ >= 0.97 * f0) & (fl_ <= 1.03 * f0)].max(initial=0.0))
            nb_ = ((fl_ >= 0.6 * f0) & (fl_ <= 0.88 * f0)) | ((fl_ >= 1.12 * f0) & (fl_ <= 1.6 * f0))
            lock = _db(pk_ / max(float(np.median(env_p[nb_])), 1e-20)) if nb_.any() and pk_ > 0 else 0.0
            sel_ = (fl_ >= 0.97 * f0) & (fl_ <= 1.03 * f0)
            swing = math.sqrt(2 * float(env_p[sel_].sum()) * float(fl_[1] - fl_[0])) if sel_.any() else 0.0
            res["loudness_same_rate_db"] = r(lock, 1)
            res["loudness_swing_db"] = r(swing, 2)
            if lock >= WOW_RHYTHM_LOCK_DB and swing >= 0.5:
                res["detected"] = False
                res["rejected"] = "the loudness pulses at the same rate: the performer's rhythm, not the carrier"
        return res

    from scipy.signal import welch
    env = 10 * np.log10(np.maximum(frame_power, 1e-12))      # whole-band power per frame: a wobbling partial
    #                                                          changes bins, not the total, so FM does not leak in
    env = np.clip(env - np.median(env), -30, 30)
    env_f, env_p = welch(env, fs=frate, nperseg=min(4096, len(env)), detrend="linear")
    out["wow"] = band(long_runs, 0.5, 4.0, "wow")
    out["flutter"] = band(short_runs, 4.0, 12.0, "flutter")
    return out


def _tone_fm(x: np.ndarray, fs: float, f0: float) -> dict | None:
    """Frequency modulation of one steady line (a hum harmonic, a pilot): heterodyne to 0 Hz,
    low-pass, read the phase slope. Rates up to ~3% of f0."""
    from scipy.signal import butter, sosfiltfilt
    bw = min(0.03 * f0, 20.0)
    t = np.arange(len(x)) / fs
    z = x * np.exp(-2j * np.pi * f0 * t)
    sos = butter(3, bw, "lp", fs=fs, output="sos")
    z = sosfiltfilt(sos, z.real) + 1j * sosfiltfilt(sos, z.imag)
    q = max(1, int(fs / (8 * bw)))
    z = z[::q]
    fr = fs / q
    amp = np.abs(z)
    dev = np.diff(np.unwrap(np.angle(z))) * fr / (2 * np.pi)          # Hz away from f0
    good = amp[1:] > 0.5 * np.median(amp)
    if good.sum() < 20 * fr:
        return None
    f_true = f0 + float(np.median(dev[good]))
    cents = 1200 * np.log2(np.maximum((f0 + dev) / f_true, 1e-3))
    edges = np.diff(np.r_[0, good.astype(np.int8), 0])
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    runs = [cents[s:e] for s, e in zip(starts, ends) if e - s >= 4 * fr]
    if not runs:
        return None
    f, a2 = _line_spectrum(runs, fr)
    top = min(4.0, bw * 0.8)
    ln = _band_line(f, a2, 0.5, top)
    if ln is None:
        return None
    return {"tone_hz": r(f_true, 2), "max_rate_hz": r(top, 1), "line_hz": r(ln["hz"], 2),
            "line_depth_pct": r(_pct(ln["amp"]), 3), "line_prominence_db": r(ln["prominence_db"], 1),
            "detected": bool(ln["prominence_db"] >= WOW_LINE_DB and _pct(ln["amp"]) >= WOW_MIN_PCT),
            "coverage_s": r(sum(len(x) for x in runs) / fr, 1)}


def _dynamics(x: np.ndarray, sr: int, lv: dict) -> dict:
    from scipy.signal import sosfilt
    kw = sosfilt(_kweight_sos(sr), x, axis=0)
    e = (kw ** 2).sum(axis=1)
    cs = np.concatenate([[0.0], np.cumsum(e, dtype=np.float64)])

    def blocks(win_s, hop_s):
        wn, hn = int(win_s * sr), int(hop_s * sr)
        st = np.arange(0, max(1, len(e) - wn + 1), hn)
        return -0.691 + _dbv((cs[np.minimum(st + wn, len(e))] - cs[st]) / wn)

    mom = blocks(0.4, 0.1)
    g = mom[mom > -70]
    lufs = None
    if len(g):
        rel = _db(np.mean(10 ** (g / 10))) - 10
        g2 = g[g > rel]
        lufs = _db(np.mean(10 ** (g2 / 10))) if len(g2) else None
    st = blocks(3.0, 1.0)
    s = st[st > -70]
    lra = None
    if len(s) >= 4:
        rel = _db(np.mean(10 ** (s / 10))) - 20
        s2 = s[s > rel]
        if len(s2) >= 4:
            lra = float(np.percentile(s2, 95) - np.percentile(s2, 10))
    mono = x.mean(axis=1)
    peak = float(np.max(np.abs(x)))
    act = np.repeat(lv["active"], HOP)[: len(mono)]
    body = mono[: len(act)][act] if act.any() else mono
    rms = math.sqrt(float(np.mean(body.astype(np.float64) ** 2))) if len(body) else 0.0
    bn = int(0.4 * sr)
    nb = len(body) // bn
    crest_short = None
    if nb >= 4:
        b = body[: nb * bn].reshape(nb, bn)
        br = np.sqrt(np.mean(b.astype(np.float64) ** 2, axis=1))
        ok = br > 10 ** (-60 / 20)
        if ok.sum() >= 4:
            crest_short = float(np.median(20 * np.log10(np.abs(b[ok]).max(axis=1) / br[ok])))
    tpd = 20 * math.log10(max(_true_peak_lin(x, sr), peak, 1e-9))
    return {"lufs_i": r(lufs, 1) if lufs is not None else None, "lra_lu": r(lra, 1) if lra is not None else None,
            "true_peak_dbtp": r(tpd, 2), "plr_db": r(tpd - lufs, 1) if lufs is not None else None,
            "crest_db": r(20 * math.log10(max(peak, 1e-9) / max(rms, 1e-9)), 1),
            "crest_short_db": r(crest_short, 1) if crest_short is not None else None}


def _true_peak_lin(x: np.ndarray, sr: int) -> float:
    """BS.1770-style true peak (linear): 4x oversampled, 10 s at a time with a 64-sample overlap."""
    from scipy.signal import resample_poly
    tp = 0.0
    step = sr * 10
    for s0 in range(0, len(x), step):
        seg = x[max(0, s0 - 64): s0 + step + 64].astype(np.float32)
        if len(seg) > 8:
            tp = max(tp, float(np.max(np.abs(resample_poly(seg, 4, 1, axis=0)))))
    return max(tp, float(np.max(np.abs(x))) if len(x) else 0.0)


def _float_decode(path: Path | str) -> tuple[np.ndarray, int] | None:
    """The source file as float32 stereo at its own rate (mix.decode_float), or None when it cannot be read."""
    try:
        p = Path(path)
        if not p.is_file():
            return None
        from .mix import decode_float
        x, fsr, _ = decode_float(p)
        return (x, fsr) if len(x) >= fsr else None
    except Exception:  # a missing ffmpeg or an unreadable file: the 16-bit master is read instead, and says so
        return None


def _noise_band(P: np.ndarray, freqs: np.ndarray, lv: dict, band: tuple[float, float] | None) -> dict:
    """How the level of the noise-only band moves over time, and against the programme."""
    if band is None:
        return {"measurable": False, "why": "no band holds noise without programme (the programme fills the "
                                            "whole noise band, or there is no measurable noise)"}
    a, b = np.searchsorted(freqs, band)
    act = lv["active"]
    nz = P[:, a:b].sum(axis=1)[act]
    pl = lv["lev"][act]
    n4 = len(nz) // 4
    if n4 < 20:
        return {"measurable": False, "why": "too short"}
    keep = pl > -95
    nz, pl = nz[keep], pl[keep]
    n4 = len(nz) // 4
    if n4 < 20:
        return {"measurable": False, "why": "too short"}
    nz = _dbv(nz[: n4 * 4].reshape(n4, 4).mean(axis=1))
    pl = _dbv((10 ** (pl[: n4 * 4] / 10)).reshape(n4, 4).mean(axis=1))
    mod = float(np.percentile(nz, 90) - np.percentile(nz, 10))
    corr = float(np.corrcoef(nz, pl)[0, 1]) if np.std(nz) > 1e-6 and np.std(pl) > 1e-6 else 0.0
    # per-cell movement in the band: stationary noise averaged over 3 frames moves ~7.5 dB P10..P90
    from scipy.ndimage import uniform_filter1d
    cells = _dbv(uniform_filter1d(P[act][keep][:, a:b:max(1, (b - a) // 64)], size=3, axis=0, mode="nearest"))
    sw = float(np.median(np.percentile(cells, 90, axis=0) - np.percentile(cells, 10, axis=0)))
    return {"measurable": True, "band_hz": [r(band[0], 0), r(band[1], 0)], "noise_mod_db": r(mod, 1),
            "noise_vs_programme": r(corr, 2), "swirl_excess_db": r(sw - SWIRL_STATIONARY_DB, 1)}


WOW_LINE_DB = 15.0            # a rate counts as a mechanism's when it stands this far over its neighbourhood
WOW_RHYTHM_LOCK_DB = 6.0      # ... and the loudness must not have a line this strong at the same rate
WOW_MIN_PCT = 0.1             # ... and is at least this deep (zero-to-peak); below it a performer's pulse does the same
SWIRL_STATIONARY_DB = 7.0     # P90 - P10 (dB) of 3-frame-averaged STFT power cells of stationary noise (measured)


def _clipping(x: np.ndarray) -> dict:
    a = np.abs(x)
    peak = float(a.max()) if a.size else 0.0
    clipped = int(np.sum(a >= 0.999))
    flat = 0
    if peak > 0:
        for c in range(x.shape[1]):
            top = a[:, c] >= peak * 0.9995
            e = np.diff(np.r_[0, top.astype(np.int8), 0])
            ln = np.where(e == -1)[0] - np.where(e == 1)[0]
            flat += int(np.sum(ln >= 3))
    # within 1 dB of the peak, or of full scale when a float decode overshoots it (a codec's overshoot is not the
    # limiter's ceiling: anime-gurenge peaks at +2.3 dBFS in float, its limiter held -0.1)
    ref = min(peak, 1.0)
    near = float(np.mean(a >= ref * 10 ** (-1 / 20))) if peak > 0 else 0.0
    return {"clipped_samples": clipped, "flat_runs": flat, "near_peak_share": r(near, 6),
            "near_peak_of": "full scale" if peak > 1.0 else "the peak",
            "peak_dbfs": r(20 * math.log10(max(peak, 1e-9)), 2),
            "reading": "clipped" if flat >= 20 else "limited~" if near > 2e-3 else "not clipped"}


def _stereo(x: np.ndarray, sr: int, file_channels: int) -> dict:
    from scipy.signal import coherence, welch
    L, R = x[:, 0].astype(np.float64), x[:, 1].astype(np.float64)
    mid, side = (L + R) / 2, (L - R) / 2
    pm, ps = float(np.mean(mid ** 2)), float(np.mean(side ** 2))
    pl, pr = float(np.mean(L ** 2)), float(np.mean(R ** 2))
    sm = _db(ps / max(pm, 1e-20))
    corr = float(np.mean(L * R) / max(math.sqrt(pl * pr), 1e-20))
    out = {"file_channels": file_channels, "corr": r(corr, 3), "side_mid_db": r(max(sm, -120.0), 1),
           "balance_db": r(_db(pl / max(pr, 1e-20)), 1)}
    if sm <= -35 or file_channels == 1:
        out["reading"] = "mono"
        if sm > -90 and file_channels != 1:
            out["note"] = "the small difference between the channels is what a lossy codec leaves on a mono source"
        return out
    n = min(len(L), sr * 60)
    s0 = max(0, (len(L) - n) // 2)
    f, c = coherence(L[s0:s0 + n], R[s0:s0 + n], fs=sr, nperseg=4096)
    _, pside = welch(side[s0:s0 + n], fs=sr, nperseg=4096)
    band = (f >= 100) & (f <= 8000)
    coh = float(np.sum(c[band] * pside[band]) / max(float(np.sum(pside[band])), 1e-20))
    seg = slice(s0, s0 + min(n, sr * 20))
    nf = 1 << int(math.ceil(math.log2(2 * (seg.stop - seg.start))))
    xc = np.fft.irfft(np.fft.rfft(L[seg], nf) * np.conj(np.fft.rfft(R[seg], nf)))
    mx = int(0.02 * sr)
    xc = np.r_[xc[-mx:], xc[: mx + 1]]
    lag = (int(np.argmax(np.abs(xc))) - mx) / sr * 1000
    out.update({"coherence": r(coh, 3), "lag_ms": r(lag, 2)})
    if abs(pl - pr) / max(pl, pr, 1e-20) > 0.99:
        out["reading"] = "one channel only"
    elif coh >= 0.8 and (corr < 0.97 or abs(lag) > 0.2):
        out["reading"] = "one source on two channels~"
        out["note"] = ("the channels differ, but one is close to a fixed filter or delay of the other: a mono "
                       "source made wide, or a single source on a stereo pair - not a mix of separate sources")
    elif sm <= -20:
        out["reading"] = "near-mono"
    else:
        out["reading"] = "stereo"
    return out


def _digital(path: Path | str, x: np.ndarray, sr: int, probe: dict | None) -> dict:
    from . import probe as probe_mod
    out: dict = {}
    p = Path(path)
    lossy = bool((probe or {}).get("lossy"))
    try:
        import soundfile as sf
        info = sf.info(str(p))
        out["file"] = {"sample_rate": info.samplerate, "subtype": info.subtype}
        if info.subtype == "PCM_16":
            n = min(info.frames, info.samplerate * 30)
            v = sf.read(str(p), dtype="int16", start=max(0, (info.frames - n) // 2), frames=n)[0]
            nz = v[v != 0]
            if nz.size:
                orv = int(np.bitwise_or.reduce(np.abs(nz.astype(np.int32)).ravel()))
                tz = (orv & -orv).bit_length() - 1
                out["bits_used"] = 16 - tz
                span = int(nz.max()) - int(nz.min()) + 1
                out["levels_used"] = int(np.unique(nz).size)
                out["levels_share"] = r(out["levels_used"] / max(span, 1), 3)
                if out["levels_share"] < 0.05 and span > 512:
                    out["bits_effective~"] = int(math.ceil(math.log2(max(out["levels_used"], 2))))
    except Exception as e:                                   # not a PCM file soundfile can open
        out["file"] = {"error": str(e)[:80]}
    lp = (probe or {}).get("lowpass") or probe_mod.lowpass_cutoff(x, sr)
    out["ceiling_hz"] = lp.get("hz")
    out["cliff"] = bool(lp.get("cliff"))
    out["cliff_drop_db"] = lp.get("drop_db")
    ce = float(lp.get("hz") or 0)
    if ce and out["cliff"]:
        near = [fs for fs in PRIOR_RATES if 0.90 <= ce / (fs / 2) <= 1.03]
        if near:
            out["prior_rate_hz~"] = near[0]
        elif (probe or {}).get("codec") == "opus" and 19500 <= ce <= 20500:
            out["ceiling_is"] = "the Opus codec's own 20 kHz limit, not the recording's"
        elif lossy and ce >= 15000:
            out["ceiling_is"] = "a lossy encoder's low-pass"
    if lossy:
        out["note"] = ("the source is lossy-coded: the 16-bit grid here was made by the decoder, so the bit depth "
                       "of any earlier stage cannot be recovered")
    return out


def _codec(P: np.ndarray, freqs: np.ndarray, lv: dict, probe: dict | None, top: float | None) -> dict:
    out: dict = {}
    if probe:
        out.update({"codec": probe.get("codec"), "lossy": probe.get("lossy"), "bitrate_kbps": probe.get("bitrate_kbps"),
                    "orig_sample_rate": probe.get("orig_sample_rate"), "container": probe.get("container"),
                    "platform": probe.get("platform")})
    else:
        out["note"] = "no probe of the source file was passed in: codec unknown, only the spectrum was read"
    top = min(float(top or 16000), 16000.0)
    a, b = np.searchsorted(freqs, [top / 4, top])
    if b - a >= 50 and lv["prog"].sum() >= 20:
        c = _dbv(P[lv["prog"]][:, a:b])
        med = np.median(c, axis=1, keepdims=True)
        ok = med[:, 0] > -110
        out["hole_share"] = r(float(np.mean(c[ok] < med[ok] - 25)), 4) if ok.sum() >= 10 else None
        out["hole_band_hz"] = [r(top / 4, 0), r(top, 0)]
    return out


def _room(path: Path | str | None, x_master: np.ndarray, sr: int) -> dict:
    from scipy.signal import butter, sosfilt
    src = "master"
    y = x_master.mean(axis=1)
    if path and Path(path).exists():
        try:
            yy, _ = _load(path, sr)
            if float(np.mean(yy ** 2)) > 1e-7:
                y = yy.mean(axis=1)
                src = Path(path).stem
        except Exception:
            pass
    h = sosfilt(butter(4, [500, 2500], "bp", fs=sr, output="sos"), y)
    hop = int(0.01 * sr)
    n = len(h) // hop
    if n < 200:
        return {"measurable": False, "why": "shorter than 2 s"}
    env = _dbv(np.mean(h[: n * hop].reshape(n, hop) ** 2, axis=1))
    live = env[env > -100]
    if len(live) < 100:
        return {"measurable": False, "why": "silent"}
    floor = float(np.percentile(live, 5))
    rts = []
    for wn in (15, 30, 60):
        if n <= wn + 2:
            continue
        v = np.lib.stride_tricks.sliding_window_view(env, wn)
        t = np.arange(wn) * 0.01
        tc = t - t.mean()
        slope = (v * tc).sum(axis=1) / (tc ** 2).sum()
        vm = v.mean(axis=1, keepdims=True)
        resid = v - vm - slope[:, None] * tc
        ss_tot = ((v - vm) ** 2).sum(axis=1)
        r2 = 1 - (resid ** 2).sum(axis=1) / np.maximum(ss_tot, 1e-9)
        drop = -slope * t[-1]
        ok = (slope < 0) & (r2 >= 0.9) & (drop >= 12) & (v[:, -1] >= floor + 3) & (v[:, 0] >= floor + 18)
        idx = np.where(ok)[0]
        last = -10 ** 9
        for i in idx:                                        # one fit per decay, not one per hop
            if i - last >= wn // 2:
                rts.append(60.0 / -slope[i])
                last = i
    if len(rts) < 8:
        return {"measurable": False, "source": src, "n_decays": len(rts),
                "why": "fewer than 8 clean decays of 12 dB or more above the floor (noise floor too high, "
                       "or the sound never stops)"}
    q = np.percentile(rts, [10, 25, 50])
    return {"measurable": True, "source": src, "n_decays": len(rts), "rt60_s~": r(q[1], 2),
            "rt60_range_s": [r(q[0], 2), r(q[2], 2)],
            "note": "upper bound on the room: a decay cannot be faster than the room, but a note can ring longer"}


# ------------------------------------------------------------------------------------ analyse

def analyse(master_path: Path | str, stems: dict | None = None, sr: int = SR, probe: dict | None = None,
            reading: bool = True, context: dict | None = None, tuning_cents: float | None = None,
            kind: str | None = None, key_between: list | None = None, float_source: Path | str | None = None) -> dict:
    """Measure the medium layer of one recording.

    master_path  the decoded master (work/master.wav), or any file ffmpeg reads
    stems        {"vocals": path, ...} (Demucs) or {"speech": path, "music": path, "effects": path}
                 (BandIt). Only used for the room estimate (speech / vocals); may be None.
    sr           analysis rate (the master is resampled to it if it differs)
    probe        the stored probe of the SOURCE file (work/state.json "probe"), for the codec facts
    context      source_context(): what the title / description / transcript say (zero evidence weight)
    tuning_cents the music's offset from A440 (the pitch layer's), one of the speed references
    key_between  the two keys an off-grid copy sits between (tuning.speed_flag), lower first: names the speed readings
    float_source the source file itself (any file ffmpeg reads): clipping and true peak are read on its float32
                 decode, where a lossy codec's overshoot past full scale survives (the 16-bit master clamps it)
    kind         song / speech / sfx: which colour estimate applies, whether tuning is a speed reference
    Returns the `medium` block (format medium/1): one measured sub-block per descriptor plus, when
    `reading` is true, the inferred `reading`.
    """
    x, ch = _load(master_path, sr)
    n = len(x)
    out: dict = {"format": FORMAT, "version": VERSION, "duration_s": r(n / sr, 2), "sr": sr}
    if n < sr:
        out.update({"measurable": False, "why": "shorter than 1 s"})
        return out
    m = x.mean(axis=1)
    freqs = np.fft.rfftfreq(NFFT, 1 / sr)
    P = _stft_power(m, NFFT, HOP)
    lv = _levels(P, x)
    if lv["programme_rms_dbfs"] < -90:
        out.update({"measurable": False, "why": "silent"})
        return out
    fl = _floor(P, lv)
    s_loud = P[lv["prog"]].mean(axis=0)
    out["level"] = {"programme_rms_dbfs": r(lv["programme_rms_dbfs"], 1), "peak_dbfs": r(lv["peak_dbfs"], 1),
                    "active_s": r(float(lv["active"].sum()) * HOP / sr, 1),
                    "programme_share": r(float(lv["prog"].sum()) / max(1, int(lv["active"].sum())), 2),
                    "lead_silence_s": r(lv["lead_silence_s"], 1), "tail_silence_s": r(lv["tail_silence_s"], 1)}
    if kind:
        out["kind"] = kind
    bw = _bandwidth(freqs, s_loud, fl["spec"] if fl["exposed"] else None)
    out["bandwidth"] = bw

    lr = _lowrate(m, sr)
    spk = _sprocket(lr)
    hum = _hum(lr, film_hz=spk.get("frame_rate_hz") if spk.get("detected") else None)
    rum = _rumble(lr, hum)
    low_bands = rum.pop("_low_bands")
    out["floor"] = _floor_block(freqs, fl, lv, low_bands)
    out["hum"] = hum
    out["sprocket"] = spk
    out["rumble"] = rum
    out["tones"] = _tones(freqs, np.median(P[lv["active"]], axis=0))

    clip16 = _clipping(x)                                    # the decode every other descriptor reads (clicks need it)
    fl32 = _float_decode(float_source) if float_source else None
    if fl32 is not None:
        xf, fsr = fl32
        clip = _clipping(xf)
        clip.update({"decode": "float32 decode of the source file (a lossy codec's overshoot past full scale survives)",
                     "over_full_scale_samples": int(np.sum(np.abs(xf) > 1.0)),
                     "int16_master": {"flat_runs": clip16["flat_runs"], "reading": clip16["reading"]}})
    else:
        clip = dict(clip16, decode="16-bit master (work/master.wav): the source file was not readable")
        if clip["flat_runs"] and clip["peak_dbfs"] >= -0.01 and (probe or {}).get("lossy"):
            clip["clamped_by_decode~"] = True
            clip["note"] = ("the flat tops sit exactly at full scale in a 16-bit decode of a lossy stream: the codec "
                            "overshoots past full scale and the decode clamps it, so they are not proof of clipping in "
                            "the master")
    peak = 10 ** (clip16["peak_dbfs"] / 20)
    ck = _clicks(m, sr, lv, clip_level=peak * 0.89 if clip16["reading"] != "not clipped" else None,
                 top=np.abs(x).max(axis=1))
    times = ck.pop("_times")
    out["clicks"] = ck

    # the band that holds noise and no programme (above the programme, under the noise ceiling)
    nz_band = None
    hi20, ceil = bw["high_20db_hz"], out["floor"]["noise_ceiling_hz"] or 20000.0
    if out["floor"]["measurable"] and out["floor"]["exposed"] and hi20 and ceil > hi20 * 1.5:
        nz_band = (hi20 * 1.12, ceil / 1.06)
    gr = _noise_band(P, freqs, lv, nz_band)
    if gr.get("measurable") and gr["noise_vs_programme"] >= 0.6 and gr["noise_mod_db"] >= 6:
        gr["programme_in_band"] = True                       # it follows the programme: not a noise-only band
    noise_only = bool(nz_band and gr.get("measurable") and not gr.get("programme_in_band"))
    out["rotation"] = _rotation(m, sr, nz_band if noise_only else None, times, n / sr,
                                follows_programme=gr.get("noise_vs_programme"))

    wf = _wow(m, sr)
    refs = []
    if hum["present"]:
        best = max(hum["lines"], key=lambda q: q["prominence_db"] + 3 * math.log2(q["k"]))
        if best["prominence_db"] >= 25:
            t = _tone_fm(lr["sig"], lr["fs"], best["hz"])
            if t:
                refs.append(dict(t, source=f"hum line {best['hz']} Hz"))
    for tone in out["tones"][:1]:
        if tone["prominence_db"] >= 25 and tone["hz"] < sr / 2 - 600:
            from scipy.signal import butter, sosfilt
            f0 = tone["hz"]
            hb = sosfilt(butter(2, [f0 - 300, f0 + 300], "bp", fs=sr, output="sos"), m)
            t = _tone_fm(hb, sr, f0)
            if t:
                refs.append(dict(t, source=f"steady tone {f0:.0f} Hz"))
    if refs:
        wf["reference_tones"] = refs
    out["wow_flutter"] = wf

    dyn = _dynamics(x, sr, lv)
    if fl32 is not None:                                     # true peak of the float decode: the int16 one stops at 0 dBFS
        tpd = 20 * math.log10(max(_true_peak_lin(fl32[0], fl32[1]), 1e-9))
        dyn.update({"true_peak_dbtp": r(tpd, 2), "true_peak_of": "float32 decode of the source file",
                    "plr_db": r(tpd - dyn["lufs_i"], 1) if dyn.get("lufs_i") is not None else None})
    else:
        dyn["true_peak_of"] = "16-bit master: clamped at 0 dBFS"
    dyn.update({"gain_riding": gr})
    out["dynamics"] = dyn
    out["clipping"] = clip
    out["stereo"] = _stereo(x, sr, ch)
    out["digital"] = _digital(master_path, x, sr, probe)
    out["codec"] = _codec(P, freqs, lv, probe, bw["high_20db_hz"])

    narrow = bool(bw["high_20db_hz"] and bw["high_20db_hz"] < 9000)
    out["denoise"] = {
        "gate_depth_db": out["floor"]["spread_db"],
        "gate_drop_db": (r(out["floor"]["between_partials_dbfs"] - out["floor"]["level_dbfs"], 1)
                         if out["floor"].get("basis") == "pauses" else None),
        "silent_share": out["floor"]["silent_share"],
        "swirl_excess_db": gr.get("swirl_excess_db"),
        "floor_follows_programme": gr.get("noise_vs_programme"),
        "missing_floor": bool(narrow and (not out["floor"]["measurable"] or out["floor"]["snr_db"] > 55)),
    }
    stem = None
    for k in ("speech", "vocals"):
        if stems and stems.get(k):
            stem = stems[k]
            break
    out["room"] = _room(stem, x, sr)
    out["colour"] = _colour(stems, bw, kind, sr)
    out["speed~"] = speed_block(out, tuning_cents, kind, key_between)
    if context:
        out["context~"] = context
    if reading:
        out["reading"] = read_medium(out)
    return out


# ------------------------------------------------------------------------- colour, speed, context

SIXTH_FC = [1000.0 * 2 ** (i / 6) for i in range(-18, 19)]         # 125 Hz .. 8 kHz


def _band_db(freqs: np.ndarray, spec: np.ndarray, centres: list, width_oct: float) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(spec, dtype=np.float64)])
    out = []
    for c in centres:
        a, b = np.searchsorted(freqs, [c * 2 ** (-width_oct / 2), c * 2 ** (width_oct / 2)])
        out.append(_db(cs[b] - cs[a]) if b > a else -200.0)
    return np.array(out)


def _loud_spectrum(path, sr: int) -> tuple[np.ndarray, float] | None:
    try:
        y, _ = _load(path, sr)
    except Exception:
        return None
    return _loud_spectrum_of(y.mean(axis=1), sr)


def _loud_spectrum_of(m: np.ndarray, sr: int) -> tuple[np.ndarray, float] | None:
    """Mean power spectrum (NFFT bins) of the frames within 20 dB of the loud level (P90), and the mean square."""
    ms = float(np.mean(m.astype(np.float64) ** 2))
    if ms < 1e-9:
        return None
    P = _stft_power(m, NFFT, HOP)
    lev = _dbv(P.sum(axis=1))
    sel = lev >= np.percentile(lev, 90) - 20
    return P[sel].mean(axis=0), ms


def _ltass_departure(freqs: np.ndarray, spec: np.ndarray, fc: list) -> np.ndarray:
    """A voice's long-term third-octave spectrum minus the standard speech spectrum (ANSI S3.5 LTASS) at the
    centres fc, mean removed, lightly smoothed (1-2-1)."""
    have = _band_db(freqs, spec, list(fc), 1 / 3)
    ref = np.array([LTASS_SPECTRUM_DB[c] + 10 * math.log10(c * (2 ** (1 / 6) - 2 ** (-1 / 6))) for c in fc])
    d = have - ref
    d = d - float(np.mean(d))
    return np.convolve(np.r_[d[0], d, d[-1]], [0.25, 0.5, 0.25], mode="valid")


def speech_departure(mono: np.ndarray, sr: int, fc: list) -> np.ndarray | None:
    """The same departure from the standard speech spectrum, read on any voice (the rebuild chain's input), at the
    target curve's centres. None when the input is silent or a centre is not a standard band."""
    if any(c not in LTASS_SPECTRUM_DB for c in fc):
        return None
    got = _loud_spectrum_of(np.asarray(mono, dtype=np.float32), sr)
    if got is None:
        return None
    return _ltass_departure(np.fft.rfftfreq(NFFT, 1 / sr), got[0], fc)


def _colour(stems: dict | None, bw: dict, kind: str | None, sr: int) -> dict:
    """The carrier's colour inside its passband: the resonances of a horn and diaphragm, the thin low end and
    presence peak of a newsreel track. A shape shared by every separated stem is the carrier's, not one
    performer's: median over the Demucs stems (>= 3% of the stem energy each) of their sixth-octave
    long-term spectra, each with its own straight-line tilt removed. A speech target has one source, so
    its long-term spectrum is compared with the standard speech spectrum (ANSI S3.5 LTASS) instead."""
    stems = stems or {}
    lo = (bw.get("low_20db_hz") or 60.0) * 1.2
    hi = (bw.get("high_20db_hz") or 12000.0) / 1.2
    freqs = np.fft.rfftfreq(NFFT, 1 / sr)
    speech_path = stems.get("speech") if (kind == "speech" or not any(stems.get(k) for k in DEMUCS_STEMS)) else None
    if speech_path:
        got = _loud_spectrum(speech_path, sr)
        if got is None:
            return {"measurable": False, "why": "the speech track is silent"}
        fc = [c for c in sorted(LTASS_SPECTRUM_DB) if lo <= c <= hi]
        if len(fc) < 6:
            return {"measurable": False, "why": "the programme band holds fewer than six reference speech bands"}
        d = _ltass_departure(freqs, got[0], fc)
        return {"measurable": True, "reference": "speech_ltass", "method": "speech long-term spectrum minus the standard speech spectrum "
                                              "(ANSI S3.5-1997, normal effort), third octaves, mean removed",
                "curve": [[float(c), r(v, 1)] for c, v in zip(fc, d)], "range_db": r(float(d.max() - d.min()), 1),
                "sources": ["speech"], "precision_db~": 4.0,
                "attributed~": "the carrier and the talker together: one voice departs from the standard spectrum by "
                               "about 3-5 dB per band, so only the larger features are the carrier's"}
    names = [k for k in DEMUCS_STEMS if stems.get(k)]
    if len(names) < 2:
        return {"measurable": False, "why": "fewer than two separated stems and no speech track"}
    spec, energy = {}, {}
    for k in names:
        got = _loud_spectrum(stems[k], sr)
        if got is not None:
            spec[k], energy[k] = got
    tot = sum(energy.values()) or 1.0
    use = [k for k in spec if energy[k] / tot >= 0.03]
    fc = np.array([c for c in SIXTH_FC if lo <= c <= hi])
    if len(use) < 2 or len(fc) < 8:
        return {"measurable": False, "why": f"{len(use)} stem(s) hold 3% of the energy, or the band is under 1.5 octaves",
                "stems": use}
    rows = []
    for k in use:
        d = _band_db(freqs, spec[k], list(fc), 1 / 6)
        ok = d >= d.max() - 30
        if ok.sum() < 6:
            continue
        fit = np.polyfit(np.log2(fc[ok]), d[ok], 1)
        res = d - np.polyval(fit, np.log2(fc))
        res[~ok] = np.nan
        rows.append(res)
    if len(rows) < 2:
        return {"measurable": False, "why": "fewer than two stems span the band", "stems": use}
    A = np.array(rows)
    cnt = np.sum(~np.isnan(A), axis=0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(A, axis=0)
    keep = cnt >= 2
    fc, med = fc[keep], med[keep]
    med = med - float(np.mean(med))
    med = np.convolve(np.r_[med[0], med, med[-1]], [0.25, 0.5, 0.25], mode="valid")
    spread = float(np.nanmedian(np.nanstd(A[:, keep], axis=0)))
    return {"measurable": True, "method": "common mode of the separated stems: median of their sixth-octave long-term "
                                          "spectra, each stem's own tilt removed, mean removed",
            "curve": [[r(float(c), 0), r(v, 1)] for c, v in zip(fc, med)], "range_db": r(float(med.max() - med.min()), 1),
            "sources": use, "stem_spread_db": r(spread, 1),
            "attributed~": "the carrier (horn, diaphragm, cutter, optical track): a shape every stem shares is not one "
                           "performer's; on a modern mix it is mostly the mix's own EQ"}


def _cents_pct(c: float) -> float:
    return (2 ** (c / 1200) - 1) * 100


def speed_block(md: dict, tuning_cents: float | None, kind: str | None,
                key_between: list | None = None) -> dict:
    """speed~: every independent reference this copy carries for how fast it plays against the original.
    + = this copy plays fast (pitch high), - = slow. Inferred: each reference rests on an assumption that
    is printed with it.

    A copy off the A440 grid sits between two notes: played at the right speed it is the UPPER key if the copy
    runs slow (every pitch low) and the LOWER key if it runs fast. key_between (tuning.speed_flag's two keys, lower
    first) names them; the words never say "the key as read", because which neighbour a key reader settles on
    depends on whether it read tuning-corrected chroma (old-bessie: D read, the copy sounds about D+52 c)."""
    refs = []
    if tuning_cents is not None and kind == "song":
        t = float(tuning_cents)
        if abs(t) <= 15:
            refs.append({"source": "tuning", "cents": r(t, 0), "speed_pct~": r(_cents_pct(t), 2),
                         "reading": f"the music sits {t:+.0f} cents from A440: consistent with this copy at speed, if the "
                                    "players tuned to A440 (many before about 1940 did not)"})
        else:
            alt = t + 100 if t < 0 else t - 100
            a, b = _cents_pct(t), _cents_pct(alt)
            slow, fast = (a, b) if a < 0 else (b, a)
            kb = [str(k) for k in key_between][:2] if isinstance(key_between, (list, tuple)) and len(key_between) >= 2 else None
            up, low = (kb[1], kb[0]) if kb else ("the upper of the two neighbouring keys", "the lower one")
            lead = f"the music sits {t:+.0f} cents from A440" + (f", between {kb[0]} and {kb[1]}~" if kb else "")
            refs.append({"source": "tuning", "cents": r(t, 0), "speed_pct~": r(a, 2), "alt_speed_pct~": r(b, 2),
                         "if_played_in": [{"key": up, "speed_pct~": r(slow, 2)}, {"key": low, "speed_pct~": r(fast, 2)}]
                         if kb else None,
                         "reading": f"{lead}: if the players tuned to A440 and played in {up}, this copy runs "
                                    f"{abs(slow):.1f}% slow; if in {low}, {abs(fast):.1f}% fast; or the players used "
                                    "another pitch standard",
                         "key_ambiguous": bool(abs(t) >= 35)})
    hum = md.get("hum") or {}
    if hum.get("speed_error_pct~") is not None:
        refs.append({"source": "hum", "speed_pct~": hum["speed_error_pct~"], "hz": hum.get("fundamental_hz"),
                     "reading": f"mains hum at {hum.get('fundamental_hz')} Hz: {hum['speed_error_pct~']:+.1f}% if it came from "
                                f"{hum.get('mains_hz')} Hz mains during the recording; nothing if a later stage added it"})
    notes = []
    if hum.get("present") and hum.get("speed_error_pct~") is None:
        notes.append(f"mains hum sits on {hum.get('mains_hz')} Hz: the transfer's own, or recorded at speed; not used as a reference")
    spk = md.get("sprocket") or {}
    if spk.get("detected"):
        sp = spk.get("speed_vs_24fps_pct~")
        refs.append({"source": "sprocket", "speed_pct~": sp, "hz": spk.get("frame_rate_hz"),
                     "reading": f"film perforations at {spk['frame_rate_hz']} fps: {sp:+.2f}% against 24 fps sound film"
                                + (f" ({spk['matches~']})" if spk.get("matches~") else "")})
    rot = md.get("rotation") or {}
    if rot.get("detected") and rot.get("matches~"):
        nom = {"78 rpm": 78.26, "45 rpm": 45.0, "33 1/3 rpm": 33.333}[rot["matches~"]]
        sp = (rot["rpm"] / nom - 1) * 100
        refs.append({"source": "rotation", "speed_pct~": r(sp, 1), "rpm": rot.get("rpm"),
                     "reading": f"the transfer turntable turned at {rot['rpm']} rpm ({sp:+.1f}% against {rot['matches~']}); "
                                "the disc may have been cut at another speed"})
    out: dict = {"inferred": True, "references": refs}
    if notes:
        out["notes"] = notes
    if not refs:
        out["summary~"] = "no speed reference in this copy (no off-frequency hum, film perforations, disc rotation or tuning offset)"
        return out
    vals = []
    for q in refs:
        opts = [q["speed_pct~"]] + ([q["alt_speed_pct~"]] if q.get("alt_speed_pct~") is not None else [])
        vals.append((q["source"], opts))
    firm = [(s, o[0]) for s, o in vals if len(o) == 1 and s != "tuning"]
    agree = None
    if len(vals) >= 2:
        anchor = firm[0][1] if firm else vals[0][1][0]
        best = [min(o, key=lambda v: abs(v - anchor)) for _, o in vals]
        agree = bool(max(best) - min(best) <= 0.6)
        out["agree"] = agree
    parts = [q["reading"] for q in refs]
    if agree is False:
        out["summary~"] = "the references disagree, so none is a fact: " + "; ".join(parts)
    elif agree:
        out["summary~"] = "the references agree: " + "; ".join(parts)
    else:
        out["summary~"] = "one reference: " + parts[0]
    return out


_YEAR = r"(?<![\d.,])(1[89]\d\d|20[0-4]\d)(?![\d.,]\d)"
_RECORD_WORDS = ("record", "filmed", "film ", "perform", "broadcast", "speech", "live", "session", "cut ", "made for",
                 "concert", "address", "aired")


def source_context(source: dict | None, info: dict | None = None, transcript: str | None = None,
                   kind: str | None = None) -> dict | None:
    """context~: what the source says about itself (title, description, uploader, upload date, years in the
    transcript). It adds NO evidence weight to the reading; the reading flags a conflict with it."""
    import re
    import datetime
    src, info = source or {}, info or {}
    title = info.get("title") or src.get("title") or ""
    desc = info.get("description") or ""
    up = info.get("uploader") or src.get("uploader")
    now = datetime.date.today().year

    def years(text):
        return [int(y) for y in re.findall(_YEAR, text or "") if 1877 <= int(y) <= now]

    out: dict = {"inferred": True, "weight": 0, "title": title or None, "uploader": up or None}
    ud = str(info.get("upload_date") or "")
    if len(ud) >= 4 and ud[:4].isdigit():
        out["uploaded"] = int(ud[:4])
    stated, frm = None, None
    ty = years(title)
    if ty:
        stated, frm = min(ty), "title"
    if stated is None and desc:
        for mt in re.finditer(_YEAR, desc):
            y = int(mt.group(1))
            pre = desc[max(0, mt.start() - 90): mt.start()].lower()
            if 1877 <= y <= now and any(w in pre for w in _RECORD_WORDS):
                stated, frm = y, "description"
                break
    if stated is None and transcript and kind == "speech":
        tyr = years(transcript)
        if tyr:
            stated, frm = max(set(tyr), key=tyr.count), "transcript"
    mentioned = sorted(set(years(desc)) - {stated})[:6]
    if stated is not None:
        out.update({"stated_year~": stated, "from": frm})
    if mentioned:
        out["years_mentioned"] = mentioned
    if stated is None and not out.get("uploaded") and not title:
        return None
    out["note"] = "what the source says about itself: context only, it adds nothing to the carrier evidence"
    return out


# ------------------------------------------------------------------------------------ reading

CANDIDATES = {
    # key: (label, era range of the carrier)
    "acoustic_78": ("acoustic-era 78 (recorded through a horn, no microphone)", (1895, 1927)),
    "electrical_78": ("electrical 78 (microphone, shellac disc)", (1925, 1955)),
    "transcription_disc": ("lacquer / transcription disc (instantaneous or broadcast disc)", (1930, 1958)),
    "am_broadcast": ("AM broadcast / line chain (band-limited, level-controlled)", (1922, 1975)),
    "film_tv": ("film / TV sound (optical track, kinescope or videotape)", (1927, 2000)),
    "tape": ("magnetic tape (open reel or cassette)", (1947, 2005)),
    "vinyl": ("vinyl LP / 45", (1948, 2026)),
    "early_digital": ("early digital (low sample rate or low bit depth)", (1979, 2005)),
    "modern_digital": ("modern digital", (1990, 2026)),
}
DISCS = ("acoustic_78", "electrical_78", "transcription_disc")
OLD = DISCS + ("am_broadcast", "film_tv")
MONO_CARRIERS = OLD                 # carriers that are mono by construction (film: before stereo prints)


def read_medium(md: dict) -> dict:
    """The inferred reading: every candidate with its evidence for (+) and against (-). Scores are
    sums of small fixed weights, shares are the squared positive scores normalised; nothing here is
    a measurement and every label carries `~`.

    Each line of evidence is tagged by what it can see: `origin` (the narrowest stage and the marks that
    survive copying: a steep band edge, a turning disc, crackle, film perforations, off-speed hum),
    `generation` (marks the LAST analogue stage lays on top: wide-band hiss past the programme, a video
    line whistle, hum at exactly mains frequency) or `both`. The candidates rank all of it; `origin~` and
    `last_generation~` rank each part, so a 1941 newsreel copied to tape reads as both."""
    bw, fl, hum, ck, rot = md["bandwidth"], md["floor"], md["hum"], md["clicks"], md["rotation"]
    st, wf, dg, cd, dn = md["stereo"], md["wow_flutter"], md["digital"], md["codec"], md["denoise"]
    gr = md["dynamics"]["gain_riding"]
    spk = md.get("sprocket") or {}
    ctx = md.get("context~") or {}
    hi = bw["high_20db_hz"] or 20000.0
    lo = bw["low_20db_hz"] or 20.0
    floor_known = bool(fl["measurable"] and fl.get("exposed"))
    snr = fl["snr_db"] if floor_known else None
    rate = ck["rate_per_s"]
    mono = st["reading"] in ("mono", "near-mono", "one channel only")
    rot_hz = rot.get("hz") if rot.get("detected") else None
    ceil = fl.get("noise_ceiling_hz") or 20000.0
    wow_det = bool(wf.get("measurable") and wf["wow"]["detected"])
    ev: dict[str, list] = {k: [] for k in CANDIDATES}
    specific: list[str] = []                                   # carrier-specific marks (not just a narrow band)

    def add(keys, w, text, tag="both"):
        for k in ((keys,) if isinstance(keys, str) else keys):
            ev[k].append([w, text, tag])

    # --- how far up the programme goes, and how sharply it stops
    hs = bw.get("high_slope_db_per_oct") or 0.0
    drop = bw.get("top_octave_drop_db")
    steep = hs >= 12
    disc_edge = bool(hs >= STEEP_DB_PER_OCT or (drop is not None and drop >= STEEP_DB_PER_OCT)
                     or (bw.get("top_into_floor") and hs >= 12))
    g = 1.0 if steep else 0.5
    gd = g if disc_edge else 0.0
    how = (f" and stops sharply ({hs:.0f} dB/oct): cut by the carrier" if steep else
           f" but falls gently ({hs:.0f} dB/oct): this may be the source's own spectrum, weak evidence")
    gentle_disc = (f"; too gentle for a disc cutter's edge (under {STEEP_DB_PER_OCT:.0f} dB/oct"
                   + (f", {drop:.0f} dB over the next octave" if drop is not None else "") + ")")
    hi_txt = f"programme ends at {hi / 1000:.1f} kHz (-20 dB)"
    if bw["reaches_top"] or hi > 10000:
        gf = 1.0 if (bw["reaches_top"] or steep or hi >= 12000) else 0.5
        t = ("programme reaches the top of the file" if bw["reaches_top"] else hi_txt) + ": full bandwidth" + \
            ("" if gf == 1 else f" (half weight: the top falls gently, {hs:.0f} dB/oct, which is the voice's own fall)")
        add("modern_digital", 2 * gf, t)
        add(("tape", "vinyl"), 1 * gf, t)
        add("early_digital", 0.5 * gf, t)
        add(DISCS + ("am_broadcast",), -3 * gf, t + ", too wide for this carrier")
        add("film_tv", -1 * gf, t)
    elif hi <= 5500:
        add("acoustic_78", 2 * gd, hi_txt + how + ("; a recording horn passes about 0.2-4 kHz" if gd else gentle_disc), "origin")
        add("transcription_disc", 1.5 * gd, hi_txt + how + ("; an early disc cutter passes about 0.1-5 kHz" if gd else gentle_disc), "origin")
        add("am_broadcast", 1.5 * g, hi_txt + how + "; a line or an AM channel passes about 0.1-5 kHz", "origin")
        add("electrical_78", 1 * gd, hi_txt + how + ("" if gd else gentle_disc), "origin")
        add("film_tv", 1 * g, hi_txt + how, "origin")
        if steep:
            add(("modern_digital", "tape", "vinyl", "early_digital"), -1.5, hi_txt + how, "origin")
    else:
        add(("electrical_78", "transcription_disc"), 2 * gd,
            hi_txt + how + ("; a microphone and a disc give about 5-9 kHz" if gd else gentle_disc), "origin")
        add(("am_broadcast", "film_tv"), 1.5 * g, hi_txt + how, "origin")
        add("acoustic_78", -2 * g, hi_txt + ": above what a recording horn passes", "origin")
        add("tape", 0.5, hi_txt + ": low for tape, possible for a slow or worn one", "origin")
        if steep:
            add(("modern_digital", "vinyl", "early_digital"), -1, hi_txt + how, "origin")
    if disc_edge and hi <= 10000:
        specific.append("a steep top edge")
    ls = bw.get("low_slope_db_per_oct") or 0.0
    lo_txt = f"programme starts at {lo:.0f} Hz (-20 dB)"
    if lo >= 150:
        gl = 1.0 if ls >= 12 else 0.5
        add("acoustic_78", 2 * gl, lo_txt + (f", sharply ({ls:.0f} dB/oct)" if ls >= 12 else "") + ": no bass, as through a horn", "origin")
        add(("am_broadcast", "transcription_disc"), 0.5 * gl, lo_txt, "origin")
        add("modern_digital", -1 * gl, lo_txt + ": no bass", "origin")
    elif lo <= 130:
        add("acoustic_78", -1.5, lo_txt + ": more bass than a horn records", "origin")
    # --- noise floor
    if not fl["measurable"]:
        t = "no measurable noise floor"
        add("modern_digital", 2, t)
        add("early_digital", 1, t)
        add(OLD + ("tape", "vinyl"), -1.5, t + ": quieter than this carrier gets")
    elif not floor_known:
        pass                                                  # the programme never exposed it: no evidence either way
    elif snr < 35:
        t = f"steady noise floor only {snr:.0f} dB under the programme"
        add(DISCS, 1.5, t)
        add(("am_broadcast", "film_tv"), 1, t)
        add("tape", 0.5, t)
        add("modern_digital", -2.5, t)
        add("early_digital", -1, t)
        specific.append("a noise floor close under the programme")
    elif snr < 65:
        t = f"steady noise floor {snr:.0f} dB under the programme"
        add(("tape", "vinyl"), 1.5, t)
        add(OLD, 0.5, t + ": clean for this carrier (a good transfer, or some denoising)")
        add("modern_digital", -1, t)
    else:
        t = f"noise floor {snr:.0f} dB under the programme"
        add("modern_digital", 1.5, t)
        add("early_digital", 1, t)
    if floor_known and ceil > 12000 and hi < 10500:
        t = f"hiss runs to {ceil / 1000:.0f} kHz, far past the programme ({hi / 1000:.1f} kHz)"
        if gr.get("programme_in_band"):
            add("tape", 0, t + f", but that band's level follows the programme (corr {gr.get('noise_vs_programme')}): "
                               "not steady hiss laid over the source, so no evidence for tape", "generation")
        else:
            add("tape", 1.5, t + ": wide-band noise laid over a narrow source - tape hiss does this", "generation")
            add(DISCS + ("am_broadcast",), -0.5, t + "; a disc or line transfer usually stops with its programme", "generation")
    if (mono and hi < 12000 and gr.get("measurable") and (gr.get("noise_vs_programme") or 0) >= 0.6
            and (gr.get("noise_mod_db") or 0) >= 6):
        add("film_tv", 0.5, f"the noise above the programme rises and falls with it (corr {gr['noise_vs_programme']}): "
                            "grain or ground-noise modulation of an optical track~, or programme reaching the band", "origin")
    if fl.get("silent_share", 0) >= 0.02:
        t = f"{fl['silent_share'] * 100:.0f}% of the body is digital silence"
        add("modern_digital", 2, t)
        add(OLD + ("tape", "vinyl"), -2, t + ": an analogue carrier is never silent")
    # --- clicks: carrier crackle, or the performance's own transients?
    cbw, qr = ck.get("bandwidth_hz"), ck.get("quiet_vs_loud_rate")
    wide = bool(cbw and not bw["reaches_top"] and cbw > 1.5 * hi)
    with_prog = bool(qr is not None and qr < 0.5)
    # a disc's crackle is made at playback, so it can reach past a cutter's steep edge; with no steep edge
    # there is no band-limited carrier to put it on, and broadband ticks are as likely the performance's
    click_carrier = not (wide and (with_prog or not disc_edge)) and md.get("kind") != "sfx"
    if rate >= 0.1 and not click_carrier:
        why = ("this is a sound effect: sharp grains are the sound itself" if md.get("kind") == "sfx" else
               f"they reach {cbw / 1000:.1f} kHz, past the programme's {hi / 1000:.1f} kHz edge, "
               + ("and come with the playing" if with_prog else "which is no steep carrier edge")
               + ": as likely transients of the performance as a disc surface")
        add(DISCS + ("vinyl",), 0, f"{rate:.2f} clicks/s, not counted as crackle: {why}", "origin")
    elif rate >= 1.0:
        t = f"{rate:.1f} clicks/s"
        add(DISCS, 2, t + ": disc surface crackle", "origin")
        add("vinyl", 1, t, "origin")
        add(("tape", "modern_digital", "early_digital"), -2, t + ": this carrier does not crackle", "origin")
        specific.append("crackle")
    elif rate >= 0.1:
        t = f"{rate:.2f} clicks/s"
        add(("vinyl", "transcription_disc", "electrical_78"), 1, t + ": occasional ticks", "origin")
        add("acoustic_78", 0.5, t + ": occasional ticks", "origin")
        add("modern_digital", -1, t, "origin")
        specific.append("occasional ticks")
    else:
        t = f"{rate:.2f} clicks/s (none to speak of)"
        add(("modern_digital", "early_digital", "tape", "am_broadcast", "film_tv"), 0.5, t)
        add(DISCS, -0.5, t + ": a disc with no crackle has been de-clicked, or is not a disc")
    # --- rotation
    if rot_hz:
        t = f"surface noise repeats at {rot_hz:.2f} Hz = {rot_hz * 60:.0f} rpm ({rot.get('from')})"
        if 1.15 <= rot_hz <= 1.42:
            add(("acoustic_78", "electrical_78"), 3, t, "origin")
            add("transcription_disc", 1.5, t, "origin")
        elif 0.52 <= rot_hz <= 0.6:
            add("vinyl", 3, t, "origin")
            add("transcription_disc", 3, t + " (16-inch transcriptions ran at 33 1/3)", "origin")
        elif 0.7 <= rot_hz <= 0.8:
            add("vinyl", 2.5, t, "origin")
        add(("tape", "modern_digital", "early_digital", "am_broadcast"), -1.5,
            t + ": nothing turns once a revolution in this carrier", "origin")
        specific.append("a turning disc")
    # --- film perforations
    if spk.get("detected"):
        t = (f"a steady {spk['frame_rate_hz']:.3f} Hz x 1-4 line series ({spk.get('gauge~')}): a film transport's "
             f"perforations")
        add("film_tv", 3, t, "origin")
        add(("tape",) + DISCS, -1.5, t + ": no film runs through this carrier", "origin")
        specific.append("film perforations")
    # --- hum
    if hum["present"]:
        t = f"{hum['mains_hz']} Hz mains hum, {hum['harmonics']} harmonic(s), {hum['level_dbfs']} dBFS"
        exact = hum.get("speed_error_pct~") is None
        add(("am_broadcast", "electrical_78", "transcription_disc", "tape", "film_tv"), 0.5 if exact else 1,
            t + (": an electrical chain, though hum at exactly mains frequency can be the transfer's own" if exact
                 else ": an electrical chain"), "generation" if exact else "origin")
        add("modern_digital", -1, t)
        if not exact:
            t2 = (f"the hum sits {hum['offset_pct']:+.1f}% off {hum['mains_hz']} Hz: consistent with a recording made on "
                  "mains-powered gear and later played off-speed, if the hum came from mains during the recording")
            add(("electrical_78", "transcription_disc", "tape"), 1.5, t2, "origin")
            add("acoustic_78", -2, t2 + " (an acoustic recording has no mains in it)", "origin")
            add(("modern_digital", "am_broadcast"), -1, t2, "origin")
            specific.append("off-frequency hum")
        else:
            add("acoustic_78", 0, t + " at exactly mains frequency: this can be the transfer's hum, so it says "
                                      "nothing about the recording", "generation")
    # --- stereo
    if mono:
        add(OLD, 0.5, "mono")
    elif st["reading"] == "stereo":
        add(DISCS + ("am_broadcast",), -3, "true stereo: this carrier is mono")
        add("film_tv", -1.5, "true stereo")
        add(("modern_digital", "vinyl", "tape"), 0.5, "true stereo")
    # --- wow / flutter
    if wow_det:
        w = wf["wow"]
        t = f"wow {w['line_depth_pct']}% at {w['line_hz']} Hz"
        add(DISCS + ("vinyl", "tape"), 1, t + ": a turning or running mechanism", "origin")
        add("modern_digital", -1, t, "origin")
        specific.append("wow")
    # --- level control
    if gr.get("measurable") and gr["noise_vs_programme"] <= -0.4 and gr["noise_mod_db"] >= 4:
        add("am_broadcast", 1.5, f"noise rises {gr['noise_mod_db']} dB when the programme drops (corr "
                                 f"{gr['noise_vs_programme']}): automatic level control after the noise")
        specific.append("level riding")
    else:
        add("am_broadcast", -0.5, "no level riding measured (an AM chain's automatic gain lifts the noise in pauses)")
    dyn, clip = md["dynamics"], md["clipping"]
    if dyn.get("lufs_i") is not None and dyn["lufs_i"] >= -11 and clip["reading"] != "not clipped":
        t = (f"{dyn['lufs_i']} LUFS with {clip['near_peak_share'] * 100:.1f}% of samples within 1 dB of "
             f"{clip.get('near_peak_of') or 'the peak'}: a loud limited master")
        add("modern_digital", 2, t)
        add(OLD + ("vinyl", "tape"), -1, t)
    # --- digital traces, steady tones
    stage_after = bool(dg.get("prior_rate_hz~") and dg.get("cliff") and dg.get("ceiling_hz")
                       and hi < 0.8 * float(dg["ceiling_hz"]))
    if dg.get("prior_rate_hz~") and dg.get("cliff"):
        if stage_after:
            add("early_digital", 0, f"spectrum cliff at {dg['ceiling_hz']:.0f} Hz (a {dg['prior_rate_hz~']} Hz stage) far above "
                                    f"the programme's {hi / 1000:.1f} kHz edge: a step in this copy's history, not its carrier",
                "generation")
        else:
            add("early_digital", 2.5, f"spectrum cliff at {dg['ceiling_hz']:.0f} Hz: an earlier stage at {dg['prior_rate_hz~']} Hz")
    if dg.get("bits_used") and dg["bits_used"] < 16:
        add("early_digital", 2.5, f"only {dg['bits_used']} bits used")
    elif dg.get("bits_effective~"):
        add("early_digital", 2.5, f"only {dg['levels_used']} distinct sample values (~{dg['bits_effective~']} bits)")
    for t in md.get("tones", []):
        lab = t.get("label~") or ""
        near = t.get("near~") or ""
        if "video" in lab:
            add("film_tv", 3, f"steady {t['hz']:.0f} Hz tone ({t['prominence_db']} dB clear): {lab}", "generation")
            add(DISCS, -0.5, f"steady {t['hz']:.0f} Hz tone: a video stage in the chain", "generation")
            specific.append("a video line whistle")
        elif "video" in near:
            add("film_tv", 1, f"steady {t['hz']:.0f} Hz tone ({t['prominence_db']} dB clear), {near}: a video stage~, "
                              "added after any mechanical transport (it does not wobble)", "generation")
        if "AM" in lab:
            add("am_broadcast", 2, f"steady {t['hz']:.0f} Hz tone: {lab}", "generation")
            specific.append("an AM whistle")
        if "FM" in lab:
            add("tape", 0.5, f"steady {t['hz']:.0f} Hz tone: {lab}", "generation")

    scores = {k: sum(w for w, _, _ in v) for k, v in ev.items()}
    pos = {k: max(0.0, s) for k, s in scores.items()}
    tot = sum(v ** 2 for v in pos.values()) or 1.0
    ranked = sorted(CANDIDATES, key=lambda k: -scores[k])

    def cand(k):
        return {"medium~": CANDIDATES[k][0], "key": k, "share": r(pos[k] ** 2 / tot, 2), "score": r(scores[k], 1),
                "era": list(CANDIDATES[k][1]),
                "for": [t for w, t, _ in ev[k] if w > 0], "against": [t for w, t, _ in ev[k] if w < 0],
                "neutral": [t for w, t, _ in ev[k] if w == 0]}

    # --- the date the source states (title or description; a year in a transcript is too weak) rules out every
    # carrier that had ended before it: a 1962 speech cannot be on an electrical 78. It adds no weight to anyone;
    # the excluded candidates stay listed under `ruled_out`, shares stay shares of ALL the evidence
    yr = ctx.get("stated_year~")
    firm_year = yr if (yr and ctx.get("from") in ("title", "description")) else None
    gone = {k for k in CANDIDATES if firm_year and CANDIDATES[k][1][1] < firm_year}
    ruled_out = [dict(cand(k), why=f"ruled out by date: the source says {firm_year} ({ctx.get('from')}); this carrier "
                                   f"ended about {CANDIDATES[k][1][1]}")
                 for k in ranked[:3] if k in gone and scores[k] > 0]     # only those the reading would have named
    cands = [cand(k) for k in ranked if k not in gone and scores[k] > 0][:3]
    close = [c for c in cands if c["share"] >= 0.6 * cands[0]["share"]] if cands else []
    conf = "none" if not cands else "weak" if cands[0]["score"] < 3.5 else "fair"
    era = [min(c["era"][0] for c in close), max(c["era"][1] for c in close)] if close else None
    no_carrier = bool(cands and cands[0]["key"] in OLD + ("tape", "vinyl") and not specific)
    if conf == "weak" or no_carrier:
        era = None                                           # a weak reading names no era

    # --- origin carrier and last analogue generation, ranked on their own evidence (never a ruled-out carrier)
    def rank(tags):
        sc = {k: sum(w for w, _, tg in v if tg in tags) for k, v in ev.items() if k not in gone}
        k = max(sc, key=lambda q: sc[q])
        return k, sc[k], sc

    o_key, o_s, _ = rank(("origin", "both"))
    g_key, g_s, g_sc = rank(("generation", "both"))
    gen_only = {k: sum(w for w, _, tg in v if tg == "generation") for k, v in ev.items()}
    origin = ({"key": o_key, "medium~": CANDIDATES[o_key][0], "score": r(o_s, 1),
               "era": list(CANDIDATES[o_key][1])} if o_s > 0 else None)
    last_gen = None
    if g_key != o_key and g_s > 0 and gen_only.get(g_key, 0) - gen_only.get(o_key, 0) >= 1.0:
        last_gen = {"key": g_key, "medium~": CANDIDATES[g_key][0], "score": r(g_s, 1),
                    "for": [t for w, t, tg in ev[g_key] if w > 0 and tg == "generation"]}

    # --- processing after the carrier (not a medium: a layer on top of it)
    proc = []
    old = bool(cands and cands[0]["key"] in OLD and not no_carrier)
    if old:
        why = []
        if dn["missing_floor"]:
            why.append("narrow programme band with no measurable hiss around it")
        if floor_known and snr > 45:
            why.append(f"floor {snr:.0f} dB under the programme: quieter than an untouched disc or line")
        if (dn.get("gate_drop_db") or 0) >= 10:
            why.append(f"the floor in the pauses is {dn['gate_drop_db']} dB under the floor between the notes: "
                       "gated or expanded (a denoiser closing in the gaps)")
        if rate < 0.1 and any(c["key"] in DISCS for c in close):
            why.append(f"no crackle ({rate:.2f} clicks/s) on what reads as a disc: de-clicked")
        if (dn.get("swirl_excess_db") or 0) >= 5 and not gr.get("programme_in_band"):
            why.append(f"noise band flickers {dn['swirl_excess_db']} dB more than steady hiss (musical noise)")
        if floor_known and bw["high_20db_hz"] and ceil < bw["high_20db_hz"] * 1.25:
            why.append(f"the hiss stops with the programme ({ceil / 1000:.1f} kHz): low-passed after transfer")
        lvl = md.get("level") or {}
        sil = [f"{lvl[k]:.1f} s of digital silence {w} the programme" for k, w in
               (("lead_silence_s", "before"), ("tail_silence_s", "after")) if (lvl.get(k) or 0) >= 1.0]
        if sil:
            why.append(" and ".join(sil) + ": an analogue lead-in groove is never silent, so the ends were edited digitally")
        if why:
            only_lp = len(why) == 1 and "low-passed" in why[0]
            proc.append({"what~": "low-passed after transfer" if only_lp else "restored / denoised", "evidence": why,
                         "confidence": "medium" if len(why) >= 2 else "low"})
    if stage_after:
        art = "an" if str(dg["prior_rate_hz~"])[:2] in ("80", "11", "18") else "a"
        proc.append({"what~": f"{art} {dg['prior_rate_hz~']} Hz sample-rate stage in this copy's history",
                     "evidence": [f"a cliff at {dg['ceiling_hz']:.0f} Hz ({dg.get('cliff_drop_db')} dB) at that rate's Nyquist, "
                                  f"well above the programme's {hi / 1000:.1f} kHz edge"], "confidence": "medium"})
    if st["reading"] == "one source on two channels~" and old:
        proc.append({"what~": "mono made wide (pseudo-stereo or added stereo reverb)",
                     "evidence": [f"side {st['side_mid_db']} dB under mid, L/R correlation {st['corr']}, coherence "
                                  f"{st.get('coherence')}: the channels differ, but the carrier read above is mono"],
                     "confidence": "medium"})
    over = clip.get("over_full_scale_samples") or 0
    if clip["reading"] != "not clipped" and not old:
        if clip.get("clamped_by_decode~"):
            what = "loud limited master that overshoots full scale once lossy-coded"
            evd = [f"{clip['near_peak_share'] * 100:.2f}% of samples within 1 dB of the peak; the {clip['flat_runs']} flat "
                   "tops are a 16-bit decode's clamp, not the master's"]
        elif over and (cd.get("lossy") or (md.get("codec") or {}).get("lossy")):
            what = ("loud limited master that overshoots full scale once lossy-coded" if clip["reading"] == "limited~"
                    else "clipped / hard-limited master that overshoots full scale once lossy-coded")
            evd = [f"{clip['near_peak_share'] * 100:.2f}% of samples within 1 dB of {clip.get('near_peak_of') or 'the peak'}, "
                   f"{clip['flat_runs']} flat-topped runs, {over} samples over full scale and true peak {dyn.get('true_peak_dbtp')} dBTP in the float "
                   "decode: the overshoot is the codec's, not proof of clipping in the master"]
        else:
            what = "peak-limited master" if clip["reading"] == "limited~" else "clipped / hard-limited master"
            evd = [f"{clip['near_peak_share'] * 100:.2f}% of samples within 1 dB of the peak, {clip['flat_runs']} flat-topped runs"]
        proc.append({"what~": what, "evidence": evd, "confidence": "medium"})
    # --- delivery (measured facts about the file that was analysed)
    deliv = None
    if cd.get("codec"):
        deliv = {"codec": cd["codec"], "lossy": cd.get("lossy"), "bitrate_kbps": cd.get("bitrate_kbps"),
                 "note": "the last hop is a lossy stream of whatever the carrier was" if cd.get("lossy") else None}

    # --- what the source says about itself (no weight), and whether the reading can be from then
    conflict = None
    name = lambda c: c["medium~"].split(" (")[0]  # noqa: E731
    gone_txt = ", ".join(f"{name(c)}~ ({c['era'][0]}-{c['era'][1]})" for c in ruled_out)
    if ruled_out and not cands:
        no_carrier = True                                    # every carrier the audio points to had ended by then
        conflict = (f"the source says {firm_year} ({ctx.get('from')}); every carrier the audio points to had ended by "
                    f"then ({gone_txt}), so none is named: the band and floor are not read as a carrier")
    elif ruled_out:
        conflict = f"the source says {firm_year} ({ctx.get('from')}); ruled out by that date: {gone_txt}"
    elif yr and cands:
        span = era or cands[0]["era"]
        t0 = cands[0]
        fits = next((c for c in cands[1:] if c["era"][0] <= yr <= c["era"][1]), None)
        if span[0] <= yr <= span[1] and not t0["era"][0] <= yr <= t0["era"][1] and not no_carrier:
            conflict = (f"the source says {yr} ({ctx.get('from')}); the top read, {name(t0)}~ "
                        f"({t0['era'][0]}-{t0['era'][1]}), cannot be from then"
                        + (f"; the next, {name(fits)}~, can" if fits else ""))
        elif not span[0] <= yr <= span[1] and not no_carrier:
            what = (f"the carrier evidence reads {span[0]}-{span[1]}" if era else
                    f"the nearest carrier read, {name(cands[0])}~, belongs to {span[0]}-{span[1]}")
            conflict = (f"the source says {yr} ({ctx.get('from')}); {what}: "
                        + ("what is measured is probably a later transfer or the restoration, not the original carrier"
                           if yr < span[0] else "the reading may be wrong, or the date is not the recording's"))

    if ruled_out and not cands:
        conf = "weak"
        head = (f"no carrier named: every carrier the audio points to had ended before {firm_year}, the year the source "
                "states: modern or unknown~")
    elif cands and no_carrier:
        top = cands[0]
        head = (f"no carrier-specific evidence in the audio (no crackle, turning disc, steep edge, hum, film "
                f"perforations or whistle): modern or unknown~; the nearest old carrier, {name(top)}~, "
                f"rests on the band and floor alone")
    elif cands:
        top = cands[0]
        head = ("weak reading (little carrier evidence in the audio): " if conf == "weak" else "") + \
            f"{top['medium~']}~ ({top['share'] * 100:.0f}% of the evidence)"
        if len(cands) > 1 and cands[1]["share"] >= 0.6 * top["share"]:
            head += f", or {cands[1]['medium~']}~ ({cands[1]['share'] * 100:.0f}%)"
        if era:
            head += f"; carrier era ~{era[0]}-{era[1]}"
        if last_gen:
            head += f"; last analogue generation~: {name(last_gen)}"
    else:
        head = "unconfirmed: no candidate has evidence"
    if cands or ruled_out:
        if proc:
            head += "; then " + ", ".join(p["what~"] for p in proc) + "~"
        if deliv and deliv.get("lossy"):
            head += f"; delivered as {deliv['codec']} {deliv.get('bitrate_kbps') or '?'} kbps"
        if ruled_out and cands:
            # the excluded carriers are named in conflict~ and ruled_out, never in the headline
            head += (f" ({len(ruled_out)} older carrier{'s' if len(ruled_out) > 1 else ''} ruled out by the date the "
                     f"source states, {firm_year})")
        elif conflict and not ruled_out:
            head += f" ({conflict})"
    return {"inferred": True, "summary~": head, "confidence": conf, "candidates": cands, "ruled_out": ruled_out,
            "era~": era, "processing": proc, "delivery": deliv, "origin~": origin, "last_generation~": last_gen,
            "no_carrier~": bool(no_carrier or not cands),
            "carrier_specific": specific, "clicks_carrier~": bool(click_carrier and rate >= 0.1), "conflict~": conflict,
            "note": "A reading, not a measurement. It names the carriers the audio is consistent with; a careful "
                    "imitation of a carrier reads the same as the carrier, and a clean transfer hides it."}


def _read_info(folder: Path, source: dict) -> dict | None:
    """The yt-dlp sidecar (<name>.info.json) of the source, next to the breakdown or in out/_corpus."""
    from .util import read_json
    name = Path(str(source.get("filename") or source.get("path") or "")).stem
    if not name:
        return None
    for c in (folder / "work" / f"{name}.info.json", folder.parent / "_corpus" / f"{name}.info.json",
              Path(str(source.get("path") or "")).with_name(f"{name}.info.json")):
        try:
            if c.is_file():
                got = read_json(c)
                if isinstance(got, dict):
                    return got
        except OSError:
            continue
    return None


def analyse_breakdown(folder: Path | str, sr: int = SR) -> dict:
    """Convenience for the pipeline: analyse out/<slug> from its cached work/ files (read only). Also
    gathers the context~ (title, description, transcript years), the kind, the tuning offset (the
    pitch layer's track["tuning"] when present, else work/state.json mix.tuning_cents), the two keys an
    off-grid copy sits between (track tuning.speed_flag.key_between, else harmony.key.between) and the
    source file, whose float decode carries clipping and true peak."""
    from .util import read_json
    folder = Path(folder)
    work = folder / "work"
    stems: dict = {}
    for sub in ("bandit", "stems"):
        d = work / sub
        if d.is_dir():
            stems.update({p.stem: p for p in d.glob("*.wav")})
    state = read_json(work / "state.json", {}) or {}
    track = read_json(folder / "track.json", {}) or {}
    kind = track.get("kind") or (state.get("kind_hint") or {}).get("kind")
    tun = track.get("tuning")
    if isinstance(tun, dict):
        tun = next((tun[k] for k in ("cents", "tuning_cents", "offset_cents") if isinstance(tun.get(k), (int, float))), None)
    if not isinstance(tun, (int, float)):
        tun = (state.get("mix") or {}).get("tuning_cents")
    kb = ((track.get("tuning") or {}).get("speed_flag") or {}).get("key_between") \
        or (((track.get("harmony") or {}).get("key") or {}).get("between"))
    transcript = None
    wj = read_json(work / "words.json")
    if isinstance(wj, dict):
        transcript = " ".join(str(s.get("text", "")) for s in wj.get("segments") or [] if isinstance(s, dict))
    src = state.get("source") or {}
    ctx = source_context(src, _read_info(folder, src), transcript, kind)
    fsrc = None
    for c in ([folder.parent / "_corpus" / str(src["filename"])] if src.get("filename") else []) + \
            ([Path(str(src["path"]))] if src.get("path") else []):
        try:
            if c.is_file():
                fsrc = c
                break
        except OSError:
            continue
    return analyse(work / "master.wav", stems, sr, probe=state.get("probe"), context=ctx,
                   tuning_cents=tun, kind=kind, key_between=kb if isinstance(kb, list) else None, float_source=fsrc)
