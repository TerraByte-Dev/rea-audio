"""Clean targets: the cleanest thing rea-audio can know about each instrument's sound.

A rebuilt synth is fitted to a target and judged against it. Until now that target was sample.wav,
a one-shot cut from a Demucs stem: it carries whatever the separator left in it (other instruments,
smeared attacks, the sound before the hit). A patch fitted to that learns the dirt, and a judge that
compares against it rewards the dirt. This module makes a better target. A target is NEVER the
shipped instrument: it is what a rebuild is fitted to and scored against.

Three ideas, in order of how much they buy:

  1. STACKING (the big one).  An instrument plays many times. Its own sound repeats; what bleeds
     into it does not. Every hit of an instrument is cut from the stem, lined up on its true attack
     (cross-correlation, then a sub-sample fit against the running average), level-matched, and
     averaged with outliers clipped (per sample: values further than 2.5 robust sigmas from the
     median across hits are pulled in, then a weighted mean, hits with less left-over weighing more).
     What repeats survives; what does not falls by ~10*log10(N) dB. Each hit only counts up to the
     next hit in its own stem (its own next hit, or another instrument of that stem), so a hat that
     always follows the kick cannot become part of the kick. Hits whose left-over is 6 dB over the
     median hit's are dropped (another variant, a layered hit). The target starts at the foot of the
     sound's own rise (_start: what precedes the listed onset is not this sound, a late onset is
     repaired) and ends where the stack is no louder than its own noise (measured by building it from
     two disjoint halves of the hits), so neither pre-roll nor a separator's floor is in it.
     Not every sound repeats sample for sample (a noise snare, a detuned unison lead). So the target
     is two layers: the COHERENT part (the average above) plus a STOCHASTIC part: what the hits have
     in common only as a spectrum (per time-frequency bin: the median power of each hit's left-over,
     minus the floor measured where the instrument is not playing), given the phase of the cleanest
     hit. `coherent_share` says how much of the target is the first kind.
     Pitched instruments are stacked per pitch (notes with the same f0), and their sustained CYCLE is
     measured across all those notes (every period resampled to 2048 samples, rotated onto a common
     phase, median harmonic by harmonic): cycle.wav is the oscillator shape with the bleed averaged
     out over hundreds of periods.
  2. THE CLEANEST SINGLE INSTANCE.  Somewhere the instrument may play alone (a breakdown, an intro).
     Per hit: how far the rest of the mix sits under it (`alone_db`). The best one is cut from the
     MASTER itself when the rest is 20+ dB down (then no separator touched it at all), else from the
     stem. single.wav. One real recording, no averaging: the second opinion on the stack.
  3. A BETTER SEPARATOR.  runners/roformer.py runs BS-RoFormer SW (6 stems), htdemucs_ft and the
     MDX23C DrumSep (kick / snare / toms / hh / ride / crash out of a drums stem) in rea-audio's own
     torch env. The same stacking is then run on each separator's stems (pass 1: every separator,
     each instrument at its main pitch) and the separator is PICKED per instrument (_pick: stacks of
     hits that replay one recording first, then the least energy a single hit holds above what the
     hits share; a stem that lost the sound is out). Pass 2 stacks every pitch on the pick only.
     The instruments and their hits still come from the Demucs inventory (work/instruments.json).

A target can be WEAK (report "weak": the hits share almost nothing; use single.wav) or TILTED
("tilt_warning": its highs differ from a single hit's by 6+ dB: hits that differ in pitch or timing
average their harmonics away). report.json says so; a fitter must read those two flags.

What is measured (all reference-free: there is no clean original to compare with):

  single_hit_noise_db   one hit against what all hits share: left-over / shared, dB. Bleed AND honest
                        hit-to-hit variation; lower = hits are purer copies of one sound.
  stack_noise_db        the same for the finished stack, measured by building it twice from disjoint
                        halves of the hits and comparing (split-half). single - stack ~ 10*log10(N).
  noise_vs_stack_db     the old sample.wav (or the single instance) against the stack, as waveforms
                        (after alignment + gain): only meaningful when the sound replays.
  vs_stack / vs_single  compare(): the same as spectra over time, split into extra_db (what it holds
                        above the target: dirt) and missing_db (what it lacks). Works for any sound.
  pre_ms / pre_floor_db how long and how loud the sound BEFORE the attack is, against the hit.
  hit_pre_floor_db      the same per raw hit (median): what sits under a hit in the stem.
  inharmonic_db         pitched: energy between the harmonics / all energy over the sustained part
                        (only when the note is long enough to tell harmonics apart; the cycle's
                        between_harmonics_db is the same idea on two-period windows and always exists).
  highs_kept_db         share of energy above 5 kHz in the target against the median hit's: far
                        below 0 = the stack lost highs (or the highs were bleed).
  alone_db              the rest of the mix against the instrument over the cleanest single hit;
                        alone_spans_s lists where it plays alone for longer (a whole clean passage).
  separator proxies     per stem: its level where none of its instruments play but the mix is loud
                        (gap_floor_db), the flatness of that left-over, the low end of the melodic
                        stems at kick times that moves WITH the kick (kick_leak_db; low_at_kicks_db
                        is all the low end there, which may be a real low synth), highs in the bass
                        stem (bass_hf_db).

Layout (default root: REA_AUDIO_CLEAN_ROOT or <REA_AUDIO_TMP>/moon/clean; nothing is written into
the track's own folder):

    <root>/<slug>/stems/<separator>/<stem>.wav + separator.json      (separate())
    <root>/<slug>/<inst_id>/target.wav          the pick: best separator's stack, -1 dBFS, mono
                            target.<separator>.wav   one per separator that was stacked
                            single.wav          the cleanest single instance
                            pitch-<midi>.wav    per-pitch stacks (pitched instruments)
                            cycle.wav           one clean cycle, 2048 samples (pitched)
                            report.json         every number above, per separator
    <root>/<slug>/clean.json                    index + separator proxies

API:   targets(slug_dir) -> {inst_id: {"target", "single", "pitches": {midi: path}, "cycle", "report", "separator"}}
       compare(y, target) -> {"extra_db", "missing_db", ...}    a rebuild (or any sound) against a target
       measure(y, f0=None), noise_against(y, target), stack(...), cycle(...), separate(slug_dir, models)
CLI:   python -m rea_audio.clean separate <out/slug> [--models sw,htdemucs_ft,drumsep]
       python -m rea_audio.clean targets  <out/slug> [--separators demucs,sw,sw+drumsep] [--force]
       python -m rea_audio.clean table    <out/slug>

Setup for separate() (once; rea-audio's own torch env only, never PianoReel's):

    uv pip install --python <TORCH_PY> --no-deps audio-separator==0.49.1 beartype ml-collections absl-py
    uv pip install --python <TORCH_PY> --no-deps --target <REA_AUDIO_HOME>/envs/roformer-libs rotary-embedding-torch==0.6.5
    weights into <REA_AUDIO_MODELS>/roformer/: BS-Roformer-SW.ckpt + BS-Roformer-SW.yaml,
    MDX23C-DrumSep-aufr33-jarredou.ckpt + config_drumsep_mdx23c.yaml (URL: see WEIGHTS_URL)
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np

from . import config
from .util import SR, log, r, read_json, run_model, write_json, write_wav

VERSION = 1
PEAK = 10 ** (-1 / 20)
PRE = 0.05              # kept before each onset: where the floor under a hit is measured
ALIGN = 0.03            # onsets in hit_list wander by this much
CORR_WIN = 0.2          # hits are compared over their first 200 ms
COINCIDE = 0.015        # another instrument starting this close is the same event, not a limit
POOL = 64               # hits compared pair by pair to find the one the others match
MAX_STACK = 128         # hits averaged
MAX_SCAN = 400          # hits tried against the template
STFT_HITS = 32          # hits whose spectra feed the stochastic layer
R_MIN = 0.5             # a hit this alike to the template (waveform correlation) replays it
MIN_HITS = 3
CLIP_SIGMA = 2.5
NFFT, HOP = 1024, 128
MAX_PITCHES = 6
MIN_PITCH_NOTES = 4
CYCLE = 2048
SOLID_SHARE = 0.7       # a replayed stack with this much coherent energy is preferred over any 'varied' one
TILT_DB = 6.0
WEAK_DB = -3.0
PICK_TIE_DB = 1.0
PREFER = ["sw+drumsep", "sw", "htdemucs_ft", "demucs+drumsep", "demucs"]   # ties: measured order over the four eval songs
ALONE_DB = -20.0        # rest of the mix this far under the instrument: cut the single from the master
DRUM_ROLES = {"kick", "snare-clap", "snare", "clap", "hat", "ride-crash", "tom", "perc"}
DRUMSEP = {"kick": ["kick"], "snare-clap": ["snare"], "snare": ["snare"], "clap": ["snare"], "hat": ["hh"],
           "tom": ["toms"], "ride-crash": ["ride", "crash"]}
SIX = ["drums", "bass", "other", "vocals", "guitar", "piano"]
WEIGHTS_URL = "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/"
LICENCES = {
    "demucs": "htdemucs_6s: Demucs code MIT (Meta); weights released with it",
    "htdemucs_ft": "Demucs code MIT (Meta); weights released with it",
    "sw": "BS-RoFormer SW: network code MIT (lucidrains / ZFTurbo, vendored in audio-separator, MIT); the "
          "checkpoint is a community release (jarredou's 'fixed' upload): its Hugging Face card says licence "
          "'unknown', one third-party listing says CC-BY-NC-SA-4.0: personal / non-commercial use only",
    "drumsep": "MDX23C DrumSep (aufr33 + jarredou): network code MIT (ZFTurbo); checkpoint is a community "
               "release with NO stated licence: personal / research use only until one is",
}


def clean_root() -> Path:
    return Path(os.environ.get("REA_AUDIO_CLEAN_ROOT") or config.SCRATCH / "moon" / "clean")


def gpu_lock() -> Path:
    return Path(os.environ.get("REA_AUDIO_GPU_LOCK") or config.SCRATCH / "rea-gpu.lock")


# =========================================================================================== signal

def _hp(y: np.ndarray, sr: int = SR, hz: float = 5.0) -> np.ndarray:
    """Causal DC / drift removal (same rule as instruments._hp: nothing may ring before an attack)."""
    from scipy.signal import butter, sosfilt, sosfilt_zi
    if len(y) < 64:
        return (y - y.mean()).astype(np.float32)
    sos = butter(2, hz, btype="high", fs=sr, output="sos")
    x = y.astype(np.float64)
    out, _ = sosfilt(sos, x, zi=sosfilt_zi(sos) * x[0])
    return out.astype(np.float32)


def _band(y: np.ndarray, sr: int = SR, band=(40.0, 16000.0)) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt
    hi = min(band[1], sr / 2 * 0.95)
    sos = butter(2, [band[0], hi], btype="band", fs=sr, output="sos")
    return sosfiltfilt(sos, y.astype(np.float64)).astype(np.float32)


def load_mono(path: Path) -> np.ndarray:
    import soundfile as sf
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(f"{path}: {sr} Hz, expected {SR}")
    return _hp(y.mean(axis=1))


def _db(x: float) -> float:
    return float(10 * np.log10(max(float(x), 1e-20)))


def _shift(X: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Delay each row of X by d[i] samples (fractional; circular, so rows need margins)."""
    n = X.shape[-1]
    F = np.fft.rfft(X, axis=-1)
    k = np.arange(F.shape[-1])
    F *= np.exp(-2j * np.pi * k[None, :] * np.asarray(d, float)[:, None] / n)
    return np.fft.irfft(F, n, axis=-1)


def _parabola(c: np.ndarray, j: int) -> float:
    """Sub-sample position of the peak of c around index j."""
    if j <= 0 or j >= len(c) - 1:
        return float(j)
    a, b, d = c[j - 1], c[j], c[j + 1]
    den = a - 2 * b + d
    return float(j + (0.5 * (a - d) / den if abs(den) > 1e-12 else 0.0))


def _xcorr_lag(a: np.ndarray, tpl: np.ndarray, max_lag: int) -> tuple[float, float]:
    """(lag, r): a[lag:lag+len(tpl)] best matches tpl, lag in 0..2*max_lag (a is 2*max_lag longer).
    Normalised correlation; the lag is sub-sample."""
    n = len(tpl)
    N = 1 << int(np.ceil(np.log2(len(a) + n)))
    xc = np.fft.irfft(np.fft.rfft(a, N) * np.conj(np.fft.rfft(tpl, N)), N)[: 2 * max_lag + 1]
    cs = np.concatenate([[0.0], np.cumsum(a.astype(np.float64) ** 2)])
    e = np.sqrt(np.maximum(cs[n:n + 2 * max_lag + 1] - cs[: 2 * max_lag + 1], 1e-18))
    c = xc / (e * (np.linalg.norm(tpl) + 1e-12))
    j = int(np.argmax(c))
    return _parabola(c, j), float(c[j])


def _stft(x: np.ndarray) -> np.ndarray:
    from scipy.signal import stft
    return stft(x, fs=SR, nperseg=NFFT, noverlap=NFFT - HOP, boundary="zeros", padded=True)[2]


def _istft(X: np.ndarray, n: int) -> np.ndarray:
    from scipy.signal import istft
    y = istft(X, fs=SR, nperseg=NFFT, noverlap=NFFT - HOP, boundary=True)[1]
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def _attack(y: np.ndarray, sr: int = SR, frac: float = 0.1) -> int:
    """First sample where the 1 ms envelope reaches `frac` of its maximum."""
    w = max(1, int(0.001 * sr))
    env = np.sqrt(np.convolve(y.astype(np.float64) ** 2, np.ones(w) / w, mode="same"))
    m = env.max()
    return int(np.argmax(env >= m * frac)) if m > 0 else 0


def _onset(y: np.ndarray, sr: int = SR) -> int:
    """Where the hit starts, for a one-shot that may sit on a floor: the envelope's first pass
    through half its maximum, walked back down the rise until it stops falling or is under 10%."""
    w = max(1, int(0.001 * sr))
    env = np.sqrt(np.convolve(np.asarray(y, np.float64) ** 2, np.ones(w) / w, mode="same"))
    m = env.max()
    if m <= 0:
        return 0
    i = int(np.argmax(env >= 0.5 * m))
    step = max(1, w // 2)
    while i - step >= 0 and env[i] > 0.1 * m and env[i - step] < env[i]:
        i -= step
    return i


def _start(y: np.ndarray, hint: int, sr: int = SR) -> int:
    """Where a hit cut around its listed onset (`hint`) really starts.
    Walk back from the listed onset down the level to the first place it stops falling, at most
    30 ms: the foot of this sound's own rise. (The level is the analytic-signal envelope smoothed over
    3 ms: an RMS window ripples on a 60 Hz sub and would stop the walk inside the attack.) A late onset detection is repaired that way,
    and whatever came before that foot (the kick that precedes every sub hit) is not this sound.
    If the level does not fall going back (a legato note, a hit on the previous hit's tail), the
    listed onset stands. When the foot is quiet (under 10% of the attack), the start then moves
    forward to where the sound clears it (3% of the attack's peak, and 2.5x the foot's level):
    leading silence and the stack's own noise floor are not sound."""
    y = np.asarray(y, np.float64)
    hint = int(np.clip(hint, 0, max(0, len(y) - 1)))
    from scipy.signal import hilbert
    w3, w1 = max(1, int(0.003 * sr)), max(1, int(0.001 * sr))
    a0, a1 = max(0, hint - int(0.12 * sr)), min(len(y), hint + int(0.12 * sr))      # a window is enough, and cheap
    env = np.zeros(len(y))
    env[a0:a1] = np.convolve(np.abs(hilbert(y[a0:a1])), np.ones(w3) / w3, mode="same")
    pk = float(env[hint: hint + int(0.03 * sr) + 1].max())
    if pk <= 0:
        return hint
    j, lo = hint, max(0, hint - int(0.03 * sr))
    while j - w1 >= lo and env[j - w1] <= env[j] * 1.02:
        j -= w1
    if env[j] >= 0.1 * pk:
        return j
    e1 = np.sqrt(np.convolve(y ** 2, np.ones(w1) / w1, mode="same"))
    p1 = float(e1[j: hint + int(0.03 * sr) + 1].max())
    over = e1[j:] >= max(0.03 * p1, 2.5 * float(env[j]))
    return j + int(np.argmax(over)) if over.any() else j


def _finish(y: np.ndarray, sr: int = SR, floor_db: float = 45.0, lead_ms: float = 2.0, hint: int | None = None) -> np.ndarray:
    """Start 2 ms before the attack (_start() when the listed onset is known, else the first sample at
    3% of the peak), end where the level stays 45 dB under the peak (the rule instruments._trim
    uses), 10 ms fade, peak -1 dBFS."""
    y = np.asarray(y, np.float64)
    if not len(y) or np.abs(y).max() <= 0:
        return np.zeros(0, np.float32)
    a = _start(y, hint, sr) if hint is not None else _attack(y, sr, 0.03)
    a = max(0, a - int(lead_ms / 1000 * sr))
    y = y[a:]
    hop = int(0.005 * sr)
    n = len(y) // hop
    if n >= 4:
        env = 10 * np.log10(np.mean(y[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-20)
        live = np.where(env > env.max() - floor_db)[0]
        y = y[: min(len(y), (int(live[-1]) + 2) * hop)]
    f = min(len(y) // 4, int(0.01 * sr))
    y = y.copy()
    if f > 1:
        y[-f:] *= np.linspace(1, 0, f)
        y[: min(f, int(0.001 * sr))] *= np.linspace(0, 1, min(f, int(0.001 * sr)))
    pk = np.abs(y).max()
    return (y / pk * PEAK).astype(np.float32) if pk > 0 else y.astype(np.float32)


# =========================================================================================== stacking

def stack(y: np.ndarray, times, limits, L: float, floor: np.ndarray | None = None, percussive: bool = True,
          yb: np.ndarray | None = None, sr: int = SR) -> dict | None:
    """Align and average the hits of one instrument (see the module docstring).

    y        the stem (mono, DC removed)
    times    onset of every hit, seconds
    limits   per hit: seconds after its onset during which it is alone in its stem
    L        longest sound to keep, seconds
    floor    power per STFT bin of what this stem holds when its instruments are silent (pitched
             sounds); a percussive sound uses what sits just before its own attacks instead
    Returns None when fewer than MIN_HITS hits can be used.
    """
    times = np.asarray(times, float)
    limits = np.clip(np.asarray(limits, float), 0.03, L)
    if yb is None:
        yb = _band(y, sr)
    pre, ml = int(PRE * sr), int(ALIGN * sr)
    n = pre + int(L * sr)
    base = np.round(times * sr).astype(int) - pre                 # window start per hit (before alignment)
    ok = np.where((base - ml - 8 >= 0) & (base + n + ml + 8 <= len(y)))[0]
    if len(ok) < MIN_HITS:
        return None
    if len(ok) > MAX_SCAN:                                        # an even spread, the longest-alone hits first
        ok = ok[np.sort(np.argsort(-limits[ok], kind="stable")[:MAX_SCAN])]
    cw = int(min(CORR_WIN, max(0.03, float(np.median(limits[ok])))) * sr)
    a0 = pre - int(0.005 * sr)                                    # comparison window: 5 ms before the onset on

    # ---- 1. the hit the others match: pairwise, at a quarter of the rate
    dec = 4
    pool = ok[np.sort(np.argsort(-limits[ok], kind="stable")[:POOL])]
    k = len(pool)
    seg = lambda i, lo, ln: yb[base[i] + lo: base[i] + lo + ln].astype(np.float64)
    W = np.array([seg(i, a0 - ml, cw + 2 * ml)[::dec] for i in pool])
    W -= W.mean(axis=1, keepdims=True)
    mld, nbd = ml // dec, cw // dec
    A = W[:, mld:mld + nbd]
    N = 1 << int(np.ceil(np.log2(W.shape[1] + nbd)))
    FW, FA = np.fft.rfft(W, N), np.conj(np.fft.rfft(A, N))
    cs = np.concatenate([np.zeros((k, 1)), np.cumsum(W ** 2, axis=1)], axis=1)
    win = np.sqrt(np.maximum(cs[:, nbd:nbd + 2 * mld + 1] - cs[:, : 2 * mld + 1], 1e-18))
    na = np.linalg.norm(A, axis=1) + 1e-12
    C = np.zeros((k, k))
    for i in range(k):
        C[i] = (np.fft.irfft(FW * FA[i][None, :], N)[:, : 2 * mld + 1] / (win * na[i])).max(axis=1)
    m = int(np.argmax(np.clip(C, 0, None).sum(axis=1)))
    tpl = seg(pool[m], a0, cw)
    tpl -= tpl.mean()
    friends = int((C[m] >= R_MIN).sum()) - 1
    # one in twelve of the compared hits replaying the same recording is a variant worth stacking on
    # its own (a snare-clap cluster holds several sounds; the one that repeats is the clean target)
    replayed = friends + 1 >= max(MIN_HITS, int(np.ceil(k / 12)))

    # ---- 2. every hit against the template (waveform when it replays, else the attack envelope)
    def env_of(x):
        w = int(0.003 * sr)
        return np.sqrt(np.convolve(x ** 2, np.ones(w) / w, mode="same"))

    lag = np.zeros(len(ok))
    rr = np.zeros(len(ok))
    for it in range(3 if replayed else 2):
        t_use = tpl if replayed else env_of(tpl) if it == 0 else tpl_env
        for q, i in enumerate(ok):
            a = seg(i, a0 - ml, cw + 2 * ml)
            a = a - a.mean() if replayed else env_of(a - a.mean())
            lg, rv = _xcorr_lag(a, t_use, ml)
            lag[q], rr[q] = lg - ml, rv
        thr = R_MIN if replayed else float(np.median(rr)) - 0.15
        mem = np.where(rr >= thr)[0]
        if len(mem) < MIN_HITS:
            mem = np.argsort(-rr)[:MIN_HITS]
        mem = mem[np.argsort(-rr[mem])][:MAX_STACK]
        # the template for the next round: mean of the members, aligned (integer here, exact below)
        Z = np.array([seg(ok[q], a0 + int(round(lag[q])), cw) for q in mem])
        Z -= Z.mean(axis=1, keepdims=True)
        if replayed:
            g = (Z @ tpl) / (tpl @ tpl + 1e-18)
            Z = Z[g > 0] / g[g > 0][:, None]
            tpl = Z.mean(axis=0) if len(Z) else tpl
        else:
            E = np.array([env_of(z) for z in Z])
            E /= np.maximum(np.sqrt(np.mean(E ** 2, axis=1, keepdims=True)), 1e-12)
            tpl_env = np.median(E, axis=0)
    mem = mem[np.argsort(-rr[mem])]
    hit = ok[mem]

    # ---- 3. cut the members at full length, sub-sample aligned, level-matched
    whole = np.floor(lag[mem]).astype(int)
    frac = lag[mem] - whole
    mg = 8
    X = np.array([y[base[i] + w - mg: base[i] + w + n + mg].astype(np.float64) for i, w in zip(hit, whole)])
    X = _shift(X, -frac)[:, mg:mg + n] if replayed else X[:, mg:mg + n]
    if replayed:
        ref = X[:, a0:a0 + cw].mean(axis=0)
        g = (X[:, a0:a0 + cw] @ ref) / (ref @ ref + 1e-18)
    else:
        g = np.sqrt(np.mean(X[:, a0:a0 + cw] ** 2, axis=1))
    keep = g > 0.2 * np.median(g[g > 0]) if (g > 0).any() else np.ones(len(g), bool)
    if keep.sum() >= MIN_HITS:
        X, g, hit, mem = X[keep], g[keep], hit[keep], mem[keep]
    X /= np.maximum(g, 1e-12)[:, None]
    K = len(X)
    lim = np.minimum(pre + (limits[hit] * sr).astype(int), n)
    V = np.arange(n)[None, :] < lim[:, None]

    def combine(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sigma-clipped weighted mean over the given member rows -> (signal, weights)."""
        Xm = np.where(V[rows], X[rows], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # all-NaN columns: nobody is valid there
            med = np.nanmedian(Xm, axis=0)
            sig = 1.4826 * np.nanmedian(np.abs(Xm - med), axis=0)
        med = np.nan_to_num(med)
        sig = np.nan_to_num(sig)
        res = np.where(V[rows], X[rows] - med, 0.0)[:, a0:a0 + cw]
        w = 1.0 / (np.mean(res ** 2, axis=1) + 1e-9 * np.mean(med[a0:a0 + cw] ** 2) + 1e-18)
        w = np.minimum(w, 4 * np.median(w))
        Xc = np.clip(np.nan_to_num(Xm), med - CLIP_SIGMA * sig - 1e-12, med + CLIP_SIGMA * sig + 1e-12)
        ww = w[:, None] * V[rows]
        den = ww.sum(axis=0)
        return np.where(den > 0, (ww * Xc).sum(axis=0) / np.maximum(den, 1e-18), 0.0), w

    xc, w = combine(np.arange(K))
    # hits that are not this sound (another variant, a layered hit, a mis-detection): their left-over
    # is 6+ dB over the median hit's. Dropped while at least half the hits (and MIN_HITS) stay.
    cmp_ = slice(pre, pre + cw)
    res_j = np.array([np.sum(np.where(V[j, cmp_], X[j, cmp_] - xc[cmp_], 0.0) ** 2) /
                      (np.sum(np.where(V[j, cmp_], xc[cmp_], 0.0) ** 2) + 1e-18) for j in range(K)])
    good = res_j <= 4 * np.median(res_j)
    dropped = int(K - good.sum())
    if replayed and dropped and good.sum() >= max(MIN_HITS, K // 2):
        X, V, lim, hit, mem, g = X[good], V[good], lim[good], hit[good], mem[good], g[good]
        K = len(X)
        xc, w = combine(np.arange(K))
    else:
        dropped = 0
    nv = V.sum(axis=0)
    need = min(MIN_HITS, K)
    alive = nv >= need
    end = int(np.argmin(alive)) if not alive.all() else n
    end = max(end, pre + int(0.03 * sr))
    cut_by = "other hits in its stem" if end < n else "its own length"
    # the stack built twice, from disjoint halves of the hits: their difference is the stack's own noise
    halves = (combine(np.arange(0, K, 2))[0], combine(np.arange(1, K, 2))[0]) if K >= 2 * MIN_HITS else None
    if halves is not None and replayed and K >= 12:
        # the sound is over where the stack is no louder than its own noise (under 1.5x its power) for
        # 30 ms: what follows in the average is the separator's floor, not a tail. Not on fewer than
        # 12 hits: there the 'noise' is mostly honest difference between a few hits.
        fr = int(0.01 * sr)
        nfr = (end - pre) // fr
        if nfr >= 6:
            sig = np.mean(xc[pre:pre + nfr * fr].reshape(nfr, fr) ** 2, axis=1)
            nse = np.mean((halves[0] - halves[1])[pre:pre + nfr * fr].reshape(nfr, fr) ** 2, axis=1) / 4
            low = sig < 1.5 * nse
            run = np.where(low[:-2] & low[1:-1] & low[2:] & (np.arange(nfr - 2) > int(np.argmax(sig))))[0]
            if len(run) and pre + int(run[0]) * fr < end:
                end = max(pre + int(run[0]) * fr, pre + int(0.03 * sr))
                cut_by = "the stack's own noise floor"
    xc[end:] = 0.0
    fo = min(int(0.005 * sr), end - pre)       # 5 ms out: a hard cut is a click, and it would be measured as highs
    xc[end - fo:end] *= np.linspace(1.0, 0.0, fo)
    neff = float(w.sum() ** 2 / (w ** 2).sum())

    # ---- 4. what one hit holds beyond the shared part, and what is left of it in the stack
    span = slice(pre, min(end, pre + max(cw, int(0.5 * sr))))
    e_c = float(np.sum(xc[span] ** 2)) + 1e-18
    per_hit = np.array([np.sum(np.where(V[j, span], X[j, span] - xc[span], 0.0) ** 2) /
                        (np.sum(np.where(V[j, span], xc[span], 0.0) ** 2) + 1e-18) for j in range(K)])
    out = {"hits": K, "scanned": int(len(ok)), "outliers_dropped": dropped, "mode": "replayed" if replayed else "varied",
           "corr": r(float(np.mean(rr[mem])), 3), "n_eff": r(neff, 1),
           "single_hit_noise_db": r(_db(np.median(per_hit)), 1), "predicted_gain_db": r(_db(neff), 1)}
    if halves is not None:
        xa, xb = halves
        half_noise = float(np.sum((xa[span] - xb[span]) ** 2)) / 4      # noise power of the full stack
        out["stack_noise_db"] = r(_db(half_noise / (float(np.sum(((xa[span] + xb[span]) / 2) ** 2)) + 1e-18)), 1)
    # the floor under a raw hit: 40..10 ms before the attack against the hit's loudest 10 ms
    pk = np.array([np.max(np.convolve(X[j, pre:pre + cw] ** 2, np.ones(441) / 441, mode="valid")) for j in range(K)])
    pf = np.mean(X[:, pre - int(0.04 * sr): pre - int(0.01 * sr)] ** 2, axis=1)
    out["hit_pre_floor_db"] = r(_db(np.median(pf / (pk + 1e-18))), 1)

    # ---- 5. the stochastic layer
    sel = np.argsort(-w)[:STFT_HITS]
    Xc_f = _stft(xc)
    T = Xc_f.shape[1]
    fc = np.arange(T) * HOP                                   # frame centres (boundary="zeros" pads NFFT/2)
    S = np.array([_stft(X[j]) for j in sel])
    P_full = np.abs(S) ** 2
    S = S - Xc_f[None]
    Vf = (fc[None, :] + NFFT // 2) <= lim[sel][:, None]
    P = np.abs(S) ** 2
    Pm = np.where(Vf[:, None, :], P, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p_res = np.nanmedian(Pm, axis=0) / np.log(2)
    p_res = np.where(Vf.sum(axis=0)[None, :] >= need, np.nan_to_num(p_res), 0.0)
    if percussive or floor is None:
        pre_fr = np.where((fc >= NFFT // 2) & (fc + NFFT // 2 <= pre - int(0.005 * sr)))[0]
        fl = (np.median(np.abs(S[:, :, pre_fr] + Xc_f[None][:, :, pre_fr]) ** 2, axis=(0, 2)) / np.log(2)
              if len(pre_fr) and percussive else np.zeros(Xc_f.shape[0]))
        floor_from = "what sits just before the attacks" if percussive else "not measured"
    else:
        gmed = float(np.median(g))
        fl = np.asarray(floor, float) / max(gmed ** 2, 1e-18)
        floor_from = "the stem where its instruments are silent"
    s_res = np.maximum(p_res - fl[:, None], 0.0)
    s_res[:, fc >= end] = 0.0
    jr = int(np.argmax(np.minimum(lim[sel], end) + 1e-3 * w[sel] / w.max()))
    Rr = S[jr]
    G = np.minimum(np.sqrt(s_res / (np.abs(Rr) ** 2 + 1e-18)), 2.0) * Vf[jr][None, :]
    post = fc >= pre
    e_coh = float(np.sum(np.abs(Xc_f[:, post]) ** 2))
    e_sto = float(np.sum((G[:, post] * np.abs(Rr[:, post])) ** 2))
    # one hit against the target's own spectrogram: energy a hit holds ABOVE it (works for sounds that
    # do not repeat sample for sample; pure noise bottoms out near -4 dB)
    p_t = np.abs(Xc_f) ** 2 + s_res
    live = (fc >= pre) & (fc < end)
    ex = [np.sum(np.where(Vf[q][None, live], np.maximum(P_full[q][:, live] - p_t[:, live], 0.0), 0.0)) /
          (np.sum(np.where(Vf[q][None, live], p_t[:, live], 0.0)) + 1e-30) for q in range(len(sel))]
    out["single_hit_excess_db"] = r(_db(np.median(ex)), 1)
    # did the averaging keep the highs? share of energy above 5 kHz in the target against the median
    # hit's (a stack that is misaligned by a fraction of a sample loses them; bleed up there goes too)
    hi = np.fft.rfftfreq(NFFT, 1 / sr) >= 5000
    p_tt = np.abs(Xc_f + G * Rr) ** 2
    sh_t = float(p_tt[hi][:, live].sum() / (p_tt[:, live].sum() + 1e-30))
    sh_h = float(np.median([np.where(Vf[q][None, live], P_full[q][:, live], 0.0)[hi].sum() /
                            (np.where(Vf[q][None, live], P_full[q][:, live], 0.0).sum() + 1e-30) for q in range(len(sel))]))
    out["highs_share_db"] = r(_db(sh_t), 1)
    out["highs_kept_db"] = r(_db(sh_t / (sh_h + 1e-30)), 1)
    full = _istft(Xc_f + G * Rr, n)
    full[end:] = 0.0
    out.update(coherent_share=r(e_coh / (e_coh + e_sto + 1e-18), 3), floor_from=floor_from,
               ref_hit_s=r(float(times[hit[sel[jr]]]), 3), tail_ends_ms=r((end - pre) / sr * 1000, 0),
               tail_cut_by=cut_by)
    out["target"] = _finish(full, sr, hint=pre)
    out["coherent"] = _finish(xc, sr, hint=pre)
    out["_aligned"] = (X, V, pre, end, hit, w)
    return out


# =========================================================================================== cycle

def cycle(notes: list[np.ndarray], f0: float, sr: int = SR, per_note: int = 24, _depth: int = 0) -> dict | None:
    """One clean cycle from many notes of one pitch: windows of two periods are resampled to
    2 * CYCLE samples, rotated onto a common phase (circular cross-correlation), and combined
    harmonic by harmonic: mean power minus the floor measured between the harmonics, phase of the
    coherent mean."""
    cyc = []
    f0s = []
    for x in notes:
        x = np.asarray(x, np.float64)
        p0 = sr / f0
        if len(x) < 4 * p0:
            continue
        seg = x[: min(len(x), 16384)]
        seg = seg - seg.mean()
        N = 1 << int(np.ceil(np.log2(2 * len(seg))))
        ac = np.fft.irfft(np.abs(np.fft.rfft(seg, N)) ** 2, N)[: len(seg)]
        lo, hi = int(p0 / 1.09), min(len(seg) - 2, int(np.ceil(p0 * 1.09)))
        if hi <= lo + 1 or ac[0] <= 0:
            continue
        j = lo + int(np.argmax(ac[lo:hi + 1]))
        if ac[j] < 0.3 * ac[0]:
            continue
        p = _parabola(ac, j)
        nc = int((len(x) - 2) // p)
        if nc < 3:
            continue
        f0s.append(sr / p)
        ph = np.arange(2 * CYCLE) / CYCLE * p
        for c in np.unique(np.linspace(0, nc - 2, min(nc - 1, per_note)).astype(int)):
            cyc.append(np.interp(c * p + ph, np.arange(len(x)), x))
    if len(cyc) < 4:
        return None
    Cy = np.array(cyc)
    Cy -= Cy.mean(axis=1, keepdims=True)
    Cy /= np.maximum(np.sqrt(np.mean(Cy ** 2, axis=1, keepdims=True)), 1e-12)
    # two periods per window: the even bins are the harmonics, the odd bins lie BETWEEN them and hold
    # only what is not this note (bleed, noise): the floor to take off each harmonic
    H = np.fft.rfft(Cy, axis=1)                      # (cycles, CYCLE + 1)
    kk = np.arange(H.shape[1])
    kmax = int(min(CYCLE // 2 - 1, sr / 2 / max(float(np.median(f0s)), 1.0)))
    even = np.zeros(H.shape[1], bool)
    even[2:2 * kmax + 1:2] = True
    ref = np.where(even, H[int(np.argmax(np.abs(H[:, 2])))], 0)
    for _ in range(3):
        xc = np.fft.irfft(H * np.conj(ref)[None, :], 2 * CYCLE, axis=1)[:, :CYCLE]
        tau = np.argmax(xc, axis=1)
        Ha = H * np.exp(2j * np.pi * kk[None, :] * tau[:, None] / (2 * CYCLE))     # undo each window's delay
        ref = np.where(even, Ha.mean(axis=0), 0)
    P = np.mean(np.abs(Ha) ** 2, axis=0)
    hk = 2 * np.arange(1, kmax + 1)
    floor = 0.5 * (P[hk - 1] + P[np.minimum(hk + 1, len(P) - 1)])
    mean = Ha.mean(axis=0)[hk]
    mag = np.sqrt(np.maximum(P[hk] - floor, 0.0))
    coh = float(np.sum(np.abs(mean) ** 2) / (np.sum(P[hk]) + 1e-18))
    # the listed pitch is often an octave low (the pitch tracker's half-frequency error): then only
    # every second harmonic holds anything, and the real cycle is half as long
    odd, evn = float(np.sum(mag[0::2] ** 2)), float(np.sum(mag[1::2] ** 2))
    if _depth < 2 and kmax >= 4 and odd < 0.03 * evn:
        up = cycle(notes, 2 * float(np.median(f0s)), sr, per_note, _depth + 1)
        if up:
            up["octave_raised"] = up.get("octave_raised", 0) + 1
            return up
    spec = np.zeros(CYCLE // 2 + 1, complex)
    spec[1:kmax + 1] = mag * np.exp(1j * np.angle(mean))
    wav = np.fft.irfft(spec, CYCLE)
    pk = np.abs(wav).max()
    h = 20 * np.log10(mag[:32] / (mag[:32].max() + 1e-18) + 1e-9)
    return {"cycle": (wav / pk * PEAK).astype(np.float32) if pk > 0 else wav.astype(np.float32),
            "cycles": int(len(Cy)), "notes": int(len(f0s)), "f0": r(float(np.median(f0s)), 2),
            "coherence": r(coh, 3), "between_harmonics_db": r(_db(float(np.sum(floor)) / (float(np.sum(P[hk])) + 1e-18)), 1),
            "bleed_drop_db": r(_db(len(Cy)), 1), "harmonics_db": [r(float(v), 1) for v in h]}


# =========================================================================================== measures

def measure(y: np.ndarray, sr: int = SR, f0: float | None = None) -> dict:
    """Reference-free numbers of one one-shot (see module docstring)."""
    y = np.asarray(y, np.float64)
    if len(y) < int(0.01 * sr) or np.abs(y).max() <= 0:
        return {"length_ms": r(len(y) / sr * 1000, 0)}
    a = _onset(y, sr)
    w = int(0.01 * sr)
    env = np.convolve(y ** 2, np.ones(w) / w, mode="valid")
    pk = float(env.max())
    out = {"length_ms": r(len(y) / sr * 1000, 0), "pre_ms": r(a / sr * 1000, 1)}
    b = a - int(0.002 * sr)
    out["pre_floor_db"] = r(_db(np.mean(y[:b] ** 2) / pk), 1) if b >= int(0.003 * sr) else None
    if f0 and f0 > 20:
        s0, s1 = a + int(0.03 * sr), len(y) - int(0.01 * sr)
        if s1 - s0 >= max(2048, int(6 * sr / f0)):
            seg = y[s0:s1]
            nf = 1 << int(np.floor(np.log2(min(len(seg), 16384))))
            hop = nf // 4
            fr = np.array([seg[i:i + nf] * np.hanning(nf) for i in range(0, len(seg) - nf + 1, hop)])
            Pw = (np.abs(np.fft.rfft(fr, axis=1)) ** 2).mean(axis=0)
            f = np.fft.rfftfreq(nf, 1 / sr)
            # refine f0 on the spectrum's own comb, then count what lies between the teeth
            best, bf = -1.0, f0
            for c in f0 * 2 ** (np.linspace(-0.7, 0.7, 57) / 12):
                hk = np.arange(1, int(min(sr / 2 * 0.9, 12000) / c) + 1) * c
                idx = np.round(hk / (sr / nf)).astype(int)
                v = float(Pw[idx[idx < len(Pw)]].sum())
                if v > best:
                    best, bf = v, c
            if 2.5 * sr / nf > bf / 4:           # the window cannot tell the harmonics apart: no number
                return out
            width = np.maximum(0.03 * np.arange(1, int(sr / 2 / bf) + 1) * bf, 2.5 * sr / nf)
            hk = np.arange(1, len(width) + 1) * bf
            on = np.zeros(len(f), bool)
            for h, wd in zip(hk, width):
                on |= np.abs(f - h) <= wd
            band = (f >= 0.5 * bf) & (f <= min(sr / 2 * 0.9, 16000))
            out["inharmonic_db"] = r(_db(Pw[band & ~on].sum() / (Pw[band].sum() + 1e-30)), 1)
            out["f0"] = r(bf, 2)
    return out


def noise_against(y: np.ndarray, tpl: np.ndarray, sr: int = SR) -> float | None:
    """Energy in y that tpl does not have, relative to tpl, dB, after alignment and a best-fit gain
    (over the first 500 ms they share)."""
    y, tpl = np.asarray(y, np.float64), np.asarray(tpl, np.float64)
    ml = int(0.08 * sr)
    n = min(len(tpl), len(y), int(0.5 * sr))
    if n < int(0.02 * sr):
        return None
    t = tpl[:n]
    a = np.concatenate([np.zeros(ml + 4), y, np.zeros(ml + n + 4)])       # a[4 + ml + i] = y[i]
    lg, _ = _xcorr_lag(a[4:], t, ml)
    w = int(np.floor(lg))
    seg = _shift(a[None, w: w + n + 8], np.array([-(lg - w)]))[0, 4:4 + n]
    g = float(seg @ t) / (float(t @ t) + 1e-18)
    if g <= 0:
        return None
    return r(_db(np.sum((seg - g * t) ** 2) / (g * g * float(t @ t) + 1e-18)), 1)


def compare(y: np.ndarray, target: np.ndarray, sr: int = SR) -> dict | None:
    """A sound against a clean target, as spectra over time (so it works for sounds that never repeat
    sample for sample): both as power in 28 log-spaced bands x 12 ms frames, lined up on their
    envelopes, levels matched on the cells where both are strong.
      extra_db    energy y holds ABOVE the target, relative to the target  (dirt: bleed, pre-roll)
      missing_db  energy the target holds above y, relative to the target  (what y lacks)
    Two clean copies of one sound sit near -15 dB or lower on both; a noise burst against another take
    of itself near -7."""
    y, target = np.asarray(y, np.float64), np.asarray(target, np.float64)
    hop, nf = 512, 2048
    if min(len(y), len(target)) < nf:
        return None
    edges = np.geomspace(40.0, min(18000.0, sr / 2 * 0.95), 29)
    f = np.fft.rfftfreq(nf, 1 / sr)
    bands = [(f >= lo) & (f < hi) for lo, hi in zip(edges[:-1], edges[1:])]
    bands = [b for b in bands if b.any()]

    def bandgram(x):
        x = np.concatenate([np.zeros(nf // 2), x, np.zeros(nf)])
        idx = np.arange(0, len(x) - nf, hop)[:, None] + np.arange(nf)[None, :]
        P = np.abs(np.fft.rfft(x[idx] * np.hanning(nf), axis=1)) ** 2
        return np.array([P[:, b].sum(axis=1) for b in bands])          # (bands, frames)

    # line them up on their envelopes to 0.7 ms: y may start up to 100 ms late (pre-roll) or 20 ms early
    eh = 32
    env = lambda x: np.sqrt(np.convolve(x ** 2, np.ones(128) / 128, mode="same"))[::eh]
    ea, eb = env(y), env(target)
    best, lag = -1.0, 0
    for lg in range(-int(0.02 * sr / eh), int(0.1 * sr / eh) + 1):
        u, v = ea[max(0, lg):], eb[max(0, -lg):]
        m = min(len(u), len(v))
        if m < 8 or m < 0.6 * min(len(ea), len(eb)):
            continue
        c = float(u[:m] @ v[:m]) / (np.linalg.norm(u[:m]) * np.linalg.norm(v[:m]) + 1e-30)
        c -= 0.15 * abs(lg) * eh / (0.1 * sr)          # a mild pull to 'they start together': short sounds match at many lags
        if c > best:
            best, lag = c, lg
    lag *= eh
    pre = bandgram(y[:lag]) if lag >= nf // 4 else np.zeros((len(bands), 0))     # what y plays before the target starts
    if 0 < lag < nf // 4:
        pre = np.full((1, 1), float(np.sum(y[:lag] ** 2)) * nf * 0.375 / hop)       # too short for a frame: its energy, same units
    A2, B2 = bandgram(y[max(0, lag):]), bandgram(target[max(0, -lag):])
    m = min(A2.shape[1], B2.shape[1])
    tailA = A2[:, m:]                                                  # ...and after it has ended
    A2, B2 = A2[:, :m], B2[:, :m]
    strong = (B2 > 0.05 * B2.max()) & (A2 > 0.05 * A2.max())
    g = float(np.median(A2[strong] / B2[strong])) if strong.sum() >= 4 else float(A2.sum() / (B2.sum() + 1e-30))
    if g <= 0:
        return None
    tot = g * float(B2.sum()) + 1e-30
    extra = float(np.maximum(A2 - g * B2, 0).sum()) + float(pre.sum())
    return {"extra_db": r(_db(extra / tot), 1), "missing_db": r(_db(float(np.maximum(g * B2 - A2, 0).sum()) / tot), 1),
            "env_r": r(best, 3), "lead_in_ms": r(max(0, lag) / sr * 1000, 1),
            "longer_by_ms": r(tailA.shape[1] * hop / sr * 1000, 0)}


# =========================================================================================== stems

def stem_sets(slug_dir: Path, root: Path | None = None) -> dict[str, dict[str, Path]]:
    """{separator: {stem: wav}} for everything that exists: 'demucs' (the track's own work/stems) and
    each folder under <root>/<slug>/stems/. 'X+drumsep' = X with its drums split by DrumSep."""
    slug_dir = Path(slug_dir)
    root = Path(root) if root else clean_root()
    sets = {"demucs": {p.stem: p for p in sorted((slug_dir / "work" / "stems").glob("*.wav"))}}
    sd = root / slug_dir.name / "stems"
    if sd.is_dir():
        for d in sorted(sd.iterdir()):
            if d.is_dir() and (read_json(d / "separator.json") or {}).get("ok") and not d.name.endswith("-drumsep"):
                sets[d.name] = {p.stem: p for p in sorted(d.glob("*.wav"))}
        for d in sorted(sd.iterdir()):
            basename = d.name[: -len("-drumsep")]
            if d.is_dir() and d.name.endswith("-drumsep") and basename in sets and (read_json(d / "separator.json") or {}).get("ok"):
                sets[basename + "+drumsep"] = {**sets[basename], **{"drumsep:" + p.stem: p for p in sorted(d.glob("*.wav"))}}
    return {k: v for k, v in sets.items() if v}


def inst_stems(inst: dict, names: set[str]) -> list[str]:
    """The stem files an instrument is read from in a stem set."""
    base = list(inst.get("stems") or (["drums", "bass"] if "drums + bass" in (inst.get("measured_on") or "") else [inst["stem"]]))
    out = []
    for s in base:
        ds = DRUMSEP.get(inst.get("role", ""))
        if s == "drums" and ds and all("drumsep:" + d in names for d in ds):
            out += ["drumsep:" + d for d in ds]
        elif s in names:
            out.append(s)
        elif s in ("guitar", "piano") and "other" in names:      # a 4-stem model keeps them in 'other'
            out.append("other")
    return list(dict.fromkeys(out))


class Stems:
    """Lazy mono stems of one set (+ their alignment band), and the master."""

    def __init__(self, files: dict[str, Path]):
        self.files, self._y, self._b = files, {}, {}

    def y(self, names: list[str]) -> np.ndarray:
        key = "+".join(names)
        if key not in self._y:
            ys = [load_mono(self.files[n]) for n in names]
            m = min(len(v) for v in ys)
            self._y[key] = np.sum([v[:m] for v in ys], axis=0).astype(np.float32)
        return self._y[key]

    def band(self, names: list[str]) -> np.ndarray:
        key = "+".join(names)
        if key not in self._b:
            self._b[key] = _band(self.y(names))
        return self._b[key]


def _limits(insts: list[dict], uses: dict[str, list[str]]) -> dict[str, np.ndarray]:
    """Per instrument, per hit: seconds until the next hit that shares one of its stem files (its
    own next hit included; hits within COINCIDE of it are the same event and do not count)."""
    out = {}
    for i in insts:
        t = np.array([h["t"] for h in i["hit_list"]], float)
        mine = set(uses[i["id"]])
        # a raw drums stem still holds the drums DrumSep pulled out of it
        shares = lambda u: bool(mine & set(u)) or ("drums" in mine and any(x.startswith("drumsep:") for x in u))
        other = np.sort(np.concatenate([[h["t"] for h in j["hit_list"]] for j in insts
                                        if shares(uses[j["id"]])] + [np.zeros(0)]))
        k = np.searchsorted(other, t + COINCIDE, side="right")
        nxt = np.where(k < len(other), other[np.minimum(k, len(other) - 1)], np.inf)
        out[i["id"]] = nxt - t
    return out


def gap_profile(y: np.ndarray, master: np.ndarray, spans: list[tuple[float, float]]) -> dict | None:
    """What a stem holds where none of its instruments play although the mix is loud: power per STFT
    bin (30th percentile over those frames: an under-estimate on purpose), its level and flatness."""
    n = min(len(y), len(master))
    hop = HOP * 4
    nfr = (n - NFFT) // hop
    if nfr < 50:
        return None
    busy = np.zeros(nfr, bool)
    c = (np.arange(nfr) * hop + NFFT // 2) / SR
    for a, b in spans:
        busy[(c >= a - 0.03) & (c <= b + 0.08)] = True
    idx = np.arange(nfr)[:, None] * hop + np.arange(NFFT)[None, :]
    pm = np.mean(master[:n][idx] ** 2, axis=1)
    loud = pm >= np.median(pm[pm > 0]) if (pm > 0).any() else np.zeros(nfr, bool)
    g = np.where(~busy & loud)[0]
    if len(g) < 40:
        return None
    win = np.hanning(NFFT)
    scale = win.sum() ** 2            # the same units as _stft (scipy's 'spectrum' scaling)
    Pg = np.abs(np.fft.rfft(y[:n][idx[g]] * win, axis=1)) ** 2 / scale
    prof = np.percentile(Pg, 30, axis=0)
    on = np.where(busy)[0]
    lvl_on = float(np.mean(y[:n][idx[on[:: max(1, len(on) // 4000)]]] ** 2)) if len(on) else 0.0
    lvl_gap = float(np.mean(y[:n][idx[g]] ** 2))
    mean = Pg.mean(axis=0)[2:]
    flat = float(np.exp(np.mean(np.log(mean + 1e-30))) / (mean.mean() + 1e-30))
    return {"profile": prof, "gap_frames": int(len(g)), "gap_floor_db": r(_db(lvl_gap / (lvl_on + 1e-30)), 1),
            "gap_flatness": r(flat, 4), "gap_seconds": r(len(g) * hop / SR, 1)}


def separator_proxies(insts: list[dict], st: Stems, master: np.ndarray) -> dict:
    """Reference-free leak numbers for one stem set."""
    out = {}
    names = [n for n in SIX if n in st.files]
    for s in names:
        spans = [(h["t"], h["end"]) for i in insts if s in inst_stems(i, set(st.files)) or i["stem"] == s for h in i["hit_list"]]
        if not spans:
            continue
        gp = gap_profile(st.y([s]), master, spans)
        if gp:
            out[s] = {k: v for k, v in gp.items() if k != "profile"}
    kick = next((i for i in insts if i.get("role") == "kick"), None)
    if kick:
        from scipy.signal import butter, sosfiltfilt
        sos = butter(4, [30, 150], btype="band", fs=SR, output="sos")
        t = np.array([h["t"] for h in kick["hit_list"]])
        ml = sosfiltfilt(sos, master.astype(np.float64))
        sl = [slice(int(x * SR), int(x * SR) + int(0.12 * SR)) for x in t if int(x * SR) + int(0.12 * SR) < len(ml)]
        em = sum(float(np.sum(ml[q] ** 2)) for q in sl) + 1e-30
        kl = sosfiltfilt(sos, st.y(["drums"]).astype(np.float64)) if "drums" in st.files else None
        for s in ("other", "vocals", "guitar", "piano"):
            if s in st.files:
                yl = sosfiltfilt(sos, st.y([s]).astype(np.float64))
                sl2 = [q for q in sl if q.stop < len(yl) and (kl is None or q.stop < len(kl))]
                ex = sum(float(np.sum(yl[q] ** 2)) for q in sl2)
                o = out.setdefault(s, {})
                o["low_at_kicks_db"] = r(_db(ex / em), 1)          # all low end there: may be a real low synth
                if kl is not None and sl2 and ex > 0:
                    a, b = np.concatenate([yl[q] for q in sl2]), np.concatenate([kl[q] for q in sl2])
                    rr = float(a @ b) / (np.sqrt(float(a @ a) * float(b @ b)) + 1e-30)
                    o["kick_corr"] = r(rr, 3)
                    o["kick_leak_db"] = r(_db(rr * rr * ex / em), 1)    # only the part that moves with the kick
    if "bass" in st.files:
        from scipy.signal import butter, sosfiltfilt
        sos = butter(4, 7000, btype="high", fs=SR, output="sos")
        yb = st.y(["bass"])
        out.setdefault("bass", {})["bass_hf_db"] = r(_db(np.mean(sosfiltfilt(sos, yb.astype(np.float64)) ** 2) / (np.mean(yb ** 2) + 1e-30)), 1)
    return out


# =========================================================================================== per instrument

def _midi(f):
    return int(round(69 + 12 * np.log2(f / 440.0))) if f and f > 0 else None


def is_percussive(inst: dict) -> bool:
    return inst.get("stem") == "drums" or inst.get("role") in DRUM_ROLES


def single_instance(inst: dict, y: np.ndarray, master: np.ndarray, limits: np.ndarray, L: float,
                    allowed: set[int] | None = None, prefer: set[int] | None = None) -> dict | None:
    """The hit where the instrument is most alone in the mix; cut from the master when it is alone
    enough (ALONE_DB), else from the stem. `allowed`: indices into hit_list of the hits a stack
    confirmed as this sound (a listed hit can be something else: a sweep in a break is 'alone' too)."""
    hl = inst["hit_list"]
    if not hl:
        return None
    n = min(len(y), len(master))
    med = float(np.median(np.minimum(limits, L)))
    dbs = np.array([h.get("db") if h.get("db") is not None else 0.0 for h in hl], float)
    best = None
    best_pref = None                            # the same among the hits of the main pitch
    solo = []                                   # every hit where the rest of the mix is ALONE_DB under it
    for j, h in enumerate(hl):
        d = float(min(limits[j], L))
        a, b = int(h["t"] * SR), int((h["t"] + d) * SR)
        if b >= n or a < int(PRE * SR) or b - a < int(0.03 * SR):
            continue
        e = float(np.sum(y[a:b].astype(np.float64) ** 2))
        rest = float(np.sum((master[a:b].astype(np.float64) - y[a:b]) ** 2))
        if e <= 0:
            continue
        al = _db(rest / e)
        if al <= ALONE_DB and dbs[j] >= np.median(dbs) - 12:
            solo.append((h["t"], h["t"] + d))
        if d < max(0.04, 0.6 * med) or dbs[j] < np.median(dbs) - 6 or (allowed is not None and j not in allowed):
            continue
        if best is None or al < best[0]:
            best = (al, j, a, b)
        if prefer is not None and j in prefer and (best_pref is None or al < best_pref[0]):
            best_pref = (al, j, a, b)
    if best is None:
        return None
    if best_pref is not None and (best_pref[0] <= ALONE_DB or best_pref[0] <= best[0] + 6):
        best = best_pref                        # a note of the pitch the target is made of, when one is alone enough
    al, j, a, b = best
    spans = []
    for s0, s1 in solo:
        if spans and s0 - spans[-1][1] <= 0.25:
            spans[-1][1] = max(spans[-1][1], s1)
        else:
            spans.append([s0, s1])
    src = master if al <= ALONE_DB else y
    pre = int(ALIGN * SR)
    seg = src[max(0, a - pre): b].astype(np.float64).copy()
    f = min(len(seg) // 4, int(0.005 * SR))
    if f > 1:
        seg[-f:] *= np.linspace(1, 0, f)
    return {"wav": _finish(seg, hint=min(pre, a)), "alone_db": r(al, 1), "at_s": r(hl[j]["t"], 3), "midi": _midi(hl[j].get("f0")),
            "cut_from": "the master (nothing else plays: no separator touched it)" if src is master else "the stem",
            "alone": bool(al <= ALONE_DB), "confirmed_by_stack": allowed is not None, "alone_hits_listed": len(solo),
            "alone_spans_s": [[r(s0, 2), r(s1, 2)] for s0, s1 in sorted(spans, key=lambda q: q[0] - q[1])[:8]]}


def instrument_targets(inst: dict, st: Stems, uses: list[str], limits: np.ndarray, master: np.ndarray,
                       floor: np.ndarray | None, main_only: bool = False, reuse: dict | None = None) -> dict:
    """Stack one instrument on one stem set. -> {"main": stack dict | None, "pitches": {midi: stack},
    "cycle": dict | None, "single": dict | None, "L": seconds}.
    main_only: a pitched instrument is stacked at its main pitch only (enough to compare separators);
    reuse: that main stack from an earlier main_only call, not to be computed twice."""
    hl = inst["hit_list"]
    y, yb = st.y(uses), st.band(uses)
    t = np.array([h["t"] for h in hl], float)
    dur = np.array([h["end"] - h["t"] for h in hl], float)
    perc = is_percussive(inst)
    fin = limits[np.isfinite(limits)]
    p90 = float(np.percentile(dur, 90))
    L = float(np.clip((np.percentile(np.minimum(fin, 3.0), 90) if len(fin) else 0.5) + 0.02,
                      max(0.12, p90), min(2.0, max(0.3, 2.5 * p90))))
    res = {"L": r(L, 3), "pitches": {}, "cycle": None, "main": None}

    def single(members, prefer=None):
        return single_instance(inst, y, master, limits, L, set(int(x) for x in members) if members is not None else None,
                               set(int(x) for x in prefer) if prefer is not None else None)

    def done():
        for s_ in [res["main"], *res["pitches"].values()]:
            if s_:
                s_.pop("_aligned", None)        # (hits x samples): far too big to keep per instrument per separator
        return res

    mids = np.array([_midi(h.get("f0")) or -1 for h in hl])
    counts = sorted(((int((mids == m).sum()), int(m)) for m in set(mids.tolist()) if m > 0), reverse=True)
    groups = [] if perc else [m for c, m in counts if c >= MIN_PITCH_NOTES][:MAX_PITCHES]
    want = (inst.get("pitch") or {}).get("midi")
    if want in groups:                          # the instrument's own pitch first, then by number of notes
        groups = [want] + [m for m in groups if m != want]
    for m in groups:
        q = np.where(mids == m)[0]
        if reuse is not None and reuse.get("midi") == m:
            s = reuse
        else:
            Lm = float(np.clip(np.percentile(np.minimum(limits[q], 3.0), 90) + 0.02, 0.1, 2.0))
            s = stack(y, t[q], limits[q], Lm, floor=floor, percussive=False, yb=yb)
            if s is not None:
                s["midi"], s["notes"] = m, int(len(q))
                s["_members"] = q[s["_aligned"][4]]
        if s is not None:
            res["pitches"][m] = s
            if res["main"] is None:
                res["main"] = s
                if "_aligned" in s:             # the clean cycle, from the notes while they are still in memory
                    X, V, pre, end, hit, w = s["_aligned"]
                    f0 = 440.0 * 2 ** ((m - 69) / 12)
                    notes = []
                    for j in range(len(X)):
                        b = int(min(V[j].sum(), end)) - int(0.005 * SR)
                        a = pre + int(min(0.03, 1.5 / f0) * SR)      # past the attack; short notes keep what they have
                        if b - a > 3.2 * SR / f0:
                            notes.append(X[j, a:b])
                    s["_cycle"] = cycle(notes, f0)
                res["cycle"] = s.get("_cycle")
            if main_only:
                break
    if res["pitches"]:
        res["single"] = single(np.concatenate([s["_members"] for s in res["pitches"].values()]), res["main"]["_members"])
        return done()
    # drums, or no pitch repeats often enough: one sound
    res["main"] = stack(y, t, limits, L, floor=None if perc else floor, percussive=perc, yb=yb)
    if res["main"]:
        res["main"]["_members"] = res["main"]["_aligned"][4]
    res["single"] = single(res["main"]["_members"] if res["main"] else None)
    return done()


def _pick(variants: dict[str, dict]) -> tuple[str, str]:
    """Which separator's stack is the target: the one whose single hits hold the least energy above
    what all hits share (single_hit_excess_db: it works for sounds that repeat and for ones that do
    not, and it is a median over hits, so steadier than the split-half number on few hits), among
    those that kept the instrument (level within 12 dB of the loudest) and stacked at least half as
    many hits as the best one."""
    ok = {k: v for k, v in variants.items() if v.get("single_hit_excess_db") is not None}
    if not ok:
        return next(iter(variants), "demucs"), "nothing could be stacked: first available"
    top = max(v.get("level_db", -200.0) for v in ok.values())
    most = max(v.get("hits", 0) for v in ok.values())
    ok2 = {k: v for k, v in ok.items() if v.get("level_db", -200.0) >= top - 12 and v.get("hits", 0) >= 0.5 * most} or ok
    # a stack of hits that replay one recording beats a spectral average of hits that do not
    solid = {k: v for k, v in ok2.items() if v.get("mode") == "replayed" and (v.get("coherent_share") or 0) >= SOLID_SHARE}
    ok2 = solid or ok2
    key = lambda k: ok2[k]["single_hit_excess_db"]
    low = min(key(k) for k in ok2)
    tied = [k for k in ok2 if key(k) <= low + PICK_TIE_DB]
    best = min(tied, key=lambda k: (PREFER.index(k) if k in PREFER else len(PREFER), key(k)))
    return best, (("among the separators where the hits replay one recording: " if solid else "")
                  + "lowest energy one hit holds above what the hits share (within "
                  f"{PICK_TIE_DB:g} dB counts as a tie, then {' > '.join(PREFER)}): "
                  + ", ".join(f"{k} {key(k):.1f} dB" for k in sorted(ok2, key=key)))


def targets(slug_dir, root=None, separators: list[str] | None = None, force: bool = False,
            only: list[str] | None = None) -> dict:
    """Build (or read back) the clean targets of every instrument of a track.

    slug_dir    out/<slug> (reads work/instruments.json, work/master.wav, work/stems/, and the
                instrument's current sample.wav for comparison; writes nothing there)
    separators  stem sets to stack (default: every one that exists, see stem_sets())
    Returns {inst_id: {"target": Path, "single": Path | None, "pitches": {midi: Path},
                       "cycle": Path | None, "report": Path, "separator": str}}.
    """
    slug_dir = Path(slug_dir)
    root = Path(root) if root else clean_root()
    out = root / slug_dir.name
    res = read_json(slug_dir / "work" / "instruments.json")
    if not res:
        raise FileNotFoundError(f"{slug_dir}/work/instruments.json: run the breakdown first")
    insts = [i for i in res["instruments"] if i.get("hit_list") and (not only or i["id"] in only)]
    all_insts = [i for i in res["instruments"] if i.get("hit_list")]
    sets = stem_sets(slug_dir, root)
    if separators:
        sets = {k: v for k, v in sets.items() if k in separators}
    sig = {"version": VERSION, "separators": sorted(sets), "hits": {i["id"]: len(i["hit_list"]) for i in all_insts}}
    index = read_json(out / "clean.json") or {}

    def paths(iid: str, rep: dict) -> dict:
        d = out / iid
        return {"target": d / "target.wav", "single": (d / "single.wav") if rep.get("single") else None,
                "pitches": {int(m): d / f"pitch-{m}.wav" for m in rep.get("pitches", {})},
                "cycle": (d / "cycle.wav") if rep.get("cycle") else None, "report": d / "report.json",
                "separator": rep.get("pick")}

    if not force and index.get("sig") == sig and not only:
        reps = {i["id"]: read_json(out / i["id"] / "report.json") for i in insts}
        if all(reps.values()) and all((out / k / "target.wav").exists() for k in reps):
            return {k: paths(k, v) for k, v in reps.items()}

    master = load_mono(slug_dir / "work" / "master.wav")
    reports: dict[str, dict] = {i["id"]: {"id": i["id"], "role": i.get("role"), "label": i.get("label"),
                                          "percussive": is_percussive(i), "hits_listed": len(i["hit_list"]),
                                          "variants": {}} for i in insts}
    keep: dict[str, dict] = {}
    proxies = {}
    def context(sname):
        st = Stems(sets[sname])
        uses = {i["id"]: inst_stems(i, set(sets[sname])) for i in all_insts}
        return st, uses, _limits([i for i in all_insts if uses[i["id"]]], uses), {}

    def floor_of(i, st, uses, floors):
        u = uses[i["id"]]
        key = "+".join(u)
        if key not in floors and not is_percussive(i):
            spans = [(h["t"], h["end"]) for j in all_insts if set(uses[j["id"]]) & set(u) for h in j["hit_list"]]
            gp = gap_profile(st.y(u), master, spans)
            floors[key] = gp["profile"] if gp else None
        return floors.get(key)

    def strip(sd):
        return {k: x for k, x in sd.items() if not k.startswith("_") and k not in ("target", "coherent")}

    def describe(got, v):
        m = got["main"]
        if m is not None:
            f0 = 440.0 * 2 ** ((m["midi"] - 69) / 12) if m.get("midi") else None
            v.update(strip(m))
            v.update(measure(m["target"], f0=f0))
        if got["single"]:
            v["single"] = {k: x for k, x in got["single"].items() if k != "wav"}
        v["pitches"] = {str(mm): strip(sd) for mm, sd in got["pitches"].items()}
        if got["cycle"]:
            v["cycle"] = {k: x for k, x in got["cycle"].items() if k != "cycle"}
        return v

    # pass 1: every separator, each instrument at its main pitch only: enough to choose a separator
    for sname in sets:
        log(f"clean: {slug_dir.name}: stacking on {sname}")
        st, uses, lim, floors = context(sname)
        proxies[sname] = separator_proxies(all_insts, st, master)
        for i in insts:
            u = uses[i["id"]]
            if not u or ("+drumsep" in sname and not any(x.startswith("drumsep:") for x in u)):
                continue            # nothing to read, or the same stems as the set without DrumSep
            got = instrument_targets(i, st, u, lim[i["id"]], master, floor_of(i, st, uses, floors), main_only=True)
            v = {"stems": u, "L_s": got["L"]}
            hl = i["hit_list"]
            yv = st.y(u)
            lv = [float(np.mean(yv[int(h["t"] * SR): int(h["end"] * SR)].astype(np.float64) ** 2)) for h in hl[:: max(1, len(hl) // 200)]
                  if int(h["end"] * SR) <= len(yv) and h["end"] > h["t"]]
            v["level_db"] = r(_db(np.median(lv)), 1) if lv else -200.0
            reports[i["id"]]["variants"][sname] = describe(got, v)
            keep.setdefault(i["id"], {})[sname] = got
    picks = {}
    for i in insts:
        have = {k: v for k, v in reports[i["id"]]["variants"].items() if keep[i["id"]][k]["main"] is not None}
        if have:
            picks[i["id"]] = _pick(have)
    # pass 2: the chosen separator in full (every pitch of a pitched instrument)
    todo: dict[str, list[dict]] = {}
    for i in insts:
        if i["id"] in picks and not is_percussive(i):
            todo.setdefault(picks[i["id"]][0], []).append(i)
    for sname, group in todo.items():
        log(f"clean: {slug_dir.name}: every pitch of {len(group)} instrument(s) on {sname}")
        st, uses, lim, floors = context(sname)
        for i in group:
            got = instrument_targets(i, st, uses[i["id"]], lim[i["id"]], master, floor_of(i, st, uses, floors),
                                     reuse=keep[i["id"]][sname]["main"])
            keep[i["id"]][sname] = got
            describe(got, reports[i["id"]]["variants"][sname])
    for i in insts:
        iid = i["id"]
        rep = reports[iid]
        d = out / iid
        have = {k: v for k, v in rep["variants"].items() if keep[iid][k]["main"] is not None}
        if not have:
            # too few hits to stack: the cleanest single instance IS the target
            singles = {k: keep[iid][k]["single"] for k in rep["variants"] if keep[iid][k]["single"]}
            if not singles:
                rep["error"] = "fewer than 3 usable hits and no usable single hit on any stem set"
                write_json(d / "report.json", rep)
                continue
            ks = min(singles, key=lambda k: singles[k]["alone_db"])
            write_wav(d / "target.wav", singles[ks]["wav"])
            write_wav(d / "single.wav", singles[ks]["wav"])
            rep.update(pick=ks, pick_why=f"only {len(i['hit_list'])} hits: nothing to stack, the target is the most alone single hit",
                       mode="single", pitches={}, cycle=None,
                       single={**{k: x for k, x in singles[ks].items() if k != "wav"}, "separator": ks, **measure(singles[ks]["wav"])})
            write_json(d / "report.json", rep)
            continue
        pick, why = picks[iid]
        rep["pick"], rep["pick_why"] = pick, why
        ex = have[pick].get("single_hit_excess_db")
        rep["mode"] = have[pick].get("mode")
        # pure noise sits near -4 dB on this number; above -3 the hits share next to nothing
        rep["weak"] = bool(ex is None or ex > WEAK_DB)
        hk = have[pick].get("highs_kept_db")
        if hk is not None and abs(hk) > TILT_DB:
            rep["tilt_warning"] = (f"the target holds {hk:+.1f} dB of highs against a single hit: its tone balance is not the "
                                   "instrument's (hits that differ in pitch or timing average their harmonics away)")
        if rep["weak"]:
            rep["weak_why"] = (f"one hit holds {ex} dB above what the hits share (over {WEAK_DB:g} dB = they share almost "
                               "nothing): the hits are not one sound, or the separator left little of it; trust single.wav more")
        got = keep[iid][pick]
        for k in have:
            write_wav(d / f"target.{k.replace('+', '-')}.wav", keep[iid][k]["main"]["target"])
        for old in d.glob("target.*.wav"):          # a separator that is no longer stacked
            if old.name not in {f"target.{k.replace('+', '-')}.wav" for k in have}:
                old.unlink()
        write_wav(d / "target.wav", got["main"]["target"])
        write_wav(d / "target_coherent.wav", got["main"]["coherent"])
        rep["pitches"] = {}
        for m, s in got["pitches"].items():
            write_wav(d / f"pitch-{m}.wav", s["target"])
            rep["pitches"][str(m)] = rep["variants"][pick]["pitches"][str(m)]
        for old in d.glob("pitch-*.wav"):
            if old.stem.split("-", 1)[1] not in rep["pitches"]:
                old.unlink()
        rep["cycle"] = None
        if got["cycle"]:
            write_wav(d / "cycle.wav", got["cycle"]["cycle"])
            rep["cycle"] = rep["variants"][pick]["cycle"]
        # the cleanest single instance: one that is truly alone (then it comes from the master, whichever
        # stem set found it), else the picked separator's own (alone_db is only comparable within a set)
        singles = {k: keep[iid][k]["single"] for k in have if keep[iid][k]["single"]}
        rep["single"] = None
        if singles:
            solo = [k for k in singles if singles[k]["alone"]]
            ks = min(solo, key=lambda k: singles[k]["alone_db"]) if solo else pick if pick in singles else next(iter(singles))
            write_wav(d / "single.wav", singles[ks]["wav"])
            sm = singles[ks].get("midi") if got["pitches"] else None
            same = got["pitches"].get(sm) if sm is not None else got["main"]      # compare like with like: the same pitch
            rep["single"] = {**{k: x for k, x in singles[ks].items() if k != "wav"}, "separator": ks,
                             **measure(singles[ks]["wav"], f0=440.0 * 2 ** ((sm - 69) / 12) if sm else None),
                             "noise_vs_stack_db": noise_against(singles[ks]["wav"], same["target"]) if same else None,
                             "vs_stack": compare(singles[ks]["wav"], same["target"]) if same else None}
        # (a) the sample rebuilds are fitted to today
        sp = slug_dir / (i.get("sample") or {}).get("sample", "")
        if sp.is_file():
            ys = load_mono(sp)
            f0 = 440.0 * 2 ** ((got["main"]["midi"] - 69) / 12) if got["main"].get("midi") else None
            rep["sample"] = {**measure(ys, f0=f0), "from": (i.get("sample") or {}).get("from"),
                             "noise_vs_stack_db": {k: noise_against(ys, keep[iid][k]["main"]["target"]) for k in have},
                             "vs_stack": {k: compare(ys, keep[iid][k]["main"]["target"]) for k in have}}
            if rep["single"] and rep["single"].get("alone"):
                rep["sample"]["vs_single"] = compare(ys, singles[ks]["wav"])
        write_json(d / "report.json", rep)
    if not only:
        write_json(out / "clean.json", {"sig": sig, "slug": slug_dir.name, "licences": {k: LICENCES.get(k.split("+")[0], "?") for k in sets},
                                        "separator_proxies": proxies,
                                        "instruments": {k: {"pick": v.get("pick"), "role": v.get("role")} for k, v in reports.items()}})
    return {k: paths(k, v) for k, v in reports.items() if "pick" in v}


# =========================================================================================== separation

def separate(slug_dir, models=("sw",), root=None, force: bool = False) -> dict:
    """Run the stronger separators (GPU, one job at a time through the lock file). 'drumsep' is run
    on every drums stem that exists (demucs and each model's). Returns {name: separator.json}."""
    slug_dir = Path(slug_dir)
    root = Path(root) if root else clean_root()
    sd = root / slug_dir.name / "stems"
    sd.mkdir(parents=True, exist_ok=True)
    runner = config.RUNNERS / "roformer.py"
    common = ["--models-dir", config.MODELS / "roformer", "--lock", gpu_lock()]
    done = {}

    def one(src: Path, dst: Path, model: str):
        facts = read_json(dst / "separator.json") or {}
        if force or not facts.get("ok"):
            dst.mkdir(parents=True, exist_ok=True)
            run_model(config.TORCH_PY, [runner, src, dst, "--model", model, *common], dst, f"separate {model} ({src.name})")
            facts = read_json(dst / "separator.json") or {}
        done[dst.name] = facts

    for m in models:
        if m != "drumsep":
            one(slug_dir / "work" / "master.wav", sd / m, m)
    if "drumsep" in models:
        one(slug_dir / "work" / "stems" / "drums.wav", sd / "demucs-drumsep", "drumsep")
        for m in models:
            if m != "drumsep" and (sd / m / "drums.wav").exists():
                one(sd / m / "drums.wav", sd / f"{m}-drumsep", "drumsep")
    return done


# =========================================================================================== CLI

def table(slug_dir, root=None, every: bool = False) -> str:
    root = Path(root) if root else clean_root()
    out = root / Path(slug_dir).name
    idx = read_json(out / "clean.json") or {}
    rows = []
    for iid in idx.get("instruments", {}):
        rep = read_json(out / iid / "report.json") or {}
        v = (rep.get("variants") or {}).get(rep.get("pick") or "", {})
        s = rep.get("sample") or {}
        nz = (s.get("noise_vs_stack_db") or {}).get(rep.get("pick"))
        rows.append(f"{iid:22s} {str(rep.get('pick')):14s} {str(v.get('mode') or rep.get('mode')):9s} hits {v.get('hits', 0):3d}  one hit {v.get('single_hit_noise_db')}  "
                    f"sample.wav {nz}  stack {v.get('stack_noise_db')} dB  coherent {v.get('coherent_share')}  "
                    f"pre {s.get('pre_ms')} ms @ {s.get('pre_floor_db')} dB -> {v.get('pre_ms')} ms  alone {(rep.get('single') or {}).get('alone_db')}")
        if every:
            for k, x in (rep.get("variants") or {}).items():
                rows.append(f"    {k:14s} {str(x.get('mode')):9s} hits {x.get('hits', 0):3d} corr {x.get('corr')}  one hit {x.get('single_hit_noise_db')} / excess {x.get('single_hit_excess_db')}"
                            f"  stack {x.get('stack_noise_db')}  coherent {x.get('coherent_share')}  hit-pre-floor {x.get('hit_pre_floor_db')}"
                            f"  inharm {x.get('inharmonic_db')}  len {x.get('length_ms')}  level {x.get('level_db')}  alone {(x.get('single') or {}).get('alone_db')}"
                            f"  sample-vs {(s.get('noise_vs_stack_db') or {}).get(k)}")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m rea_audio.clean", description="clean per-instrument targets")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("separate", help="run the stronger separators (GPU)")
    a.add_argument("slug_dir")
    a.add_argument("--models", default="sw,drumsep")
    a.add_argument("--force", action="store_true")
    b = sub.add_parser("targets", help="stack every instrument, write targets + reports")
    b.add_argument("slug_dir")
    b.add_argument("--separators", default="")
    b.add_argument("--only", default="")
    b.add_argument("--force", action="store_true")
    c = sub.add_parser("table", help="print the per-instrument numbers")
    c.add_argument("slug_dir")
    c.add_argument("--all", action="store_true", help="one line per separator too")
    for p in (a, b, c):
        p.add_argument("--root", default="")
    ns = ap.parse_args(argv)
    root = ns.root or None
    if ns.cmd == "separate":
        res = separate(ns.slug_dir, [m for m in ns.models.split(",") if m], root, ns.force)
        for k, v in res.items():
            print(k, "ok" if v.get("ok") else v.get("error", "failed"), v.get("seconds"))
        return 0 if all(v.get("ok") for v in res.values()) else 1
    if ns.cmd == "targets":
        got = targets(ns.slug_dir, root, [s for s in ns.separators.split(",") if s] or None, ns.force,
                      [s for s in ns.only.split(",") if s] or None)
        for k, v in got.items():
            print(k, v["separator"], v["target"])
    print(table(ns.slug_dir, root, getattr(ns, "all", False)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
