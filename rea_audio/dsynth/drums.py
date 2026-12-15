"""Differentiable drum synth: rebuild a kick / snare / clap / hat / perc / foley hit from MANY hits.

The old way (rea_audio.synth.fit) searched ~12 knobs against ONE cut sample, so it copied the stem's
bleed and could not model a pitch step, a distorted tail or a band-dependent noise decay. This one
is analysis-by-synthesis with gradients: one set of SHARED sound parameters is fitted jointly to up
to 32 hits of the instrument cut from the separated stem, each hit with its own nuisance parameters
(onset: cross-correlation before the fit; gain: learned in the fit). The loss is a multi-resolution
STFT distance in dB, per hit, with a quantile (pinball) penalty at q = 0.4: bleed only ever ADDS
energy to a cell, so the model is pulled to the lower side of what the hits agree on and whatever
is in only some hits (another drum, a bass note, the previous tail) averages out instead of being
copied. Each hit also brings the spectrum of the 46 ms before its attack (the bleed and old tails it
lands on): a cell counts as the instrument only where the hit stands 3 dB over that floor (the floor
is then subtracted); under it the model is told not to be louder and is pulled gently to silence. Cells are weighted by how
loud they are (the instrument's dominant cells). When the hits replay one recording, their
phase-coherent mean (bleed drops by 10 log10(hits) dB) joins the fit with twice the hits' weight.

The synth is what drum machines and sample designers build (all parameters in real units):

  partials   K sine oscillators, each: end frequency, a two-stage pitch envelope (fast drop + slow
             drop, in semitones and ms: together a 2-3 segment pitch curve; two partials with
             different pitches and decays make a pitch STEP), attack, two-stage amplitude decay, its
             own waveshaper (tanh <-> foldback, drive in dB, bias for even harmonics) and a
             post-shaper decay (a hard-clipped hardstyle tail that fades cleanly). Kick: body, a
             distorted tail, a second mode and a pitched "tok". Snare / perc: modal body partials.
  bus        soft clip on the summed partials (drive in dB), then a 12-band minimum-phase EQ.
  noise      white noise split in 12 bands (60 Hz - 16 kHz), each band with its own level, decay,
             and a second slower decay (the room / reverb tail): the measured noise profile.
             Claps: the fast part is repeated as bursts at the measured offsets (fixed), each with
             a learned level; the tail follows the last burst.
  click      a second, very short noise burst with its own 12-band colour (the transient).
  metal      hats / cymbals: six band-limited square oscillators (the 808 cymbal bank), a 12-band
             EQ and a two-stage decay.

One code path renders with numpy (the deterministic renderer every other module uses, no torch) and
with torch (the fit, on the GPU, run by rea_audio/runners/dsynth_drums.py in rea-audio's torch env):
`synth()` takes a tiny backend object, so the two cannot drift apart.

After the fit the hits are compared with the model once more to MEASURE how they differ from each
other: how the 12 band levels move with the hit's loudness (velocity layers) and how much they and
the decay scatter around that (round robins). The one-shots are rendered from those numbers, so the
layers differ the way the real hits differ; nothing in them is cut from the song.

    python -m rea_audio.dsynth.drums fit out/the-sun-will-rise --only 02-snare-clap
    python -m rea_audio.dsynth.drums fit out/dragonborn                 # every drum-like instrument
    python -m rea_audio.dsynth.drums render PARAMS.json OUT.wav [--vel 2 --rr 1 --sr 48000]
    python -m rea_audio.dsynth.drums finish DIR                         # re-render one-shots / SFZ / LMMS

Output per instrument, in <dest>/<slug>/<id>/ (dest defaults to D:/cache/tmp/moon/drums; never out/):
params.json (real units + layers + round robins + stereo width), fit.json (per-hit onset / gain, loss),
oneshot/<id>_v<1-3>_rr<1-3>.wav (48 kHz / 24-bit stereo, v3 = hardest), <id>.sfz, lmms.json (Kicker
or AudioFileProcessor, verified by a headless LMMS render), numbers.json (before / after:
eval_recreation metrics + rea_audio.ear), variants.json + variants/ (a clean target from
D:/cache/tmp/moon/clean/<slug>/<id>/target.wav is fitted as a second variant; the ear keeps the better
one), target_stack.wav / target_best.wav (what it was fitted to, to listen side by side).

GPU: fits run under the lock file D:/cache/tmp/rea-gpu.lock (taken once per 6 fits, ~1 GB VRAM,
30-110 s a fit depending on how busy the CPU is). The renderer and everything after it is numpy.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

VERSION = 1
NB = 12                         # noise / EQ bands
BAND_LO, BAND_HI = 60.0, 16000.0
PRE_S = 0.002                   # the model's attack sits 2 ms into every fitted hit
PAD = 2048                      # zero padding for the FFT filters (their ringing must not wrap)
HM = 24                         # odd harmonics kept per metal square
PRE_ROLL_S = 0.0495             # how much audio before each attack is kept to measure the floor it lands on
FLOOR_NFFT = 1024
DEST = Path("D:/cache/tmp/moon/drums")
CLEAN = Path("D:/cache/tmp/moon/clean")
GPU_LOCK = Path("D:/cache/tmp/rea-gpu.lock")
OUT_SR = 48000
DRUM_ROLES = {"kick": "kick", "snare-clap": "snare", "snare": "snare", "clap": "snare", "hat": "hat",
              "cymbal": "hat", "perc": "perc", "tom": "perc", "sfx-noise": "foley", "foley": "foley"}

# name: (shape, lo, hi, scale, population jitter in sigmoid units). Shapes: K partials, B bands,
# M metal oscillators, J clap bursts, s scalar.
SPEC = {
    "gain_db": ("s", -40.0, 20.0, "lin", 0.0),
    "f_hz": ("K", 20.0, 12000.0, "log", 0.06),
    "drop1_st": ("K", 0.0, 48.0, "lin", 0.5),
    "drop1_ms": ("K", 1.0, 80.0, "log", 0.5),
    "drop2_st": ("K", -6.0, 24.0, "lin", 0.3),
    "drop2_ms": ("K", 20.0, 800.0, "log", 0.5),
    "level_db": ("K", -70.0, 6.0, "lin", 0.3),
    "attack_ms": ("K", 0.05, 300.0, "log", 0.5),
    "decay_ms": ("K", 3.0, 2000.0, "log", 0.4),
    "tail_db": ("K", -60.0, 0.0, "lin", 0.4),
    "tail_ms": ("K", 30.0, 4000.0, "log", 0.4),
    "drive_db": ("K", -6.0, 42.0, "lin", 0.6),
    "fold": ("K", 0.0, 1.0, "lin", 0.5),
    "bias": ("K", -0.6, 0.6, "lin", 0.3),
    "post_ms": ("K", 20.0, 4000.0, "log", 0.3),
    "phase": ("K", 0.0, 1.0, "lin", 0.8),
    "bus_drive_db": ("s", -6.0, 36.0, "lin", 0.6),
    "tone_db": ("B", -30.0, 18.0, "lin", 0.2),
    "noise_db": ("B", -90.0, 10.0, "lin", 0.2),
    "noise_ms": ("B", 1.0, 1500.0, "log", 0.3),
    "noise_tail_db": ("B", -60.0, 0.0, "lin", 0.3),
    "noise_tail_ms": ("B", 30.0, 4000.0, "log", 0.3),
    "noise_attack_ms": ("s", 0.05, 30.0, "log", 0.5),
    "click_db": ("B", -90.0, 10.0, "lin", 0.3),
    "click_ms": ("s", 0.2, 12.0, "log", 0.5),
    "burst_db": ("J", -24.0, 6.0, "lin", 0.3),
    "metal_hz": ("M", 100.0, 2000.0, "log", 0.25),
    "metal_db": ("B", -90.0, 10.0, "lin", 0.3),
    "metal_ms": ("s", 3.0, 1500.0, "log", 0.4),
    "metal_tail_db": ("s", -60.0, 0.0, "lin", 0.4),
    "metal_tail_ms": ("s", 30.0, 4000.0, "log", 0.4),
}
PARTIAL_KEYS = [k for k, v in SPEC.items() if v[0] == "K"]
METAL_808 = (205.3, 304.4, 369.6, 522.7, 540.0, 800.0)


# ------------------------------------------------------------------------------------------ backend

class NumpyBackend:
    """The renderer's arithmetic. TorchBackend (in the runner) has the same five members."""
    x = np

    def A(self, v):
        return np.asarray(v, dtype=np.float64)

    def cumsum(self, v):
        return np.cumsum(v, axis=-1)

    def relu(self, v):
        return np.maximum(v, 0.0)

    def clip01(self, v):
        return np.clip(v, 0.0, 1.0)


class TorchBackend:
    def __init__(self, torch, device):
        self.x, self.torch, self.device = torch, torch, device

    def A(self, v):
        t = self.torch
        return v if t.is_tensor(v) else t.as_tensor(np.asarray(v, dtype=np.float32), device=self.device)

    def cumsum(self, v):
        return self.torch.cumsum(v, dim=-1)

    def relu(self, v):
        return self.torch.relu(v)

    def clip01(self, v):
        return self.torch.clamp(v, 0.0, 1.0)


def band_centers() -> np.ndarray:
    return np.geomspace(BAND_LO, BAND_HI, NB)


_MASKS: dict = {}


def band_masks(n: int, sr: int) -> np.ndarray:
    """(NB, n // 2 + 1) triangular bands on a log-frequency axis that sum to 1 at every bin over 20 Hz:
    the first band holds everything under 60 Hz, the last everything over 16 kHz."""
    if (n, sr) not in _MASKS:
        f = np.fft.rfftfreq(n, 1.0 / sr)
        pos = np.interp(np.log2(np.maximum(f, 1.0)), np.log2(band_centers()), np.arange(NB))
        m = np.maximum(0.0, 1.0 - np.abs(pos[None, :] - np.arange(NB)[:, None]))
        m = m * np.minimum(1.0, (f / 20.0) ** 2)             # nothing under 20 Hz: no DC, no rumble in a one-shot
        _MASKS[(n, sr)] = m
    return _MASKS[(n, sr)]


def _fold(N: int) -> np.ndarray:
    w = np.zeros(N)
    w[0] = 1.0
    w[1:N // 2] = 2.0
    w[N // 2] = 1.0
    return w


def _dc_block(N: int, sr: int, hz: float = 20.0) -> np.ndarray:
    """ln gain of a 2nd-order high-pass at `hz` on an N-point rfft grid, floored at -80 dB."""
    f = np.fft.rfftfreq(N, 1.0 / sr)
    return np.maximum(0.5 * np.log(f ** 4 / (f ** 4 + hz ** 4) + 1e-300), -9.2)


def white(n: int, seed: int) -> np.ndarray:
    """Unit white noise, the same for a seed at any length (a longer render only adds samples)."""
    return np.random.RandomState(int(seed) & 0x7FFFFFFF).standard_normal(n)


def synth(p: dict, cfg: dict, n: int, sr: int, B, noise, click):
    """(P, n) audio from a batch of P parameter sets. `p` holds backend arrays with a leading batch
    axis (see SPEC for names / units), `noise` and `click` are (1 or P, n) white noise."""
    x = B.x
    t = B.A(np.arange(n) / sr)
    N = n + PAD + ((n + PAD) & 1)
    masks = B.A(band_masks(N, sr))
    ln10 = math.log(10.0) / 20.0

    def col(name):                                   # (P, K|B, 1)
        return p[name][..., None]

    def ms(name):
        return p[name][..., None] * 1e-3

    def amp(v):
        return x.exp(v * ln10)

    def curve(db):                                   # (P, B) band gains -> (P, F) ln gain
        return (db[..., None] * masks).sum(-2) * ln10

    def bands_of(w):                                 # (Pn, n) -> (Pn, NB, n)
        W = x.fft.rfft(w, n=N)
        return x.fft.irfft(W[:, None, :] * masks, n=N)[..., :n]

    out = 0.0
    if cfg.get("K", 0):
        d = col("drop1_st") * x.exp(-t / ms("drop1_ms")) + col("drop2_st") * x.exp(-t / ms("drop2_ms"))
        f = col("f_hz") * x.exp(d * (math.log(2.0) / 12.0))
        ph = 2.0 * math.pi * (B.cumsum(f) / sr + col("phase"))
        tl = amp(col("tail_db"))
        env = (1.0 - x.exp(-t / ms("attack_ms"))) * (x.exp(-t / ms("decay_ms")) + tl * x.exp(-t / ms("tail_ms"))) / (1.0 + tl)
        g = amp(col("drive_db"))
        fo = col("fold")
        b = col("bias") * env

        def shape(v):
            return (1.0 - fo) * x.tanh(v) + fo * x.sin(v * (math.pi / 2.0)) * (2.0 / math.pi)

        y = (shape(g * x.sin(ph) * env + b) - shape(b)) / x.tanh(g)
        y = y * x.exp(-t / ms("post_ms")) * amp(col("level_db"))
        tonal = y.sum(1)
        gb = amp(p["bus_drive_db"][..., None])
        tonal = x.tanh(gb * tonal) / x.tanh(gb)
        # 12-band EQ + a 20 Hz high-pass (a biased waveshaper leaves DC; a one-shot must not carry it), both
        # minimum phase (no pre-ringing before the attack): fold the real cepstrum
        c = x.fft.irfft(curve(p["tone_db"]) + B.A(_dc_block(N, sr)) + 0j, n=N) * B.A(_fold(N))
        H = x.exp(x.fft.rfft(c, n=N))
        out = out + x.fft.irfft(x.fft.rfft(tonal, n=N) * H, n=N)[..., :n]

    if cfg.get("noise", True):
        nb = bands_of(noise)
        att = p["noise_attack_ms"][..., None, None] * 1e-3
        bursts = cfg.get("burst_ms") or [0.0]
        tl = amp(col("noise_tail_db"))
        env = 0.0
        for j, dj in enumerate(bursts):
            tj = B.relu(t - dj * 1e-3)
            on = B.A((np.arange(n) / sr >= dj * 1e-3).astype(np.float64)) * (1.0 - x.exp(-tj / att))
            e = on * x.exp(-tj / ms("noise_ms"))
            if j == len(bursts) - 1:
                e = e + on * tl * x.exp(-tj / ms("noise_tail_ms"))
            gj = amp(p["burst_db"][:, j, None, None]) if len(bursts) > 1 else 1.0
            env = env + gj * e
        out = out + (amp(col("noise_db")) * env * nb).sum(1)

    if cfg.get("click", True):
        cb = bands_of(click)
        out = out + (amp(col("click_db")) * cb).sum(1) * x.exp(-t / (p["click_ms"][..., None] * 1e-3))

    if cfg.get("M", 0):
        fm = p["metal_hz"]
        h = B.A(np.arange(1, 2 * HM, 2))
        w = B.clip01((0.45 * sr - fm[..., None] * h) / 500.0) / h           # (P, M, HM), band-limited
        arg = (2.0 * math.pi * fm[..., None] * t)[:, :, None, :] * h[:, None]
        sq = (x.sin(arg) * w[..., None]).sum(2).sum(1)
        sq = x.fft.irfft(x.fft.rfft(sq, n=N) * x.exp(curve(p["metal_db"])), n=N)[..., :n]
        tl = amp(p["metal_tail_db"][..., None])
        em = (1.0 - x.exp(-t / 0.0003)) * (x.exp(-t / (p["metal_ms"][..., None] * 1e-3))
                                           + tl * x.exp(-t / (p["metal_tail_ms"][..., None] * 1e-3)))
        out = out + sq * em
    return out * amp(p["gain_db"][..., None])


# ------------------------------------------------------------------------------------------ params

def shape_of(name: str, cfg: dict) -> tuple:
    kind = SPEC[name][0]
    return {"K": (cfg.get("K", 0),), "B": (NB,), "M": (cfg.get("M", 0),),
            "J": (len(cfg.get("burst_ms") or [0.0]),), "s": ()}[kind]


def bounds(name: str, cfg: dict) -> tuple[float, float]:
    lo, hi = SPEC[name][1], SPEC[name][2]
    r = (cfg.get("range") or {}).get(name)
    return (float(r[0]), float(r[1])) if r else (lo, hi)


def active(cfg: dict) -> list[str]:
    """The parameter names a config uses (a hat has no `tone_db` unless it has partials, ...)."""
    out = ["gain_db"]
    if cfg.get("K", 0):
        out += PARTIAL_KEYS + ["bus_drive_db", "tone_db"]
    if cfg.get("noise", True):
        out += ["noise_db", "noise_ms", "noise_tail_db", "noise_tail_ms", "noise_attack_ms"]
        if len(cfg.get("burst_ms") or [0.0]) > 1:
            out += ["burst_db"]
    if cfg.get("click", True):
        out += ["click_db", "click_ms"]
    if cfg.get("M", 0):
        out += ["metal_hz", "metal_db", "metal_ms", "metal_tail_db", "metal_tail_ms"]
    return out


DEFAULTS = {"gain_db": 0.0, "f_hz": 200.0, "drop1_st": 2.0, "drop1_ms": 10.0, "drop2_st": 0.0, "drop2_ms": 100.0,
            "level_db": -12.0, "attack_ms": 0.3, "decay_ms": 80.0, "tail_db": -30.0, "tail_ms": 300.0,
            "drive_db": 0.0, "fold": 0.1, "bias": 0.0, "post_ms": 2000.0, "phase": 0.0, "bus_drive_db": 0.0,
            "tone_db": 0.0, "noise_db": -30.0, "noise_ms": 60.0, "noise_tail_db": -30.0, "noise_tail_ms": 300.0,
            "noise_attack_ms": 0.3, "click_db": -40.0, "click_ms": 2.0, "burst_db": 0.0, "metal_hz": 400.0,
            "metal_db": -40.0, "metal_ms": 40.0, "metal_tail_db": -30.0, "metal_tail_ms": 300.0}


def complete(params: dict, cfg: dict) -> dict:
    """Every active parameter as a float64 array of its own shape, clipped into its range."""
    out = {}
    for k in active(cfg):
        shp = shape_of(k, cfg)
        v = np.asarray(params.get(k, DEFAULTS[k]), dtype=np.float64)
        v = np.broadcast_to(v, shp).copy() if v.shape != shp and v.size in (1,) else v.reshape(shp)
        lo, hi = bounds(k, cfg)
        out[k] = np.clip(v, lo, hi)
    return out


def apply_variation(params: dict, cfg: dict, var: dict | None) -> dict:
    """A copy of `params` moved by a variation: {gain_db, band_db[12], decay_scale, pitch_cents}."""
    p = complete(params, cfg)
    if not var:
        return p
    bd = np.asarray(var.get("band_db", 0.0), dtype=np.float64)
    for k in ("tone_db", "noise_db", "click_db", "metal_db"):
        if k in p:
            p[k] = p[k] + bd
    s = float(var.get("decay_scale", 1.0))
    for k in ("decay_ms", "tail_ms", "post_ms", "noise_ms", "noise_tail_ms", "metal_ms", "metal_tail_ms"):
        if k in p:
            p[k] = p[k] * s
    r = 2.0 ** (float(var.get("pitch_cents", 0.0)) / 1200.0)
    for k in ("f_hz", "metal_hz"):
        if k in p:
            p[k] = p[k] * r
    p["gain_db"] = p["gain_db"] + float(var.get("gain_db", 0.0))
    return p


def length_samples(doc: dict, sr: int) -> int:
    return int(round(float(doc["length_ms"]) * 1e-3 * sr))


def render(doc: dict, sr: int = OUT_SR, var: dict | None = None, seed: int | None = None,
           n: int | None = None) -> np.ndarray:
    """The deterministic renderer: params.json (as a dict) -> mono float64 audio at `sr`. `var` is one
    entry of doc["layers"] / doc["round_robins"] merged (see `variation`). The last 8 ms fade out."""
    cfg = doc["config"]
    p = apply_variation(doc["params"], cfg, var)
    n = n or length_samples(doc, sr)
    seed = int((var or {}).get("seed", doc.get("seed", 0)) if seed is None else seed)
    B = NumpyBackend()
    y = synth({k: v[None] for k, v in p.items()}, cfg, n, sr, B, white(n, seed)[None], white(n, seed + 7919)[None])[0]
    k = min(n, int(0.008 * sr))
    y[n - k:] *= np.cos(np.linspace(0, np.pi / 2, k)) ** 2
    return y


def render_stereo(doc: dict, sr: int = OUT_SR, var: dict | None = None) -> np.ndarray:
    """(n, 2), as wide as the stem's hits measured per band (doc["stereo"]["band_corr"]: the left-right
    correlation of each of the 12 bands). Noise: mid = the share both sides have in common, side = a
    second noise with the same band levels and decays. Partials: each starts +theta on the left and
    -theta on the right of its phase, with tan^2(theta) = the side / mid power of its band (after the
    waveshaper the harmonics spread further, as a widened distorted tail does). The click and the metal
    bank sit in the middle. Without a measurement: the mono render on both sides."""
    rho = np.clip(np.asarray((doc.get("stereo") or {}).get("band_corr", np.ones(NB)), dtype=np.float64), 0.0, 1.0)
    cfg = doc["config"]
    if float(rho.min()) > 0.98:
        y = render(doc, sr, var)
        return np.stack([y, y], axis=1)
    base = apply_variation(doc["params"], cfg, var)
    seed = int((var or {}).get("seed", doc.get("seed", 0)))
    ratio = (1 - rho) / (1 + rho)                                               # side / mid power per band
    sides = []
    for sign in (1.0, -1.0):
        p = dict(base)
        if cfg.get("noise", True):
            p["noise_db"] = base["noise_db"] + 10 * np.log10((1 + rho) / 2 + 1e-9)
        if cfg.get("K", 0):
            end = base["f_hz"] * 2 ** (base["drop2_st"] / 12)                   # the pitch it settles around
            th = np.arctan(np.sqrt(np.interp(np.log2(end), np.log2(band_centers()), ratio)))
            p["phase"] = base["phase"] + sign * th / (2 * np.pi)
        sides.append(render({**doc, "params": p, "config": {**cfg, "range": {**(cfg.get("range") or {}), "phase": [-1.0, 2.0]}}},
                            sr, seed=seed))
    L, R = sides
    if cfg.get("noise", True):
        side_cfg = {**cfg, "K": 0, "M": 0, "click": False}
        sp = {k: v for k, v in {**base, "noise_db": base["noise_db"] + 10 * np.log10((1 - rho) / 2 + 1e-9)}.items()
              if k in active(side_cfg)}
        s = render({"config": side_cfg, "length_ms": doc["length_ms"], "seed": seed + 104729, "params": sp}, sr)
        L, R = L + s, R - s
    return np.stack([L, R], axis=1)


def measure_width(y2: np.ndarray, sr: int, hits: list[tuple[float, float]], percentile: float = 40.0) -> dict | None:
    """Left-right correlation of each band over the hits [(t, valid seconds)] of a stereo stem: the
    `percentile` across hits of side / mid power (bleed mostly widens, so under the median)."""
    if y2.ndim != 2 or y2.shape[1] != 2:
        return None
    ratios = []
    mono = y2.mean(axis=1)
    for t, valid in hits:
        a, m = int(t * sr), int(min(valid, 0.15) * sr)
        if m < int(0.03 * sr) or a + m > len(mono):
            continue
        mid = band_levels(mono[a:a + m], sr, m)
        side = band_levels((y2[a:a + m, 0] - y2[a:a + m, 1]) / 2, sr, m)
        ratios.append(10 ** ((side - mid) / 10))
    if len(ratios) < 3:
        return None
    r = np.percentile(np.array(ratios), percentile, axis=0)
    return {"band_corr": [round(float(v), 3) for v in np.clip((1 - r) / (1 + r), 0, 1)], "percentile": percentile,
            "measured_on": f"{len(ratios)} hits, {percentile:.0f}th percentile of side / mid power per band"}


def variation(doc: dict, vel: int = 0, rr: int = 0) -> dict:
    """Layer `vel` (0 = hardest ... as listed in doc["layers"], hardest LAST) + round robin `rr`."""
    L = (doc.get("layers") or [{}])
    R = (doc.get("round_robins") or [{}])
    a, b = L[min(vel, len(L) - 1)], R[min(rr, len(R) - 1)]
    return {"gain_db": a.get("gain_db", 0.0) + b.get("gain_db", 0.0),
            "band_db": (np.asarray(a.get("band_db", np.zeros(NB))) + np.asarray(b.get("band_db", np.zeros(NB)))).tolist(),
            "decay_scale": a.get("decay_scale", 1.0) * b.get("decay_scale", 1.0),
            "pitch_cents": b.get("pitch_cents", 0.0), "seed": int(doc.get("seed", 0)) + int(b.get("seed", 0))}


# ------------------------------------------------------------------------------------------ hits

def _smooth(v: np.ndarray, k: int) -> np.ndarray:
    k = max(1, int(k))
    c = np.cumsum(np.concatenate([[0.0], v]))
    out = (c[k:] - c[:-k]) / k
    return np.concatenate([np.full(k // 2, out[0]), out, np.full(len(v) - len(out) - k // 2, out[-1])])


def detect_onsets(y: np.ndarray, sr: int, min_gap_s: float = 0.12, rise_db: float = 9.0) -> list[float]:
    """Onsets of separate hits in a clip that has no hit list (foley): a 5 ms loudness curve that
    rises `rise_db` over its lowest point of the last 40 ms, within 30 dB of the loudest moment."""
    hop = int(0.005 * sr)
    m = len(y) // hop
    db = 10 * np.log10(np.mean(y[:m * hop].reshape(m, hop) ** 2, axis=1) + 1e-12)
    top, out, last = db.max(), [], -1e9
    for i in range(1, m):
        lo = i - 1 - int(np.argmin(db[max(0, i - 8):i][::-1]))
        if db[i] - db[lo] >= rise_db and db[i] > top - 30 and (i * hop / sr) - last >= min_gap_s:
            j = next(k for k in range(lo + 1, i + 1) if db[k] - db[lo] >= min(6.0, rise_db))   # where the rise starts
            last = j * hop / sr
            out.append(last)
    return out


def _xcorr_shift(a: np.ndarray, ref: np.ndarray, max_lag: int) -> tuple[int, float]:
    """Lag (samples, + = `a` is late) that lines `a` up with `ref`, and the correlation there."""
    n = len(a)
    N = 1 << int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.fft.rfft(a, N) * np.conj(np.fft.rfft(ref, N)), N)
    lags = np.concatenate([np.arange(0, max_lag + 1), np.arange(-max_lag, 0)])
    vals = c[lags % N]
    i = int(np.argmax(vals))
    den = float(np.sqrt(np.sum(a ** 2) * np.sum(ref ** 2))) or 1.0
    return int(lags[i]), float(vals[i] / den)


def pick_hits(hits: list[dict], others: list[float], length_s: float, max_pool: int = 96) -> list[dict]:
    """The hits worth fitting: {t, valid_s, db, clean}. `valid_s` is how long the hit rings before
    ANY next onset on its stem (the fit ignores a hit past that point); `clean` = no other
    instrument starts within 150 ms before it or 30 ms after it. Clean, long, loud hits first."""
    own = np.array(sorted(h["t"] for h in hits))
    oth = np.array(sorted(others)) if len(others) else np.zeros(0)
    every = np.sort(np.concatenate([own, oth]))
    out = []
    for h in hits:
        t = float(h["t"])
        nxt = every[np.searchsorted(every, t + 0.02)] if np.searchsorted(every, t + 0.02) < len(every) else t + 9.0
        valid = float(min(length_s, nxt - t - 0.004))
        near = oth[(oth > t - 0.15) & (oth < t + 0.03)] if len(oth) else []
        prev = own[own < t - 0.01]
        out.append({"t": t, "valid_s": valid, "db": float(h.get("db") or 0.0), "clean": len(near) == 0,
                    "gap_s": float(t - prev[-1]) if len(prev) else 9.0})
    med = float(np.median([o["db"] for o in out])) if out else 0.0
    out.sort(key=lambda o: (not o["clean"], -min(o["valid_s"], length_s) - 0.15 * min(o["gap_s"], 1.0)
                            + 0.01 * abs(o["db"] - med)))
    long_enough = [o for o in out if o["valid_s"] >= min(0.04, length_s)]
    return (long_enough if len(long_enough) >= 4 else out)[:max_pool]


def cut_and_align(y: np.ndarray, sr: int, picks: list[dict], length_s: float, margin_s: float = 0.010) -> dict:
    """Cut every picked hit, line them up (loudness curve first, then the waveform itself when the
    hits replay one recording), put the common attack PRE_S into the frame and scale each hit to
    unit RMS over its first 120 ms. Returns hits (H, n), valid (samples), corr (each hit's first
    80 ms against the reference), shift_ms (the per-hit onset nuisance), group (the hits that replay
    the most common recording, corr >= 0.6), same (such a group exists), stack (the phase-coherent
    mean of the group: bleed is not coherent, so it drops by 10 log10(hits) dB)."""
    n = int(round((length_s + PRE_S) * sr))
    mg = int(margin_s * sr)
    pr = int(PRE_ROLL_S * sr)
    segs, keep = [], []
    for o in picks:
        a = int(round((o["t"] - PRE_S) * sr)) - mg
        if a - pr < 0 or a + n + 2 * mg > len(y):
            continue
        s = y[a - pr:a + n + 2 * mg].astype(np.float64)
        if np.max(np.abs(s[pr:])) < 1e-5:
            continue
        segs.append(s)
        keep.append(o)
    if not segs:
        raise ValueError("no hit fits inside the audio")
    F = np.stack(segs)
    F = F / (np.sqrt(np.mean(F[:, pr + mg:pr + mg + int(0.12 * sr)] ** 2, axis=1, keepdims=True)) + 1e-9)
    S = F[:, pr:]
    shifts = np.zeros(len(S), dtype=int)
    E = np.stack([_smooth(np.abs(s), int(0.0015 * sr)) for s in S])

    def rolled(M):
        return np.stack([np.roll(m, -int(k)) for m, k in zip(M, shifts)])

    for _ in range(2):                                   # loudness-curve alignment
        ref = np.median(rolled(E), axis=0)
        for i in range(len(S)):
            k, _ = _xcorr_shift(np.roll(E[i], -shifts[i]), ref, mg // 2)
            shifts[i] = np.clip(shifts[i] + k, -mg, mg)
    corr = np.zeros(len(S))
    env_shifts = shifts.copy()
    w0, w1 = mg, mg + int((PRE_S + 0.08) * sr)           # hits are compared on their first 80 ms: what follows is the song

    def win(i, sh):
        return np.roll(S[i], -int(sh))[w0:w1]

    best = (-1, None)
    for r in range(min(12, len(S))):                     # the reference hit: the one most other hits replay
        ref = win(r, env_shifts[r])
        got = [_xcorr_shift(win(i, env_shifts[i]), ref, int(0.006 * sr)) for i in range(len(S))]
        cnt = sum(c >= 0.6 for _, c in got)
        if cnt > best[0]:
            best = (cnt, got)
    group = np.zeros(len(S), dtype=bool)
    if best[0] >= max(4, int(0.15 * len(S))):            # enough hits replay one recording: line the waveforms up
        corr = np.array([c for _, c in best[1]])
        group = corr >= 0.6
        shifts = np.where(group, np.clip(env_shifts + np.array([k for k, _ in best[1]]), -mg, mg), env_shifts)
        for _ in range(2):
            ref = np.mean([win(i, shifts[i]) for i in np.where(group)[0]], axis=0)
            for i in range(len(S)):
                k, corr[i] = _xcorr_shift(win(i, shifts[i]), ref, int(0.0015 * sr))
                if corr[i] >= 0.5:
                    shifts[i] = np.clip(shifts[i] + k, -mg, mg)
            group = corr >= 0.6
    else:
        ref = np.mean([win(i, shifts[i]) for i in range(len(S))], axis=0)
        corr = np.array([_xcorr_shift(win(i, shifts[i]), ref, 0)[1] for i in range(len(S))])
    same = bool(group.sum() >= 4)
    A = rolled(S)
    stack = np.mean(A[group] if same else A, axis=0)
    # the common attack: on the hits with everything under ~130 Hz taken out (a low tail still ringing from the
    # hit before is loud but is no attack), find where the median loudness curve rises fastest, then walk
    # back to where that rise leaves its quietest level of the 15 ms before
    k3 = int(0.0033 * sr)
    rows = A[group] if same else A
    hp = rows - np.stack([_smooth(r_, k3) for r_ in rows])
    env = _smooth(np.median(np.abs(hp), axis=0), int(0.001 * sr))
    w = int(0.0015 * sr)
    rise = env[w:] - env[:-w]
    pk = int(np.argmax(rise[:mg + int(0.06 * sr)])) + w // 2
    lo = max(0, pk - int(0.015 * sr))
    base = float(env[lo:pk + 1].min())
    top = float(env[pk:pk + int(0.02 * sr)].max())
    under = np.where(env[lo:pk + 1] <= base + 0.1 * (top - base))[0]
    on = lo + int(under[-1]) if len(under) else lo
    a = int(np.clip(on - int(PRE_S * sr), 0, 2 * mg))
    hits = A[:, a:a + n]
    AF = rolled(F)
    pre = AF[:, a:a + pr - int(0.003 * sr)]              # what sounded just before each attack
    floors = floor_psd(pre)
    stack_pre = np.mean(pre[group] if same else pre, axis=0)
    valid = np.array([int(min(n, (o["valid_s"] + PRE_S) * sr - (a - mg) - sh)) for o, sh in zip(keep, shifts)])
    return {"hits": hits, "valid": np.maximum(valid, int(0.02 * sr)), "corr": corr, "picks": keep,
            "shift_ms": ((shifts + a - mg) / sr * 1e3).tolist(), "stack": stack[a:a + n],
            "stacked": int(group.sum()) if same else len(A), "same": same, "group": group,
            "floors": floors, "pre": pre, "stack_pre": stack_pre}


def floor_psd(pre: np.ndarray) -> np.ndarray:
    """(H, 513) mean power spectrum (1024-sample Hann frames) of each hit's pre-roll: the bleed and
    old tails the hit lands on. A cell of the hit counts as the instrument only where it stands over
    this floor; under it the fit only asks the model not to be louder than what is there."""
    nfft, hop = FLOOR_NFFT, 256
    w = np.hanning(nfft)
    fr = [np.abs(np.fft.rfft(pre[:, j:j + nfft] * w, axis=1)) ** 2 for j in range(0, pre.shape[1] - nfft + 1, hop)]
    return np.mean(fr, axis=0)


# ------------------------------------------------------------------------------------------ measured start

def _spec_db(y: np.ndarray, sr: int, nfft: int = 1 << 16) -> tuple[np.ndarray, np.ndarray]:
    w = np.hanning(len(y))
    S = np.abs(np.fft.rfft(y * w, nfft))
    return np.fft.rfftfreq(nfft, 1 / sr), 20 * np.log10(S + 1e-12)


def spectral_peaks(y: np.ndarray, sr: int, lo: float, hi: float, k: int, min_ratio: float = 1.12) -> list[tuple[float, float]]:
    """Up to k strongest spectral peaks (Hz, dB) between lo and hi, at least `min_ratio` apart."""
    f, S = _spec_db(y, sr)
    m = (f >= lo) & (f <= hi)
    idx = np.where(m)[0]
    if len(idx) < 3:
        return []
    s = S[idx]
    loc = np.where((s[1:-1] >= s[:-2]) & (s[1:-1] > s[2:]))[0] + 1
    out = []
    for i in sorted(loc, key=lambda i: -s[i]):
        fi = float(f[idx[i]])
        if all(max(fi, g) / min(fi, g) >= min_ratio for g, _ in out):
            out.append((fi, float(s[i])))
        if len(out) == k:
            break
    return out


def band_profile(hits: np.ndarray, valid: np.ndarray, sr: int, floor: np.ndarray | None = None) -> dict:
    """Per band, from the MEDIAN spectrogram of the hits (bleed that is not in most hits drops out)
    minus the median pre-attack floor (bleed that is in all of them): peak level (dB), the time
    constant of the first 20 dB of decay (ms), the slower one after it."""
    nfft, hop = 1024, 128
    H, n = hits.shape
    w = np.hanning(nfft)
    T = 1 + (n - nfft) // hop if n >= nfft else 1
    P = np.full((H, nfft // 2 + 1, T), np.nan)
    for h in range(H):
        for j in range(T):
            if j * hop + nfft <= valid[h] or j == 0:
                seg = hits[h, j * hop:j * hop + nfft]
                seg = np.pad(seg, (0, nfft - len(seg)))
                P[h, :, j] = np.abs(np.fft.rfft(seg * w)) ** 2
    med = np.nan_to_num(np.nanmedian(P, axis=0), nan=0.0)
    Pb = band_masks(nfft, sr) ** 2 @ med                                   # (NB, T)
    if floor is not None:
        Fb = (band_masks(nfft, sr) ** 2 @ floor)[:, None]
        Pb = np.where(Pb > 2.0 * Fb, Pb - Fb, 1e-3 * Pb)                   # same rule as the fit: 3 dB over the floor
    E = 10 * np.log10(Pb + 1e-12)
    tt = (np.arange(T) * hop + nfft / 2) / sr * 1e3
    lvl, tau, tail_ms, tail_db = [], [], [], []
    for b in range(NB):
        e = E[b]
        i0 = int(np.argmax(e))
        lvl.append(float(e[i0]))
        after = np.where(e[i0:] <= e[i0] - 20)[0]
        t20 = (tt[i0 + after[0]] - tt[i0]) if len(after) else (tt[-1] - tt[i0]) * 20 / max(3.0, e[i0] - e[-1])
        tau.append(float(np.clip(t20 / 2.303, 2.0, 1200.0)))
        late = np.where(e[i0:] <= e[i0] - 40)[0]
        t40 = (tt[i0 + late[0]] - tt[i0]) if len(late) else None
        tail_ms.append(float(np.clip(((t40 - t20) / 2.303) if t40 else tau[-1] * 3, 40.0, 3000.0)))
        tail_db.append(-20.0)
    return {"level_db": lvl, "decay_ms": tau, "tail_ms": tail_ms, "tail_db": tail_db, "t_ms": tt.tolist(), "E": E}


def clap_bursts(stack_hits: np.ndarray, sr: int) -> list[float]:
    """Offsets (ms) of the separate bursts of a clap in the first 70 ms, [0.0] when it is one hit:
    peaks of the 1-8 kHz loudness curve, 6-30 ms apart, each within 10 dB of the loudest, with a dip
    of 4 dB or more between neighbours."""
    n = stack_hits.shape[1]
    X = np.fft.rfft(stack_hits, axis=1)
    f = np.fft.rfftfreq(n, 1 / sr)
    X[:, (f < 1000) | (f > 8000)] = 0
    e = _smooth(np.median(np.abs(np.fft.irfft(X, n, axis=1)), axis=0), int(0.002 * sr))
    db = 20 * np.log10(e + 1e-9)
    lim = int(0.07 * sr)
    pk = [i for i in range(1, min(lim, n - 1)) if db[i] >= db[i - 1] and db[i] > db[i + 1] and db[i] > db[:lim].max() - 10]
    out: list[int] = []
    for i in pk:
        if not out:
            out.append(i)
        elif (i - out[-1]) / sr >= 0.006 and db[out[-1]:i].min() <= min(db[out[-1]], db[i]) - 4:
            out.append(i)
        elif db[i] > db[out[-1]] and (i - out[-1]) / sr < 0.006:
            out[-1] = i
    if len(out) < 2:
        return [0.0]
    out = out[:4]
    return [round((i - out[0]) / sr * 1e3, 2) for i in out]


def role_config(role: str) -> dict:
    r = DRUM_ROLES.get(role, role)
    # own_low_hz: under it the low end is the instrument's own (a kick's tail rings into the next kick: what
    # sits before the attack there is not bleed). silent_under_hz: under it the instrument has nothing (a hat
    # over a bass note, a snare over the kick it lands on): never evidence, the model is pulled to silence.
    if r == "kick":
        return {"role": r, "K": 4, "M": 0, "noise": True, "click": True, "range": {"f_hz": [20.0, 1200.0]}, "own_low_hz": 300.0}
    if r == "snare":
        return {"role": r, "K": 3, "M": 0, "noise": True, "click": True, "range": {"f_hz": [100.0, 3000.0]}, "silent_under_hz": 90.0}
    if r == "hat":
        return {"role": r, "K": 0, "M": 6, "noise": True, "click": True, "silent_under_hz": 250.0}
    if r == "perc":
        return {"role": r, "K": 4, "M": 0, "noise": True, "click": True}
    return {"role": "foley", "K": 2, "M": 0, "noise": True, "click": True}


def measured_start(al: dict, sr: int, role: str) -> tuple[dict, dict, dict]:
    """(config, starting parameters in real units, what was measured) from the aligned hits."""
    cfg = role_config(role)
    r = cfg["role"]
    hits, valid, stack = al["hits"], al["valid"], al["stack"]
    ref = stack if al["same"] else hits[int(np.argmax(al["corr"]))]
    pre = int(PRE_S * sr)
    n = hits.shape[1]
    prof = band_profile(hits, valid, sr, np.median(al["floors"], axis=0) if "floors" in al else None)
    lv = np.array(prof["level_db"])
    p: dict = {}
    notes: dict = {"band_level_db": [round(v, 1) for v in lv], "band_decay_ms": [round(v, 1) for v in prof["decay_ms"]]}
    K = cfg["K"]
    tonal_share = {"kick": 0.0, "snare": -10.0, "perc": -8.0, "foley": -14.0, "hat": -30.0}[r]
    # noise band levels: the band's peak power as white-noise density through that band's mask
    bw = (band_masks(1024, sr) ** 2).sum(1)
    dens = lv - 10 * np.log10(bw * 1024 * 0.375 + 1e-9)                    # hann power gain 0.375
    noise_db = dens + (-14.0 if r == "kick" else 0.0)
    p.update(noise_db=noise_db, noise_ms=np.array(prof["decay_ms"]) * (0.5 if r == "kick" else 1.0),
             noise_tail_db=np.full(NB, -24.0), noise_tail_ms=np.array(prof["tail_ms"]), noise_attack_ms=0.4,
             click_db=dens - 6.0, click_ms=1.5, tone_db=np.zeros(NB), bus_drive_db=0.0)
    if r == "snare":
        b = clap_bursts(hits[:min(len(hits), 24)], sr)
        if len(b) > 1:
            cfg["burst_ms"] = b
            p["burst_db"] = np.zeros(len(b))
            p["noise_ms"] = np.minimum(p["noise_ms"], 8.0)
            p["noise_tail_db"] = np.full(NB, -6.0)
            p["noise_tail_ms"] = np.array(prof["decay_ms"])
        notes["clap_bursts_ms"] = b
    if r == "kick":
        late = ref[pre + int(0.05 * sr):]
        pk = spectral_peaks(late if len(late) > 0.05 * sr else ref, sr, 25.0, 160.0, 2, 1.2)
        f_end = pk[0][0] if pk else 50.0
        early = ref[pre:pre + int(0.012 * sr)]
        zc = np.where(np.diff(np.signbit(_lowpass(early, sr, 900.0))))[0]
        f_start = float(np.clip(sr / (2.0 * np.median(np.diff(zc))) if len(zc) >= 3 else 4 * f_end, f_end, 16 * f_end))
        drop = 12 * math.log2(f_start / f_end)
        low_tau = float(np.max(prof["decay_ms"][:3]))
        tok = spectral_peaks(ref[pre:pre + int(0.03 * sr)], sr, 180.0, 900.0, 1)
        f2 = pk[1][0] if len(pk) > 1 else f_end * 1.5
        p.update(f_hz=[f_end, f_end, f2, tok[0][0] if tok else 300.0],
                 drop1_st=[drop * 0.7, drop * 0.5, 2.0, 6.0], drop1_ms=[12.0, 12.0, 10.0, 6.0],
                 drop2_st=[drop * 0.3, drop * 0.2, 0.0, 0.0], drop2_ms=[60.0, 60.0, 100.0, 60.0],
                 level_db=[-6.0, -14.0, -16.0, -14.0], attack_ms=[0.3, 12.0, 1.0, 0.2],
                 decay_ms=[low_tau, low_tau * 1.5, low_tau * 0.6, 14.0], tail_db=[-24.0, -12.0, -30.0, -40.0],
                 tail_ms=[low_tau * 3, low_tau * 3, low_tau * 2, 80.0], drive_db=[6.0, 20.0, 0.0, 3.0],
                 fold=[0.1, 0.1, 0.05, 0.1], bias=[0.0, 0.1, 0.0, 0.0], post_ms=[2000.0, low_tau * 4, 2000.0, 2000.0],
                 phase=[0.0, 0.0, 0.0, 0.0])
        notes.update(f_end_hz=round(f_end, 1), f_start_hz=round(f_start, 1), second_peak_hz=round(f2, 1))
    elif K:
        lo, hi = {"snare": (110.0, 1200.0), "perc": (70.0, 7000.0), "foley": (70.0, 5000.0)}[r]
        pk = spectral_peaks(ref[pre:pre + int(0.08 * sr)], sr, lo, hi, K)
        while len(pk) < K:
            pk.append(((pk[-1][0] * 1.6) if pk else 200.0, (pk[-1][1] - 12) if pk else -20.0))
        top = max(v for _, v in pk)
        bi = [int(np.argmin(np.abs(np.log2(band_centers() / f)))) for f, _ in pk]
        p.update(f_hz=[f for f, _ in pk], drop1_st=[3.0 if r == "snare" else 1.0] * K, drop1_ms=[12.0] * K,
                 drop2_st=[0.0] * K, drop2_ms=[100.0] * K,
                 level_db=[float(np.clip(-10.0 + tonal_share + (v - top), -60, 0)) for _, v in pk],
                 attack_ms=[0.3] * K, decay_ms=[float(prof["decay_ms"][b]) for b in bi], tail_db=[-30.0] * K,
                 tail_ms=[float(prof["tail_ms"][b]) for b in bi], drive_db=[0.0] * K, fold=[0.05] * K,
                 bias=[0.0] * K, post_ms=[2000.0] * K, phase=[0.0] * K)
        notes["partials_hz"] = [round(f, 1) for f, _ in pk]
    if cfg["M"]:
        top3 = float(np.mean(np.sort(prof["decay_ms"][7:])[-3:]))
        p.update(metal_hz=list(METAL_808), metal_db=dens - 16.0, metal_ms=top3, metal_tail_db=-24.0,
                 metal_tail_ms=top3 * 4)
    full = complete(p, cfg)
    # level: the start render gets the hits' loudness (they are unit RMS over 120 ms)
    doc = {"config": cfg, "params": full, "length_ms": n / sr * 1e3, "seed": 0}
    y = render(doc, sr, n=n)
    rms = float(np.sqrt(np.mean(y[:int(0.12 * sr)] ** 2))) + 1e-9
    full["gain_db"] = np.clip(full["gain_db"] - 20 * math.log10(rms), -40, 20)
    return cfg, full, notes


def _lowpass(y: np.ndarray, sr: int, hz: float) -> np.ndarray:
    X = np.fft.rfft(y, 4 * len(y))
    f = np.fft.rfftfreq(4 * len(y), 1 / sr)
    X *= 1.0 / (1.0 + (f / hz) ** 8)
    return np.fft.irfft(X)[:len(y)]


# ------------------------------------------------------------------------------------------ fit (torch)

def to_unit(name: str, cfg: dict, v: np.ndarray) -> np.ndarray:
    lo, hi = bounds(name, cfg)
    v = np.clip(np.asarray(v, dtype=np.float64), lo, hi)
    s = (np.log(v / lo) / math.log(hi / lo)) if SPEC[name][3] == "log" else (v - lo) / (hi - lo)
    s = np.clip(s, 1e-4, 1 - 1e-4)
    return np.log(s / (1 - s))


def from_unit_np(name: str, cfg: dict, u: np.ndarray) -> np.ndarray:
    lo, hi = bounds(name, cfg)
    s = 1 / (1 + np.exp(-u))
    return lo * (hi / lo) ** s if SPEC[name][3] == "log" else lo + (hi - lo) * s


FFTS = ((128, 24), (512, 48), (2048, 96), (8192, 160))     # (window, mel bands the power is pooled into)


def mel_matrix(sr: int, nfft: int, nb: int, fmin: float = 20.0) -> np.ndarray:
    """(bands, nfft // 2 + 1) triangular mel filters, rows summing to 1; filters narrower than one
    bin are dropped, so the low end keeps single-bin detail (a kick's pitch) and the top is pooled
    (noise: one STFT cell of noise scatters ~6 dB around its level, a pooled band does not)."""
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    mel = lambda v: 2595.0 * np.log10(1.0 + np.asarray(v) / 700.0)
    e = np.linspace(mel(fmin), mel(sr / 2.0), nb + 2)
    m = mel(f)
    rows = []
    for i in range(nb):
        up = (m - e[i]) / (e[i + 1] - e[i])
        dn = (e[i + 2] - m) / (e[i + 2] - e[i + 1])
        w = np.maximum(0.0, np.minimum(up, dn))
        if w.sum() > 0:
            rows.append(w / w.sum())
    return np.stack(rows)


def fit(hits: np.ndarray, valid: np.ndarray, weight: np.ndarray, sr: int, cfg: dict, start: dict,
        steps: int = 800, pop: int = 10, q: float = 0.4, seed: int = 0, device: str | None = None,
        log=None, focus: float = 2.0, pre_roll: np.ndarray | None = None) -> dict:
    """Joint gradient fit of the shared parameters to all hits. hits (H, n) unit-RMS, attack at
    PRE_S; valid (H,) samples each hit can be trusted for; weight (H,). A population of `pop`
    parameter sets (the measured start + jittered copies) descends in parallel with Adam; twice the
    worse half is replaced by jittered copies of the better half. Returns the best set (real units),
    its loss in dB, the per-hit gains (dB) and the loss history. `focus` = the exponent on the cell
    weight (how far a cell stands over the floor, 0-1): 2 looks at the dominant cells (hits cut from
    a stem: the quiet cells are mostly bleed), 1 also follows the quiet tail (a clean target)."""
    import torch
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    B = TorchBackend(torch, dev)
    g = torch.Generator(device="cpu").manual_seed(seed)
    H, n = hits.shape
    pre = int(PRE_S * sr)
    names = active(cfg)
    U = {}
    for k in names:
        u0 = torch.as_tensor(to_unit(k, cfg, start[k]), dtype=torch.float32)
        u = u0[None].repeat(pop, *([1] * u0.dim()))
        jit = torch.randn(u.shape, generator=g) * SPEC[k][4]
        jit[0] = 0
        U[k] = (u + jit).to(dev).requires_grad_(True)
    ghit = torch.zeros(pop, H, device=dev, requires_grad=True)

    def real(k):
        lo, hi = bounds(k, cfg)
        s = torch.sigmoid(U[k])
        return lo * (hi / lo) ** s if SPEC[k][3] == "log" else lo + (hi - lo) * s

    def model(noise, click):
        y = synth({k: real(k) for k in names}, cfg, n - pre, sr, B, noise, click)
        return torch.nn.functional.pad(y, (pre, 0))

    def pooled(y, t):                                    # (X, n) -> dB (X, bands, frames)
        S = torch.stft(y, t["nfft"], hop_length=t["hop"], window=t["win"], center=True, return_complex=True).abs()
        return 10 * torch.log10(torch.matmul(t["mb"], S * S) + 1e-12)

    Y = torch.as_tensor(hits, dtype=torch.float32, device=dev)
    hw = torch.as_tensor(weight / weight.sum(), dtype=torch.float32, device=dev)
    T = []
    for nfft, nb in FFTS:
        t = {"nfft": nfft, "hop": nfft // 4, "win": torch.hann_window(nfft, device=dev),
             "mb": torch.as_tensor(mel_matrix(sr, nfft, nb), dtype=torch.float32, device=dev)}
        S = torch.stft(Y, nfft, hop_length=t["hop"], window=t["win"], center=True, return_complex=True).abs()
        Ph = torch.matmul(t["mb"], S * S)                                    # (H, bands, frames) power
        fg = torch.ones_like(Ph)
        fmel = torch.matmul(t["mb"], torch.fft.rfftfreq(nfft, 1.0 / sr).to(dev)[:, None])[None]   # (1, bands, 1) Hz
        if pre_roll is not None:                              # the pre-attack floor of every hit, in this window and these bands
            m = min(nfft, 1 << int(math.log2(pre_roll.shape[1])))
            w = np.hanning(m)
            Pf = np.mean([np.abs(np.fft.rfft(pre_roll[:, j:j + m] * w, axis=1)) ** 2
                          for j in range(0, pre_roll.shape[1] - m + 1, max(1, m // 4))], axis=0)
            if m < nfft:                                 # a longer window than the pre-roll: scale as for a steady tone
                f0, f1 = np.fft.rfftfreq(m, 1.0 / sr), np.fft.rfftfreq(nfft, 1.0 / sr)
                Pf = np.stack([np.interp(f1, f0, row) for row in Pf]) * float((np.hanning(nfft).sum() / w.sum()) ** 2)
            Pf = torch.matmul(t["mb"], torch.as_tensor(Pf, dtype=torch.float32, device=dev)[:, :, None])
            Pf = Pf * (fmel >= float(cfg.get("own_low_hz", 0.0))).float()
            fg = (Ph > 2.0 * Pf).float()
            Ph = torch.where(fg > 0, Ph - Pf, Ph)
        fg = fg * (fmel >= float(cfg.get("silent_under_hz", 0.0))).float()
        Lh = 10 * torch.log10(Ph + 1e-12)
        tt = torch.arange(Lh.shape[-1], device=dev) * t["hop"]
        vm = (tt[None, :] <= torch.as_tensor(valid, device=dev)[:, None]).float()
        vm[:, 0] = 1.0
        floor = float((Lh * fg - 200.0 * (1 - fg)).max()) - 70.0
        Lh = torch.clamp(Lh, min=floor)
        t.update(Lh=Lh, vm=vm, floor=floor, fg=fg, wl=torch.clamp((Lh - floor) / 70.0, 0.0, 1.0) * fg)
        T.append(t)

    def loss_of(y):
        tot = 0.0
        for t in T:
            Lm = torch.clamp(pooled(y, t)[:, None] + ghit[:, :, None, None], min=t["floor"])      # (P, H, bands, frames)
            D = t["Lh"][None] - Lm
            W = torch.maximum(t["wl"][None], torch.clamp((Lm.detach() - t["floor"]) / 70.0, 0.0, 1.0)) ** focus
            W = W * t["vm"][None, :, None, :] * hw[None, :, None, None]
            # under a hit's floor: "not louder than what is there", plus a small pull towards silence
            # (sound needs evidence: a cell must stand over the floor in a quarter of the hits to stay)
            pin = q * torch.relu(D) * t["fg"][None] + (1 - q) * torch.relu(-D) \
                + 0.1 * (1 - t["fg"][None]) * (Lm - t["floor"])
            tot = tot + (W * pin).sum((1, 2, 3)) / W.sum((1, 2, 3))
        return tot / len(T) * 2.0                                                        # ~dB per cell

    def fresh(k):
        return torch.randn(1, n - pre, generator=gg, device=dev)

    gg = torch.Generator(device=dev).manual_seed(seed + 1)
    with torch.no_grad():                               # start gains: level-match every hit
        t = T[1]
        Lm = torch.clamp(pooled(model(fresh(0), fresh(1)), t), min=t["floor"])
        w = t["wl"][None] * t["vm"][None, :, None, :] + 1e-9
        ghit += ((t["Lh"][None] - Lm[:, None]) * w).sum((2, 3)) / w.sum((2, 3))

    def make_opt():
        return torch.optim.Adam([{"params": list(U.values()), "lr": 0.05}, {"params": [ghit], "lr": 0.1}])

    opt = make_opt()
    hist, recent = [], []
    exploit = {int(steps * 0.3), int(steps * 0.55)}
    t0 = time.time()
    for step in range(steps):
        lr = 0.004 + 0.046 * 0.5 * (1 + math.cos(math.pi * step / steps))
        opt.param_groups[0]["lr"] = lr
        opt.param_groups[1]["lr"] = 2 * lr
        opt.zero_grad(set_to_none=True)
        L = loss_of(model(fresh(0), fresh(1)))
        L.sum().backward()
        torch.nn.utils.clip_grad_norm_(list(U.values()) + [ghit], 50.0)
        opt.step()
        ld = L.detach()
        recent = (recent + [ld])[-12:]
        if step % 25 == 0 or step == steps - 1:
            hist.append([step, round(float(ld.min()), 3), round(float(ld.median()), 3)])
            if log:
                log(f"   step {step:4d}  best {float(ld.min()):.3f}  median {float(ld.median()):.3f}  {time.time() - t0:.0f}s")
        if step in exploit and pop >= 4:
            avg = torch.nan_to_num(torch.stack(recent).mean(0), nan=1e9)
            order = torch.argsort(avg)
            half = pop // 2
            with torch.no_grad():
                for j in range(half, pop):
                    src, dst = order[j - half], order[j]
                    for k in names:
                        U[k][dst] = U[k][src] + torch.randn(U[k][src].shape, generator=g).to(dev) * SPEC[k][4] * 0.3
                    ghit[dst] = ghit[src]
            opt = make_opt()
            recent = []
    with torch.no_grad():                               # pick the winner on the renderer's own noise
        tot = 0.0
        for s in range(4):
            nz = B.A(white(n - pre, s)[None])
            ck = B.A(white(n - pre, s + 7919)[None])
            tot = tot + torch.nan_to_num(loss_of(model(nz, ck)), nan=1e9)
        best = int(torch.argmin(tot))
        out = {k: real(k)[best].detach().cpu().double().numpy() for k in names}
        gains = ghit[best].detach().cpu().double().numpy()
        final = float(tot[best] / 4)
    return {"params": out, "loss_db": final, "hit_gain_db": gains, "history": hist, "pop_losses": (tot / 4).cpu().tolist(),
            "device": dev, "seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------------------------------------ how the hits differ

def band_levels(y: np.ndarray, sr: int, n: int) -> np.ndarray:
    """(NB,) dB of a hit's energy per band over its first n samples."""
    seg = y[:n]
    P = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 1 << int(np.ceil(np.log2(max(len(seg), 2)))))) ** 2
    return 10 * np.log10(band_masks((len(P) - 1) * 2, sr) ** 2 @ P + 1e-12)


def _t20(y: np.ndarray, sr: int) -> float | None:
    e = 20 * np.log10(_smooth(np.abs(y), int(0.004 * sr)) + 1e-9)
    i0 = int(np.argmax(e))
    after = np.where(e[i0:] <= e[i0] - 20)[0]
    return float(after[0] / sr * 1e3) if len(after) else None


def measure_variation(al: dict, model: np.ndarray, sr: int, raw_gain_db: np.ndarray) -> dict:
    """How the real hits differ from each other, for the velocity layers and round robins.
    `raw_gain_db` is each hit's loudness in the song (dB, before the unit-RMS scaling). Per band:
    slope (dB of band level per dB of hit loudness: louder hits are usually brighter) and the scatter
    left after that slope (robust std, dB). Decay: slope of log(time to -20 dB) per dB and its scatter.
    The scatter also holds whatever bleed each hit carries, so the renderer uses half of it."""
    hits, valid = al["hits"], al["valid"]
    pre = int(PRE_S * sr)
    use = [i for i in range(len(hits)) if valid[i] >= min(hits.shape[1], int(0.06 * sr))
           and (al["group"][i] or al["group"].sum() < 6)]
    if len(use) < 6:
        use = list(range(len(hits)))
    m = int(min(int(np.median(valid[use])), hits.shape[1]))
    ref = band_levels(model[pre:], sr, m - pre)
    lv = np.stack([band_levels(hits[i][pre:], sr, m - pre) for i in use])
    lv = lv - lv.mean(1, keepdims=True)                      # each hit's own colour, loudness removed
    ref = ref - ref.mean()
    gdb = np.asarray(raw_gain_db, dtype=np.float64)[use]
    gc = gdb - np.median(gdb)
    strong = ref > ref.max() - 30
    slope, scat = np.zeros(NB), np.zeros(NB)
    spread = float(np.percentile(gdb, 95) - np.percentile(gdb, 10)) if len(gdb) > 3 else 0.0
    for b in range(NB):
        d = lv[:, b] - np.median(lv[:, b])
        if spread >= 2.0 and len(use) >= 8:
            slope[b] = float(np.clip(np.polyfit(gc, d, 1)[0], -1.0, 1.0))
        res = d - slope[b] * gc
        scat[b] = float(1.4826 * np.median(np.abs(res - np.median(res))))
    slope[~strong] = 0.0
    scat[~strong] = 0.0                                      # a band the instrument is not in: its scatter is bleed
    t20 = np.array([_t20(hits[i][pre:valid[i]], sr) or np.nan for i in use])
    ok = np.isfinite(t20)
    dslope, dscat = 0.0, 0.0
    if ok.sum() >= 8:
        lt = np.log(t20[ok])
        if spread >= 2.0:
            dslope = float(np.clip(np.polyfit(gc[ok], lt, 1)[0], -0.05, 0.05))
        res = lt - dslope * gc[ok]
        dscat = float(1.4826 * np.median(np.abs(res - np.median(res))))
    return {"hits_measured": len(use), "loudness_spread_db": round(spread, 2),
            "loudness_quantiles_db": [round(float(np.percentile(gdb, q) - np.percentile(gdb, 95)), 2) for q in (10, 50, 95)] if len(gdb) > 3 else [0, 0, 0],
            "band_slope_db_per_db": [round(float(v), 3) for v in slope], "band_scatter_db": [round(float(v), 2) for v in scat],
            "decay_slope_log_per_db": round(dslope, 4), "decay_scatter_log": round(dscat, 3),
            "same_recording": bool(al["same"]), "median_corr": round(float(np.median(al["corr"])), 3)}


def layers_from(var: dict, n_layers: int = 3, n_rr: int = 3, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """(velocity layers soft -> hard, round robins) in the renderer's `variation` units."""
    q10, q50, _ = var["loudness_quantiles_db"]
    if var["loudness_spread_db"] >= 2.0:
        gains = [max(q10, -18.0), max(q50, -12.0), 0.0]
        note = f"measured: the hits span {var['loudness_spread_db']} dB (10th-95th percentile)"
    else:
        gains = [-8.0, -4.0, 0.0]
        note = f"the song plays this hit at one level (spread {var['loudness_spread_db']} dB): the layers only differ in level"
    if n_layers == 2:
        gains = [gains[0], 0.0]
    slope = np.array(var["band_slope_db_per_db"])
    layers = [{"gain_db": round(g, 2), "band_db": [round(float(v), 2) for v in slope * g],
               "decay_scale": round(float(np.exp(var["decay_slope_log_per_db"] * g)), 3), "note": note} for g in gains]
    rs = np.random.RandomState(1000 + seed)
    scat = np.minimum(np.array(var["band_scatter_db"]) * 0.5, 3.0)
    dsc = min(var["decay_scatter_log"] * 0.5, 0.15)
    rr = [{"gain_db": 0.0, "band_db": [0.0] * NB, "decay_scale": 1.0, "pitch_cents": 0.0, "seed": 0}]
    for k in range(1, n_rr):
        z = rs.standard_normal(NB)
        z = np.convolve(np.pad(z, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid") * 1.6      # neighbours move together
        rr.append({"gain_db": round(float(rs.standard_normal() * 0.4), 2), "band_db": [round(float(v), 2) for v in z * scat],
                   "decay_scale": round(float(np.exp(rs.standard_normal() * dsc)), 3),
                   "pitch_cents": 0.0 if var["same_recording"] else round(float(rs.standard_normal() * 6.0), 1),
                   "seed": 0 if var["same_recording"] else k})
    return layers, rr


# ------------------------------------------------------------------------------------------ params.json

def _lst(v, nd=3):
    a = np.asarray(v, dtype=np.float64)
    return round(float(a), nd) if a.ndim == 0 else [round(float(x), nd) for x in a]


def to_doc(cfg: dict, params: dict, length_ms: float, **extra) -> dict:
    doc = {"version": VERSION, "kind": "dsynth-drum", "role": cfg["role"], "config": cfg,
           "length_ms": round(float(length_ms), 2), "seed": 0,
           "units": {"*_hz": "Hz", "*_ms": "ms (time constants: the level falls 8.7 dB per time constant)",
                     "*_db": "dB", "*_st": "semitones above the end pitch", "phase": "cycles", "fold": "0 tanh .. 1 foldback",
                     "bands_hz": [round(float(c), 1) for c in band_centers()]},
           "params": {k: _lst(v) for k, v in complete(params, cfg).items()}}
    doc.update(extra)
    return doc


def describe(doc: dict) -> list[str]:
    """Plain-words lines of what the fitted sound is made of."""
    p, cfg, out = doc["params"], doc["config"], []
    c = band_centers()
    for k in range(cfg.get("K", 0)):
        f = p["f_hz"][k]
        start = f * 2 ** ((p["drop1_st"][k] + p["drop2_st"][k]) / 12)
        out.append(f"partial {k + 1}: {start:.0f} -> {f:.0f} Hz (drops {p['drop1_st'][k]:.1f} st in {p['drop1_ms'][k]:.0f} ms, "
                   f"then {p['drop2_st'][k]:.1f} st in {p['drop2_ms'][k]:.0f} ms), level {p['level_db'][k]:.0f} dB, "
                   f"decay {p['decay_ms'][k]:.0f} ms, drive {p['drive_db'][k]:.0f} dB")
    if cfg.get("noise", True):
        b = int(np.argmax(p["noise_db"]))
        out.append(f"noise: loudest around {c[b]:.0f} Hz, decays {min(p['noise_ms']):.0f}-{max(p['noise_ms']):.0f} ms across the bands"
                   + (f", bursts at {cfg['burst_ms']} ms" if len(cfg.get("burst_ms") or []) > 1 else ""))
    if cfg.get("click", True):
        out.append(f"click: {p['click_ms']:.1f} ms burst, loudest around {c[int(np.argmax(p['click_db']))]:.0f} Hz")
    if cfg.get("M", 0):
        out.append("metal: squares at " + ", ".join(f"{f:.0f}" for f in p["metal_hz"]) + f" Hz, decay {p['metal_ms']:.0f} ms")
    return out


# ------------------------------------------------------------------------------------------ files (main env)

def write_wav24(path: Path, y: np.ndarray, sr: int) -> Path:
    import soundfile as sf
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.wav")
    sf.write(str(tmp), np.clip(y, -1.0, 1.0), sr, subtype="PCM_24")
    os.replace(tmp, path)
    return path


def render_set(doc: dict, folder: Path, name: str, sr: int = OUT_SR) -> list[dict]:
    """Every velocity layer x round robin as <name>_v<i>_rr<j>.wav (48 kHz / 24-bit). The hardest
    layer's first round robin peaks at -1 dBFS; everything else keeps its level relative to it."""
    L, R = doc.get("layers") or [{}], doc.get("round_robins") or [{}]
    top = render_stereo(doc, sr, variation(doc, len(L) - 1, 0))
    scale = 10 ** (-1 / 20) / (float(np.max(np.abs(top))) or 1.0)
    out = []
    for i in range(len(L)):
        for j in range(len(R)):
            y = render_stereo(doc, sr, variation(doc, i, j)) * scale
            pk = float(np.max(np.abs(y)))
            if pk > 0.999:
                y *= 0.999 / pk
            f = write_wav24(Path(folder) / f"{name}_v{i + 1}_rr{j + 1}.wav", y, sr)
            out.append({"file": f.name, "vel": i + 1, "rr": j + 1, "peak_dbfs": round(20 * math.log10(max(pk, 1e-9)), 2)})
    return out


def sfz_text(name: str, files: list[dict], key: int = 36, folder: str = "oneshot") -> str:
    nv = max(f["vel"] for f in files)
    nr = max(f["rr"] for f in files)
    edges = [0] + [int(round(127 * (i + 1) / nv)) for i in range(nv)]
    lines = [f"// {name}: rebuilt by rea-audio's differentiable drum synth (nothing here is cut from the song)",
             f"// {nv} velocity layers x {nr} round robins, 48 kHz / 24-bit", "<control>", f"default_path={folder}/",
             "<global>", f"key={key} pitch_keytrack=0 loop_mode=one_shot amp_veltrack=40"]
    for v in range(1, nv + 1):
        lines.append(f"<group> lovel={edges[v - 1] + 1} hivel={edges[v]} seq_length={nr}")
        for f in files:
            if f["vel"] == v:
                lines.append(f"<region> sample={f['file']} seq_position={f['rr']}")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------ LMMS

def kicker_guess(doc: dict) -> dict:
    """LMMS Kicker settings read off the fitted kick's body partial (the loudest low one)."""
    p = doc["params"]
    k = int(np.argmax(np.array(p["level_db"]) - 100.0 * (np.array(p["f_hz"]) > 200)))
    f = p["f_hz"][k]
    start = f * 2 ** ((p["drop1_st"][k] + p["drop2_st"][k]) / 12)
    return {"startfreq": float(np.clip(start, 5, 1000)), "endfreq": float(np.clip(f, 5, 1000)),
            "decay": float(np.clip(4.0 * p["decay_ms"][k], 30, 2000)), "dist": float(np.clip(p["drive_db"][k] * 2.0, 0, 100)),
            "distend": float(np.clip(p["drive_db"][k] * 1.0, 0, 100)), "gain": 1.0, "env": 0.25, "noise": 0.02,
            "click": 0.3, "slope": float(np.clip(p["drop1_ms"][k] / max(4.0 * p["decay_ms"][k], 1.0), 0.01, 1.0))}


KICKER_RANGE = {"startfreq": (5, 1000), "endfreq": (5, 1000), "decay": (5, 5000), "dist": (0, 100), "distend": (0, 100),
                "gain": (0.1, 5), "env": (0.01, 1), "noise": (0, 1), "click": (0, 1), "slope": (0.001, 1)}


def kicker_xml(k: dict):
    import xml.etree.ElementTree as ET
    inst = ET.Element("instrument", {"name": "kicker"})
    a = {n: f"{float(k[n]):.4f}" for n in KICKER_RANGE}
    a.update(startnote="0", endnote="0", version="1", syncmode="0", decay_numerator="4", decay_denominator="4")
    ET.SubElement(inst, "kicker", a)
    return inst


def test_project(tracks: list[tuple[str, object, int]], note_ticks: int = 384) -> str:
    """A one-note LMMS project: every (name, <instrument> element, basenote) on its own track, one
    note at tick 0 on that basenote (so an AudioFileProcessor plays the file at its own pitch)."""
    import xml.etree.ElementTree as ET
    root = ET.Element("lmms-project", {"version": "1.0", "type": "song", "creator": "LMMS", "creatorversion": "1.2.2"})
    ET.SubElement(root, "head", {"timesig_numerator": "4", "timesig_denominator": "4", "mastervol": "100",
                                 "masterpitch": "0", "bpm": "120"})
    tc = ET.SubElement(ET.SubElement(root, "song"), "trackcontainer", {"type": "song"})
    for name, inst, base in tracks:
        tr = ET.SubElement(tc, "track", {"type": "0", "name": name, "muted": "0", "solo": "0"})
        it = ET.SubElement(tr, "instrumenttrack", {"pan": "0", "pitch": "0", "pitchrange": "1", "fxch": "0",
                                                   "basenote": str(base), "usemasterpitch": "0", "vol": "100"})
        it.append(inst)
        pat = ET.SubElement(tr, "pattern", {"pos": "0", "name": name, "type": "1", "muted": "0", "steps": "16"})
        ET.SubElement(pat, "note", {"pos": "0", "len": str(note_ticks), "key": str(base), "vol": "100", "pan": "0"})
    ET.indent(root, space=" ")
    return '<?xml version="1.0"?>\n<!DOCTYPE lmms-project>\n' + ET.tostring(root, encoding="unicode") + "\n"


def _eval_metrics():
    import importlib.util
    path = Path(__file__).resolve().parents[2] / "scripts" / "eval_recreation.py"
    spec = importlib.util.spec_from_file_location("eval_recreation", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load44(path: Path) -> np.ndarray:
    import soundfile as sf
    y, sr = sf.read(str(path), dtype="float64", always_2d=True)
    y = y.mean(axis=1)
    if sr != 44100:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=44100)
    return y


def kicker_emulate(k: dict, n: int, sr: int = 44100, seed: int = 0) -> np.ndarray:
    """What LMMS 1.2.2's Kicker plays for these settings (plugins/kicker/KickerOsc.h, read from the
    source): one sine whose frequency falls from startfreq to endfreq as 1 - (t / decay)^slope, an
    amplitude of 1 - (t / decay)^env, `click` as a start phase, noise^2 of white noise, then the
    "Distortion" waveshaper x (|x| + d) / (x^2 + (d - 1) |x| + 1) with d sliding from dist to distend.
    Only used to search settings quickly: the choice is made on real LMMS renders."""
    L = max(1.0, float(k["decay"]) * sr / 1000.0)
    r = np.minimum(np.arange(n) / L, 1.0)
    gain = 1.0 - r ** float(k["env"])
    f = float(k["endfreq"]) + (float(k["startfreq"]) - float(k["endfreq"])) * (1.0 - r ** float(k["slope"])) * (r < 1.0)
    f = np.concatenate([[float(k["startfreq"])], f[:-1]])
    ph = float(k["click"]) * 0.25 + np.cumsum(f) / sr
    nz = float(k["noise"]) ** 2
    x = (np.sin(2 * np.pi * ph) * (1.0 - nz) + np.random.RandomState(seed).uniform(-1, 1, n) * gain * gain * nz) * gain
    d = float(k["dist"]) + (float(k["distend"]) - float(k["dist"])) * r
    ax = np.abs(x)
    return float(k["gain"]) * x * (ax + d) / (x * x + (d - 1.0) * ax + 1.0)


def kicker_search(target: np.ndarray, guess: dict, sr: int = 44100, rounds: int = 3, per_round: int = 160,
                  keep: int = 6, seed: int = 0) -> list[tuple[float, dict]]:
    """The `keep` best Kicker settings for a target kick, by eval_recreation's score on the
    emulation: a random search that narrows around its best finds. [(score, settings), ...]."""
    ev = _eval_metrics()
    rs = np.random.RandomState(seed)
    n = len(target)
    logk = ("startfreq", "endfreq", "decay", "gain", "slope", "env")

    def score(k):
        y = kicker_emulate(k, n, sr)
        return ev.metrics(target, y, kick=True)["score"] if np.max(np.abs(y)) > 1e-6 else -1.0

    pool = [(score(guess), dict(guess))]
    for rnd in range(rounds):
        width = (0.6, 0.25, 0.1)[min(rnd, 2)]
        seeds = [k for _, k in sorted(pool, key=lambda t: -t[0])[:keep]]
        for i in range(per_round):
            k = dict(seeds[i % len(seeds)])
            for nme, (lo, hi) in KICKER_RANGE.items():
                if rs.rand() < 0.3:
                    continue
                if nme in logk:
                    k[nme] = float(np.clip(k[nme] * math.exp(rs.standard_normal() * width * (0.25 if nme == "endfreq" else 1.0)), lo, hi))
                else:
                    k[nme] = float(np.clip(k[nme] + rs.standard_normal() * width * (hi - lo) * 0.3, lo, hi))
            k["startfreq"] = max(k["startfreq"], k["endfreq"])
            pool.append((score(k), k))
    return sorted(pool, key=lambda t: -t[0])[:keep]


def lmms_map(doc: dict, idir: Path, name: str, seed: int = 0) -> dict:
    """Choose and VERIFY the LMMS instrument by rendering it headless (`lmms rendertracks` on a
    one-note project): the hardest one-shot through AudioFileProcessor and, for kicks, the six best
    Kicker settings found on the emulation. Every render is scored against our own clean one-shot
    with scripts/eval_recreation.metrics. Kicker is chosen only when its best real render comes
    within 10 points of what the one-shot itself scores through AudioFileProcessor."""
    import soundfile as sf
    from ..remake import lmms_instruments as LI
    ev = _eval_metrics()
    idir = Path(idir)
    L = doc.get("layers") or [{}]
    shot = idir / "oneshot" / f"{name}_v{len(L)}_rr1.wav"
    target = _load44(shot)
    res = {"how": "audiofileprocessor", "src": shot.as_posix(), "basenote": 57, "oneshot": True,
           "note": "play as a step note (negative length): the whole file rings out; one-shots are 48 kHz / 24-bit"
                   + (", stereo" if sf.info(str(shot)).channels == 2 else "")}
    if LI.lmms_exe() is None:
        res.update(verified=False, why="lmms.exe not found")
        return res
    kick = doc["config"]["role"] == "kick"
    cands = [("afp", LI.afp(shot), None, None)]
    if kick:
        for i, (sc, k) in enumerate(kicker_search(target, kicker_guess(doc), seed=seed)):
            cands.append((f"kicker{i}", kicker_xml(k), k, sc))
    folder = idir / "lmms"
    folder.mkdir(parents=True, exist_ok=True)
    mmp = folder / "test.mmp"
    ticks = int(math.ceil(max(len(target) / 44100.0, max((c[2]["decay"] / 1e3 for c in cands if c[2]), default=0.0)) * 2 * 48)) + 48
    tmp = mmp.with_suffix(".tmp")
    tmp.write_text(test_project([(nme, inst, 57) for nme, inst, _, _ in cands], note_ticks=ticks), encoding="utf-8")
    os.replace(tmp, mmp)
    files = LI.render_tracks(mmp, folder / "tracks", [c[0] for c in cands], timeout=600)
    best, log = None, []
    for nme, _, k, emu in cands:
        f = files.get(nme)
        if not f:
            continue
        y = _load44(f)
        if np.max(np.abs(y)) < 1e-5:
            log.append({"track": nme, "silent": True})
            continue
        m = ev.metrics(target, y, kick=kick)
        log.append({"track": nme, "score": m["score"], "mel_db": m["mel_db"], "env_db": m["env_db"], "emulated_score": emu})
        if nme == "afp":
            res.update(verified=True, afp_score=m["score"], afp_mel_db=m["mel_db"], afp_render=Path(f).as_posix(),
                       lmms_render_sr=sf.info(str(f)).samplerate)
        elif best is None or m["score"] > best[0]:
            best = (m["score"], k, m, Path(f).as_posix(), emu)
    res.setdefault("verified", False)
    if best:
        res["kicker"] = {"settings": {k: round(v, 4) for k, v in best[1].items()}, "score": best[0], "mel_db": best[2]["mel_db"],
                         "env_db": best[2]["env_db"], "pitch_ct": best[2].get("pitch_ct"), "render": best[3],
                         "emulated_score": best[4], "candidates_rendered": len(cands) - 1,
                         "xml": {**{k: round(v, 4) for k, v in best[1].items()}, "startnote": 0, "endnote": 0, "version": 1},
                         "note_length": "hold each note at least `decay` ms (Kicker stops at note-off)"}
        if res.get("afp_score") is not None and best[0] >= res["afp_score"] - 10.0:
            res.update(how="kicker", why=f"Kicker's LMMS render scores {best[0]} / 100 against our one-shot "
                                         f"(the one-shot itself through AudioFileProcessor: {res['afp_score']})")
        else:
            res["why"] = (f"Kicker's best LMMS render scores {best[0]} / 100 against our one-shot (mel {best[2]['mel_db']} dB; the "
                          f"one-shot itself through AudioFileProcessor: {res.get('afp_score')}): it is one sine with one "
                          f"waveshaper and no EQ, no second partial, no tail - so the rendered one-shot is used")
    res["renders"] = log
    return res


# ------------------------------------------------------------------------------------------ orchestration (main env)

def gpu_lock(timeout_s: float = 3600.0, poll_s: float = 3.0):
    """Context manager: create D:/cache/tmp/rea-gpu.lock exclusively with our PID, delete it after.
    Waits while another job holds it."""
    import contextlib

    @contextlib.contextmanager
    def held():
        GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        while True:
            try:
                fd = os.open(str(GPU_LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except FileExistsError:
                if time.time() - t0 > timeout_s:
                    raise TimeoutError(f"{GPU_LOCK} held for over {timeout_s:.0f}s")
                time.sleep(poll_s)
        try:
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            yield
        finally:
            try:
                os.unlink(str(GPU_LOCK))
            except FileNotFoundError:
                pass
    return held()


def jobs_for(out: Path, dest: Path = DEST, only: str | None = None, steps: int = 500, pop: int = 8,
             extra: dict | None = None) -> list[dict]:
    """One fit job per drum-like instrument of a breakdown (work/instruments.json)."""
    out = Path(out).absolute()                         # absolute, NOT resolve(): out/ is a junction and stays one
    res = json.loads((out / "work" / "instruments.json").read_text(encoding="utf-8"))
    slug = out.name
    jobs = []
    tails = [o for o in res["instruments"] if o.get("role") == "pitched kick tail"]
    listless = set()
    for inst in res["instruments"]:
        role = DRUM_ROLES.get(inst["role"])
        if role is None or (only and only not in (inst["id"], inst["role"])):
            continue
        stem = inst.get("stem")
        src = out / "work" / "stems" / f"{stem}.wav"
        if not src.exists():
            src = out / "work" / "master.wav"
        if not inst.get("hit_list"):                       # a foley clip: its hits are found by onset, once per source
            if src in listless:
                continue
            listless.add(src)
        own = [inst]
        source: object = src.as_posix()
        hit_list = inst.get("hit_list") or []
        note = None
        if role == "kick" and tails and hit_list:          # a pitched kick: fit the note it plays most
            th = sorted((h["t"], h.get("f0")) for h in (tails[0].get("hit_list") or []) if h.get("f0"))
            tt = np.array([t for t, _ in th])
            semis = []
            for h in hit_list:
                i = int(np.searchsorted(tt, h["t"] - 0.03)) if len(tt) else 0
                ok = i < len(tt) and tt[i] - h["t"] < 0.15
                semis.append(int(round(12 * math.log2(th[i][1] / 55.0))) if ok else None)
            known = [v for v in semis if v is not None]
            if known:
                mode = max(set(known), key=known.count)
                keep = [h for h, v in zip(hit_list, semis) if v == mode]
                if len(keep) >= 12:
                    hit_list = keep
                    note = {"tail_note_hz": round(55.0 * 2 ** (mode / 12), 2), "hits_on_it": len(keep), "of": len(semis)}
        if role == "kick" and tails:                       # hardstyle: the separator put the kick's tail in the bass stem
            own += tails
            source = [src.as_posix()] + [(out / "work" / "stems" / f"{t['stem']}.wav").as_posix() for t in tails[:1]]
        stems_used = {o.get("stem") for o in own}
        others = [h["t"] for o in res["instruments"] if all(o is not w for w in own) and o.get("stem") in stems_used
                  for h in (o.get("hit_list") or [])]
        clean = CLEAN / slug / inst["id"] / "target.wav"
        jobs.append({"slug": slug, "id": inst["id"], "role": role, "source": source,
                     "hits": [{"t": h["t"], "end": h.get("end"), "db": h.get("db")} for h in hit_list], "pitched_kick": note,
                     "others": others, "clean": clean.as_posix() if clean.exists() else None,
                     "sample_ms": (inst.get("sample") or {}).get("length_ms"), "sfz_key": inst.get("sfz_key") or 36,
                     "out": (Path(dest) / slug / inst["id"]).as_posix(), "steps": steps, "pop": pop,
                     "breakdown": out.as_posix(), **(extra or {})})
    return jobs


def variant_score(num: dict) -> float:
    """What a fit variant is ranked by: the ear judge's score when it ran, else eval_recreation's
    score against the stacked hits."""
    e = (num.get("ear") or {}).get("after") or {}
    if e.get("score") is not None:
        return float(e["score"])
    return float((((num.get("stack") or num.get("sample") or {}).get("after")) or {}).get("score") or 0.0)


def variants_of(job: dict) -> list[tuple[str, dict]]:
    """A job is fitted once to the cut hits + their stack, and - when a clean target exists - once
    more with the clean target leading; the judge picks (see run_fits)."""
    if "w_clean" in job:
        return [("as-asked", {})]
    out = [("hits", {"w_clean": 0.0})]
    if job.get("clean"):
        out.append(("clean", {"w_clean": 3.0, "w_stack_beside_clean": 1.0, "focus": 2.0}))
    return out


def run_fits(jobs: list[dict], batch: int = 6, root: Path | None = None) -> list[Path]:
    """Fit every job (and its variants) in the torch env. The GPU lock is taken once per `batch` fits
    (~40 s each) and given back in between, so another workflow's job can run. Then, on the CPU:
    each variant is rendered and judged, the best one's files become the instrument folder's."""
    import shutil
    from .. import config, util
    files, plan = [], []
    for job in jobs:
        idir = Path(job["out"])
        for tag, over in variants_of(job):
            vdir = idir / "variants" / tag
            vdir.mkdir(parents=True, exist_ok=True)
            util.write_json(vdir / "job.json", {**job, **over, "out": vdir.as_posix()})
            files.append(vdir / "job.json")
            plan.append((idir, tag))
    root = Path(root or (Path(jobs[0]["out"]).parent.parent if jobs else DEST))
    root.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(files), batch):
        chunk = files[i:i + batch]
        with gpu_lock():
            util.run_model(config.TORCH_PY, [config.RUNNERS / "dsynth_drums.py", *chunk], root,
                           f"dsynth drums {len(chunk)} fits ({chunk[0].parent.parent.parent.name} ...)", timeout=3600)
    done = []
    for idir in dict.fromkeys(p[0] for p in plan):
        tags = [t for d, t in plan if d == idir]
        scores = {}
        for tag in tags:
            if (idir / "variants" / tag / "params.json").exists():
                scores[tag] = variant_score(finish(idir / "variants" / tag, lmms=False, quick=True)["numbers"]) if len(tags) > 1 else 0.0
        if not scores:
            continue
        best = max(scores, key=scores.get)
        for f in ("params.json", "fit.json", "job.json", "target_stack.wav", "target_best.wav"):
            shutil.copyfile(idir / "variants" / best / f, idir / (f + ".tmp"))
            os.replace(idir / (f + ".tmp"), idir / f)
        util.write_json(idir / "variants.json", {"kept": best, "scores": scores,
                                                 "ranked_by": "rea_audio.ear score (eval_recreation score when the ear is missing)"})
        done.append(idir)
    return done


def numbers(idir: Path, job: dict, doc: dict, name: str, quick: bool = False) -> dict:
    """Before / after with scripts/eval_recreation.metrics. Reference = the breakdown's own stacked
    sample.wav (so the numbers line up with eval_recreation's table) and, separately, the hits the
    fit saw (target_stack.wav = their phase-coherent mean). before = the old patch (recreated_synth
    = pure synth; recreated = synth + a transient CUT from the song), after = our hardest one-shot."""
    ev = _eval_metrics()
    idir = Path(idir)
    L = doc.get("layers") or [{}]
    ours = _load44(idir / "oneshot" / f"{name}_v{len(L)}_rr1.wav")
    kick = doc["config"]["role"] == "kick"
    old = Path(job["breakdown"]) / "remake" / "instruments" / job["id"]
    refs = {"sample": old / "sample.wav", "stack": idir / "target_stack.wav", "best_hit": idir / "target_best.wav"}
    cands = {"before_synth": old / "recreated_synth.wav", "before": old / "recreated.wav"}
    out: dict = {}
    keep = ("score", "mel_db", "mel_fg", "env_db", "attack_db", "cen_oct", "pitch_ct")
    for rn, rp in refs.items():
        if not rp.exists():
            continue
        ref = _load44(rp)
        row = {}
        for cn, cp in cands.items():
            if cp.exists():
                m = ev.metrics(ref, _load44(cp), kick=kick)
                row[cn] = {k: m.get(k) for k in keep}
        m = ev.metrics(ref, ours, kick=kick)
        row["after"] = {k: m.get(k) for k in keep}
        out[rn] = row
    out["ear"] = ear_numbers(idir, job, name, len(L), {} if quick else {**cands, "cut_sample": old / "sample.wav"})
    return out


def ear_numbers(idir: Path, job: dict, name: str, n_layers: int, others: dict) -> dict:
    """rea_audio.ear (the judge calibrated to the listener's verdicts), when that module exists: every
    candidate one-shot is played on the instrument's hit list (ear.place) and judged against the stem
    + master over the 8 s where the instrument is most alone. `cut_sample` = the sample cut from the
    song that the kit ships today (what the listener called rough)."""
    try:
        from .. import ear
        if not job.get("hits"):
            return {"unavailable": "no hit list in the breakdown (foley clip)"}
        ref, ctx = ear.reference_for(job["breakdown"], job["id"])
        import soundfile as sf
        if not ref.get("stem"):                            # a clip with no stems: the clip itself is the reference
            ref = {"stem": job["source"] if isinstance(job["source"], str) else job["source"][0]}
        info = sf.info(ref["stem"] if isinstance(ref["stem"], str) else ref["stem"][0])
        ctx["span"] = list(ear.pick_moment(ref, ctx, 8.0))
        res = {"span": ctx["span"]}
        files = {"after": idir / "oneshot" / f"{name}_v{n_layers}_rr1.wav", **others}
        for cn, cp in files.items():
            if not Path(cp).exists():
                continue
            cand = ear.place(str(cp), ctx["hits"], info.duration, sr=info.samplerate)
            r = ear.compare((cand, info.samplerate), ref, ctx)
            res[cn] = {"score": r.get("score"), "grade": r.get("grade"), "verdict": r.get("verdict"),
                       "words": r.get("words"), "errs": {a: round(float(v["err"]), 2) for a, v in (r.get("aspects") or {}).items() if v.get("err") is not None}}
        return res
    except Exception as exc:                               # noqa: BLE001 - optional judge
        return {"unavailable": f"{type(exc).__name__}: {exc}"[:300]}


def finish(idir: Path, lmms: bool = True, quick: bool = False) -> dict:
    """params.json -> one-shots, SFZ, LMMS mapping (verified by a headless render), numbers.json."""
    from .. import util
    idir = Path(idir)
    doc = json.loads((idir / "params.json").read_text(encoding="utf-8"))
    job = json.loads((idir / "job.json").read_text(encoding="utf-8"))
    name = job["id"]
    if (doc.get("stereo") or {}).get("percentile") != 40.0 and (idir / "fit.json").exists():   # width, measured here
        import soundfile as sf
        srcs = job["source"] if isinstance(job["source"], list) else [job["source"]]
        ys = [sf.read(s, dtype="float64", always_2d=True) for s in srcs]
        m = min(len(y) for y, _ in ys)
        fitj = json.loads((idir / "fit.json").read_text(encoding="utf-8"))
        w = measure_width(sum(y[:m] for y, _ in ys), ys[0][1], [(h["t"], h["valid_ms"] / 1e3) for h in fitj["hits"]])
        if w:
            doc["stereo"] = w
            util.write_json(idir / "params.json", doc)
    files = render_set(doc, idir / "oneshot", name)
    util.write_text(idir / f"{name}.sfz", sfz_text(name, files, key=int(job.get("sfz_key") or 36)))
    num = numbers(idir, job, doc, name, quick)
    util.write_json(idir / "numbers.json", num)
    lm = lmms_map(doc, idir, name) if lmms else {"how": "audiofileprocessor", "verified": False, "why": "not run"}
    util.write_json(idir / "lmms.json", lm)
    return {"dir": idir.as_posix(), "files": [f["file"] for f in files], "numbers": num, "lmms": lm,
            "describe": describe(doc)}


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m rea_audio.dsynth.drums", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="fit every drum-like instrument of a breakdown (GPU, torch env)")
    f.add_argument("out", nargs="+", help="breakdown folder(s), e.g. out/the-sun-will-rise")
    f.add_argument("--only")
    f.add_argument("--dest", default=str(DEST))
    f.add_argument("--steps", type=int, default=500)
    f.add_argument("--set", action="append", default=[], help="job override, e.g. --set w_clean=3")
    f.add_argument("--pop", type=int, default=8)
    f.add_argument("--no-lmms", action="store_true")
    r = sub.add_parser("render", help="render one one-shot from params.json")
    r.add_argument("params")
    r.add_argument("wav")
    r.add_argument("--vel", type=int, default=None)
    r.add_argument("--rr", type=int, default=1)
    r.add_argument("--sr", type=int, default=OUT_SR)
    d = sub.add_parser("finish", help="re-render one-shots / SFZ / LMMS mapping / numbers of a fitted folder")
    d.add_argument("dir")
    d.add_argument("--no-lmms", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "render":
        doc = json.loads(Path(a.params).read_text(encoding="utf-8"))
        nv = len(doc.get("layers") or [{}])
        y = render(doc, a.sr, variation(doc, (a.vel or nv) - 1, a.rr - 1))
        write_wav24(Path(a.wav), y / (np.max(np.abs(y)) or 1.0) * 10 ** (-1 / 20), a.sr)
        return 0
    if a.cmd == "finish":
        print(json.dumps(finish(Path(a.dir), lmms=not a.no_lmms)["numbers"], indent=1))
        return 0
    extra = {k: float(v) for k, v in (s.split("=", 1) for s in a.set)}
    jobs = [j for o in a.out for j in jobs_for(Path(o), Path(a.dest), a.only, a.steps, a.pop, extra)]
    by_dir = {Path(j["out"]): j for j in jobs}
    for idir in run_fits(jobs, root=Path(a.dest)):
        job = by_dir[idir]
        res = finish(idir, lmms=not a.no_lmms)
        s = res["numbers"].get("sample") or {}
        print(f"{job['slug']}/{job['id']}: before {((s.get('before_synth') or s.get('before') or {}).get('score'))} "
              f"-> after {(s.get('after') or {}).get('score')}  LMMS: {res['lmms']['how']}  {idir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
