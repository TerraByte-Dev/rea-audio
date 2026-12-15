"""Small numpy synths that rebuild an extracted instrument, and a fitter that tunes them to it.

Each patch type is a handful of knobs a person can turn in any synth (FL 3xOsc / Sytrus, LMMS
TripleOscillator, Vital, Serum): pitch, envelope, drive, filter. `fit()` searches those knobs so the
render sounds like the extracted sample: it minimises a distance over the log-mel spectrogram (how
the spectrum moves in time), a finer view of the first 80 ms (the transient), the fine low spectrum
(pitch) and the amplitude envelope. The search is bounded and has a hard cap on renders: from the
measured start, a global look, then a sparse evolution search (1-3 knobs moved at a time), run twice
independently with the better result kept.
The match score (0-1) is the distance mapped through exp(-d / 12 dB): 1 = identical,
0.85 ~ 2 dB average error, 0.6 ~ 6 dB.

The models:
  kick     sine with a two-stage pitch fall (fast 'click' sweep + slower 'punch' sweep), hold + fade,
           a waveshaper (soft clip / hard clip / wavefolder), a tone tilt, a low-pass, a noise click
           with its own length and colour, and an 'air' layer (noise under the whole body).
  snare    two tuned body modes (a drum head rings on more than one note) with a pitch drop,
           coloured band noise, a snap transient, drive.
  clap     noise bursts with their own spacing and length, then a tail.
  hat      white noise + six square waves at the 808 cymbal ratios (base pitch is a knob), band-limited.
  tonal    one oscillator shape (saw / square / sine / WAVETABLE) stacked in unison, a resonant
           low-pass whose cutoff can move (filter envelope), ADSR, pitch glide, waveshaper, noise layer.
  partials / fm / riser: as before (inharmonic hits, noise sweeps).

WAVETABLE: `extract_wavetable()` measures one cycle of a pitched sample at its steadiest stretch
(every harmonic's level and phase, written back as 2048 samples). That single cycle is the sound's
actual waveform: Vital, Serum and LMMS load it as a single-cycle .wav. As the `wave` of a tonal patch
it replaces the textbook saw / square.

HYBRID: where synthesis cannot reach a transient, `hybridize()` keeps the first ~20 ms of the
extracted hit and crossfades into the synthesised body (lined up in time and level).

Two patch types rebuild sounds with no single pitch (a bell, a cowbell, a metallic hit, a chop whose
partials are not one harmonic series): "partials" (additive: up to four sines at measured frequencies,
each with its own level and decay) and "fm" (two-operator FM: a carrier, a modulator at a ratio, an
index that fades). The caller fits both and keeps the closer one.

The patches are MODELS, not the producer's preset: a fitted kick says "a sine falling 180 -> 49 Hz
in 40 ms, driven hard", which is a way to build that sound, not proof of how it was built.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

SR = 44100
FLOOR_DB = -70.0
WT_SIZE = 2048      # single-cycle wavetable length (Serum / Vital / LMMS all read 2048)
WT_HARMONICS = 128  # harmonics kept in a patch's wavetable
WT_FRAMES = 6       # cycles measured along the sound (attack -> end): the table a wavetable synth morphs through

# name -> (lo, hi, scale, unit, plain words). scale: log | lin | int
SPECS: dict[str, dict[str, tuple]] = {
    "kick": {
        "pitch_start_hz": (50.0, 1200.0, "log", "Hz", "pitch at the very start of the hit (the 'click' of the sweep)"),
        "pitch_end_hz": (25.0, 160.0, "log", "Hz", "pitch the kick settles on (its tail note)"),
        "sweep_ms": (3.0, 300.0, "log", "ms", "time for the fast pitch fall to get 90% of the way down"),
        "punch_st": (0.0, 24.0, "lin", "semitones", "second, slower pitch fall: how far above the tail note it starts (0 = off)"),
        "punch_ms": (20.0, 600.0, "log", "ms", "time for that slower fall to get 90% of the way down"),
        "body_attack_ms": (0.5, 250.0, "log", "ms", "rise time of the body (1 = instant; 50+ = the tail swells in after the click, as in a hardstyle kick)"),
        "hold_ms": (0.0, 600.0, "lin", "ms", "time at full level before the fade starts"),
        "decay_ms": (20.0, 2000.0, "log", "ms", "fade time from full level to -40 dB"),
        "drive_db": (0.0, 40.0, "lin", "dB", "gain into the distortion: 0 = clean sine, 20+ = square-ish (heavily distorted)"),
        "shape": (0, 2, "int", "0=soft clip 1=hard clip 2=wavefolder", "distortion curve"),
        "tone_db_oct": (-6.0, 6.0, "lin", "dB/octave", "tilt EQ after the distortion, around 200 Hz (- = darker tail, + = brighter)"),
        "lowpass_hz": (150.0, 16000.0, "log", "Hz", "low-pass filter after the distortion"),
        "click_db": (-60.0, 0.0, "lin", "dB", "level of a short noise click on the attack, relative to the body"),
        "click_ms": (0.5, 40.0, "log", "ms", "length of that click (fade to -40 dB)"),
        "click_hz": (300.0, 9000.0, "log", "Hz", "the click is noise above this frequency (lower = thud, higher = tick)"),
        "air_db": (-60.0, 0.0, "lin", "dB", "noise layer under the whole body, following its volume (-60 = off)"),
    },
    "snare": {
        "body_hz": (80.0, 450.0, "log", "Hz", "pitch of the drum body (a decaying sine)"),
        "body_decay_ms": (10.0, 500.0, "log", "ms", "body fade time to -40 dB"),
        "body_bend_st": (0.0, 24.0, "lin", "semitones", "the body starts this far above its pitch and drops in ~30 ms"),
        "body2_ratio": (1.2, 3.2, "log", "x", "second body tone = body pitch x this (a drum head's second mode: ~1.6, 2.1 or 2.3)"),
        "body2_db": (-60.0, 0.0, "lin", "dB", "level of the second body tone against the first (-60 = off)"),
        "noise_hz": (400.0, 9000.0, "log", "Hz", "centre of the band-passed noise (the snare wires / rattle)"),
        "noise_width_oct": (0.3, 5.0, "lin", "octaves", "width of that noise band"),
        "noise_color_db_oct": (-6.0, 6.0, "lin", "dB/octave", "noise colour: 0 = white, -3 = pink (darker), + = brighter"),
        "noise_decay_ms": (20.0, 1000.0, "log", "ms", "noise fade time to -40 dB"),
        "body_db": (-40.0, 12.0, "lin", "dB", "body level relative to the noise"),
        "snap_db": (-60.0, 6.0, "lin", "dB", "bright click on the attack (first ~4 ms), relative to the noise (-60 = off)"),
        "drive_db": (0.0, 24.0, "lin", "dB", "soft-clip gain"),
    },
    "clap": {
        "bursts": (1, 5, "int", "count", "number of quick noise bursts at the start (a real clap is 3-4)"),
        "spacing_ms": (2.0, 30.0, "log", "ms", "gap between the bursts"),
        "burst_decay_ms": (2.0, 30.0, "log", "ms", "fade of each burst but the last to -40 dB"),
        "noise_hz": (400.0, 7000.0, "log", "Hz", "centre of the band-passed noise"),
        "noise_width_oct": (0.3, 5.0, "lin", "octaves", "width of that noise band"),
        "noise_color_db_oct": (-6.0, 6.0, "lin", "dB/octave", "noise colour: 0 = white, - = darker, + = brighter"),
        "tail_decay_ms": (20.0, 1500.0, "log", "ms", "fade of the last burst / room tail to -40 dB"),
        "drive_db": (0.0, 18.0, "lin", "dB", "soft-clip gain"),
    },
    "hat": {
        "highpass_hz": (300.0, 14000.0, "log", "Hz", "high-pass on the noise: where the hat's sizzle starts"),
        "lowpass_hz": (3000.0, 20000.0, "log", "Hz", "low-pass: how much top-end air"),
        "color_db_oct": (-9.0, 9.0, "lin", "dB/octave", "tilt between those two filters (- = darker, + = brighter)"),
        "attack_ms": (0.1, 20.0, "log", "ms", "rise time"),
        "decay_ms": (10.0, 2500.0, "log", "ms", "fade to -40 dB (closed hat ~50 ms, open hat / crash 300+ ms)"),
        "metal_db": (-40.0, 12.0, "lin", "dB", "level of six inharmonic square waves (the 808-style metallic ring) against the noise"),
        "metal_hz": (120.0, 900.0, "log", "Hz", "lowest of those six squares (808 cymbal: 205 Hz); the other five keep the 808 ratios"),
    },
    "tonal": {
        "wave": (0, 2, "int", "0=saw 1=square 2=sine 3=wavetable", "oscillator shape"),
        "voices": (1, 9, "int", "count", "stacked oscillators (unison); 5-9 with detune = supersaw"),
        "detune_cents": (0.0, 60.0, "lin", "cents", "spread of the unison voices"),
        "cutoff_hz": (80.0, 16000.0, "log", "Hz", "low-pass filter cutoff (where it rests)"),
        "resonance": (0.5, 8.0, "log", "Q", "filter resonance: 0.7 = none, 2+ = a peak at the cutoff"),
        "cutoff_env_oct": (-3.0, 6.0, "lin", "octaves", "filter envelope: the cutoff starts this far above (+) or below (-) and moves to rest"),
        "cutoff_decay_ms": (5.0, 2000.0, "log", "ms", "time for the cutoff to get 90% of the way to rest"),
        "attack_ms": (0.5, 1500.0, "log", "ms", "envelope attack"),
        "decay_ms": (5.0, 4000.0, "log", "ms", "envelope decay to the sustain level"),
        "sustain": (0.0, 1.0, "lin", "0-1", "sustain level"),
        "release_ms": (5.0, 1500.0, "log", "ms", "fade after the note is let go"),
        "gate_ms": (0.0, 4000.0, "lin", "ms", "how long the note is held before it is let go (0 = held to the end of the sound)"),
        "tail_db": (-60.0, 0.0, "lin", "dB", "what keeps ringing after the note is let go (reverb / delay), against the held note (-60 = nothing)"),
        "drive_db": (0.0, 36.0, "lin", "dB", "gain into the distortion"),
        "shape": (0, 2, "int", "0=soft clip 1=hard clip 2=wavefolder", "distortion curve"),
        "glide_st": (-12.0, 12.0, "lin", "semitones", "pitch offset at the note start, gliding to the note (pitch envelope)"),
        "glide_ms": (1.0, 600.0, "log", "ms", "time of that glide"),
        "noise_db": (-60.0, 0.0, "lin", "dB", "noise layer through the same filter (-60 = off)"),
    },
    "partials": {
        "f1_hz": (20.0, 16000.0, "log", "Hz", "frequency of the strongest sine (partial 1)"),
        "f2_hz": (20.0, 16000.0, "log", "Hz", "frequency of partial 2"),
        "f3_hz": (20.0, 16000.0, "log", "Hz", "frequency of partial 3"),
        "f4_hz": (20.0, 16000.0, "log", "Hz", "frequency of partial 4"),
        "l2_db": (-60.0, 6.0, "lin", "dB", "level of partial 2 against partial 1 (-60 = off)"),
        "l3_db": (-60.0, 6.0, "lin", "dB", "level of partial 3 against partial 1 (-60 = off)"),
        "l4_db": (-60.0, 6.0, "lin", "dB", "level of partial 4 against partial 1 (-60 = off)"),
        "d1_ms": (5.0, 4000.0, "log", "ms", "fade of partial 1 to -40 dB"),
        "d2_ms": (5.0, 4000.0, "log", "ms", "fade of partial 2 to -40 dB"),
        "d3_ms": (5.0, 4000.0, "log", "ms", "fade of partial 3 to -40 dB"),
        "d4_ms": (5.0, 4000.0, "log", "ms", "fade of partial 4 to -40 dB"),
        "attack_ms": (0.1, 200.0, "log", "ms", "rise time of every partial"),
    },
    "fm": {
        "carrier_hz": (20.0, 12000.0, "log", "Hz", "pitch of the carrier sine (the tone you hear)"),
        "ratio": (0.25, 12.0, "log", "x", "modulator frequency = carrier x ratio (whole numbers = harmonic, others = metallic)"),
        "index": (0.0, 20.0, "lin", "", "FM amount at the attack: 0 = plain sine, 2-5 = bright, 10+ = clangy"),
        "index_decay_ms": (5.0, 4000.0, "log", "ms", "time for the FM amount to fade to -40 dB (the brightness dying away)"),
        "decay_ms": (5.0, 4000.0, "log", "ms", "volume fade to -40 dB"),
        "attack_ms": (0.1, 200.0, "log", "ms", "volume rise time"),
    },
    "riser": {
        "cutoff_start_hz": (80.0, 6000.0, "log", "Hz", "filter cutoff at the start of the sweep"),
        "sweep_oct": (0.5, 8.0, "lin", "octaves", "how far the cutoff climbs over the riser"),
        "curve": (0.3, 4.0, "log", "", "sweep shape: 1 = even in octaves, >1 = most of the rise at the end"),
        "level_start_db": (-48.0, 0.0, "lin", "dB", "level at the start relative to the end (volume swell)"),
        "resonance": (0.5, 8.0, "log", "Q", "filter resonance (a whistling peak at the cutoff)"),
    },
}

# Defaults are NEUTRAL for every knob added after the first version, so an old patch.json (without
# those knobs) renders exactly the sound it was fitted as.
DEFAULTS = {
    "kick": {"pitch_start_hz": 250.0, "pitch_end_hz": 50.0, "sweep_ms": 40.0, "punch_st": 0.0, "punch_ms": 120.0,
             "body_attack_ms": 0.8, "hold_ms": 60.0, "decay_ms": 300.0, "drive_db": 6.0, "shape": 0, "tone_db_oct": 0.0, "lowpass_hz": 8000.0,
             "click_db": -24.0, "click_ms": 13.8, "click_hz": 2000.0, "air_db": -60.0},
    "snare": {"body_hz": 190.0, "body_decay_ms": 120.0, "body_bend_st": 0.0, "body2_ratio": 1.6, "body2_db": -60.0,
              "noise_hz": 3000.0, "noise_width_oct": 2.0, "noise_color_db_oct": 0.0, "noise_decay_ms": 200.0,
              "body_db": -6.0, "snap_db": -60.0, "drive_db": 3.0},
    "clap": {"bursts": 3, "spacing_ms": 10.0, "burst_decay_ms": 8.0, "noise_hz": 1500.0, "noise_width_oct": 1.5,
             "noise_color_db_oct": 0.0, "tail_decay_ms": 250.0, "drive_db": 0.0},
    "hat": {"highpass_hz": 7000.0, "lowpass_hz": 16000.0, "color_db_oct": 0.0, "attack_ms": 0.5, "decay_ms": 80.0,
            "metal_db": -30.0, "metal_hz": 205.3},
    "tonal": {"wave": 0, "voices": 1, "detune_cents": 10.0, "cutoff_hz": 4000.0, "resonance": 0.7071,
              "cutoff_env_oct": 0.0, "cutoff_decay_ms": 100.0, "attack_ms": 5.0, "decay_ms": 300.0,
              "sustain": 0.7, "release_ms": 50.0, "gate_ms": 0.0, "tail_db": -60.0, "drive_db": 0.0, "shape": 0, "glide_st": 0.0, "glide_ms": 30.0,
              "noise_db": -60.0},
    "partials": {"f1_hz": 440.0, "f2_hz": 880.0, "f3_hz": 1320.0, "f4_hz": 1760.0, "l2_db": -60.0, "l3_db": -60.0,
                 "l4_db": -60.0, "d1_ms": 300.0, "d2_ms": 300.0, "d3_ms": 300.0, "d4_ms": 300.0, "attack_ms": 1.0},
    "fm": {"carrier_hz": 440.0, "ratio": 1.4, "index": 3.0, "index_decay_ms": 200.0, "decay_ms": 400.0, "attack_ms": 1.0},
    "riser": {"cutoff_start_hz": 300.0, "sweep_oct": 4.0, "curve": 1.0, "level_start_db": -24.0, "resonance": 1.5},
}

WAVES = ["saw", "square", "sine", "wavetable"]
SHAPES = ["soft clip", "hard clip", "wavefolder"]
METAL_RATIOS = (1.0, 1.4827, 1.8003, 2.5460, 2.6303, 3.8967)   # 808 cymbal: 205.3 304.4 369.6 522.7 540 800 Hz
# knobs that hold a pitch (not a filter): what `transpose()` moves
PITCH_KNOBS = {"kick": ("pitch_start_hz", "pitch_end_hz"), "snare": ("body_hz",), "clap": (), "hat": ("metal_hz",),
               "partials": ("f1_hz", "f2_hz", "f3_hz", "f4_hz"), "fm": ("carrier_hz",), "riser": ("cutoff_start_hz",)}
# knobs that follow the pitch when a drum is re-tuned as a whole (a sampler shifts everything)
TONE_KNOBS = {"kick": ("click_hz",), "snare": ("noise_hz",), "clap": ("noise_hz",), "hat": ("highpass_hz",)}


# ------------------------------------------------------------------------------------------ renders

def _sos(kind, f, sr, order=2):
    from scipy.signal import butter
    nyq = sr / 2 * 0.98
    if kind == "band":
        lo, hi = max(20.0, f[0]), min(nyq, f[1])
        if hi <= lo * 1.05:
            hi = min(nyq, lo * 1.1)
        if lo >= hi:
            lo = hi / 1.1
        return butter(order, [lo, hi], btype="band", fs=sr, output="sos")
    return butter(order, min(max(f, 20.0), nyq), btype=kind, fs=sr, output="sos")


def _filt(kind, x, f, sr, order=2):
    from scipy.signal import sosfilt
    return sosfilt(_sos(kind, f, sr, order), x)


def _drive(x, drive_db, shape=0):
    """Waveshaper on a signal peaking near 1. 0 = tanh soft clip; 1 = hard clip; 2 = sine wavefolder
    (past full scale the wave folds back on itself: new harmonics that a clipper cannot make)."""
    g = 10 ** (drive_db / 20)
    shape = int(round(shape))
    if shape == 1:
        return np.clip(g * x, -1.0, 1.0) if g > 1.001 else x
    if shape == 2:
        return np.sin(np.pi / 2 * g * x) if g > 1.001 else x
    if g <= 1.001:
        return x
    return np.tanh(g * x) / math.tanh(g)


def _fade40(t, ms):
    """Exponential fade reaching -40 dB at `ms`."""
    return np.exp(-t / max(ms / 1000, 1e-4) * math.log(100))


def _band(f, width_oct):
    h = 2 ** (width_oct / 2)
    return (f / h, f * h)


@lru_cache(maxsize=16)
def _noise_cached(n, seed):
    y = np.random.default_rng(seed).standard_normal(n)
    y.setflags(write=False)
    return y


def _noise(n, seed):
    return _noise_cached(int(n), int(seed))


def _tilt(y, db_oct, sr, pivot=1000.0):
    """Tilt EQ: `db_oct` dB per octave around `pivot` (zero phase, +-30 dB at most)."""
    if abs(db_oct) < 0.05:
        return y
    n = len(y)
    f = np.fft.rfftfreq(n, 1 / sr)
    g = np.clip(db_oct * np.log2(np.maximum(f, 20.0) / pivot), -30.0, 30.0)
    return np.fft.irfft(np.fft.rfft(y) * 10 ** (g / 20), n)


def _unit(y):
    return y / (np.abs(y).max() or 1)


def kick(p, n, sr, seed=0):
    t = np.arange(n) / sr
    f0, f1 = p["pitch_start_hz"], p["pitch_end_hz"]
    tau = max(p["sweep_ms"], 0.1) / 1000 / math.log(10)
    pst = p.get("punch_st", 0.0)
    if pst > 0.01:   # two stages: a slow fall onto the tail note, and the fast click sweep on top of it
        slow = f1 * 2 ** (pst / 12 * np.exp(-t / (max(p["punch_ms"], 1.0) / 1000 / math.log(10))))
        f = slow + (f0 - f1 * 2 ** (pst / 12)) * np.exp(-t / tau)
        f = np.maximum(f, 10.0)
    else:
        f = f1 + (f0 - f1) * np.exp(-t / tau)
    body = np.sin(2 * np.pi * np.cumsum(f) / sr)
    att = max(p.get("body_attack_ms", 0.8), 0.1) / 1000
    hold = att + p["hold_ms"] / 1000
    env = np.where(t < hold, 1.0, _fade40(np.maximum(t - hold, 0), p["decay_ms"]))
    env *= np.clip(t / att, 0, 1)
    y = _drive(body * env, p["drive_db"], p.get("shape", 0))
    y = _tilt(y, p.get("tone_db_oct", 0.0), sr, 200.0)
    if p["lowpass_hz"] < sr / 2 * 0.95:
        y = _filt("low", y, p["lowpass_hz"], sr)
    click_on, air_on = p["click_db"] > -59, p.get("air_db", -60.0) > -59
    if click_on or air_on:
        nz = _filt("high", _noise(n, seed), p.get("click_hz", 2000.0), sr)
        nz = nz / (np.abs(nz).max() or 1)
        ref = np.abs(y).max() or 1.0
        if click_on:
            c = nz * _fade40(t, p.get("click_ms", 13.8))
            y = y + c / (np.abs(c).max() or 1) * 10 ** (p["click_db"] / 20)
        if air_on:
            y = y + nz * env * 10 ** (p["air_db"] / 20) * ref
    return y


def snare(p, n, sr, seed=0):
    t = np.arange(n) / sr
    bend = p.get("body_bend_st", 0.0)
    if bend > 0.01:
        ph = 2 * np.pi * np.cumsum(p["body_hz"] * 2 ** (bend / 12 * np.exp(-t / 0.013))) / sr
    else:
        ph = 2 * np.pi * p["body_hz"] * t
    body = np.sin(ph) * _fade40(t, p["body_decay_ms"])
    b2 = p.get("body2_db", -60.0)
    if b2 > -59:
        body = body + 10 ** (b2 / 20) * np.sin(ph * p.get("body2_ratio", 1.6) + 1.0) * _fade40(t, p["body_decay_ms"] * 0.7)
    wn = _noise(n, seed)
    nz = _filt("band", wn, _band(p["noise_hz"], p["noise_width_oct"]), sr)
    nz = _tilt(nz, p.get("noise_color_db_oct", 0.0), sr, p["noise_hz"])
    nz = nz / (np.abs(nz).max() or 1) * _fade40(t, p["noise_decay_ms"])
    y = nz + body * 10 ** (p["body_db"] / 20)
    sn = p.get("snap_db", -60.0)
    if sn > -59:
        c = _filt("high", wn, 3000.0, sr) * _fade40(t, 4.0)
        y = y + c / (np.abs(c).max() or 1) * 10 ** (sn / 20)
    y *= np.clip(t / 0.0008, 0, 1)
    return _drive(y / (np.abs(y).max() or 1), p["drive_db"])


def clap(p, n, sr, seed=0):
    t = np.arange(n) / sr
    k = int(round(p["bursts"]))
    sp = p["spacing_ms"] / 1000
    env = np.zeros(n)
    for i in range(k):
        t0 = i * sp
        last = i == k - 1
        e = np.where(t >= t0, _fade40(np.maximum(t - t0, 0), p["tail_decay_ms"] if last else p.get("burst_decay_ms", 8.0)), 0.0)
        env = np.maximum(env, e)
    nz = _filt("band", _noise(n, seed), _band(p["noise_hz"], p["noise_width_oct"]), sr)
    nz = _tilt(nz, p.get("noise_color_db_oct", 0.0), sr, p["noise_hz"])
    y = nz / (np.abs(nz).max() or 1) * env
    return _drive(y / (np.abs(y).max() or 1), p["drive_db"])


def hat(p, n, sr, seed=0):
    t = np.arange(n) / sr
    x = _noise(n, seed)
    if p["metal_db"] > -39:
        # six inharmonic squares (the 808 cymbal recipe), mixed under the noise
        base = p.get("metal_hz", 205.3)
        m = sum(np.sign(np.sin(2 * np.pi * min(base * rr, sr * 0.45) * t)) for rr in METAL_RATIOS)
        x = x + m / 6 * 10 ** (p["metal_db"] / 20) * 3
    lo = min(p["lowpass_hz"], sr / 2 * 0.95)
    x = _filt("high", x, p["highpass_hz"], sr, 4)
    if lo > p["highpass_hz"] * 1.1 and lo < sr / 2 * 0.94:
        x = _filt("low", x, lo, sr)
    x = _tilt(x, p.get("color_db_oct", 0.0), sr, math.sqrt(p["highpass_hz"] * max(lo, p["highpass_hz"] * 1.1)))
    env = np.clip(t / max(p["attack_ms"] / 1000, 1e-4), 0, 1) * _fade40(t, p["decay_ms"])
    return x * env


# ---- oscillators: every shape is a band-limited single-cycle table read at the voice's phase

def _harm_table(amp: np.ndarray, phase: np.ndarray, size: int = WT_SIZE) -> np.ndarray:
    """One cycle from harmonic levels (linear) and phases: sum of amp[h-1] * cos(2 pi h x + phase[h-1])."""
    k = min(len(amp), size // 2 - 1)
    spec = np.zeros(size // 2 + 1, complex)
    spec[1:k + 1] = amp[:k] * np.exp(1j * phase[:k]) * (size / 2)
    return np.fft.irfft(spec, size)


@lru_cache(maxsize=64)
def _std_table(wave: int, nharm: int) -> np.ndarray:
    h = np.arange(1, max(1, nharm) + 1, dtype=float)
    if wave == 0:      # saw rising -1 -> 1: -(2/pi) sum sin(2 pi h x) / h
        amp, ph = 2 / np.pi / h, np.full(len(h), np.pi / 2)
    elif wave == 1:    # square: (4/pi) sum over odd h of sin(2 pi h x) / h
        amp, ph = np.where(h % 2 == 1, 4 / np.pi / h, 0.0), np.full(len(h), -np.pi / 2)
    else:
        amp, ph = np.where(h == 1, 1.0, 0.0), np.full(len(h), -np.pi / 2)
    tab = _harm_table(amp, ph)
    tab.setflags(write=False)
    return tab


_WT_CACHE: dict = {}


def _wt_arrays(wt: dict) -> tuple[np.ndarray, np.ndarray]:
    """(frames x harmonics) linear levels and the (harmonics,) phases of a patch's wavetable. A
    single-cycle table has one frame ("harmonics_db"); a morphing one has "frames_db"."""
    db = np.atleast_2d(np.asarray(wt.get("frames_db") or [wt["harmonics_db"]], float))
    return np.where(db <= -79.5, 0.0, 10 ** (db / 20)), np.asarray(wt["phases"], float)


def _wt_tables(wt: dict, nharm: int) -> np.ndarray:
    """(frames, WT_SIZE) band-limited cycles, every frame at the same loudness (the patch's own
    envelope sets the level)."""
    key = (hash(tuple(map(tuple, wt["frames_db"])) if wt.get("frames_db") else tuple(wt["harmonics_db"])),
           hash(tuple(wt["phases"])), nharm)
    tabs = _WT_CACHE.get(key)
    if tabs is None:
        amp, ph = _wt_arrays(wt)
        k = max(1, min(nharm, amp.shape[1], len(ph)))
        tabs = np.array([_harm_table(a[:k], ph[:k]) for a in amp])
        tabs /= np.maximum(np.sqrt(np.mean(tabs ** 2, axis=1, keepdims=True)), 1e-9)
        if len(_WT_CACHE) > 256:
            _WT_CACHE.clear()
        _WT_CACHE[key] = tabs
    return tabs


def _read(tab: np.ndarray, phase: np.ndarray) -> np.ndarray:
    x = (phase % 1.0) * len(tab)
    i = x.astype(np.int64)
    fr = x - i
    i %= len(tab)
    return tab[i] * (1 - fr) + tab[(i + 1) % len(tab)] * fr


def _read_morph(tabs: np.ndarray, phase: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Read a (frames, size) table at `phase`, crossfading between the frames around `pos` (0..frames-1)."""
    size = tabs.shape[1]
    x = (phase % 1.0) * size
    i = x.astype(np.int64)
    fr = x - i
    i %= size
    j = (i + 1) % size
    a = np.minimum(pos.astype(np.int64), len(tabs) - 1)
    b = np.minimum(a + 1, len(tabs) - 1)
    m = pos - a
    lo = tabs[a, i] * (1 - fr) + tabs[a, j] * fr
    hi = tabs[b, i] * (1 - fr) + tabs[b, j] * fr
    return lo * (1 - m) + hi * m


def _biquad_lp(fc, q, sr):
    w = 2 * math.pi * min(max(fc, 20.0), sr * 0.49) / sr
    a = math.sin(w) / (2 * max(q, 0.3))
    c = math.cos(w)
    b = np.array([(1 - c) / 2, 1 - c, (1 - c) / 2]) / (1 + a)
    return b, np.array([1.0, -2 * c / (1 + a), (1 - a) / (1 + a)])


def _lowpass_env(y, fc_t, q, sr, k=5):
    """Resonant low-pass whose cutoff follows `fc_t` (Hz per sample): `k` fixed filters spread over
    the cutoff's range, crossfaded sample by sample (cheap, and close for the smooth envelopes here)."""
    from scipy.signal import lfilter
    lo, hi = float(fc_t.min()), float(fc_t.max())
    if hi / max(lo, 1e-9) < 1.03:
        return lfilter(*_biquad_lp((lo + hi) / 2, q, sr), y)
    grid = np.geomspace(lo, hi, k)
    pos = np.clip(np.log(fc_t / lo) / math.log(hi / lo), 0, 1) * (k - 1)
    out = np.zeros(len(y))
    for j, fc in enumerate(grid):
        w = np.clip(1 - np.abs(pos - j), 0, 1)
        if w.any():
            out += w * lfilter(*_biquad_lp(float(fc), q, sr), y)
    return out


def tonal(p, n, sr, seed=0, f0=220.0, stereo=False):
    t = np.arange(n) / sr
    wave = int(round(p["wave"]))
    v = max(1, int(round(p["voices"])))
    bend = 2 ** (p["glide_st"] / 12 * np.exp(-t / max(p["glide_ms"] / 1000 / math.log(10), 1e-4)))
    top = f0 * 2 ** ((max(p["glide_st"], 0.0) + (p["detune_cents"] / 100 if v > 1 else 0.0)) / 12)
    nharm = max(1, int(sr * 0.47 / top))
    nharm = nharm if nharm < 32 else int(2 ** (math.floor(math.log2(nharm) * 4) / 4))   # few distinct tables
    wt = p.get("wavetable") if wave == 3 else None
    tabs = pos = None
    if wt:
        tabs = _wt_tables(wt, nharm)
        if len(tabs) > 1:   # morph through the measured frames at the times they were measured
            pos = np.interp(t * 1000, wt["frame_times_ms"], np.arange(len(tabs)))
        tab = tabs[-1]
    else:
        tab = _std_table(min(wave, 2), nharm)
    y = np.zeros((2, n) if stereo else n)
    for i in range(v):  # fixed start phases: the same patch always renders the same beating
        c = 0.0 if v == 1 else (i / (v - 1) - 0.5) * 2 * p["detune_cents"]
        f = f0 * 2 ** (c / 1200) * bend
        ph = (i * 0.618034) % 1.0 + np.cumsum(f) / sr
        s = _read(tab, ph) if pos is None else _read_morph(tabs, ph, pos)
        if stereo:   # voices spread left to right, the centre voice in the middle
            pan = 0.5 if v == 1 else i / (v - 1)
            y[0] += s * math.cos(pan * math.pi / 2) * math.sqrt(2)
            y[1] += s * math.sin(pan * math.pi / 2) * math.sqrt(2)
        else:
            y += s
    y /= math.sqrt(v)
    nd = p.get("noise_db", -60.0)
    if nd > -59:
        y = y + _noise(n, seed) * 10 ** (nd / 20) * 0.5
    ce = p.get("cutoff_env_oct", 0.0)
    q = p.get("resonance", 0.7071)
    if abs(ce) > 0.02 or p["cutoff_hz"] < sr / 2 * 0.95 or q > 0.75:
        fc = p["cutoff_hz"] * 2 ** (ce * np.exp(-t / max(p.get("cutoff_decay_ms", 100.0) / 1000 / math.log(10), 1e-4)))
        fc = np.clip(fc, 30.0, sr * 0.47)
        y = np.array([_lowpass_env(ch, fc, q, sr) for ch in y]) if stereo else _lowpass_env(y, fc, q, sr)
    a = max(p["attack_ms"], 0.1) / 1000
    d = max(p["decay_ms"], 1) / 1000
    s = p["sustain"]
    env = np.where(t < a, t / a, s + (1 - s) * np.exp(-np.maximum(t - a, 0) / (d / math.log(100))))
    rel = max(p["release_ms"], 1) / 1000
    gate = p.get("gate_ms", 0.0) / 1000
    if gate > 0.002 and gate < n / sr:      # let go inside the sound: an exponential release (-40 dB in release_ms)
        g = int(gate * sr)
        tail = np.ones(n)
        tail[g:] = _fade40(t[g:] - t[g], p["release_ms"])
        tdb = p.get("tail_db", -60.0)
        if tdb > -59:                       # a reverb-like remainder: slow fade (-40 dB in 1.5 s) from tail_db
            tail[g:] = np.maximum(tail[g:], 10 ** (tdb / 20) * _fade40(t[g:] - t[g], 1500.0))
        tail *= np.clip((n / sr - t) / 0.003, 0, 1)
    else:                                   # held to the end: a short linear fade closes it
        tail = np.clip((n / sr - t) / rel, 0, 1)
    y = y * env * tail
    return _drive(y / (np.abs(y).max() or 1), p["drive_db"], p.get("shape", 0))


def riser(p, n, sr, seed=0):
    from scipy.signal import iirpeak, lfilter, butter
    x = _noise(n, seed)
    blk = 512
    nb = max(1, n // blk + 1)
    u = (np.arange(nb) / max(nb - 1, 1)) ** p["curve"]
    fc = p["cutoff_start_hz"] * 2 ** (p["sweep_oct"] * u)
    y = np.zeros(n)
    zi_lp = None
    zi_pk = None
    for i in range(nb):
        a0, a1 = i * blk, min(n, (i + 1) * blk)
        if a0 >= n:
            break
        f = float(min(max(fc[i], 30.0), sr / 2 * 0.9))
        b, a = butter(2, f, btype="low", fs=sr)
        bp, ap = iirpeak(f, max(p["resonance"], 0.5), fs=sr)
        if zi_lp is None:
            zi_lp, zi_pk = np.zeros(2), np.zeros(2)
        seg, zi_lp = lfilter(b, a, x[a0:a1], zi=zi_lp)
        pk, zi_pk = lfilter(bp, ap, seg, zi=zi_pk)
        y[a0:a1] = seg + pk * (p["resonance"] / 4)
    t = np.arange(n) / n
    lvl = 10 ** (p["level_start_db"] * (1 - t) / 20)
    return y * lvl


def partials(p, n, sr, seed=0):
    """Additive: up to four sines, each at its own frequency, level and decay (fixed start phases)."""
    t = np.arange(n) / sr
    y = np.zeros(n)
    for k in range(1, 5):
        lv = 0.0 if k == 1 else p[f"l{k}_db"]
        if lv <= -59.5:
            continue
        f = min(p[f"f{k}_hz"], sr / 2 * 0.95)
        y += 10 ** (lv / 20) * np.sin(2 * np.pi * f * t + k * 0.7) * _fade40(t, p[f"d{k}_ms"])
    return y * np.clip(t / max(p["attack_ms"] / 1000, 1e-4), 0, 1)


def fm(p, n, sr, seed=0):
    """Two-operator FM: sin(2 pi fc t + I(t) sin(2 pi fc ratio t)), I(t) fading to -40 dB."""
    t = np.arange(n) / sr
    fc = min(p["carrier_hz"], sr / 2 * 0.95)
    fmod = min(fc * p["ratio"], sr / 2 * 0.95)
    idx = p["index"] * _fade40(t, p["index_decay_ms"])
    y = np.sin(2 * np.pi * fc * t + idx * np.sin(2 * np.pi * fmod * t))
    return y * _fade40(t, p["decay_ms"]) * np.clip(t / max(p["attack_ms"] / 1000, 1e-4), 0, 1)


RENDER = {"kick": kick, "snare": snare, "clap": clap, "hat": hat, "tonal": tonal, "riser": riser,
          "partials": partials, "fm": fm}


def _params(patch: dict) -> dict:
    typ = patch["type"]
    p = {**DEFAULTS[typ], **{k: v for k, v in patch.items() if k in SPECS[typ]}}
    if typ == "tonal" and patch.get("wavetable"):
        p["wavetable"] = patch["wavetable"]
    return p


def render(patch: dict, sr: int = SR, seed: int = 0, stereo: bool = False) -> np.ndarray:
    """Render a patch (as written to patch.json) to a float32 one-shot, peak 0.9. `stereo` (tonal
    only): the unison voices spread left to right, returned as (n, 2)."""
    typ = patch["type"]
    p = _params(patch)
    n = max(64, int(patch.get("length_ms", 500) / 1000 * sr))
    if typ == "tonal":
        y = tonal(p, n, sr, seed, f0=float(patch.get("f0_hz") or 220.0), stereo=stereo)
        if stereo:
            y = y.T
    else:
        y = RENDER[typ](p, n, sr, seed)
    y = np.nan_to_num(y)
    return (y / (np.abs(y).max() or 1) * 0.9).astype(np.float32)


def transpose(patch: dict, semitones: float) -> dict:
    """The same patch re-tuned: a tonal patch plays another note; a drum has every pitched part
    (and the noise colour that goes with it) moved together, as a sampler would."""
    k = 2 ** (semitones / 12)
    typ = patch["type"]
    out = dict(patch)
    if typ == "tonal":
        out["f0_hz"] = round(float(patch.get("f0_hz") or 220.0) * k, 3)
        return out
    for name in PITCH_KNOBS.get(typ, ()) + TONE_KNOBS.get(typ, ()):
        if name in out:
            lo, hi = SPECS[typ][name][:2]
            out[name] = round(float(min(max(out[name] * k, lo * 0.25), hi * 4)), 3)
    return out


# ------------------------------------------------------------------------------------------ wavetable

def _harm_levels(seg: np.ndarray, win: np.ndarray, sr: int, f: float, nh: int) -> np.ndarray:
    """Level (linear) of each harmonic of f in a windowed stretch: the energy within half a harmonic
    spacing of it, from a zero-padded spectrum (a unison stack smears a harmonic; its energy stays)."""
    m = 1 << int(np.ceil(np.log2(len(seg) * 4)))
    S = np.abs(np.fft.rfft(seg * win, m)) ** 2
    ff = np.fft.rfftfreq(m, 1 / sr)
    edges = np.searchsorted(ff, (np.arange(nh + 1) + 0.5) * f)
    cs = np.concatenate([[0.0], np.cumsum(S)])
    return np.sqrt(np.maximum(cs[edges[1:]] - cs[edges[:-1]], 0.0))


def extract_wavetable(y: np.ndarray, sr: int, f0: float, max_harm: int = WT_HARMONICS, frames: int = WT_FRAMES,
                      allow_sub: bool = True) -> dict | None:
    """The waveform of a pitched sound: one cycle measured where it is steadiest, and the same cycle
    measured at `frames` moments from attack to end (how its harmonics move while the note plays).

    The steady window (>= 8 periods, >= 60 ms when the sound is that long) slides over the sound
    after its attack; the stretch with the most energy on the harmonics of f0 wins. f0 is then
    fine-tuned (+-6%, a semitone) to where those harmonics are strongest. SUB-OCTAVE (`allow_sub`):
    when the same window, read at f0 / 2, holds an eighth or more of its harmonic energy on the ODD
    harmonics (which f0 itself cannot have), the waveform really repeats every two periods of f0 (a
    sub-oscillator, or a pitch tracker that read an octave high): the cycle is measured at f0 / 2
    and "sub_octave" is true. Then every harmonic h * f0 under 20 kHz
    is read: its phase from the projection onto exp(-j 2 pi h f0 t), its level from the energy within
    half a harmonic spacing of it (so a unison stack, whose voices smear each harmonic, keeps its
    level). The frames reuse those phases (so morphing between them never cancels) and re-measure the
    levels on shorter windows (6 periods, >= 23 ms), only where the note is still sounding (within
    20 dB of its loudest frame).
    Returns {"f0_hz", "harmonics_db" (the steady cycle, 0 = strongest), "phases" (rad), "frames_db",
    "frame_times_ms", "at_s", "periods", "harmonic_share" (0-1: how much of the steady window's energy
    sits on the harmonics; low = noisy or not one note), "sub_octave"} or None when the sound is
    under 3 periods."""
    y = np.asarray(y, np.float64)
    if not f0 or f0 <= 0 or len(y) < int(3 * sr / f0) + 8:
        return None
    per = sr / f0
    want = int(max(8 * per, 0.06 * sr))
    L = min(len(y), max(int(3 * per), min(want, int(len(y) * 0.6))))
    hop = max(1, int(per))
    win = np.hanning(L)
    t = np.arange(L) / sr
    nh0 = max(1, min(12, int(sr * 0.45 / f0)))
    wnorm = float(win.sum() ** 2 / (2 * np.sum(win ** 2)))   # |projection|^2 of a full-scale sine / its windowed energy

    def harm_energy(seg, f, nh):
        e = np.exp(-2j * np.pi * np.outer(np.arange(1, nh + 1) * f, t))
        return np.abs(e @ (seg * win)) ** 2

    best = (-1.0, 0)
    peak = np.abs(y).max() or 1.0
    start0 = min(int(0.015 * sr), max(0, len(y) - L))
    for a in range(start0, len(y) - L + 1, hop):
        seg = y[a:a + L]
        tot = float(np.sum((seg * win) ** 2)) * wnorm
        if tot <= 0:
            continue
        share = float(harm_energy(seg, f0, nh0).sum()) / tot
        lvl = float(np.sqrt(np.mean(seg ** 2))) / peak
        s = share * min(1.0, lvl / 0.2)          # steady AND not the dying tail
        if s > best[0]:
            best = (s, a)
    a = best[1]
    seg = y[a:a + L]
    cand = f0 * 2 ** (np.linspace(-0.085, 0.085, 59))     # +-6%
    f = float(cand[int(np.argmax([harm_energy(seg, c, nh0).sum() for c in cand]))])
    cand = f * 2 ** (np.linspace(-0.004, 0.004, 17))
    f = float(cand[int(np.argmax([harm_energy(seg, c, nh0).sum() for c in cand]))])
    if allow_sub and f / 2 >= 22.0 and L >= 6 * sr / f:
        cand = (f / 2) * 2 ** (np.linspace(-0.01, 0.01, 21))
        nh2 = max(2, min(2 * nh0, int(sr * 0.45 / (f / 2))))
        en = [harm_energy(seg, c, nh2) for c in cand]
        e2 = en[int(np.argmax([e.sum() for e in en]))]
        if e2.sum() > 0 and float(e2[0::2].sum() / e2.sum()) >= 0.12:
            sub = extract_wavetable(y, sr, f / 2, max_harm, frames, allow_sub=False)
            if sub:
                sub["sub_octave"] = True
                sub["odd_share"] = round(float(e2[0::2].sum() / e2.sum()), 2)
                return sub
    nh = max(1, min(max_harm, int(min(20000.0, sr * 0.48) / f)))
    proj = np.exp(-2j * np.pi * np.outer(np.arange(1, nh + 1) * f, t)) @ (seg * win)
    amp = _harm_levels(seg, win, sr, f, nh)
    db = 20 * np.log10(np.maximum(amp / (amp.max() or 1.0), 1e-4))
    # phases referenced to the fundamental's own phase (so the cycle starts the same way every time)
    ph = np.angle(proj)
    ph = ph - np.arange(1, nh + 1) * (ph[0] + np.pi / 2)
    ph = (ph + np.pi) % (2 * np.pi) - np.pi
    tot = float(np.sum((seg * win) ** 2)) * wnorm
    share = float(np.sum(np.abs(proj) ** 2)) / tot if tot > 0 else 0.0
    out = {"f0_hz": round(f, 3), "harmonics_db": [round(float(x), 1) for x in db],
           "phases": [round(float(x), 3) for x in ph], "at_s": round(a / sr, 4),
           "periods": round(L / (sr / f), 1), "harmonic_share": round(min(share, 1.0), 3)}
    L2 = min(len(y), int(max(6 * sr / f, 0.023 * sr)))   # under ~5 periods a harmonic's energy spills into its neighbours
    k = int(max(1, min(frames, (len(y) - L2) // max(1, L2 // 2) + 1)))
    if k >= 2:
        w2 = np.hanning(L2)
        starts = np.linspace(0, len(y) - L2, k).astype(int)
        # only where the note is sounding (within 20 dB of its loudest frame): after it is let go the
        # window holds the room / the stem's background, and that is not the instrument's waveform
        lv = np.array([np.sqrt(np.mean(y[s0:s0 + L2] ** 2)) for s0 in starts])
        starts = starts[lv >= 0.1 * lv.max()]
    if k >= 2 and len(starts) >= 2:
        F = np.array([_harm_levels(y[s0:s0 + L2], w2, sr, f, nh) for s0 in starts])
        F /= np.maximum(np.sqrt(np.sum(F ** 2, axis=1, keepdims=True)), 1e-12)      # every frame equally loud
        fdb = 20 * np.log10(np.maximum(F / (F.max() or 1.0), 1e-4))
        out["frames_db"] = [[round(float(x), 1) for x in row] for row in fdb]
        out["frame_times_ms"] = [round(float((s0 + L2 / 2) / sr * 1000), 1) for s0 in starts]
    return out


def wavetable_cycle(wt: dict, size: int = WT_SIZE, all_frames: bool = False) -> np.ndarray:
    """The steady single cycle as `size` float32 samples, peak 0.9 (write it as a mono .wav: that file
    is a single-cycle wavetable for Vital / Serum / LMMS / any wavetable synth). `all_frames`: every
    measured frame back to back (frames x size samples: import it as a wavetable with frame size
    `size`, and the synth's wavetable-position knob walks from the attack's cycle to the last)."""
    one = {"harmonics_db": wt["harmonics_db"], "phases": wt["phases"]}
    amp, ph = _wt_arrays(wt if all_frames else one)
    tabs = np.array([_harm_table(a, ph, size) for a in amp])
    tabs = tabs / np.maximum(np.abs(tabs).max(axis=1, keepdims=True), 1e-12) * 0.9
    return tabs.reshape(-1).astype(np.float32)


def wavetable_shape(wt: dict) -> dict:
    """What textbook wave the measured cycle is closest to: slope of the harmonic levels (a saw and a
    square fall 6 dB per octave, a triangle 12) and how strong the even harmonics are against the odd
    ones (a square and a triangle have none)."""
    db = np.asarray(wt["harmonics_db"], float)[:32]
    h = np.arange(1, len(db) + 1)
    ok = db > -60
    if ok.sum() < 3:
        return {"like": "sine", "slope_db_oct": None, "even_db": None, "harmonics": int(ok.sum())}
    slope = float(np.polyfit(np.log2(h[ok]), db[ok], 1)[0])
    odd, even = db[0::2], db[1::2]
    k = min(len(odd), len(even), 6)
    even_db = float(np.mean(even[:k]) - np.mean(odd[:k])) if k else 0.0
    if even_db < -12:
        like = "triangle" if slope < -9.5 else "square"
    elif slope < -14 and db[1] < -18:
        like = "sine"
    else:
        like = "saw" if slope > -9.5 else "low-passed saw"
    return {"like": like, "slope_db_oct": round(slope, 1), "even_db": round(even_db, 1), "harmonics": int((db > -40).sum())}


# ------------------------------------------------------------------------------------------ hybrid

def onset(y: np.ndarray, sr: int, under_db: float = 14.0) -> int:
    """Sample index where the hit starts, looked for in the first 150 ms on 1 ms steps.

    A sound cut from a busy stem can sit on something as loud as itself (the previous kick's tail, a
    held bass), so level alone cannot find its attack. Two readings:
      burst  the part above 500 Hz (an attack is a broadband burst): the first step where its next
             10 ms hold >= 9 dB more power than the 20 ms before (and >= 70% of the largest such step);
      level  the first step within `under_db` of the loudest one, walked back to where the rise began.
    When the level reading finds quiet before the hit, the earlier of the two is the start (a burst
    more than 10 ms after it is something inside the sound). When the sound is loud from its first
    3 ms, a burst within the first 75 ms (the most pre-roll the sample cutter leaves) is the start
    if it peaks 5 dB over everything before it; otherwise the sound starts where it starts."""
    y = np.asarray(y, np.float64)
    h = max(1, int(0.001 * sr))
    n = min(len(y) // h, 150)
    if n < 8:
        return 0

    def env(x):
        return 10 * np.log10(np.mean(x[: n * h].reshape(n, h) ** 2, axis=1) + 1e-12)

    e = env(y)
    pk = float(e.max())
    i = int(np.argmax(e >= pk - under_db))
    floor = float(np.min(e[: i + 1])) + 6.0
    while i > 0 and e[i - 1] > floor and e[i - 1] < e[i]:
        i -= 1
    hi = env(_filt("high", y[: n * h + h], 500.0, sr))
    hi = np.maximum(hi, float(hi.max()) - 50.0)
    # rise at step k: the mean POWER of the next 10 ms against that of the 20 ms before. Power, not dB:
    # a distorted tail pulses once per cycle and a clap is several bursts, and neither is a new attack
    # unless more energy arrives than was already there
    cs = np.concatenate([[0.0], np.cumsum(10 ** (hi / 10))])
    ks = np.arange(3, n - 10)
    prev = (cs[ks] - cs[np.maximum(ks - 20, 0)]) / np.minimum(ks, 20)
    rise = 10 * np.log10(((cs[ks + 10] - cs[ks]) / 10) / prev)
    if len(rise) and float(rise.max()) >= 9.0:
        k0 = int(np.argmax(rise >= max(9.0, 0.7 * float(rise.max()))))   # the first strong rise, not the largest
        j = int(ks[k0])
        up = np.where(hi[j:j + 12] >= 10 * np.log10(prev[k0]) + 6.0)[0]   # the step in that window where it goes up
        j += int(up[0]) if len(up) else 0
        if i <= 3:
            # loud from its first samples: the burst is the start only when nothing before it peaked
            # within 5 dB of it (the first 2 ms may hold the click of the cut itself)
            new = j <= 75 and (j <= 2 or float(hi[2:j].max()) <= float(hi[j:j + 12].max()) - 5.0)
            return j * h if new else i * h
        if j <= i + 10:
            return min(i, j) * h
    return i * h


def hybridize(target: np.ndarray, body: np.ndarray, sr: int, ms: float = 20.0, xfade_ms: float = 8.0) -> tuple[np.ndarray, dict]:
    """The first `ms` of `target` (the real transient), crossfaded over `xfade_ms` into `body` (the
    synth). The body is slid (+-8 ms) to where it lines up best with the target just after the
    transient and scaled to the target's level there, so the join does not cancel or jump."""
    target = np.asarray(target, np.float64)
    body = np.asarray(body, np.float64)
    n = min(len(target), len(body))
    a, b = int(ms / 1000 * sr), int((ms + xfade_ms) / 1000 * sr)
    if n < b + int(0.01 * sr):
        return target[:n].copy(), {"transient_ms": ms, "lag_ms": 0.0, "gain_db": 0.0, "all_sample": True}
    w0, w1 = int(a * 0.6), min(n, b + int(0.04 * sr))
    seg = target[w0:w1]
    best = (-2.0, 0)
    for lag in range(-int(0.008 * sr), int(0.008 * sr) + 1, max(1, sr // 22050)):
        s0 = w0 + lag
        if s0 < 0 or s0 + len(seg) > len(body):
            continue
        cand = body[s0:s0 + len(seg)]
        c = float(seg @ cand) / (np.linalg.norm(seg) * np.linalg.norm(cand) + 1e-12)
        if c > best[0] + 1e-9 or (abs(c - best[0]) <= 1e-9 and abs(lag) < abs(best[1])):
            best = (c, lag)
    lag = best[1] if best[0] > 0.3 else 0           # noise bodies have nothing to line up
    sh = np.zeros(n)
    if lag >= 0:
        sh[: n - lag] = body[lag:n]
    else:
        sh[-lag:] = body[: n + lag]
    ra = float(np.sqrt(np.mean(target[a:w1] ** 2)))
    rb = float(np.sqrt(np.mean(sh[a:w1] ** 2)))
    g = ra / rb if rb > 0 else 1.0
    out = sh * g
    out[:a] = target[:a]
    ramp = np.linspace(0, 1, b - a)
    if best[0] > 0.3:    # in phase: a linear crossfade keeps the level
        out[a:b] = target[a:b] * (1 - ramp) + sh[a:b] * g * ramp
    else:                # unrelated (noise): equal power
        out[a:b] = target[a:b] * np.cos(ramp * np.pi / 2) + sh[a:b] * g * np.sin(ramp * np.pi / 2)
    return out, {"transient_ms": ms, "xfade_ms": xfade_ms, "lag_ms": round(lag / sr * 1000, 2),
                 "gain_db": round(20 * math.log10(max(g, 1e-9)), 1), "join_r": round(float(best[0]), 2)}


# ------------------------------------------------------------------------------------------ distance

@lru_cache(maxsize=8)
def _melfb(sr, n_fft, n_mels):
    import librosa
    small = n_fft * 22050 < 1024 * sr      # the attack view's short windows cannot resolve the lowest bands
    return librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=150.0 if small else 30.0, fmax=sr / 2)


def _frames(y, n_fft, hop):
    y = np.asarray(y, dtype=np.float64)
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    yp = np.pad(y, (n_fft // 2, n_fft // 2))
    return np.lib.stride_tricks.sliding_window_view(yp, n_fft)[::hop]


def _rel_db(M, floor=FLOOR_DB):
    L = 10 * np.log10(M + 1e-12)
    return np.maximum(L - L.max(), floor)


@lru_cache(maxsize=8)
def _logbands(sr, nl):
    """FFT bins 20 Hz - 2 kHz pooled into 1/24-octave bands (a low bin stays its own band)."""
    f = np.fft.rfftfreq(nl, 1 / sr)
    f = f[(f >= 20) & (f <= 2000)]
    idx = np.floor(24 * np.log2(f / 20)).astype(int)
    _, inv = np.unique(idx, return_inverse=True)
    return inv


ATTACK_S = 0.08     # the stretch the fine-time 'attack' view covers


def _low_power(y: np.ndarray, sr: int) -> np.ndarray:
    """Time-averaged power in the 1/24-octave bands of 20 Hz - 2 kHz (the 'long' view, before dB)."""
    nl = 4096 if sr <= 24000 else 8192
    fl = _frames(y, nl, nl // 4)
    PL = np.abs(np.fft.rfft(fl * np.hanning(nl), axis=1)) ** 2
    f = np.fft.rfftfreq(nl, 1 / sr)
    PL = PL[:, (f >= 20) & (f <= 2000)].mean(axis=0)  # time-averaged: pitch, not noise grain
    band = _logbands(sr, nl)
    return np.bincount(band, PL) / np.bincount(band)


def low_pitch(y: np.ndarray, sr: int, hop_s: float = 0.008, win_s: float = 0.064) -> tuple[np.ndarray, np.ndarray]:
    """The pitch of the low end over time, for kicks: the part under 300 Hz in 64 ms windows stepped
    8 ms, each window's period read off its autocorrelation (divided by the overlap, so short lags
    are not favoured; the shortest lag within 90% of the best peak, so a distorted body's harmonics
    do not pull it up nor its sub-multiples down; 28-220 Hz). Returns (Hz per step, energy per step
    relative to the loudest). A 40 Hz tail has a 25 ms period: no spectrum of a 130 ms kick can tell
    39 Hz from 47, the period can."""
    y = np.asarray(y, np.float64)
    hop, win = max(1, int(hop_s * sr)), int(win_s * sr)
    lo = _filt("low", y, 300.0, sr, 4)
    if len(lo) < win + hop:
        lo = np.pad(lo, (0, win + hop - len(lo)))
    fr = np.lib.stride_tricks.sliding_window_view(lo, win)[::hop]
    fr = fr - fr.mean(axis=1, keepdims=True)
    W = np.sum(fr ** 2, axis=1)
    m = 1 << int(np.ceil(np.log2(2 * win)))
    ac = np.fft.irfft(np.abs(np.fft.rfft(fr, m, axis=1)) ** 2, m, axis=1)[:, :win] / (win - np.arange(win))
    a, b = int(sr / 220.0), min(int(sr / 28.0), win - 2)
    seg = ac[:, a:b]
    best = seg.max(axis=1, keepdims=True)
    pk = (seg[:, 1:-1] >= seg[:, :-2]) & (seg[:, 1:-1] >= seg[:, 2:]) & (seg[:, 1:-1] >= 0.9 * best) & (best > 0)
    has = pk.any(axis=1)
    j = np.where(has, np.argmax(pk, axis=1) + 1, np.argmax(seg, axis=1))
    j = np.clip(j, 1, seg.shape[1] - 2)
    r = np.arange(len(seg))
    y0, y1, y2 = seg[r, j - 1], seg[r, j], seg[r, j + 1]
    den = y0 - 2 * y1 + y2
    off = np.where(np.abs(den) > 1e-18, np.clip(0.5 * (y0 - y2) / np.where(den == 0, 1, den), -0.5, 0.5), 0.0)
    return sr / (a + j + off), W / (W.max() or 1.0)


def features(y: np.ndarray, sr: int, pitch_view: bool = False) -> tuple:
    """Four views, each dB relative to its max and floored (+ low_pitch() when `pitch_view`):
    short  = 40-band log-mel, ~12 ms hop (how the spectrum moves in time);
    long   = fine low spectrum 20 Hz - 2 kHz, ~190 ms windows averaged over the sound (pitch, detune,
             the kick's tail note: the mel bands are too wide down there to tell 36 Hz from 52 Hz);
    env    = amplitude envelope on the short frames;
    tonal  = 0-1, how pitched that low spectrum is (weights the long view in distance());
    attack = 8-band log-mel of the first 80 ms on ~12 ms windows stepped 3 ms (the transient, which
             the 46 ms windows of the short view smear)."""
    n_fft = 1024 if sr <= 24000 else 2048
    fr = _frames(y, n_fft, n_fft // 4)
    P = np.abs(np.fft.rfft(fr * np.hanning(n_fft), axis=1)) ** 2
    M = P @ _melfb(sr, n_fft, 40).T
    if len(M) > 2:  # 3-frame smoothing: noise sounds stop scoring on their random fine structure
        M = (np.vstack([M[:1], M[:-1]]) + M + np.vstack([M[1:], M[-1:]])) / 3
    e = _rel_db(np.mean(fr ** 2, axis=1))
    PL = _rel_db(_low_power(y, sr), -50.0)
    # how pitched the low spectrum is: peaks standing out of their 1/3-octave neighbourhood (a tone's
    # harmonics: 10-20 dB; averaged noise: ~3 dB). Noise has no pitch to match, so its fine low
    # spectrum is mostly grain and gets little weight.
    sm = np.convolve(PL, np.ones(9) / 9, mode="same")
    ex = (PL - sm)[PL > -30]
    tonal = float(np.clip((np.percentile(ex, 95) - 3) / 6, 0, 1)) if len(ex) else 0.0
    na = n_fft // 4
    ya = np.asarray(y[: int(ATTACK_S * sr)], np.float64)
    fa = _frames(ya, na, na // 4)
    A = (np.abs(np.fft.rfft(fa * np.hanning(na), axis=1)) ** 2) @ _melfb(sr, na, 8).T
    if len(A) > 2:
        A = (np.vstack([A[:1], A[:-1]]) + A + np.vstack([A[1:], A[-1:]])) / 3
    out = (_rel_db(M), PL, e, tonal, _rel_db(A, -55.0))
    return (*out, low_pitch(y, sr)) if pitch_view else out


def _wmean(a, b, floor_vec=None):
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    if floor_vec is not None:   # under the background that was there before the hit: not this sound
        a, b = np.maximum(a, floor_vec), np.maximum(b, floor_vec)
    floor = min(float(a.min()), float(b.min()), -1.0)
    w = (np.maximum(a, b) - floor) / -floor + 0.05
    if floor_vec is not None:
        w = w * ((a > floor_vec) | (b > floor_vec))
        if not np.any(w):
            return 0.0
    return float(np.sum(w * np.abs(a - b)) / np.sum(w))


def distance(fa, fb, floor=None) -> float:
    """Weighted mean dB error of b against the target a: short spectrogram 40% + attack view 15% +
    fine low spectrum 25% (scaled by how pitched the target is) + envelope 25% (+ for kicks the
    low-end pitch over time, 25%: features(..., pitch_view=True)). Bins where both are
    at the floor weigh little, so a sparse sound does not score well just for being silent in the
    same places. `floor`: background_floor() of the target = the level of what sounded just before
    the hit (stem bleed, the previous note's tail), per mel band, per low-spectrum band and overall;
    whatever sits under it in both sounds is ignored, so the patch is not asked to copy the bleed
    (without this a clean lead gets a loud noise layer fitted, to fill in the bleed under it)."""
    fm, fl, fe = floor if isinstance(floor, tuple) else (floor, None, None)
    wl = 0.25 * fa[3]
    d = 0.40 * _wmean(fa[0], fb[0], fm) + wl * _wmean(fa[1], fb[1], fl) + 0.25 * _wmean(fa[2], fb[2], fe)
    norm = 0.65 + wl
    if len(fa) > 4 and len(fb) > 4:
        d += 0.15 * _wmean(fa[4], fb[4])
        norm += 0.15
    if len(fa) > 5 and len(fb) > 5:
        # kicks: the low end's pitch over time, 2 dB per semitone of error (at most an octave), each
        # step weighted by the target's energy there. Weight 25%
        (Fa, Wa), (Fb, _) = fa[5], fb[5]
        m = min(len(Fa), len(Fb))
        st = np.minimum(np.abs(12 * np.log2(Fb[:m] / Fa[:m])), 12.0)
        d += 0.25 * 2.0 * float(np.sum(Wa[:m] * st) / (np.sum(Wa[:m]) or 1.0))
        norm += 0.25
    return d / norm


def background_floor(pre: np.ndarray, target: np.ndarray, sr: int) -> tuple | None:
    """What sounded just before the hit (`pre`), as floors for distance(): (per mel band of the short
    view, per band of the low-spectrum view, the overall level), each in dB under the target's own
    peak in that view, + 3 dB, never above -12 (-9 for the level). None under 8 ms of `pre`.
    The low-spectrum floor assumes the background goes on under the whole hit: `pre` is repeated to
    the target's length and measured exactly as the target is (then smoothed over 9 bands, since the
    repetition draws a comb)."""
    n_fft = 1024 if sr <= 24000 else 2048
    pre = np.asarray(pre, np.float64)
    target = np.asarray(target, np.float64)
    if len(pre) < int(0.008 * sr):
        return None
    seg = pre[-n_fft:]
    w = np.hanning(len(seg))
    P = np.abs(np.fft.rfft(seg * w, n_fft)) ** 2 * (np.sum(np.hanning(n_fft) ** 2) / (np.sum(w ** 2) or 1))
    bg = 10 * np.log10(P @ _melfb(sr, n_fft, 40).T + 1e-12)
    fr = _frames(target, n_fft, n_fft // 4)
    M = (np.abs(np.fft.rfft(fr * np.hanning(n_fft), axis=1)) ** 2) @ _melfb(sr, n_fft, 40).T
    mel = np.clip(bg - float(10 * np.log10(M.max() + 1e-12)) + 3.0, FLOOR_DB, -12.0)
    from scipy.ndimage import maximum_filter1d
    tiled = np.resize(pre, len(target))
    lowt = _low_power(target, sr)
    low = 10 * np.log10(maximum_filter1d(_low_power(tiled, sr), 9) / (lowt.max() or 1.0) + 1e-12) + 3.0
    lvl = 10 * np.log10((np.mean(pre ** 2) + 1e-18) / (np.mean(fr ** 2, axis=1).max() or 1.0)) + 3.0
    return mel, np.clip(low, -50.0, -12.0), float(np.clip(lvl, FLOOR_DB, -9.0))


def match(d: float) -> float:
    return float(math.exp(-d / 12.0))


def score(a: np.ndarray, b: np.ndarray, sr: int, floor=None, pitch_view: bool = False) -> float:
    """Match (0-1) of b against the target a, trimmed to the shorter. `pitch_view`: as fit() scores a kick."""
    n = min(len(a), len(b))
    return match(distance(features(a[:n], sr, pitch_view), features(b[:n], sr, pitch_view), floor))


# ------------------------------------------------------------------------------------------ fitting

def _to_unit(spec, k, v):
    lo, hi, sc = spec[k][:3]
    v = min(max(float(v), lo), hi)
    if hi <= lo:
        return 0.0
    if sc == "log":
        return math.log(v / lo) / math.log(hi / lo)
    return (v - lo) / (hi - lo)


def _from_unit(spec, k, u):
    lo, hi, sc = spec[k][:3]
    u = min(max(float(u), 0.0), 1.0)
    if sc == "log":
        return lo * (hi / lo) ** u
    v = lo + (hi - lo) * u
    return float(round(v)) if sc == "int" else v


class _Budget(Exception):
    pass


def _cma(obj, x0: np.ndarray, sigma: float, rng, gens: int):
    """CMA-ES in the unit cube (candidates clipped to it). Runs `gens` generations or until its step
    collapses / it stalls; `obj` raises _Budget when the render cap is hit. Returns (best_x, best_f)."""
    n = len(x0)
    lam = max(8, 4 + int(3 * math.log(n)))
    mu = lam // 2
    w = math.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1 / np.sum(w ** 2)
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0.0, math.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chi = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m = x0.copy()
    pc, ps = np.zeros(n), np.zeros(n)
    B, D, C = np.eye(n), np.ones(n), np.eye(n)
    best_x, best_f = x0.copy(), float("inf")
    stall = 0
    for g in range(gens):
        z = rng.standard_normal((lam, n))
        ysamp = (z * D) @ B.T
        X = np.clip(m + sigma * ysamp, 0.0, 1.0)
        F = np.array([obj(x) for x in X])
        order = np.argsort(F)
        if F[order[0]] < best_f - 1e-4:
            best_f, best_x, stall = float(F[order[0]]), X[order[0]].copy(), 0
        else:
            stall += 1
        sel = X[order[:mu]]
        m_old = m
        m = w @ sel
        ym = (m - m_old) / sigma
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (B @ ((B.T @ ym) / D))
        hs = np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * (g + 1))) / chi < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hs * math.sqrt(cc * (2 - cc) * mueff) * ym
        ys = (sel - m_old) / sigma
        C = (1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hs) * cc * (2 - cc) * C) + cmu * (ys.T * w) @ ys
        sigma = float(np.clip(sigma * math.exp((cs / damps) * (np.linalg.norm(ps) / chi - 1)), 1e-4, 0.5))
        C = (C + C.T) / 2
        ev, B = np.linalg.eigh(C)
        D = np.sqrt(np.clip(ev, 1e-12, None))
        if sigma * D.max() < 2e-3 or stall >= 10:
            break
    return best_x, best_f


def fit(target: np.ndarray, sr: int, typ: str, init: dict | None = None, fixed: dict | None = None,
        bounds: dict | None = None, budget: int = 300, seed: int = 0, floor=None,
        method: str = "restarts") -> dict:
    """Search a patch of type `typ` whose render matches `target` (a one-shot at `sr`).
    init: measured starting values; fixed: knobs held (e.g. f0 / wave / wavetable for tonal); bounds:
    tighter (lo, hi) per knob from measurements; floor: background_floor() of the target.
    method "restarts" (default): two independent runs of the sparse search, half the renders each,
    the better result kept (one run when budget < 400). "es": one run with all the renders. "cma":
    CMA-ES restarted when it stalls. Measured at equal renders (1200; 660 for pitched sounds; 3 seeds)
    on 4 synthetic + 6 extracted sounds, mean distance in dB: two runs 2.46, one run 2.49, CMA-ES
    2.71. So CMA-ES is behind here (12-17 knobs and a few hundred renders leave it too few generations
    to learn the landscape; the measured start matters more than the search), and the second run buys
    robustness more than accuracy: its edge over one long run is within the seed-to-seed noise.
    Re-measure on real breakdowns with scripts/eval_recreation.py --search.
    Returns {"patch", "match", "distance_db", "evals"}."""
    spec = {k: (*((bounds or {}).get(k, v[:2])), *v[2:]) for k, v in SPECS[typ].items()}
    fixed = dict(fixed or {})
    if typ == "tonal" and int(round(fixed.get("wave", 0))) == 3:
        spec["wave"] = (0, 3, *spec["wave"][2:])
    free = [k for k in spec if k not in fixed]
    n = len(target)
    pv = typ == "kick"       # a kick IS its pitch envelope: scored on the low end's pitch over time too
    ft = features(target, sr, pv)
    f0 = float(fixed.pop("f0_hz", 0.0) or 0.0) if typ == "tonal" else 0.0
    rng = np.random.default_rng(seed)
    cache: dict = {}
    state = {"evals": 0, "best": (float("inf"), None), "cap": budget}

    def params(u):
        p = {**DEFAULTS[typ], **fixed}
        for k, x in zip(free, u):
            p[k] = _from_unit(spec, k, x)
        return p

    def obj(u):
        p = params(u)
        key = tuple(round(p[k], 5) for k in free)
        if key in cache:
            return cache[key]
        if state["evals"] >= state["cap"]:
            raise _Budget
        state["evals"] += 1
        y = tonal(p, n, sr, seed, f0=f0) if typ == "tonal" else RENDER[typ](p, n, sr, seed)
        m = np.abs(y).max()
        d = distance(ft, features(y / (m or 1), sr, pv), floor) if m > 0 and np.isfinite(m) else 99.0
        cache[key] = d
        if d < state["best"][0]:
            state["best"] = (d, p)
        return d

    nf = len(free)
    u0 = np.array([_to_unit(spec, k, (init or {}).get(k, DEFAULTS[typ][k])) for k in free])

    def run_es(r, share):
        """One run: a global look (35% of its renders: half anywhere, half near the measured start),
        then a (1+1) evolution strategy moving 1-3 knobs at a time, its step adapting (1/5th rule)."""
        best_u, best_d = u0, obj(u0)
        for _ in range(int(share * 0.35)):
            u = r.random(nf) if r.random() < 0.5 else np.clip(u0 + r.normal(0, 0.15, nf), 0, 1)
            d = obj(u)
            if d < best_d:
                best_u, best_d = u, d
        sigma = 0.08
        while True:
            u = best_u.copy()
            idx = r.choice(nf, size=min(nf, int(r.integers(1, 4))), replace=False)
            u[idx] = np.clip(u[idx] + r.normal(0, sigma, len(idx)), 0, 1)
            d = obj(u)
            if d < best_d:
                best_u, best_d, sigma = u, d, min(0.3, sigma * 1.5)
            else:
                sigma = max(0.004, sigma * 0.92)

    def run_cma(r):
        best_u, best_d = u0, obj(u0)
        sigma0 = 0.12
        while True:
            lam = max(8, 4 + int(3 * math.log(nf)))
            x, f = _cma(obj, best_u, sigma0, r, max(1, int((state["cap"] - state["evals"]) / lam)))
            if f < best_d:
                best_u, best_d = x, f
            sigma0 = min(0.3, sigma0 * 1.6)

    runs = 1 if method != "restarts" or budget < 400 or nf < 2 else 2
    for k in range(runs):
        state["cap"] = budget if k == runs - 1 else state["evals"] + budget // runs
        try:
            if not nf:
                obj(u0)
            elif method == "cma":
                run_cma(rng)
            else:
                run_es(np.random.default_rng(seed + 7919 * k), state["cap"] - state["evals"])
        except _Budget:
            pass
    d, p = state["best"]
    patch = {"type": typ, **({"f0_hz": round(f0, 2)} if typ == "tonal" else {}),
             **{k: (int(v) if spec[k][2] == "int" else round(float(v), 3)) for k, v in p.items() if k in SPECS[typ]},
             "length_ms": round(n / sr * 1000)}
    if typ == "tonal":
        patch["wave_name"] = WAVES[int(patch["wave"])]
        if int(patch["wave"]) == 3 and p.get("wavetable"):
            patch["wavetable"] = p["wavetable"]
    if "shape" in patch:
        patch["shape_name"] = SHAPES[int(patch["shape"])]
    return {"patch": patch, "match": round(match(d), 3), "distance_db": round(d, 2), "evals": state["evals"]}


def describe(patch: dict) -> list[str]:
    """Plain-word lines: every knob with its unit and what it does."""
    typ = patch["type"]
    out = []
    if typ == "tonal" and patch.get("f0_hz"):
        out.append(f"pitch: {patch['f0_hz']} Hz (the note the sample plays)")
    for k, (lo, hi, sc, unit, words) in SPECS[typ].items():
        if k not in patch:
            continue
        v = patch[k]
        if k == "wave":
            v = WAVES[int(v)]
        elif k == "shape":
            v = SHAPES[int(v)]
        out.append(f"{k}: {v} {unit if k not in ('wave', 'shape') else ''}".rstrip() + f" - {words}")
    return out
