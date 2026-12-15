"""Estimate a reusable instrument from the change between dry and mixed solo notes.

The output has no song clock. Each new key retriggers the same oscillator,
amplitude and filter envelopes. No audio samples are copied into the synth.
"""

from __future__ import annotations

import base64
import copy
import xml.etree.ElementTree as ET

import numpy as np

from ..remake import lmms, lmms_instruments as li
from . import native as syn


def _events(track, bpm):
    scale = 60 / (48 * bpm)
    for p in track.findall("pattern"):
        for n in p.findall("note"):
            yield (
                (int(p.get("pos")) + int(n.get("pos"))) * scale,
                int(n.get("len")) * scale,
                int(n.get("key")) + 12,
            )


def response(track, bpm, wet, dry):
    """Pool by note age. Long notes reveal the sustain, short ones the attack.

    Divide out the notes' original dynamics and beating. Omit the outer
    few ms, where the preceding release and the renderer block can dominate.
    """
    notes = list(_events(track, bpm))
    duration = float(np.clip(np.percentile([n[1] for n in notes], 75), 0.065, 0.8))
    times = np.arange(0.01, duration, 0.01)
    start = np.array([n[0] for n in notes])[:, None]
    age = np.array([n[1] for n in notes])[:, None]
    center = np.rint((start + times) * syn.RATE).astype(int)

    def rms(y):
        s = np.r_[0, np.cumsum(np.mean(y * y, axis=1), dtype=float)]
        return np.sqrt((s[(center + 440).clip(0, len(y))] - s[(center - 440).clip(0, len(y))]) / 880)

    w, d = rms(wet), rms(dry)
    usable = (age >= times) & (d > max(1e-7, np.percentile(d, 90) * 0.025))
    # Ignore rests and very quiet ghost notes, including notes gated off by a fader.
    usable &= w.max(1, keepdims=True) > np.max(w) * 0.07
    ratio = w / np.maximum(d, max(1e-7, np.percentile(d, 90) * 0.16))
    ratio /= np.maximum(ratio.max(1, keepdims=True), 1e-7)
    shape = np.array([np.median(col[use]) if use.any() else 0 for col, use in zip(ratio.T, usable.T)])
    known = np.flatnonzero(shape > 0)
    if len(known):
        shape = np.interp(times, times[known], shape[known])
        shape /= max(np.max(shape), 1e-7)
    else:
        shape[:] = 1
    # Use the last strong point before the sustained portion.
    end = times[np.flatnonzero(shape >= 0.68)[-1]]
    tail = np.median(shape[-max(2, len(shape) // 5) :])
    return dict(
        duration_ms=round(1000 * duration),
        body_ms=round(1000 * end),
        sustain=round(float(tail), 3),
        rise_ms=round(1000 * times[np.argmax(shape >= 0.5)]),
        rising=bool(shape[-3:].mean() > 1.65 * shape[: max(2, len(shape) // 4)].mean()),
    )


def partials(track, bpm, wet, dry):
    """Fit relative changes in harmonic energy, independent of pitch and phase."""
    offsets, keys = [], []
    for time, length, key in _events(track, bpm):
        if length < 0.04:
            continue
        for frac in (0.26, 0.48, 0.66):
            offsets.append(round((time + frac * length) * syn.RATE))
            keys.append(key)
    if not offsets:
        return np.ones(24)
    freq = syn._hz(np.array(keys))[:, None]
    hz = freq * np.arange(1, 25)
    bw = np.minimum(0.4 * freq, np.maximum(38, 0.03 * hz))

    def measure(y):
        # Integrate power across the unison voices and small pitch bends.
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(y.mean(1), 1600), 3200)
        frames = windows[np.clip(offsets, 0, len(y))]
        power = np.cumsum(np.abs(np.fft.rfft(frames * np.hanning(3200), syn.FFT)) ** 2, axis=1)

        def bins(x):
            index = np.rint(x * syn.FFT / syn.RATE).astype(int).clip(0, power.shape[1] - 1)
            return np.take_along_axis(power, index, axis=1)

        return np.maximum(0, bins(hz + bw) - bins(hz - bw))

    target, original = measure(wet), measure(dry)
    valid = (hz < 14500) & (original > max(1e-7, original.max() * 1e-5))
    a = (target * valid).sum(0)
    b = (original * valid).sum(0)
    change = np.sqrt((a + 1e-6) / (b + 1e-6))
    if not np.any(b):
        return np.ones(24)
    change /= max(1e-6, np.median(change[b > b.max() * 0.003]))
    return np.where(valid.sum(0) >= 2, change.clip(0.65, 1.6), 1)


def _balance(w, correction, depth):
    # Only operate on the analytically generated oscillator grids. Keep the
    # unison phases and the octave relationships of the four voices intact.
    for name in ("a1", "a2", "b1", "b2"):
        k = name + "_wave"
        wave = np.frombuffer(base64.b64decode(w.get(k)), dtype="<f")
        z = np.fft.rfft(wave)
        series = np.arange(1, len(z)) * float(w.get(name + "_mult")) / 8
        z[1:] *= np.interp(series, np.arange(1, len(correction) + 1), correction, right=1) ** depth
        wave = np.fft.irfft(z, n=len(wave))
        wave /= max(abs(wave).max(), 1e-8)
        w.set(k, base64.b64encode(wave.astype("<f").tobytes()).decode("ascii"))


def _envelope(it, attack, hold, decay, sustain, release, cutoff=None, q=0.71, sweep=0):
    def knob(ms):
        return li._knob(ms / 1000)

    s = np.sqrt(sustain)
    vol = li._env(
        "elvol",
        att=knob(attack),
        hold=knob(hold),
        dec=min(2, knob(decay) / max(0.05, 1 - s)),
        sustain=s,
        rel=knob(release),
        amt=1,
    )
    cut = None
    if sweep:
        cut = li._env(
            "elcut",
            att=knob(attack),
            hold=knob(hold),
            dec=knob(decay),
            sustain=0,
            rel=knob(release),
            amt=np.sqrt(sweep / 6000),
        )
    it.remove(it.find("eldata"))
    it.append(li.eldata(vol, cut, cutoff, q))


def _voices(it, volumes, mix, amount, attack, hold, decay):
    w = it.find("instrument/watsyn")
    for k, v in zip(("a1", "a2", "b1", "b2"), volumes):
        w.set(k + "_vol", str(v))
    w.attrib.update(abmix=str(mix), envAmt=str(amount), envAtt=str(attack), envHold=str(hold), envDec=str(decay))
    return w


def _effects(it, *effects):
    chain = ET.SubElement(it, "fxchain", enabled="1", numofeffects=str(len(effects)))
    chain.extend(effects)


def _saturation(drive, mix):
    x = np.arange(1, 201) / 200
    y = np.tanh(x * drive) / drive * mix + x * (1 - mix)
    curve = base64.b64encode(y.astype("<f").tobytes()).decode("ascii")
    return lmms._effect(
        "waveshaper", ET.Element("waveshapercontrols", inputGain="1", outputGain="1", clipInput="1", waveShape=curve)
    )


def _space(wet):
    e = lmms._effect(
        "reverbsc", ET.Element("ReverbSCControls", input_gain="0", size=".58", color="9900", output_gain="0")
    )
    e.set("wet", li._f(wet))
    return e


def _noise_band(y):
    power = np.mean(syn.spectra(y, dict(start=0, bpm=120)) ** 2, axis=0)
    f = np.arange(len(power)) * syn.RATE / syn.FFT
    region = (f > 400) & (f < 1900)
    peak = f[region][np.argmax(np.convolve(power, np.ones(12), mode="same")[region])]
    return int(peak)


def candidates(base, bpm, wet, dry):
    """Small families of patches. Select using actual renders, including the unmodified patch."""
    name = base.get("name")
    learned = response(base, bpm, wet, dry)
    sustain = learned["sustain"]
    body = learned["body_ms"]
    duration = learned["duration_ms"]
    rise = learned["rise_ms"]
    correction = partials(base, bpm, wet, dry) if name != "Cymbals" else None
    variants = {"original": copy.deepcopy(base)}

    def add(label):
        tr = copy.deepcopy(base)
        variants[label] = tr
        return tr.find("instrumenttrack")

    if name == "Cymbals":
        # Resonant body and airy top in parallel within one Dual Filter.
        mid = _noise_band(wet)
        learned["resonance_hz"] = mid
        width = np.clip(np.std(wet[:, 0] - wet[:, 1]) / max(1e-7, 2 * np.std(wet.mean(1))), 0.05, 1)
        for label, q, air, dry_mix in [
            ("metal", 1.9, 0.23, 0.06),
            ("wash", 1.45, 0.28, 0.1),
            ("soft", 1.2, 0.26, 0.14),
        ]:
            it = add(label)
            _envelope(it, 15, 12, 0.43 * duration, np.clip(sustain * 0.7, 0.2, 0.63), 55)
            filt = ET.Element(
                "DualFilterControls",
                enabled1="1",
                enabled2="1",
                filter1="2",
                filter2="2",
                mix="0",
                gain1="200",
                gain2=li._f(200 * air),
                cut1=str(mid),
                cut2="7300",
                res1=str(q),
                res2=".74",
            )
            fx = lmms._effect("dualfilter", filt)
            fx.set("wet", li._f(1 - dry_mix))
            _effects(it, fx, lmms.width_effect(width))
            it.set("vol", "105")
    elif name == "Kick":
        for label, att, h, s in [("body", 5, 0.44, 0.16), ("weight", 2, 0.4, 0.45)]:
            it = add(label)
            _envelope(it, att, h * duration, 0.6 * duration, s, 54, 980)
    elif name == "Rim":
        for label, a, rel in [("ring", 13, 65), ("snap", 9, 60)]:
            it = add(label)
            _envelope(it, a, 10, 0.93 * duration, 0.115, rel, 9200)
            if label == "snap":
                _effects(it, _saturation(3, 0.45))
    elif name == "Bass":
        for label, depth in [("round", 0), ("lift", 1), ("swell", 0.78)]:
            it = add(label)
            if depth and learned["rising"]:
                # Keep the fundamental in phase while the richer A pair fades up.
                w = _voices(
                    it,
                    (160, 60, 70, 30),
                    -60,
                    round(125 * depth),
                    0,
                    round(0.45 * rise if depth == 1 else 0),
                    round(0.7 * duration),
                )
                _balance(w, correction, 1 - depth)
                _envelope(it, min(170, rise * (0.79 if depth == 1 else 1)), 0, 0, 1, 38, 3400)
            else:
                _balance(it.find("instrument/watsyn"), correction, 0.65)
                _envelope(it, min(40, rise / 2), 0.52 * body, 0.35 * duration, np.clip(sustain, 0.13, 0.9), 45, 3300)
                if not learned["rising"]:
                    break
    else:
        learned["partial_gain"] = correction.round(3).tolist()
        for label, attack, depth, wetness, mix, amount, drive, soft in [
            ("bloom", 0.8, 1.22, 0.15, 25, -43, 4, 0.82),
            ("wide", 0.76, 1, 0.12, -6, 32, 3.4, 0.62),
            ("bite", 0.61, 1.1, 0.14, 19, -41, 4, 0.75),
            ("pulse", 0.81, 0.75, 0.12, 10, -25, 3.4, 0.64),
            ("silk", 1.05, 1.35, 0.18, 22, -36, 4.6, 0.8),
        ]:
            it = add(label)
            att = round(np.clip(attack * rise, 5, 55))
            length = body * (0.67 if label == "pulse" else 0.96)
            _envelope(
                it,
                att,
                max(0, length - att),
                np.clip(0.46 * body, 40, 158),
                np.clip(sustain, 0.13, 0.86),
                24 if label == "pulse" else 35,
                8350 if label == "silk" else 9250,
                0.77,
                4450,
            )
            w = _voices(it, (145, 94, 89, 68), mix, amount, round(0.3 * body), round(0.1 * body), round(0.5 * body))
            _balance(w, correction, depth)
            _effects(it, _saturation(drive, soft), _space(wetness))
    return learned, variants
