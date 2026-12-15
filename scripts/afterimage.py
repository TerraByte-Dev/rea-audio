"""Afterimage • an original, sample-free LMMS score for rea-audio.

Run with the project Python from the checkout. The score and all the
instrument definitions are here. No other arrangements or audio are read.
"""

from __future__ import annotations

import argparse
import base64
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import mido
import numpy as np
from scipy.signal import resample_poly

from rea_audio import rebuild
from rea_audio.dsynth import native, standalone as sound, drums
from rea_audio.remake import lmms, lmms_instruments as li, playable
from rea_audio.util import write_text, write_json

BPM = 172
RATE = native.RATE
BAR = 192
SECONDS = 240 / BPM


def room(wet, size=0.75, color=7800):
    fx = sound._space(wet)
    fx[0].attrib.update(size=str(size), color=str(color))
    return fx


def osc(name, level, voices, env, filt, morph=(0, 0, 0, 0, 120), fx=()):
    """Four independently detuned, analytically drawn oscillators."""
    tr, it = native.track(name, level)
    instrument = ET.SubElement(it, "instrument", name="watsyn")
    w = ET.SubElement(instrument, "watsyn", amod="0", bmod="0", xtalk="0")
    it.append(li.eldata())
    sound._voices(it, [v[0] for v in voices], *morph)
    for tag, (_, harmonics, phase, left, right, mult) in zip(("a1", "a2", "b1", "b2"), voices, strict=True):
        for param, value in dict(
            wave=native._wave(np.asarray(harmonics), phase), pan=0, ltune=left, rtune=right, mult=mult
        ).items():
            w.set(tag + "_" + param, str(value))
    sound._envelope(it, *env, *filt)
    if fx:
        sound._effects(it, *fx)
    return tr


def kit(name, vol, hz, end, ms, drive, body, curve, click, noise, slope):
    tr, it = native.track(name, vol)
    it.append(
        drums.kicker_xml(
            dict(
                startfreq=hz,
                endfreq=end,
                decay=ms,
                dist=drive,
                distend=body,
                gain=1,
                env=curve,
                noise=noise,
                click=click,
                slope=slope,
            )
        )
    )
    it.append(li.eldata())
    return tr


def noise(name, vol, env, freq, q, mode, fx=(), sweep=0):
    tr, it = native.track(name, vol)
    v = li.triple_osc(dict(wave=2, voices=1), None)
    v[0].set("wavetype0", "6")
    it.append(v)
    it.append(li.eldata())
    sound._envelope(it, *env, freq, q, sweep)
    it.find("eldata").set("ftype", str(mode))
    if fx:
        sound._effects(it, *fx)
    return tr


def bank():
    """Each entry can be saved directly as an XPF."""
    h = np.arange(1, 64)
    saw = h**-0.89
    silk = h**-1.17
    hollow = saw * np.where(h % 2 == 0, 0.18, 1)
    reed = saw * (1 + 0.92 * np.exp(-(((h - 5) / 2.1) ** 2)))
    glass = [1, 0.22, 0.048, 0.33, 0.13, 0.031, 0.016, 0.18, 0, 0, 0.014, 0.034]
    air = [0.35, 0.51, 0.87, 0.22, 0.19, 0.68, 0.28, 0.19, 0.08, 0.24, 0.11, 0.058, 0.07]
    soft = [1, 0.27, 0.18, 0.07, 0.025, 0.05, 0.026, 0.012]
    low = [1, 0.055, 0.08, 0.012, 0.02]
    pure = [1]
    grit = saw * np.minimum(h / 5, 1) ** 1.1
    tones = {
        "Vesper": osc(
            "Vesper",
            96,
            [
                (170, saw, 0.002, 0, 0, 8),
                (112, saw, 0.03, 11, -10, 8),
                (118, reed, 0.014, -14, 12, 8),
                (111, saw, 0.064, 3, -5, 4),
            ],
            (9, 70, 165, 0.69, 105),
            (5860, 0.73, 3650),
            (1, -44, 39, 25, 124),
            [sound._saturation(4, 0.64), room(0.204, 0.74)],
        ),
        "Halo": osc(
            "Halo",
            95,
            [
                (127, saw, 0.005, 26, -19, 8),
                (125, saw, 0.021, 5, -7, 8),
                (122, saw, 0.038, -21, 27, 8),
                (110, saw, 0.043, -7, 8, 4),
            ],
            (24, 77, 260, 0.69, 116),
            (6350, 0.74, 4750),
            (0, 22, 123, 25, 250),
            [room(0.21, 0.79)],
        ),
        "Prism": osc(
            "Prism",
            73,
            [
                (134, soft, 0.05, 0, 0, 8),
                (67, glass, 0.16, -4, 6, 16),
                (98, glass, 0.27, 9, -7, 8),
                (31, air, 0.14, 1, -2, 24),
            ],
            (2, 9, 310, 0.075, 305),
            (2300, 0.72, 5950),
            (-60, 98, 1, 1, 114),
            [room(0.315, 0.849, 6700)],
        ),
        "Embers": osc(
            "Embers",
            65,
            [
                (125, pure, 0, 0, 0, 8),
                (72, soft, 0.013, 4, -6, 8),
                (89, glass, 0.04, -3, 4, 8),
                (48, [1, 0.19, 0.45], 0.71, -5, 6, 16),
            ],
            (6, 15, 695, 0.12, 365),
            (1640, 0.7, 4500),
            (-48, 113, 0, 4, 180),
            [room(0.255, 0.812, 5400)],
        ),
        "Aurora": osc(
            "Aurora",
            76,
            [
                (120, silk, 0.03, 4, -5, 8),
                (82, saw, 0.22, -17, 18, 8),
                (115, saw, 0.12, 13, -9, 8),
                (78, hollow, 0.192, -7, 7, 16),
            ],
            (175, 62, 360, 0.71, 452),
            (1750, 0.68, 1540),
            (-27, 65, 205, 66, 480),
            [room(0.27, 0.84, 6700)],
        ),
        "Flare": osc(
            "Flare",
            88,
            [
                (129, saw, 0.014, 0, 0, 8),
                (95, saw, 0.132, -9, 8, 8),
                (96, saw, 0.027, 17, -14, 8),
                (92, saw, 0.28, -18, 19, 8),
            ],
            (34, 32, 158, 0.14, 53),
            (2300, 0.84, 4200),
            (0, 29, 38, 10, 155),
            [sound._saturation(3.5, 0.51), room(0.116, 0.73)],
        ),
        "Undertow": osc(
            "Undertow",
            53,
            [(108, low, 0, 0, 0, 8), (60, pure, 0, 0, 0, 8), (104, low, 0, 0, 0, 8), (60, pure, 0, 0, 0, 8)],
            (7, 58, 252, 0.91, 35),
            (560, 0.69, 0),
        ),
        "Tungsten": osc(
            "Tungsten",
            84,
            [
                (157, saw, 0.002, -13, 11, 8),
                (122, grit, 0.004, 25, -19, 8),
                (144, grit, 0.001, -34, 36, 8),
                (150, grit, 0.017, 2, -4, 8),
            ],
            (6, 31, 265, 0.73, 48),
            (745, 1.02, 2080),
            (25, -112, 71, 9, 196),
            [sound._saturation(8, 0.85), lmms.width_effect(0.695)],
        ),
        "Rotor": osc(
            "Rotor",
            96,
            [
                (164, grit, 0.02, 0, 0, 8),
                (84, saw, 0.003, 4, -3, 16),
                (150, hollow, 0.004, -9, 7, 8),
                (67, grit, 0.027, 5, -7, 16),
            ],
            (3, 8, 130, 0.055, 35),
            (680, 1.53, 5450),
            (42, -103, 3, 4, 154),
            [sound._saturation(4.7, 0.69), lmms.width_effect(0.6)],
        ),
        "Impact": kit("Impact", 50, 375, 43, 163, 5.65, 2.3, 0.56, 0.32, 0.185, 0.061),
        "Knock": kit("Knock", 45, 980, 143, 45, 5.3, 1.1, 0.24, 0.72, 0.56, 0.268),
        "Copper": kit("Copper", 45, 498, 165, 115, 4.6, 1.6, 0.4, 0.17, 0.47, 0.081),
        "Crack": noise(
            "Crack", 89, (0.52, 8, 174, 0.015, 69), 2050, 0.71, 2, [lmms.width_effect(0.57), room(0.213, 0.687)], 2450
        ),
        "Dust": noise("Dust", 65, (0.3, 2, 56, 0, 22), 8200, 0.8, 1, [lmms.width_effect(0.51)]),
        "Sizzle": noise(
            "Sizzle", 58, (2, 10, 202, 0.012, 68), 7200, 0.93, 1, [lmms.width_effect(0.77), room(0.111, 0.6)]
        ),
        "Clatter": noise(
            "Clatter", 54, (1, 6, 76, 0.021, 45), 4850, 2.1, 2, [lmms.width_effect(0.75), room(0.138, 0.67)]
        ),
        "Wash": noise("Wash", 52, (4, 14, 1130, 0.005, 380), 5550, 0.76, 1, [room(0.215, 0.79)]),
        "Inhale": noise("Inhale", 56, (1290, 45, 300, 0.58, 115), 1060, 1.1, 2, [room(0.21, 0.75)], 5600),
        "Beacon": osc(
            "Beacon",
            85,
            [
                (122, soft, 0.035, -5, 3, 8),
                (73, silk, 0.137, 9, -12, 8),
                (95, saw, 0.018, -15, 11, 8),
                (58, soft, 0.127, 4, -7, 16),
            ],
            (87, 90, 260, 0.49, 345),
            (1600, 0.87, 2510),
            (10, -50, 114, 10, 330),
            [room(0.34, 0.835)],
        ),
    }
    tones["Wake"] = noise(
        "Wake", 92, (6, 7, 228, 0.005, 92), 995, 0.77, 2, [lmms.width_effect(0.69), room(0.265, 0.73)], 1180
    )
    tones["Mirage"] = osc(
        "Mirage",
        86,
        [
            (120, silk, 0.11, 9, -8, 8),
            (86, saw, 0.25, -9, 12, 8),
            (92, soft, 0.162, 5, -6, 8),
            (58, soft, 0.08, -5, 3, 4),
        ],
        (8, 21, 145, 0.135, 220),
        (1830, 0.78, 1380),
        fx=[room(0.375, 0.81)],
    )

    # Two vowel-shaped harmonic spectra, in different oscillator pairs.
    def formant(f1, f2):
        def peak(hz, width):
            return np.exp(-0.5 * ((h * 185 - hz) / width) ** 2)

        return (
            0.79 * peak(f1, 113) + 0.42 * peak(f2, 175) + 0.15 * peak(2690, 193) + 0.09 * peak(3680, 380) + 0.23 / h
        )

    a = formant(770, 1230)
    e = formant(385, 1920)
    tones["Vox"] = osc(
        "Vox",
        80,
        [(127, a, 0.029, -3, 4, 8), (81, a, 0.19, 11, -9, 8), (121, e, 0.067, 1, -2, 8), (78, e, 0.031, -14, 10, 8)],
        (12, 43, 135, 0.43, 93),
        (4300, 0.69, 840),
        (63, -149, 38, 17, 149),
        [room(0.226, 0.765)],
    )
    tones["Bend"] = osc(
        "Bend",
        79,
        [
            (149, saw, 0.04, 0, 0, 8),
            (87, grit, 0.028, -15, 16, 8),
            (104, grit, 0.013, 9, -6, 16),
            (102, hollow, 0.004, -16, 13, 8),
        ],
        (3, 45, 230, 0.28, 85),
        (900, 2.36, 2250),
        (-36, 115, 49, 28, 121),
        [sound._saturation(7.4, 0.82), room(0.092, 0.60)],
    )
    tones["Flood"] = noise(
        "Flood", 67, (4, 50, 970, 0.034, 520), 3100, 0.67, 2, [lmms.width_effect(0.65), room(0.42, 0.854)], 2950
    )
    tones["Scatter"] = kit("Scatter", 41, 328, 74, 207, 3.2, 1.42, 0.64, 0.038, 0.23, 0.21)
    return tones


# Bars are zero-based here. Each position inside a bar is in sixteenths.
# The MIDI bend values belong to notes so the gesture follows a pitch edit.
SECTIONS = {
    0: "First light",
    4: "Lift",
    8: "Afterimage",
    16: "Reply",
    24: "Half time",
    32: "Ascent",
    40: "Four on the floor",
    48: "Return",
    56: "Last light",
    60: "Dissolve",
}
LEVELS = {
    "Vesper": (0.73, "Hook", "#2cdbbc"),
    "Halo": (0.64, "Unison", "#23b9bd"),
    "Beacon": (0.285, "Answer", "#23a5c4"),
    "Prism": (0.38, "Glass", "#f1ae57"),
    "Embers": (0.325, "Keys", "#e58d57"),
    "Aurora": (0.32, "Air", "#b193dc"),
    "Flare": (0.56, "Stabs", "#9860cc"),
    "Undertow": (0.59, "Sub", "#dd6193"),
    "Tungsten": (0.92, "Reese", "#ba508b"),
    "Rotor": (0.50, "Pulse", "#aa4984"),
    "Impact": (1.05, "Kick", "#ec6949"),
    "Knock": (0.45, "Click", "#e98a54"),
    "Copper": (0.89, "Snare", "#ff9254"),
    "Crack": (1.52, "Clap", "#f79b53"),
    "Dust": (0.325, "Hats", "#ddc461"),
    "Sizzle": (0.218, "Open", "#d9b54b"),
    "Clatter": (0.315, "Shuffle", "#e1be7a"),
    "Wash": (0.36, "Crash", "#5c91dd"),
    "Inhale": (0.56, "Sweep", "#4787c9"),
    "Wake": (1.16, "Room", "#f47b54"),
    "Mirage": (0.323, "Delay", "#43baf4"),
    "Vox": (0.46, "Vowels", "#64ccbc"),
    "Bend": (0.94, "Wobble", "#c65981"),
    "Flood": (0.43, "Surf", "#6384cb"),
    "Scatter": (0.73, "Toms", "#e27951"),
}
HARMONY = {
    "D": (38, [54, 57, 61, 64, 69]),
    "E": (40, [52, 59, 64, 66, 68]),
    "F": (42, [54, 57, 61, 64, 68]),
    "A": (33, [52, 57, 61, 64, 71]),
    "C": (37, [52, 56, 59, 61, 68]),
    "B": (35, [54, 57, 59, 62, 69]),
    "X": (37, [53, 56, 61, 65, 68]),
    "G": (44, [52, 56, 59, 64, 68]),
}

TURN = ["D", "E", "F", "A", "D", "B", "F", "E"]
SECOND = ["D", "E", "F", "G", "B", "D", "E", "X"]
# (onset, duration, MIDI key). The hook starts on a ninth and answers
# with the same shape turned downwards over a different chord.
HOOK = [
    [(0, 2.35, 76), (3, 2.6, 78), (6, 5.3, 81), (12, 1.5, 76), (14, 1.65, 73)],
    [(0, 5.2, 80), (6, 1.55, 78), (8, 2.5, 76), (11, 1.45, 73), (13, 2.45, 71)],
    [(0, 2.45, 73), (3, 2.55, 76), (6, 6.4, 78), (13, 1.2, 76), (14.5, 1.2, 78)],
    [(0, 5.35, 81), (6, 1.48, 80), (8, 2.4, 76), (11, 3.52, 73)],
    [(0, 2.45, 76), (3, 2.52, 78), (6, 5.2, 81), (12, 1.48, 85), (14, 1.62, 83)],
    [(0, 4.43, 81), (5, 2.47, 78), (8, 1.65, 76), (10, 3.54, 74), (14, 1.45, 73)],
    [(0, 2.4, 73), (3, 2.5, 76), (6, 4.6, 78), (11, 1.54, 73), (13, 2.34, 76)],
    [(0, 3.46, 80), (4, 1.48, 78), (6, 4.7, 76), (11, 1.2, 71), (13, 1.2, 73), (14.5, 1.2, 76)],
]
REPLY = [
    [(0, 5.5, 81), (6, 1.6, 83), (8, 4.3, 85), (13, 2.3, 81)],
    [(0, 2.4, 80), (3, 2.3, 76), (6, 1.5, 78), (8, 3.52, 80), (12, 2.65, 83)],
    [(0, 2.34, 81), (3, 2.5, 78), (6, 4.52, 73), (11, 1.4, 76), (13, 2.35, 78)],
    [(0, 5.25, 80), (6, 1.45, 78), (8, 2.6, 76), (11, 4.35, 71)],
    [(0, 1.5, 74), (2, 1.6, 73), (4, 1.5, 71), (6, 5.48, 78), (12, 2.8, 81)],
    [(0, 2.5, 76), (3, 2.4, 78), (6, 2.51, 81), (9, 2.18, 83), (12, 3.4, 85)],
    [(0, 3.65, 83), (4, 1.48, 81), (6, 4.73, 80), (11, 1.33, 76), (13, 2.42, 78)],
    [(0, 2.45, 77), (3, 2.32, 80), (6, 4.8, 85)],
]


# A stretched version of the opening cell with the high notes held
# across the kick, followed by a clipped octave response.
LIFT = [
    [(0, 2.35, 76), (3, 2.42, 78), (6, 8.61, 81)],
    [(0, 1.43, 83), (2, 1.39, 80), (4, 1.4, 76), (6, 4.67, 83), (12, 1.29, 80), (14, 1.38, 83)],
    [(0, 9.4, 85), (10, 1.41, 81), (12, 3.29, 78)],
    [(0, 2.52, 80), (3, 1.41, 76), (5, 2.51, 71), (8, 3.38, 76)],
    [(0, 1.6, 74), (2, 1.55, 78), (4, 1.58, 81), (6, 6.46, 83), (13, 2.5, 81)],
    [(0, 5.49, 78), (6, 2.67, 81), (9, 2.39, 83), (12, 3.62, 85)],
    [(0, 2.58, 88), (3, 2.35, 83), (6, 2.45, 80), (9, 4.42, 76), (14, 1.53, 78)],
    [(0, 4.54, 77), (5, 1.46, 80), (7, 3.55, 85)],
]


class Score:
    channels = LEVELS

    def __init__(self):
        self.events = {key: [] for key in self.channels}

    @staticmethod
    def instruments():
        return bank()

    def add(self, voice, bar, at, dur, key, vol=100, pan=0, bend=()):
        self.events[voice].append(
            (bar * BAR + round(at * 12), max(1, round(dur * 12)), int(key), max(1, round(vol)), int(pan), bend)
        )

    def drum(self, name, bar, at, vel, dur=2, pan=0):
        self.add(name, bar, at, dur, 60, vel, pan)

    def kick(self, bar, pos, strength=100):
        self.drum("Impact", bar, pos, strength, 2.55)
        self.drum("Knock", bar, pos, strength, 1.22)

    def snare(self, bar, pos, strength=100, tail=True):
        self.drum("Copper", bar, pos, strength, 1.85)
        self.drum("Crack", bar, pos + 0.04, strength, 2.03)
        if tail:
            self.drum("Crack", bar, pos + 0.14, strength * 0.7, 1.25, -29)
            self.drum("Wake", bar, pos + 0.05, strength, 2.87, 4)
            self.drum("Clatter", bar, pos + 0.26, strength * 1.48, 1.74, 25)

    def play(self, bar, phrase, level=100, double=True, octave=0, low=False):
        prev = None
        for pos, length, key in phrase:
            key += octave
            fall = length >= 4
            gap = prev - key if prev is not None else -1
            initial = np.clip(gap, -2, 2) * (0.64 if fall else 0.23)
            ramp = [(0, initial), (3 if fall else 2, 0)]
            length += 0.18
            n = round(length * 12)
            if fall:
                for tick in range(25, n, 4):
                    ramp.append((tick, round(0.12 * np.sin((tick - 25) * 0.47), 3)))
                ramp.append((n - 1, -0.45))
            vol = level * (1.045 if fall else 1 if length >= 2 else 0.82)
            self.add("Vesper", bar, pos, length, key, vol, 0, ramp)
            if double:
                self.add("Halo", bar, pos + 0.04, length, key - 12 * low, vol * (1.02 if fall else 0.76), 0, ramp)
            if length > 2:
                self.add("Mirage", bar, pos + 3, min(2.28, length), key, vol, 48 if pos < 6 else -48)
                self.add("Mirage", bar, pos + 6, min(1.61, length), key, vol * 0.51, -47 if pos < 6 else 47)
            prev = key

    def chords(self, bar, code, amount=100, pattern=None):
        _, notes = HARMONY[code]
        for i, key in enumerate(notes):
            pan = [-12, 14, 6, -25, 20][i]
            if pattern is None:
                self.add(
                    "Aurora", bar, 0.044 * i, 14.56 - i * 0.04, key, amount * [1, 0.84, 0.91, 0.77, 0.71][i], pan
                )
            else:
                for at, dur, v in pattern:
                    self.add("Flare", bar, at + i * 0.022, dur, key, v * amount * 0.01 * (1 if i < 3 else 0.78), pan)

    def beat(self, b, i, four=False, big=False):
        if four:
            kicks = [0, 4, 8, 12]
            if i == 7:
                kicks = [0, 4, 8, 10]
        else:
            kicks = [[0, 10], [0, 7, 10], [0, 10], [0, 6, 10, 14], [0, 10], [0, 7, 10], [0, 10], [0, 3, 6, 10]][i]
        for p in kicks:
            self.kick(b, p, 103 if p == 0 else (81 if p in (7, 14) else 98))
        for p in [4, 12]:
            if p == 12 and i == 7:
                continue
            self.snare(b, p, 102 if p == 4 else 107)
        if i % 2 == 0:
            self.drum("Crack", b, 7.17, 33, 1, -17)
            self.drum("Copper", b, 9.1, 21, 1.33, 10)
        if i % 4 == 1:
            self.drum("Crack", b, 15.14, 37, 1.25, 18)
        for j in range(8):
            if i == 7 and j >= 6:
                break
            at = 2 * j
            if j % 2 == 1 and (four or j in (1, 5)):
                self.drum("Sizzle", b, at, 95 if four else 84, 1.86, (-13 if j == 1 else 13))
            self.drum("Dust", b, at, [72, 98, 58, 103, 76, 89, 53, 100][j], 1.22, -13)
            if j in ((0, 3, 4, 6, 7) if big else (2, 4, 7)):
                self.drum("Dust", b, at + 1.12, 51 if j != 7 else 69, 0.72, 24)
        for j, at in enumerate([1.2, 5.16, 6.15, 9.15, 13.18, 15.1]):
            if i == 7 and at > 11:
                break
            self.drum("Clatter", b, at, [57, 51, 102, 66, 59, 83][j], 1, 26 if j % 2 else -21)
        if i == 3:
            for at, v in [(13.1, 51), (14.5, 73), (15.2, 95)]:
                self.snare(b, at, v, False)

    def bass(self, b, i, code, four=False):
        k = HARMONY[code][0]
        sub = k - 12 if k >= 35 else k
        # Give the kick its own pocket and write the answers around it.
        rhythm = [
            [(1.7, 4, 0), (6, 3.6, 0), (11.7, 2.1, 0), (14, 1.55, 7)],
            [(1.7, 3.78, 0), (5.9, 0.83, 7), (8.25, 1.31, 0), (11.7, 3.96, 0)],
            [(1.7, 3.87, 0), (6, 3.52, 0), (11.7, 3.98, 0)],
            [(1.7, 3.93, 0), (7.5, 2.12, 0), (11.65, 1.93, 0), (15.16, 0.56, 7)],
            [(1.7, 4.04, 0), (6, 1.67, 12), (8, 1.48, 7), (11.7, 3.78, 0)],
            [(1.7, 3.91, 0), (5.8, 0.9, 7), (8.32, 1.21, 0), (11.7, 3.9, 0)],
            [(1.7, 4, 0), (6, 3.43, 0), (11.7, 1.91, 0), (14, 1.6, 12)],
            [(1.65, 1.14, 0), (4.53, 1.13, 0), (7.55, 1.95, 0), (11.45, 0.46, 0)],
        ][i]
        if four:
            rhythm = [(1.65 + 4 * j, 2.17, 0) for j in range(3 if i == 7 else 4)]
        for j, (at, length, offset) in enumerate(rhythm):
            if offset == 7 and i == 5 and code == "D":
                offset = 12
            slide = [(0, 2.5), (2, 0.35), (4, 0)] if j == 0 else []
            if i in (2, 5) and j == len(rhythm) - 1 and not four:
                slide = [(0, 0), (22, 0), (36, -1.15), (round(length * 12) - 1, -5)]
            self.add("Undertow", b, at, length, sub + offset, 96 if j else 104, bend=slide)
            self.add(
                "Tungsten", b, at - 0.12, length, k + (12 if k < 35 else 0) + offset, 93 if four else 105, bend=slide
            )
            if j % 2 or i % 2 == 0 or four:
                self.add("Rotor", b, at - 0.08, min(length, 2.21), k + 12 + offset, 85 if not four else 104)

    def soaring(self, b, i):
        self.play(b, LIFT[i], 103, True, low=True)
        # Lift into the held notes, then bend away from them on release.
        for name in ("Vesper", "Halo"):
            for j in range(len(self.events[name]) - 1, -1, -1):
                t, n, key, v, pan, p = self.events[name][j]
                if t < b * BAR:
                    break
                if n < 50:
                    continue
                pitch = [(0, -5 if i != 2 else -7), (3, -1.3), (8, 0.1), (12, 0)]
                for z in range(23, n - 12, 4):
                    pitch.append((z, round(0.167 * np.sin((z - 23) * 0.425), 3)))
                pitch.extend([(n - 11, 0), (n - 5, -0.54), (n - 1, -2.26)])
                self.events[name][j] = (t, n, key, v, pan, pitch)
        if i in (0, 1, 2, 4, 5, 6):
            accents = {
                0: (5.97, 7.98, 73),
                1: (5.98, 4.51, 76),
                2: (0, 8.21, 78),
                4: (5.97, 6.54, 78),
                5: (0, 5.13, 73),
                6: (0.02, 4.43, 80),
            }
            pos, length, key = accents[i]
            self.add("Beacon", b, pos, length, key, 114, -12, [(0, -2.17), (6, 0)])
        if i == 3:
            for hit, k in [(11.74, 52), (13.65, 47), (14.74, 52)]:
                self.add("Bend", b, hit, 1.35, k, 127, bend=[(0, 7), (4, 0), (14, -1)])
                self.add("Vox", b, hit, 1.25, k + 12, 117, 17, [(0, 0.26), (7, 0)])
        if i != 7:
            for j in range(4):
                pitch = HARMONY[SECOND[i]][0]
                self.add(
                    "Bend",
                    b,
                    4 * j + 1.39,
                    2.35,
                    pitch,
                    83 if j % 2 else 74,
                    bend=[(0, 7), (2, 2.21), (5, 0), (26, 0)],
                )

    def drop(self, b, i, second=False, four=False, big=False):
        code = (SECOND if second else TURN)[i]
        self.beat(b, i, four, big)
        self.bass(b, i, code, four)
        self.chords(b, code, 72 if i != 7 else 57)
        stabs = (
            [(1.4, 2.02, 95), (5.4, 2.11, 89), (9.41, 2.12, 94), (13.4, 2, 97)]
            if four
            else [(1.54, 2.23, 97), (5.84, 2.61, 86), (11.65, 1.95, 92), (14.05, 1.54, 62)]
        )
        self.chords(b, code, 90 if four else 72, stabs[:2] if i == 7 else stabs)
        if four:
            self.soaring(b, i)
        else:
            self.play(b, (REPLY if second else HOOK)[i], 102 if big else 97, low=True)
        if i == 0:
            self.drum("Wash", b, 0, 107, 14)
        if i == 4:
            self.drum("Wash", b, 0, 68, 11)
        if i == 6:
            self.drum("Inhale", b, 0, 66, 15.7)
        if big or i % 2:
            notes = HARMONY[code][1]
            for j, p in enumerate([2, 5, 8, 11, 14] if big else [2, 8, 10, 14]):
                if i == 7 and p > 10:
                    continue
                self.add("Prism", b, p, 0.83, notes[[2, 1, 4, 3, 2][j]] + 12, 72 if big else 50, (-1) ** j * 37)

    def answers(self, b, i):
        variants = [
            [(0, 5.4, 66), (6, 4.5, 69)],
            [(5.7, 1.7, 64), (7.9, 4.6, 68)],
            [(1.7, 3.45, 61), (6, 3.5, 64), (11.8, 3.15, 66)],
            [(0, 2.37, 64), (3.1, 2.28, 61), (8, 4.92, 69)],
            [(0, 3.3, 66), (6, 4.41, 69)],
            [(4, 2.8, 66), (7.9, 6.6, 62)],
            [(0, 4.7, 61), (6, 2, 64), (11, 3.34, 66)],
            [(1.53, 2.18, 68), (6, 4.2, 64)],
        ]
        for at, dur, key in variants[i]:
            bend = [(0, -0.9), (3, -0.14), (6, 0)]
            if dur > 3:
                bend.extend([(int(dur * 12) - 7, 0), (int(dur * 12) - 1, -1.62)])
            self.add("Vox", b, at, dur, key, 86 if i % 2 else 68, (-1) ** i * 11, bend)
        if i in [1, 3, 6, 7]:
            k = HARMONY[TURN[i]][0]
            self.add(
                "Bend", b, 11.6 if i != 7 else 7.6, 3.68, k + 12, 109, bend=[(0, 0.1), (7, 0), (25, 0), (43, -5.4)]
            )
        if i in (0, 4):
            self.drum("Flood", b, 0, 80 if not i else 47, 13)

    def chime(self, b, phrase, strength, voice="Prism", octave=0):
        for j, (at, dur, key) in enumerate(phrase):
            v = strength * (1 if dur > 2.2 else 0.74)
            self.add(voice, b, at, dur, key + octave, v)
            self.add("Mirage", b, at + 3.05, min(dur, 2.55), key + octave, v * 0.88, 43 * (-1) ** j)
            if dur > 2.4:
                self.add(voice, b, at + 6, min(dur, 1.94), key + octave, v * 0.32, -43 * (-1) ** j)

    def broken(self, b, code, strength, quick=False):
        k, notes = HARMONY[code]
        for j, key in enumerate(notes):
            self.add("Embers", b, 0.093 * j, 6.75 - j * 0.08, key, strength * (1 - 0.058 * j), (j - 2) * 12)
        self.add("Embers", b, 0, 6.7, k + 12, strength * 0.81, -12)
        for j, at in enumerate([6.03, 9, 12.06, 14]):
            self.add(
                "Embers", b, at, 2.36, notes[[1, 2, 4, 2][j]], strength * [0.75, 0.58, 0.65, 0.51][j], 21 * (-1) ** j
            )
        if quick:
            for j, index in enumerate([2, 1, 3, 4, 1, 3, 0, 1, 2, 1, 3, 4, 3, 1, 2, 4]):
                self.add(
                    "Prism",
                    b,
                    j,
                    0.82,
                    notes[index] + 12,
                    strength * [0.64, 0.27, 0.42, 0.31][j % 4],
                    round(np.sin(j * 0.51 + b) * 53),
                )

    def roll(self, b, start, step, count, low, high):
        for j in range(count):
            pos = start + step * j
            v = (low + (high - low) * j / max(1, count - 1)) * [1, 0.71, 0.89, 0.77][j % 4]
            self.drum("Crack", b, pos, v, min(step * 0.84, 1.6), (-1) ** j * 10)
            self.drum("Copper", b, pos, v * (0.54 if step < 1 else 0.71), min(step * 0.94, 1.7))
            self.add("Rotor", b, pos, min(step * 0.9, 1.52), 54 + j * 12 // count, v * 0.47)

    def airlock(self, b):
        self.drum("Inhale", b, 0, 127, 15.22)
        self.add("Beacon", b, 0, 14.78, 66, 86, 0, [(0, 0), (80, 1.24), (119, 4.31), (162, 10), (177, 12)])

    def opening(self):
        self.drum("Flood", 0, 0, 48, 14)
        self.drum("Impact", 0, 0, 67, 3)
        self.add("Bend", 0, 0, 4.6, 38, 33, 0, [(0, 3), (5, 0), (43, -4.6), (54, -10)])
        for i, code in enumerate(TURN[:4]):
            k, notes = HARMONY[code]
            self.broken(i, code, 89)
            self.chords(i, code, 72)
            self.chime(i, HOOK[i], 122)
            self.add("Undertow", i, 1.6 if not i else 0, 12, k - 12 if k >= 35 else k, 51)
            if i in (0, 2):
                self.add("Beacon", i, 5.92, 8, HOOK[i][2][-1] - 12, 87, 0, [(0, -2), (12, 0)])
            if i >= 2:
                self.kick(i, 0, 71)
                self.snare(i, 8, 52)
                self.drum("Sizzle", i, 8.12, 67, 2)
                for j in range(4):
                    self.drum("Dust", i, 2 + j * 4, 47 + j * 9, 1, 11)
        self.drum("Inhale", 3, 0, 69, 15.86)
        for i, code in enumerate(TURN[4:7]):
            b = i + 4
            self.broken(b, code, 70, True)
            self.chords(b, code, 94)
            self.chords(b, code, 68, [(2, 1.72, 91), (6, 1.74, 80), (10, 1.77, 86), (14, 1.78, 90)])
            self.chime(b, HOOK[i + 4], 98)
            self.play(b, HOOK[i + 4], 47 + 12 * i, False, -12)
            self.kick(b, 0, 85)
            self.kick(b, 8, 77)
            self.snare(b, 4, 73)
            self.snare(b, 12, 77)
            for j in range(4):
                self.drum("Sizzle", b, j * 4 + 2, 61 + 5 * i, 1.83, 15)
            for at in (1.62, 9.62):
                self.add("Undertow", b, at, 5.68, HARMONY[code][0] - 12, 72)
            if i == 1:
                self.roll(b, 10, 2, 3, 23, 47)
            if i == 2:
                self.roll(b, 0, 2, 8, 37, 62)
                self.airlock(b)
        b = 7
        self.chords(b, "E", 91)
        self.add("Undertow", b, 0, 6.47, 28, 53)
        self.roll(b, 0, 1, 8, 41, 74)
        self.roll(b, 8, 0.5, 5, 55, 83)
        self.drum("Inhale", b, 0, 155, 10.6)
        self.add("Halo", b, 0, 10.44, 64, 91, 0, [(0, 0), (72, 1.5), (124, 12)])
        self.add("Vesper", b, 0, 10.8, 76, 68, 0, [(0, 0), (74, 0), (98, 2), (126, 11.96)])
        self.add("Vox", b, 12, 1.33, 73, 105, -15)
        self.add("Prism", b, 12, 1.25, 85, 101)
        self.add("Mirage", b, 13.5, 1.05, 73, 94, 33)

    def bridge(self):
        # Let the hook fall away to its underlying suspended chords.
        self.drum("Flood", 24, 0, 81, 14)
        self.drum("Wash", 24, 0, 48, 10)
        self.drum("Scatter", 24, 0, 96, 3)
        bridge = ["B", "D", "A", "E", "B", "D", "F", "C"]
        tune = [
            [(1, 4.7, 73), (6, 6.25, 74), (13, 2.61, 73)],
            [(0, 7.56, 69), (8, 4.4, 66), (13, 2.58, 69)],
            [(0, 4.47, 71), (5, 2.56, 73), (8, 6.6, 76)],
            [(0, 7.15, 71), (9, 2.6, 68), (12, 2.63, 64)],
            [(0, 5.37, 66), (6, 5.44, 69), (12, 3.51, 73)],
            [(0, 3.35, 74), (4, 1.56, 73), (6, 4.42, 69), (11, 4.25, 66)],
            [(0, 2.52, 68), (3, 2.55, 69), (6, 7.65, 73)],
            [(0, 5.52, 68), (6, 4.36, 71), (11, 1.4, 73), (13, 2.42, 76)],
        ]
        for i, code in enumerate(bridge):
            b = i + 24
            self.chords(b, code, 83 if i < 4 else 93)
            self.broken(b, code, 100 if i < 4 else 83)
            self.chime(b, tune[i], 93, "Prism", 12)
            for j, (p, n, k) in enumerate(tune[i]):
                self.add("Beacon", b, p, n, k, 98 if n > 3 else 73, 0, [(0, -0.68), (7, 0)])
            root = HARMONY[code][0]
            sub = root if root < 35 else root - 12
            if i < 4:
                self.add("Undertow", b, 0.75, 13, sub, 47 if i != 3 else 61)
                if i == 3:
                    self.drum("Inhale", b, 0, 72, 15.75)
                continue
            self.kick(b, 0, 88)
            self.kick(b, 6, 67)
            self.snare(b, 8, 91)
            self.drum("Wake", b, 8.12, 74, 4)
            self.add("Undertow", b, 1.64, 4.05, sub, 79)
            self.add("Undertow", b, 7.64, 7.86, sub, 78)
            self.add("Tungsten", b, 7.62, 6, root, 58)
            for j in range(8):
                self.drum("Dust", b, j * 2, 44 if j % 2 == 0 else 75, 1.25, 16 * (-1) ** j)
            self.drum("Sizzle", b, 10, 82, 2.34)
            self.drum("Clatter", b, 14.22, 89, 1, 26)
            if i == 7:
                self.drum("Scatter", b, 11, 77, 1.76, -27)
                self.snare(b, 12, 61, False)
                self.drum("Scatter", b, 14, 102, 2.4, 20)
                self.drum("Inhale", b, 0, 69, 15.5)

    def cut(self, b, start, voices=None):
        """Stop playing at a break. Let the instruments' own tails decay."""
        t = b * BAR + round(start * 12)
        for name in voices or self.events:
            kept = []
            for pos, length, *other in self.events[name]:
                if pos >= t:
                    continue
                kept.append((pos, min(length, t - pos), *other))
            self.events[name] = kept

    def answer_drop(self):
        for i, code in enumerate(SECOND):
            b = 16 + i
            self.drop(b, i, second=True)
            self.chords(b, code, 42, [(3, 1, 106), (9, 1, 88)])
            if i in (1, 3, 7):
                self.cut(b, 5.8 if i != 7 else 10.8, ["Vesper", "Halo", "Mirage", "Prism"])
                # The lead and the low resonant voice trade the last half of the bar.
                k = HARMONY[code][0]
                for at, dur, up in [(6, 1.47, 12), (8, 1.54, 19), (11.57, 3.33, 12)]:
                    if i == 7 and at != 6:
                        continue
                    self.add("Bend", b, at, dur, k + up, 118, bend=[(0, 1.4), (4, 0), (16, 0), (38, -4.68)])
                    self.add("Vox", b, at, dur, k + up + 12, 93, -11, [(0, -1.11), (4, 0)])
                if i == 1:
                    self.drum("Inhale", b, 0, 47, 15)
            if i == 4:
                self.add("Beacon", b, 0, 12, 66, 86, 0, [(0, 0), (51, 0), (64, 3)])
                self.drum("Flood", b, 0, 57, 12)
            if i == 7:
                self.cut(b, 10.91)
                self.add("Vox", b, 11.11, 3.32, 65, 92, 0, [(0, 0), (15, -0.15), (39, -12)])
                for j, at in enumerate([11.5, 13, 14.5]):
                    self.drum("Scatter", b, at, 83 - 14 * j, 1.4, -31 + j * 29)

    def ascent(self):
        for i, code in enumerate(SECOND):
            b = 32 + i
            k = HARMONY[code][0]
            self.chords(b, code, 88)
            self.broken(b, code, 69, True)
            if i < 4:
                self.chime(b, REPLY[i], 99)
                self.play(b, REPLY[i], 59 + i * 5, False, -12)
                for p in (0, 8):
                    self.kick(b, p, 89)
                    self.add("Undertow", b, p + 1.7, 5.94, k - 12, 71)
                    self.add("Tungsten", b, p + 1.62, 5.38, k, 61)
                for p in (4, 12):
                    self.snare(b, p, 69)
                for p in (2, 6, 10, 14):
                    self.drum("Sizzle", b, p, 65, 1.42, 12)
                if i == 0:
                    self.drum("Wash", b, 0, 86, 12)
                if i == 3:
                    self.roll(b, 8, 2, 4, 36, 62)
                    self.airlock(b)
                continue
            self.chime(b, LIFT[i], 104)
            if i < 7:
                self.play(b, LIFT[i], 60 + 7 * (i - 4), True)
                for p in (0, 4, 8, 12):
                    self.kick(b, p, 85 - (i - 4) * 11)
                    self.add("Undertow", b, p + 1.65, 2.15, k - 12, 81 - (i - 4) * 16)
                    self.chords(b, code, 90, [(p + 1.67, 1.63, 101)])
                    self.drum("Sizzle", b, p + 2, 74, 1.7, -8)
            if i == 4:
                self.roll(b, 0, 2, 8, 30, 48)
                self.drum("Flood", b, 0, 51, 14)
            elif i == 5:
                self.roll(b, 0, 1, 16, 38, 59)
                self.drum("Inhale", b, 0, 70, 15.9)
            elif i == 6:
                self.roll(b, 0, 1, 8, 46, 71)
                self.roll(b, 8, 0.5, 16, 35, 61)
                self.airlock(b)
                self.add("Halo", b, 0, 15, 68, 79, 0, [(0, 0), (82, 1.74), (172, 12)])
            else:
                self.drum("Impact", b, 0, 89, 2.51)
                self.drum("Flood", b, 0, 94, 6.08)
                self.play(b, [(0, 6.42, 77)], 94, True)
                self.roll(b, 0, 0.5, 11, 51, 74)
                self.cut(b, 7.23)
                # A dry vocal-shaped pickup after a genuine rest.
                for j, (p, n) in enumerate([(10, 61), (11.5, 65), (13, 68)]):
                    self.add("Vox", b, p, 1.1 + j * 0.34, n, 79 + 14 * j, 18 - j * 18, [(0, -1.65), (3, 0)])
                    self.add("Prism", b, p, 1.26, n + 12, 90)

    def reprise(self):
        for i in range(8):
            b = 40 + i
            self.drop(b, i, True, True, True)
            if i in (0, 4):
                self.drum("Flood", b, 0, 91 if not i else 53, 14)
            if i in (1, 5):
                self.add("Bend", b, 13.6, 2.1, HARMONY[SECOND[i]][0] + 12, 101, bend=[(0, 0), (12, 0), (24, -7)])
            if i == 7:
                self.cut(b, 10.94)
                self.drum("Scatter", b, 11.16, 93, 1.69, -21)
                self.snare(b, 12.89, 84)
                self.drum("Scatter", b, 14, 88, 1.3, 24)
                self.drum("Knock", b, 15, 104, 1.11)
        top = [
            [(0, 5.3, 73), (6, 5.32, 78), (12, 2.58, 73)],
            [(0, 5.32, 76), (6, 1.71, 73), (8, 4.42, 71)],
            [(0, 4.93, 69), (6, 6.52, 73)],
            [(0, 5.3, 76), (6, 1.47, 76), (8, 2.3, 73), (11, 3.51, 69)],
            [(0, 2.45, 73), (3, 2.57, 74), (6, 5.18, 78), (12, 3.44, 81)],
            [(0, 5, 78), (5, 2.44, 74), (8, 1.65, 73), (10, 3.54, 71)],
            [(0, 4.54, 69), (6, 4.65, 73), (11, 1.4, 69), (13, 2.3, 73)],
            [(0, 3.44, 76), (4, 1.37, 73), (6, 4.73, 71)],
        ]
        for i in range(8):
            b = 48 + i
            self.drop(b, i, big=True)
            self.answers(b, i)
            for pos, dur, note in top[i]:
                self.add("Beacon", b, pos, dur, note, 100 if i < 4 else 114, -7)
            if i in (3, 7):
                self.drum("Inhale", b, 0, 74, 15.56)
            if i == 7:
                self.cut(b, 11.16)
                self.add("Vesper", b, 12, 1.65, 73, 79)
                self.add("Vesper", b, 14, 1.65, 76, 88)
                self.add("Vox", b, 12, 1.62, 61, 94)
                self.add("Vox", b, 14, 1.71, 64, 107)

    def ending(self):
        last = [
            [(0, 2.4, 76), (3, 2.48, 78), (6, 7.3, 81)],
            [(0, 5.36, 80), (6, 1.58, 78), (8, 5.12, 76)],
            [(0, 2.35, 73), (3, 2.51, 76), (6, 8.48, 78)],
            [(0, 4.6, 73), (6, 4.5, 68), (12, 2.46, 69)],
        ]
        for i, code in enumerate(["D", "E", "F", "C"]):
            b = i + 56
            self.play(b, last[i], 87 if i < 3 else 72, low=True)
            self.chords(b, code, 89)
            self.broken(b, code, 78)
            self.chime(b, last[i], 87)
            self.kick(b, 0, 101)
            self.snare(b, 8, 87 if i < 3 else 61)
            if i == 0:
                self.drum("Flood", b, 0, 93, 11)
            if i < 3:
                self.kick(b, 6, 78)
                self.drum("Sizzle", b, 10, 74, 1.8)
                self.drum("Dust", b, 14, 80, 1.3, 18)
            for p, dur in [(1.58, 4.1), (7.62, 6.96)]:
                self.add("Undertow", b, p, dur, HARMONY[code][0] - 12, 88 - i * 5)
                self.add("Tungsten", b, p, dur, HARMONY[code][0], 72 - i * 9)
        self.cut(59, 12)
        self.drum("Flood", 60, 0, 51, 14)
        for i, code in enumerate(["D", "E", "F"]):
            b = 60 + i
            self.chords(b, code, 64 if i < 2 else 58)
            if i < 2:
                self.broken(b, code, 77 - i * 10)
                self.chime(b, HOOK[i], 93)
            else:
                for j, key in enumerate([42, 49, 54, 57, 61, 68]):
                    self.add("Embers", b, j * 0.165, 12.6, key, 83 - j * 5, (j - 2) * 8)
                self.add("Undertow", b, 0, 9, 30, 42)
                self.chime(b, [(0, 2.44, 73), (3, 2.62, 76), (6, 6.8, 78)], 75)
                self.add("Beacon", b, 5.9, 7.56, 66, 63)

    def compose(self):
        self.opening()
        self.cut(7, 15.9)
        for i in range(8):
            self.drop(i + 8, i)
            self.answers(i + 8, i)
        self.cut(15, 15.95)
        self.answer_drop()
        self.bridge()
        self.ascent()
        self.reprise()
        self.ending()
        return self

    def tidy(self):
        """Keep notes inside clips. Give noise flams separate piano-roll keys."""
        percussion = {
            "Crack",
            "Wake",
            "Clatter",
            "Wash",
            "Dust",
            "Sizzle",
            "Inhale",
            "Impact",
            "Knock",
            "Copper",
            "Scatter",
            "Flood",
        }
        for name, rows in self.events.items():
            clean = []
            by_key = {}
            for start, duration, key, velocity, pan, bend in sorted(rows):
                duration = min(duration, 4 * BAR - start % (4 * BAR))
                if name in percussion:
                    # These have fixed pitch (or white noise). Avoid hiding the
                    # second stroke under the first one in the piano roll.
                    while key in by_key and sum(clean[by_key[key]][:2]) > start:
                        key += 1
                if key in by_key:
                    prev = clean[by_key[key]]
                    step = start - prev[0]
                    if step < 3:
                        prev[1] = max(prev[1], duration + step)
                        prev[3] = max(prev[3], velocity)
                        continue
                    prev[1] = min(prev[1], step)
                by_key[key] = len(clean)
                clean.append([start, duration, key, velocity, pan, bend])
            self.events[name] = clean
        return self

    def project(self, first=0, stop=64, gain=0, limit=True, levels=None, only=None):
        r, s, tc, bus = playable._session(BPM, None)
        effects = [ceiling(gain)] if limit else []
        bus[0].update(effects=effects, name="Afterimage")
        voices = self.instruments()
        uid = 361000
        for key, (level, label, color) in self.channels.items():
            if only and key not in only:
                continue
            events = [row for row in self.events[key] if BAR * first <= row[0] < BAR * stop]
            if not events:
                continue
            tr = voices[key]
            tr.set("name", key + "  /  " + label)
            it = tr.find("instrumenttrack")
            it.set("fxch", str(len(bus)))
            bus.append(dict(num=len(bus), name=key, volume=(levels or {}).get(key, level)))
            tc.append(tr)
            clips = {}
            for when, dur, pitch, vel, pan, bend in sorted(events):
                b = when // BAR
                start = max(first, b // 4 * 4)
                if start not in clips:
                    section = max(j for j in SECTIONS if j <= start)
                    title = SECTIONS[section]
                    clips[start] = ET.SubElement(
                        tr,
                        "pattern",
                        type="1",
                        muted="0",
                        pos=str((start - first) * BAR),
                        steps="16",
                        color=color,
                        name=title + "   /   " + label,
                    )
                note = ET.SubElement(
                    clips[start],
                    "note",
                    pos=str(when - start * BAR),
                    len=str(dur),
                    key=str(pitch - 12),
                    vol=str(vel),
                    pan=str(pan),
                )
                if bend:
                    lane = ET.SubElement(
                        ET.SubElement(note, "automationpattern"),
                        "detuning",
                        pos="0",
                        len="192",
                        name="Note detuning",
                        tens="1",
                        prog="1",
                        mute="0",
                    )
                    for tick, val in dict(bend).items():
                        if tick < dur:
                            ET.SubElement(lane, "time", pos=str(tick), value=li._f(val, 3))
                    ET.SubElement(lane, "object", id=str(uid))
                    uid += 1
        lmms._fx_mixer(s, bus)
        return r


def ceiling(gain):
    # Gentle saturation above the knee, with less than a dB change at 0.72.
    x = np.arange(1, 201) / 200
    y = 0.63 + 0.26 * np.tanh((x - 0.63) / 0.26)
    y = np.where(x <= 0.63, x, y)
    return lmms._effect(
        "waveshaper",
        ET.Element(
            "waveshapercontrols",
            inputGain=li._f(10 ** (gain / 20)),
            # Leave room for the intersample peaks of the layered percussion.
            outputGain="0.85",
            clipInput="1",
            waveShape=base64.b64encode(y.astype("<f").tobytes()).decode("ascii"),
        ),
    )


def midi(root, path):
    """Copy the performance. Give pitch bends their own channels and preserve ports."""
    song = mido.MidiFile(type=1, ticks_per_beat=480)
    control = song.add_track("Afterimage")
    control.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(BPM)))
    control.append(mido.MetaMessage("time_signature", numerator=4, denominator=4))
    prev = 0
    for b, name in SECTIONS.items():
        control.append(mido.MetaMessage("marker", text=name, time=(b - prev) * BAR * 10))
        prev = b
    for i, tr in enumerate(root.findall(".//track[@type='0']")):
        port, ch = divmod(i, 15)
        ch += int(ch >= 9)  # Leave General MIDI's percussion channel free.
        track = song.add_track(tr.get("name"))
        track.append(mido.MetaMessage("midi_port", port=port))
        events = []

        def add(t, priority, kind, **data):
            events.append((t, priority, mido.Message(kind, channel=ch, **data)))

        if tr.find(".//detuning") is not None:
            for ctrl, v in ((101, 0), (100, 0), (6, 12), (38, 0), (101, 127), (100, 127)):
                add(0, -1, "control_change", control=ctrl, value=v)
        for pat in tr.findall("pattern"):
            for n in pat.findall("note"):
                t = int(pat.get("pos")) + int(n.get("pos"))
                end = t + int(n.get("len"))
                pitch = int(n.get("key")) + 12
                add(t, 3, "note_on", note=pitch, velocity=min(127, max(1, round(0.82 * int(n.get("vol"))))))
                add(end, 0, "note_off", note=pitch, velocity=0)
                bend = n.findall("automationpattern/detuning/time")
                if bend:
                    x = [int(p.get("pos")) for p in bend]
                    v = [float(p.get("value")) for p in bend]
                    for j, amount in enumerate(np.interp(np.arange(x[-1] + 1), x, v)):
                        add(t + j, 2, "pitchwheel", pitch=min(8191, max(-8192, round(amount * 8192 / 12))))
                    add(end, 1, "pitchwheel", pitch=0)
        prev = 0
        for when, _, msg in sorted(events, key=lambda event: event[:2]):
            msg.time = (when - prev) * 10
            prev = when
            track.append(msg)
    song.save(str(path))


GUIDE = """# Afterimage

An original electronic piece in F sharp minor at 172 BPM, written for LMMS.
Open **Afterimage.mmp** and press Play. All the instruments and effects live
inside the project. The piano rolls contain every hit, chord, echo and glide.
No downloads, samples or sound libraries are needed.

## Listen for

| Time | Bar | What happens |
|---|---:|---|
| 0:00 | 1 | Glass keys introduce the hook |
| 0:11 | 9 | Breakbeat, reese bass and the full lead |
| 0:22 | 17 | The bass answers the lead |
| 0:33 | 25 | A quiet bridge opens into half time |
| 0:45 | 33 | The arpeggio rises and the drums fall away |
| 0:56 | 41 | A four-on-the-floor variation with longer slides |
| 1:07 | 49 | The first hook returns with a harmony above the breakbeat |
| 1:18 | 57 | The band thins out and the opening keys return |

## Change the music

Double-click a colored pattern to open its piano roll. Start at bar 9 on
Vesper. Halo doubles the hook and Mirage carries the echoes. Mute those two
while writing a new melody. The slides stay attached to the notes you move.

Click an instrument name to edit the sound. On Vesper, change B2 to adjust
the lower octave or move the A/B mix for a new tone. On Vox, try changing
the A/B envelope to reshape the vowels. On Impact, turn the kick pitch
sweep and decay knobs. A single soft clipper on the master catches peaks.

The presets folder contains the individual instruments as XPFs. Each works
in a blank project. The mixer balances are in Afterimage.mmp. The MIDI file
is for moving the notes and bends to another DAW. It uses two MIDI ports
and a 12-semitone bend range. The LMMS file carries the actual sounds.

Save your edits under a new name.
"""


def write(dest, score_type=Score, guide=GUIDE, gain=0.15):
    dest = Path(dest).absolute()
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise ValueError("Preserving existing work. Choose a fresh output directory.")
    if not li.lmms_exe():
        raise ValueError("LMMS is required to verify the project.")
    dest.mkdir(parents=True, exist_ok=True)
    score = score_type().compose().tidy()
    root = score.project(gain=gain)
    project = dest / "Afterimage.mmp"
    playable._save(project, root)
    midi(root, dest / "Afterimage.mid")
    for name, tr in score.instruments().items():
        playable._preset(dest / "presets" / (name + ".xpf"), tr)
    write_text(dest / "Start here.md", guide)
    with tempfile.TemporaryDirectory(dir=dest) as scratch:
        wave = li.render_mix(project, Path(scratch) / "master.wav")
        if not wave:
            raise RuntimeError("LMMS did not finish the render.")
        stats = li.clip_stats(wave)
        audio = rebuild._load(wave)
        if stats["clipped"] or not np.isfinite(audio).all() or len(audio) < 63 * SECONDS * RATE:
            raise ValueError("Invalid LMMS render.")
        if np.max(abs(audio[-int(RATE * 0.05) :])) > 0.006:
            raise ValueError("The ending needs more space to decay.")
        # Check the reconstructed peaks as well as the raw sample values.
        peak = max(
            np.max(abs(resample_poly(audio[max(0, i - 32) : i + RATE + 32], 4, 1, axis=0)))
            for i in range(0, len(audio), RATE)
        )
        if peak >= 1:
            raise ValueError("Intersample overload in the LMMS render.")
        rebuild._write_wave(dest / "Afterimage.wav", audio)
        excerpt = audio[round(38 * SECONDS * RATE) : round(50 * SECONDS * RATE)].copy()
        excerpt[:660] *= np.linspace(0, 1, 660)[:, None]
        excerpt[-19000:] *= np.linspace(1, 0, 19000)[:, None]
        rebuild._write_wave(dest / "Drop.wav", excerpt)
        data = dict(
            bpm=BPM,
            seconds=round(len(audio) / RATE, 3),
            tracks=len(root.findall(".//track[@type='0']")),
            automation_tracks=len(root.findall(".//track[@type='5']")),
            notes=len(root.findall(".//note")),
            patterns=len(root.findall(".//pattern")),
            slides=len(root.findall(".//detuning")),
            lufs=round(float(li.loudness(audio, RATE)), 2),
            peak_4x_db=round(float(20 * np.log10(peak)), 2),
            **stats,
        )
        write_json(dest / "render.json", data)
    with ZipFile(dest / "Afterimage.zip", "w", compression=ZIP_DEFLATED) as z:
        for file in [
            project,
            dest / "Afterimage.mid",
            dest / "Start here.md",
            *sorted((dest / "presets").glob("*.xpf")),
        ]:
            z.write(file, file.relative_to(dest).as_posix())
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("-o", "--out", type=Path, default=Path("out/afterimage"))
    print(write(cli.parse_args().out))
