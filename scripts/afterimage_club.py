"""Afterimage • Club mix. Rebuild this arrangement with the stock LMMS plugins.

Run `python scripts/afterimage_club.py` from a checkout with rea-audio installed.
The original score supplies the themes and the shared LMMS and MIDI exporters.
"""

from __future__ import annotations

import argparse
import base64
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from rea_audio.dsynth import standalone as sound
from rea_audio.remake import lmms, lmms_instruments as li

if __package__:
    from . import afterimage as a
else:
    import afterimage as a

BAR = a.BAR
HARMONY = a.HARMONY


def sat(drive, knee=0.38, maximum=0.91, scale=1):
    """Peak control using LMMS Waveshaper. The curve is linear below the knee."""
    x = np.arange(1, 201) / 200
    span = maximum - knee
    y = np.where(x < knee, x, knee + span * np.tanh((x - knee) / span))
    return lmms._effect(
        "waveshaper",
        ET.Element(
            "waveshapercontrols",
            inputGain=li._f(drive),
            outputGain=li._f(scale),
            clipInput="1",
            waveShape=base64.b64encode(y.astype("<f").tobytes()).decode("ascii"),
        ),
    )


def palette():
    sounds = a.bank()
    osc = a.osc
    kit = a.kit
    noise = a.noise
    room = a.room
    h = np.arange(1.0, 59)
    tooth = h**-0.66
    bright = 0.52 + 0.55 * np.minimum(1, h / 3)
    body = h**-0.8 * np.minimum(1, h / 5) ** 1.24
    sounds["Rotor"] = osc(
        "Rotor",
        88,
        [
            (180, tooth * bright, 0.012, 0, 0, 8),
            (115, body, 0.002, 3, -4, 16),
            (125, body, 0.18, -7, 7, 8),
            (95, body, 0.142, 4, -4, 16),
        ],
        (3, 16, 170, 0.18, 42),
        (870, 1.31, 5500),
        (8, -107, 4, 7, 155),
        [sound._saturation(4.9, 0.64), lmms.width_effect(0.67)],
    )
    sounds["Impact"] = kit("Impact", 56, 574, 44, 176, 6.56, 2.17, 0.65, 0.34, 0.079, 0.021)
    sounds["Knock"] = kit("Knock", 62, 998, 215, 29, 7.3, 1.1, 0.52, 0.75, 0.51, 0.352)
    sounds["Wake"] = noise(
        "Wake", 88, (8.1, 14, 247, 0.01, 87), 1250, 1.45, 2, [lmms.width_effect(0.66), room(0.343, 0.733, 9300)], 680
    )
    sounds["Sizzle"] = noise(
        "Sizzle", 52, (2.5, 22, 142, 0.02, 93), 8750, 1.35, 1, [lmms.width_effect(0.72), room(0.156, 0.703, 9900)]
    )
    sounds["Dust"] = noise("Dust", 68, (0.3, 3.5, 45, 0, 20), 9120, 1.22, 1, [lmms.width_effect(0.54)])
    sounds["Clatter"] = noise(
        "Clatter", 63, (0.3, 6, 77, 0.01, 38), 5560, 2.8, 2, [lmms.width_effect(0.62), room(0.094, 0.71)]
    )

    # Keep high notes focused. The upper pair on Halo supplies the shimmer.
    def voice(slope, stop):
        return h ** (-slope) * np.clip((stop - h) / (stop * 0.38), 0, 1)

    center = voice(0.723, 22) * np.array([1.44, 0.86, 0.99, 1.08, 1.11, 0.96, 1.09] + [1] * 51)
    silk = voice(0.769, 25)
    sounds["Vesper"] = osc(
        "Vesper",
        117,
        [
            (183, center, 0.003, 0, 0, 8),
            (116, voice(0.64, 19), 0.008, -6, 6, 8),
            (119, voice(0.68, 20), 0.012, 10, -11, 8),
            (120, voice(0.71, 22), 0.031, 4, -4, 4),
        ],
        (7, 66, 214, 0.61, 59),
        (7700, 0.84, 4280),
        (2, -68, 54, 9, 168),
        [sat(2.51, 0.097, 0.343), lmms.width_effect(0.716), room(0.149, 0.754, 9400)],
    )
    sounds["Halo"] = osc(
        "Halo",
        108,
        [
            (166, silk, 0.001, 19, -16, 8),
            (139, voice(0.73, 23), 0.041, 7, -8, 16),
            (153, voice(0.62, 37), 0.021, -23, 25, 8),
            (126, voice(0.69, 18), 0.125, -6, 9, 16),
        ],
        (19, 52, 181, 0.72, 130),
        (5930, 0.75, 5660),
        (0, -26, 63, 61, 90),
        [sat(1.52, 0.22, 0.524), room(0.232, 0.806, 9300)],
    )
    sounds["Copper"] = kit("Copper", 57, 593, 183, 128, 4.62, 1.47, 0.455, 0.15, 0.55, 0.049)
    sounds["Crack"] = noise(
        "Crack",
        80,
        (0.51, 9, 114, 0.01, 53),
        2830,
        1.35,
        2,
        [lmms.width_effect(0.56), sat(1.92, 0.182, 0.54, 0.78), room(0.195, 0.69, 9300)],
        3100,
    )

    def mouth(f1, f2, roll):
        z = h * 92
        return (
            0.53 * body
            + 0.305 / (h**0.61)
            + 0.734 * np.exp(-0.5 * ((z - f1) / 109) ** 2)
            + 0.55 * np.exp(-0.5 * ((z - f2) / 200) ** 2)
            + 0.18 * np.exp(-0.5 * ((z - 2850) / 370) ** 2)
        ) * np.minimum(1, roll / h)

    # A coarse detuned edge around an anchored pair. Pan lives above the sub.
    sounds["Tungsten"] = osc(
        "Tungsten",
        107,
        [
            (168, mouth(465, 1460, 31), 0.012, -4, 4, 8),
            (172, mouth(475, 1510, 31), 0.002, 13, -11, 8),
            (145, mouth(865, 2110, 34), 0.035, -19, 18, 8),
            (110, body, 0.002, 7, -9, 8),
        ],
        (10, 63, 201, 0.76, 45),
        (2210, 1.12, 3240),
        (-68, 152, 85, 25, 193),
        [sat(2.7, 0.08, 0.34), lmms.width_effect(0.55)],
    )
    z = h**-0.74
    sounds["Bend"] = osc(
        "Bend",
        106,
        [
            (186, mouth(550, 1850, 35), 0.02, 0, 0, 8),
            (106, z, 0.06, 6, -6, 16),
            (183, mouth(940, 2600, 34), 0.013, -13, 12, 8),
            (107, z, 0.015, 3, -4, 8),
        ],
        (3, 48, 174, 0.32, 52),
        (1640, 2.94, 3170),
        (-53, 144, 54, 19, 149),
        [sat(2.46, 0.039, 0.39), lmms.width_effect(0.683), room(0.079, 0.651)],
    )

    # Felt attack, octave overtones and a short-lived bell partial.
    tine = np.array([1, 0.58, 0.32, 0.16, 0.11, 0.045, 0.07, 0.066, 0.011, 0.012, 0.009, 0.005])
    bell = np.array([0.36, 1, 0.07, 0.5, 0.39, 0.1, 0.23, 0.02, 0.014, 0.04, 0.03, 0.02, 0.04, 0.011])
    sounds["Prism"] = osc(
        "Prism",
        95,
        [
            (164, tine, 0.03, -2, 1, 8),
            (72, tine, 0.073, 6, -4, 8),
            (137, bell, 0.308, 3, -2, 8),
            (52, bell, 0.076, 10, -12, 16),
        ],
        (1.46, 16, 366, 0.048, 310),
        (2430, 0.69, 5350),
        (-82, 143, 1, 3, 98),
        [sat(1.39, 0.2, 0.53), room(0.46, 0.878, 9200)],
    )
    sounds["Embers"] = osc(
        "Embers",
        80,
        [
            (138, tine, 0.072, 0, 0, 8),
            (77, [1, 0.2, 0.12], 0.19, 9, -7, 8),
            (99, bell, 0.161, -4, 3, 8),
            (60, voice(0.88, 16), 0.023, 12, -10, 8),
        ],
        (6, 17, 569, 0.17, 412),
        (1640, 0.67, 3150),
        (-60, 130, 4, 8, 175),
        [room(0.34, 0.843, 6800)],
    )
    # The upper partials move independently of the chord root.
    cloud = h**-0.51 * np.minimum(1, h / 3.5)
    sounds["Aurora"] = osc(
        "Aurora",
        86,
        [
            (175, cloud, 0.044, 3, -4, 8),
            (122, voice(0.87, 28), 0.061, -12, 14, 8),
            (174, cloud, 0.007, 17, -16, 8),
            (105, cloud, 0.15, -6, 7, 16),
        ],
        (137, 125, 350, 0.78, 422),
        (2670, 0.79, 1980),
        (-56, 138, 196, 82, 700),
        [room(0.405, 0.867, 8650)],
    )
    sounds["Flare"] = osc(
        "Flare",
        99,
        [
            (183, cloud, 0.02, 4, -6, 8),
            (124, voice(0.77, 44), 0.06, -8, 8, 8),
            (167, cloud, 0.11, 20, -14, 8),
            (138, cloud, 0.3, -22, 18, 8),
        ],
        (16, 55, 185, 0.42, 89),
        (4400, 0.81, 4630),
        (-10, 42, 80, 15, 157),
        [sat(1.53, 0.185, 0.57), room(0.205, 0.785, 9400)],
    )

    # A wide chord with a thin low end. The bass carries the root.
    edge = h**-0.63 * np.minimum(h / 2.8, 1) ** 2 * np.minimum(21 / h, 1) ** 1.34
    sounds["Strata"] = osc(
        "Strata",
        101,
        [
            (152, edge, 0.004, 7, -9, 8),
            (165, cloud, 0.081, -13, 16, 8),
            (173, edge, 0.017, -5, 3, 8),
            (158, cloud, 0.12, 21, -22, 8),
        ],
        (29, 59, 270, 0.85, 91),
        (7950, 0.86, 3450),
        (-25, 75, 107, 31, 243),
        [sat(1.82, 0.136, 0.446), room(0.18, 0.742, 9900)],
    )
    sounds["Ribbon"] = noise("Ribbon", 83, (11, 41, 120, 0.41, 91), 6750, 0.89, 1, [room(0.289, 0.789, 9570)])

    # Cluster the partials around two bands. Detune all four oscillators.
    foil = (np.exp(-0.5 * ((h - 35) / 6) ** 2) + 0.74 * np.exp(-0.5 * ((h - 47) / 5) ** 2)) * (
        0.69 + 0.43 * np.cos(h * 5.74)
    )
    sounds["Foil"] = osc(
        "Foil",
        101,
        [
            (149, foil, 0.057, -31, 32, 8),
            (171, foil, 0.023, 47, -43, 8),
            (161, foil, 0.217, 9, -13, 8),
            (136, foil, 0.513, -18, 15, 8),
        ],
        (1.7, 7, 147, 0.034, 87),
        (12750, 0.71, 2000),
        (-12, 44, 25, 17, 55),
        [lmms.width_effect(0.718), room(0.113, 0.68, 9300)],
    )

    low = [1, 0.228, 0.085, 0.046, 0.012, 0.01]
    sounds["Undertow"] = osc(
        "Undertow",
        54,
        [(114, low, 0, 0, 0, 8), (62, [1], 0, 0, 0, 8), (114, low, 0, 0, 0, 8), (62, [1], 0, 0, 0, 8)],
        (9, 45, 162, 0.92, 40),
        (450, 0.69, 0),
    )
    sounds["Drive"] = a.kit("Drive", 72, 514, 46.8, 317, 8.08, 3.9, 0.885, 0.31, 0.067, 0.0137)
    return sounds


FADERS = dict(
    Vesper=0.877,
    Halo=0.617,
    Prism=0.451,
    Aurora=0.185,
    Flare=0.315,
    Embers=0.305,
    Beacon=0.288,
    Impact=1.13,
    Knock=0.793,
    Copper=0.884,
    Crack=1.225,
    Wake=1.393,
    Undertow=0.847,
    Tungsten=0.421,
    Bend=0.48,
    Rotor=0.339,
    Vox=0.56,
    Wash=0.415,
    Inhale=0.78,
    Dust=0.361,
    Sizzle=0.234,
    Clatter=0.313,
    Mirage=0.366,
)


def pump(root, sc, first, stop, depth=0.728):
    """Dip the synth bus briefly under strong drum hits. Leave the sub unmodulated."""
    length = (stop - first) * BAR
    tc = root.find("song/trackcontainer")
    mixer = root.find("song/fxmixer")
    group = {
        "Vesper",
        "Strata",
        "Ribbon",
        "Halo",
        "Aurora",
        "Flare",
        "Tungsten",
        "Bend",
        "Prism",
        "Embers",
        "Vox",
        "Beacon",
        "Mirage",
        "Rotor",
    }
    sends = [e for e in mixer if e.get("name") in group]
    if not sends:
        return
    idx = str(len(mixer))
    ret = ET.SubElement(mixer, "fxchannel", num=idx, name="Kick space", muted="0")
    ET.SubElement(ret, "volume", id="1710", value="1", scale_type="linear")
    ET.SubElement(ret, "fxchain", enabled="0", numofeffects="0")
    ET.SubElement(ret, "send", channel="0", amount="1")
    for ch in sends:
        ch.find("send").set("channel", idx)
    points = np.ones(length)
    for name in ["Impact", "Drive", "Copper"]:
        for t, _, _, vel, _, _ in sc.events[name]:
            t -= first * BAR
            if t < 0 or t >= length or vel < 68:
                continue
            shape = [0, 2, 5, 9, 14] if name == "Copper" else [0, 2, 6, 11, 16]
            ii = np.arange(max(0, t - 1), min(length - 1, t + shape[-1]) + 1)
            env = np.interp(ii - t, shape, [0.96, 1, 0.62, 0.16, 0])
            points[ii] = np.minimum(
                points[ii], 1 - depth * env * min(1, vel / 105) ** 1.5 * (0.55 if name == "Copper" else 1)
            )

    segments = []
    for start in range(0, length, 4 * BAR):
        end = min(start + 4 * BAR, length) - 1
        if np.all(points[start : end + 1] == 1):
            continue
        corners = (
            [start] + (np.flatnonzero(abs(np.diff(points[start : end + 1], 2)) > 1.0e-5) + start + 1).tolist() + [end]
        )
        segments.append((start, end, [(i, li._f(points[i])) for i in corners]))
    lmms._automation_track(tc, "Kick space", False, 1710, segments)


class ClubScore(a.Score):
    channels = a.LEVELS | {
        "Foil": (0.462, "Metal", "#deb856"),
        "Strata": (0.309, "Wide chords", "#8272db"),
        "Ribbon": (0.086, "Air", "#7598ec"),
        "Drive": (0.865, "Long kick", "#e7545a"),
    }

    instruments = staticmethod(palette)

    def project(self, first=0, stop=64, gain=0, limit=True, levels=None, only=None):
        root = super().project(first, stop, only=only, limit=False, levels=FADERS | (levels or {}))
        if limit:
            master = root.find(".//fxchannel[@num='0']/fxchain")
            master.attrib.update(enabled="1", numofeffects="1")
            master.append(sat(1.125, 0.465, 0.85, 0.766 * 10 ** (gain / 20)))
        pump(root, self, first, stop)
        return root

    def play(self, bar, phrase, level=100, double=True, octave=0, low=False):
        super().play(bar, phrase, level, double, octave, low)
        if not (8 <= bar < 24 or 40 <= bar < 56):
            return
        for voice in ["Vesper", "Halo"]:
            events = self.events[voice]
            for j in range(len(events) - 1, -1, -1):
                t, dur, key, v, p, bend = events[j]
                if t < bar * BAR:
                    break
                pos = t % BAR
                if dur < 26:
                    v *= 0.937
                    dur -= 5
                elif dur < 42:
                    dur -= 6
                elif dur >= 50:
                    dur -= 2
                    v *= 1.02
                if pos >= 132 and bar % 4 == 0:
                    v *= 0.84
                curve = [(tick, value) for tick, value in bend if tick < dur - 4]
                if dur > 30:
                    curve.extend([(dur - 4, 0), (dur - 1, -0.63)])
                if pos in (72, 73) and bar % 2 == 0:
                    curve = [(0, -1.75), (2, -0.47), (5, 0.1), (8, 0)] + [item for item in curve if item[0] > 10]
                events[j] = (t, dur, key, round(v), p, curve)

    def bass(self, b, i, code, four=False):
        super().bass(b, i, code, four)
        for name in ("Tungsten", "Undertow", "Rotor"):
            rows = self.events[name]
            for j in range(len(rows) - 1, -1, -1):
                t, n, k, v, p, env = rows[j]
                if t < b * BAR:
                    break
                off = min(6 if four else 5, t - b * BAR)
                if name == "Undertow" and k < 25:
                    k += 12
                rows[j] = (t - off, n + off, k, v, p, env)
        k = HARMONY[code][0]
        if not four and i in (0, 2, 4):
            self.add(
                "Bend",
                b,
                10.85,
                3.7,
                k if k >= 35 else k + 12,
                89,
                0,
                [(0, 4.75), (3, 0.41), (8, 0.1), (12, 0), (32, -0.25), (43, -3)],
            )

    def opening(self):
        super().opening()
        self.events["Bend"].clear()
        self.events["Impact"].pop(0)
        self.add("Undertow", 0, 0, 1.57, 38, 68, 0, [(0, 0), (18, -11.9)])
        self.drum("Scatter", 0, 0, 71, 2.1)
        for b in [0, 2]:
            self.drum("Inhale", b, 0, 36, 9.12)
            self.add("Vox", b, 9, 4.46, 66 if b == 0 else 61, 55, -15, [(0, -2), (7, 0), (38, 0.12), (52, -0.84)])
            self.add("Vox", b, 14, 1.61, 64 if b == 0 else 66, 46, 28)
        for i, row in enumerate(self.events["Vesper"]):
            t, n, k, v, p, curve = row
            if t // BAR < 7:
                self.events["Vesper"][i] = (t, n, k, round(v * 0.525), p, curve)
        self.cut(7, 10.6)
        self.add("Vox", 7, 11.92, 1.52, 61, 132, 0, [(0, -2.4), (3, 0)])
        self.add("Vox", 7, 13.55, 0.95, 64, 95, -15, [(0, -0.61), (4, 0.1), (10, -0.27)])
        self.add("Prism", 7, 12, 1.23, 85, 85)
        self.add("Mirage", 7, 14.8, 0.72, 76, 62, 37)

    def kick(self, bar, pos, strength=100):
        if not 40 <= bar < 48:
            super().kick(bar, pos, strength)
            return
        self.drum("Drive", bar, pos, strength, 1.96 if bar == 47 and pos == 8 else 3.78)
        self.drum("Knock", bar, pos, strength * 1.125, 1.19)

    def snare(self, bar, pos, strength=100, tail=True):
        # Tight flams and a single off-centre early reflection.
        self.drum("Copper", bar, pos, strength, 1.62)
        self.drum("Crack", bar, pos, strength, 0.93, -6)
        if tail:
            self.drum("Crack", bar, pos + 0.10, strength * 0.67, 0.78, -28)
            self.drum("Wake", bar, pos + 0.16, strength * 0.92, 2.14, 4)
            self.drum("Clatter", bar, pos + 0.23, strength * 1.34, 1.4, 29)
            self.drum("Crack", bar, pos + 0.313, strength * 0.41, 0.92, 25)

    def drop(self, b, i, second=False, four=False, big=False):
        super().drop(b, i, second, four, big)
        code = (a.SECOND if second else a.TURN)[i]
        _, notes = HARMONY[code]
        pattern = [(0, 5.28), (6, 5.47), (12, 3.64)] if i % 2 == 0 else [(0, 6.67), (8, 5.73)]
        if i == 7:
            pattern = [(0, 2.6), (3, 2.31), (6, 4.48)]
        if four:
            pattern = [(0, 11 if i == 7 else 15.74)]
        if second and not four and i in (1, 3):
            pattern = [(0, 4.67)]
        for at, n in pattern:
            for j, key in enumerate([notes[0] + 12, notes[2], notes[3], notes[4]]):
                self.add(
                    "Strata",
                    b,
                    at + 0.02 * j,
                    n,
                    key,
                    (96 if big else 77) * [0.76, 1, 0.94, 0.87][j],
                    [-39, 27, -21, 36][j],
                )
        for t, n, k, v, p, bend in self.events["Vesper"][::-1]:
            if t < b * BAR:
                break
            if n >= 33:
                self.add("Ribbon", b, (t % BAR) / 12, n / 12, k, v * 0.95, 0)
        if i == 2:
            self.drum("Inhale", b, 3, 63, 12.82)
        if i == 3 and not second:
            self.cut(b, 12.35)
            for j, (at, n) in enumerate([(12.66, 57), (13.61, 52), (14.57, 45)]):
                self.add("Bend", b, at, 0.83, n, 123 - j * 12, 0, [(0, 0), (6, -0.3), (9, -4)])
                self.drum("Clatter", b, at, 117 - j * 8, 0.53, 42 * (j - 1))
            self.drum("Scatter", b, 14.54, 117, 1.41)

    def bridge(self):
        super().bridge()
        for b in (24, 26, 28, 30):
            self.drum("Inhale", b, 2.74, 35, 12.98, -22)
        for b, keys in [(25, [69, 66, 64]), (27, [68, 64, 59]), (29, [69, 66, 61]), (31, [68, 64, 61])]:
            for j, key in enumerate(keys):
                self.add(
                    "Vox",
                    b,
                    8 + j * 3,
                    2.37 if not j else 1.57,
                    key,
                    79 - j * 11,
                    (-1) ** j * 14,
                    [(0, -1.4), (3, 0), (15, -0.23)],
                )

    def beat(self, b, i, four=False, big=False):
        super().beat(b, i, four, big)
        for j, at in enumerate([2, 6, 9.11, 10, 13.16, 14, 15.10]):
            if i == 7 and at > 11:
                break
            self.add(
                "Foil",
                b,
                at,
                [1.7, 1.47, 0.56, 1.99, 0.71, 1.3, 0.71][j],
                [56, 59, 62, 58, 59, 56, 61][j],
                [89, 98, 44, 86, 31, 97, 61][j],
                -16 if j % 2 else 12,
            )
            if j in (0, 3, 5):
                self.add("Foil", b, at + 0.12, 1.13, 63, 74, 19)
        if i == 5:
            self.drum("Clatter", b, 14.45, 98, 0.47, -22)
            self.drum("Clatter", b, 14.95, 112, 0.53, 26)

    def soaring(self, b, i):
        super().soaring(b, i)
        for voice in ("Vesper", "Halo"):
            for j in range(len(self.events[voice]) - 1, -1, -1):
                t, n, k, v, p, bend = self.events[voice][j]
                if t < b * BAR:
                    break
                if n < 50:
                    continue
                # A few larger scoops at the phrase ends. Ease off on the way down.
                scale = 0.91 if i in (2, 6) else 0.427
                curve = [(tick, val * (scale if tick <= 8 else 0.58)) for tick, val in bend]
                self.events[voice][j] = (t, n, k, v, p, curve)

    def climb(self):
        # Open with the glass melody on its own. Bring the octave back in stages.
        for voice in ("Vesper", "Halo", "Copper", "Crack", "Wake", "Tungsten", "Vox"):
            keep = []
            for t, n, k, v, p, bend in self.events[voice]:
                b = t // BAR
                if 32 <= b < 40:
                    if voice == "Vesper":
                        if b < 34:
                            continue
                        v *= [0.42, 0.694, 0.64, 0.84, 0.88, 0.89][b - 34]
                    if voice == "Halo" and b == 38 and n < 150:
                        continue
                    if voice == "Tungsten" and b < 34:
                        continue
                    if voice in ("Copper", "Crack", "Wake"):
                        v *= 0.825
                    if b == 39 and voice == "Vox":
                        v *= 1.28
                if 56 <= b < 60 and voice == "Vesper":
                    v *= 0.675
                keep.append((t, n, k, round(v), p, bend))
            self.events[voice] = keep
        for b, key in [(32, 66), (33, 68), (34, 69), (35, 71)]:
            self.add("Vox", b, 6.05, 1.5, key, 113, -9, [(0, -2.15), (4, 0)])
            self.add("Vox", b, 8, 4.26, key - 5, 95, 10, [(0, 0.6), (4, 0), (41, -0.13), (50, -2)])
        self.drum("Inhale", 34, 0, 68, 15.84, 13)
        self.drum("Inhale", 39, 0, 97, 6.52, -13)

    def last_hook(self):
        # A two-bar half-time feint. Double the pace, leave a breath, climb out.
        for voice in (
            "Knock",
            "Impact",
            "Copper",
            "Crack",
            "Wake",
            "Clatter",
            "Dust",
            "Sizzle",
            "Foil",
            "Scatter",
            "Bend",
            "Undertow",
            "Rotor",
            "Tungsten",
            "Flare",
        ):
            self.events[voice] = [e for e in self.events[voice] if not 48 * BAR <= e[0] < 50 * BAR]
        for i, key in enumerate((38, 40)):
            b = 48 + i
            self.kick(b, 0, 112)
            self.kick(b, 6, 91)
            self.snare(b, 8, 113)
            self.drum("Wake", b, 8.32, 94, 3.24)
            for j in range(4):
                self.drum("Sizzle", b, 2 + 4 * j, 72 + j * 8, 1.6, 14 * (-1) ** j)
            for pos, dur in [(1.46, 4.2), (7.5, 7.3)]:
                self.add("Undertow", b, pos, dur, key - 12, 111)
                self.add("Tungsten", b, pos, dur, key, 128, 0, [(0, 2.1), (6, 0.1), (9, 0)])
            self.add("Bend", b, 8.67, 6.14, key, 119, 0, [(0, 7), (9, 0), (51, 0), (71, -4)])
        for j in range(6):
            at = 12 + j * 2 / 3
            self.drum("Clatter", 49, at, 64 + 11 * j, 0.59, -36 + j * 14)
            if j % 2 == 0:
                self.snare(49, at, 60 + 9 * j, False)
        self.drum("Wash", 50, 0, 84, 12)
        # Keep the upper harmony and all echoes tied to the new lead figure.
        for voice in ("Vesper", "Halo", "Mirage", "Ribbon"):
            self.events[voice] = [e for e in self.events[voice] if not 52 * BAR <= e[0] < 56 * BAR]
        finish = [
            [(0, 2.36, 76), (3, 2.42, 78), (6, 4.73, 81), (11, 1.38, 83), (13, 2.58, 85)],
            [(0, 7.47, 86), (8, 1.57, 85), (10, 1.68, 81), (12, 3.53, 78)],
            [(0, 5.13, 85), (6, 4.56, 81), (11, 1.53, 80), (13, 2.37, 78)],
            [(0, 3.32, 80), (4, 1.5, 78), (6, 4.65, 76), (12, 1.5, 73), (14, 1.58, 76)],
        ]
        for i, phrase in enumerate(finish):
            self.play(52 + i, phrase, 98, True, low=True)
            for pos, n, k in phrase:
                if n >= 3:
                    self.add("Ribbon", 52 + i, pos, n, k, 95)
        self.events["Mirage"] = [e for e in self.events["Mirage"] if not 55 * BAR + 134 <= e[0] < 56 * BAR]

    def tidy(self):
        # MIDI pitch wheels apply to a whole channel. Give each slide a clear lane.
        super().tidy()
        for notes in self.events.values():
            if not any(e[-1] for e in notes):
                continue
            cleaned = []
            for row in notes:
                if cleaned:
                    prev = cleaned[-1]
                    span = row[0] - prev[0]
                    if span < 3:
                        cleaned.pop()
                    elif span < prev[1]:
                        prev[1] = span
                cleaned.append(row)
            notes[:] = cleaned
        return self

    def compose(self):
        super().compose()
        # Keep space around the melody outside the drops.
        for voice, mult in {
            "Tungsten": 0.76,
            "Undertow": 0.83,
            "Vesper": 0.77,
            "Halo": 0.81,
            "Prism": 0.839,
            "Crack": 0.87,
            "Copper": 0.874,
            "Wake": 0.83,
        }.items():
            for i, (t, n, k, v, p, bend) in enumerate(self.events[voice]):
                b = t // BAR
                if 8 <= b < 24 or 40 <= b < 56:
                    continue
                if voice == "Undertow" and k < 25:
                    k += 12
                if 36 <= b < 39 and voice == "Vesper":
                    v *= 1.1
                self.events[voice][i] = (t, n, k, round(v * mult), p, bend)
        for b in [15, 23, 39, 47, 55]:
            # Little chopped lift just before the change.
            for j, pos in enumerate([6.12, 7.68, 9.11, 9.86, 10.64]):
                if b == 39 and pos > 7:
                    break
                self.add("Ribbon", b, pos, 0.44, 60, 86 + 11 * j, (-1) ** j * 32)
        self.climb()
        self.last_hook()
        # Where Drive sustains into the offbeat, thin the moving bass under it.
        for voice, scale in {
            "Undertow": 0.364,
            "Tungsten": 0.765,
            "Bend": 0.722,
            "Vesper": 1.11,
            "Strata": 1.31,
            "Crack": 1.154,
            "Sizzle": 1.263,
            "Foil": 1.12,
        }.items():
            for i, (t, n, k, v, p, bend) in enumerate(self.events[voice]):
                if 40 * BAR <= t < 48 * BAR:
                    self.events[voice][i] = (t, n, k, round(v * scale), p, bend)
        return self


GUIDE = (
    a.GUIDE.replace("# Afterimage", "# Afterimage · Club mix", 1).replace(
        "The first hook returns with a harmony above the breakbeat",
        "The hook returns in half-time, then climbs over the breakbeat",
    )
    + """
## Club mix

Strata carries the wide chords, Foil adds metallic accents to the hats
and Ribbon gives breath to sustained notes. All three have their own
piano rolls. Vesper can carry the tune on its own.

The first drop uses the short Impact kick. At bar 41, Drive takes
over with a longer pitched tail. To change the pulse of that section,
edit Drive and Knock together. Undertow is quieter here by design.

The last lane, Kick space, moves one mixer fader on the synth group.
Each four-bar clip follows the kick and snare as written. If you move
a drum hit, move its dip too or mute that lane and set the group to
100%. The master has one fixed Waveshaper and no EQ. The standalone
patches include their own envelopes and insert effects. Start with a
low monitor level when trying new combinations in a blank project.
"""
)


def write(dest):
    return a.write(dest, score_type=ClubScore, guide=GUIDE, gain=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("-o", "--out", type=Path, default=Path("out/afterimage-club"))
    print(write(cli.parse_args().out))
