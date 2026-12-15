"""Recover short, reusable hits from a recording. A slice may contain bleed."""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import subprocess
import tempfile

import mido
import numpy as np
import soundfile as sf
from scipy import signal

from . import config
from .util import publish_folder, write_json, write_text

SR = 48000
HOP = 120
NAMES = ("kick", "snare", "hat", "percussion")
KEYS = (36, 38, 42, 39)


def decode(src, start, seconds):
    if not src.is_file():
        raise ValueError("Select a local recording.")
    raw = subprocess.check_output([
        config.ffmpeg(), "-v", "error", "-nostdin", "-ss", str(start), "-i",
        str(src.resolve()), "-map", "0:a:0", "-t", str(seconds), "-ac", "2",
        "-ar", str(SR), "-f", "f32le", "-",
    ])
    audio = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)
    if len(audio) < SR // 10 or not np.isfinite(audio).all() or np.max(abs(audio)) < 1e-6:
        raise ValueError("The excerpt is silent, damaged or too short.")
    return audio


def attacks(audio):
    # Use stereo power, including antiphase transients. Compare the energy in
    # each band to its own preceding 20 ms so quiet hats can follow a loud kick.
    n = len(audio) // HOP
    bands = []
    for low, high in ((35, 160), (160, 800), (800, 4200), (4200, 17500)):
        filt = signal.butter(2, (low, high), "bandpass", fs=SR, output="sos")
        samples = signal.sosfilt(filt, audio[:n * HOP], axis=0)
        bands.append(np.sqrt(np.mean(samples.reshape(n, -1)**2, axis=1)))
    energy = np.stack(bands, axis=1)
    baseline = signal.lfilter(np.ones(8) / 8, [1.0], np.pad(energy, ((2, 0), (0, 0))), axis=0)[:-2]
    floor = np.maximum(energy.max(axis=0) * .032, max(1e-12, energy.max() * .002))
    change = np.log1p(np.maximum(0, energy - baseline) / (baseline + floor))
    attack = np.max(change, axis=1) + change.mean(axis=1) * .4
    peaks, _ = signal.find_peaks(np.r_[0, attack, 0], height=1.12, prominence=.8, distance=23)
    anchors = []
    for frame in peaks - 1:
        a = max(0, frame - 6) * HOP
        b = min(len(audio), (frame + 2) * HOP)
        amp = np.max(np.abs(audio[a:b]), axis=1)
        threshold = max(amp.max() * .09, np.median(amp[:HOP]) * 2.5)
        crossing = np.flatnonzero(amp > threshold)
        point = a + int(crossing[0]) if crossing.size else frame * HOP
        point = 0 if frame <= 1 else max(0, int(point) - 60)
        if len(audio) - point >= SR * .035:
            anchors.append((point, float(attack[frame])))
    return anchors


def candidates(audio):
    marks = attacks(audio)
    result = []
    for index, (a, strength) in enumerate(marks):
        b = min(a + SR * 3 // 5, marks[index+1][0] if index+1 < len(marks) else len(audio))
        clip = audio[a:b].copy()
        peak = float(np.max(abs(clip)))
        if peak < 1e-6 or len(clip) < 1000:
            continue
        # Trim quiet tails but leave breathing room around the decay.
        live = np.flatnonzero(abs(clip).max(axis=1) > peak * .015)
        clip = clip[:int(live[-1]) + 480]
        if len(clip) < 600:
            continue
        power = np.sum(abs(np.fft.rfft(clip[:5760], n=8192, axis=0))**2, axis=1)
        edges = np.searchsorted(np.fft.rfftfreq(8192, 1 / SR), [0, 150, 420, 1800, 5400, 12500, 24000])
        color = np.array([power[i:j].sum() for i, j in zip(edges, edges[1:])])
        color /= max(float(color.sum()), 1e-15)
        low, body = color[:2]
        air = color[4:].sum()
        if air > .54 and color[2] < .08:
            kind, clarity = 2, air
            # High-frequency hits often sit on the decay of the previous kick.
            # Keep a provenance flag. Don't filter the drum or percussion pads.
            if low + body > .04:
                clip = signal.sosfilt(signal.butter(2, 1600, fs=SR, btype="highpass",
                                                    output="sos"), clip, axis=0)
                peak = max(1e-8, float(np.max(abs(clip))))
        elif low > .55:
            kind, clarity = 0, low
        elif body > .12 or color[3] > .36:
            kind, clarity = 1, body + color[3]
        else:
            kind, clarity = 3, color[2]
        clip[:36] *= np.linspace(0, 1, 36)[:, None]
        tail = min(len(clip)//4, 720)
        clip[-tail:] *= np.linspace(1, 0, tail)[:, None]
        quality = strength * min(1, len(clip) / 9600)**.4 * (.15 + clarity)**2
        result.append((kind, quality, np.sqrt(color), a, clip * (.82 / peak)))
    return result


def select(audio, count):
    pool = sorted(candidates(audio), key=lambda hit: -hit[1])
    picked = []
    # Preserve one of each observed family first. Do not pad the bank with
    # identical kicks just because the input loop is long.
    for kind in (*range(len(NAMES)), None):
        for hit in pool:
            if len(picked) == count:
                break
            if kind is not None and hit[0] != kind:
                continue
            if any(other[0] == hit[0] and other[2] @ hit[2] > .964 for other in picked):
                continue
            picked.append(hit)
            if kind is not None:
                break
    if not picked:
        raise ValueError("No clear hits. Try a drum stem or a less crowded excerpt.")
    return picked


def sequence(bank, bpm):
    # New two-bar performance. Silence is preserved for missing families.
    steps = (
        (0, 6, 10, 16, 19, 22, 27, 30),
        (4, 12, 20, 28),
        (0, 2, 4, 6, 8, 10, 11, 12, 14, 16, 18, 20, 22, 23, 24, 26, 28, 30, 31),
        (3, 9, 15, 18, 25, 29),
    )
    midi = mido.MidiFile(ticks_per_beat=480)
    tr = midi.add_track("New pattern")
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
    events, messages = [], []
    used = set()
    for pad, info in enumerate(bank):
        kind = NAMES.index(info["family"])
        pattern = steps[kind] if kind not in used else (7, 26 + (pad % 5))
        used.add(kind)
        for step in pattern:
            tick = step * 120 + (12 if step % 2 else 0)
            vel = (110, 103, 69 if step % 4 else 52, 82)[kind]
            events.append(dict(pad=pad, step=step, tick=tick, velocity=vel))
            messages.extend([(tick, info["key"], vel), (tick+100, info["key"], 0)])
    last = 0
    for tick, key, vel in sorted(messages):
        tr.append(mido.Message("note_on" if vel else "note_off", channel=9,
                               note=key, velocity=vel, time=tick-last))
        last = tick
    tr.append(mido.MetaMessage("end_of_track", time=3840-last))
    return midi, sorted(events, key=lambda event: event["tick"])


def write(src: Path, out: Path, bpm=112, start=0., seconds=30., pads=8):
    if out.exists() or out.is_symlink():
        raise ValueError("Choose a new output folder.")
    if not (math.isfinite(start) and start >= 0 and .1 <= seconds <= 120
            and 50 <= bpm <= 220 and 1 <= pads <= 12):
        raise ValueError("Use a nonnegative start, 0.1–120 s, 50–220 BPM and 1–12 pads.")
    audio = decode(src, start, seconds)
    selected = select(audio, pads)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp) / "kit"
        root.mkdir()
        bank, regions, payload = [], [], []
        used = set()
        for i, (kind, _, color, a, wave) in enumerate(selected):
            key = KEYS[kind] if kind not in used else 48+i
            used.add(kind)
            name = f"{i+1:02}-{NAMES[kind]}.wav"
            sf.write(root / name, wave, SR, subtype="PCM_24")
            regions.append(f"<region> key={key} sample={name} loop_mode=one_shot")
            bank.append(dict(family=NAMES[kind], file=name, key=key, start_sample=a,
                             end_sample=a+len(wave), source_seconds=start+a/SR,
                             highpass_hz=1600 if kind == 2 and sum(color[:2]**2) > .04 else None))
            payload.append(base64.b64encode((root / name).read_bytes()).decode("ascii"))
        midi, notes = sequence(bank, bpm)
        midi.save(root / "Pattern.mid")
        mix = np.zeros((round(SR * 480 / bpm), 2))
        for e in notes:
            i = round(e["tick"] * SR / (8 * bpm))
            wave = selected[e["pad"]][4]
            np.add.at(mix, (np.arange(len(wave)) + i) % len(mix), wave * (e["velocity"]/127))
        mix *= .8 / max(1e-8, float(abs(mix).max()))
        sf.write(root / "Groove.wav", mix, SR, subtype="PCM_24")
        write_text(root / "Kit.sfz", "\n".join(regions) + "\n")
        info = dict(schema="rea-audio/kit/1", rate=SR, start=start, bpm=bpm, pads=bank,
                    notes=notes, note="Guessed families. Slices can contain bleed. The pattern is new.")
        write_json(root / "kit.json", info)
        player = Path(__file__).with_name("pads.html").read_text(encoding="utf-8")
        write_text(root / "Pads.html", player.replace("__BANK__", json.dumps(dict(info, wav=payload))))
        publish_folder(root, out)
    return dict(folder=str(out), pads=len(bank), player="Pads.html", pattern="Pattern.mid",
                instrument="Kit.sfz", preview="Groove.wav", evidence="kit.json")
