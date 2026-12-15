"""Native LMMS instrument, performance and portable preset export."""

from __future__ import annotations

import copy
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mido
import numpy as np

from .. import rebuild, audition
from ..dsynth import native as synth, voices
from ..util import log, read_json, write_json, write_text
from . import lmms, playable, lmms_instruments as li

RATE = synth.RATE
COLORS = {"Lead": "#21b4a5", "Bass": "#967cee", "Kick": "#e3754e", "Rim": "#eba43c", "Cymbals": "#6695d9"}


def _arrangement(track, out, proof):
    # An existing numeric transcription lets both editions share the same notes.
    # Neither the project nor its instruments depend on the sample-based edition.
    export = read_json(out / "playable/export.json") or {}
    notes = out / "playable/song.json"
    if (
        proof["mix_sha256"] == export.get("performance")
        and notes.is_file()
        and rebuild._sha(notes) == export.get("files", {}).get("song.json")
    ):
        return read_json(notes)
    parts = out / "rebuild/parts"
    drums = rebuild._load(parts / "drums.wav") if "drums" in proof["parts"] else None
    times, ticks, bpm = voices.timing(track, drums)
    stops = {0: ""}
    for s in track.get("sections", []):
        tick = int(ticks[np.argmin(abs(times - s["start"]))])
        stops[tick] = (s.get("label") or "").title()
    clips = {}
    for a, b in zip(sorted(stops), sorted(stops)[1:] + [int(ticks[-1])]):
        for pos in range(a, b, 768):
            clips[pos] = stops[a]
    doc = dict(
        bpm=bpm, start=float(times[0]), clips=list(clips), labels={str(k): v for k, v in clips.items()}, parts={}
    )
    for role, name in playable.NAMES.items():
        if role not in proof["parts"]:
            continue
        y = drums if role == "drums" else rebuild._load(parts / (role + ".wav"))
        with np.load(out / "rebuild/score" / (role + ".npz"), allow_pickle=False) as z:
            stem = "mid" if "mid_pitch" in z else "side"
            bank = {"mid_" + k: z[stem + "_" + k] for k in ("pitch", "level")}
        events = voices.events(y, bank, times, ticks, role)
        if not events:
            continue
        delay = round(0.017 * bpm * 48 / 60) if role == "bass" and times[0] > 0.01 else 0
        doc["parts"][role] = dict(name=name, notes=[[e.tick + delay, e.length, e.key, 64] for e in events])
    return doc


def _patterns(tr, rows, doc):
    name = tr.get("name")
    index = int(tr.find("instrumenttrack").get("fxch"))
    pats = {}
    for t, length, key, volume, bends in rows:
        start = max(x for x in doc["clips"] if x <= t)
        if start not in pats:
            label = doc["labels"].get(str(start), "")
            pats[start] = ET.SubElement(
                tr,
                "pattern",
                pos=str(start),
                name=f"{name} {len(pats) + 1}  {label}".rstrip(),
                type="1",
                muted="0",
                steps="16",
                color=COLORS.get(name, "#30b4ab"),
            )
        note = ET.SubElement(
            pats[start], "note", key=str(key - 12), vol=str(volume), pan="0", pos=str(t - start), len=str(length)
        )
        if bends and any(abs(v) > 0.01 for _, v in bends):
            env = ET.SubElement(
                ET.SubElement(note, "automationpattern"),
                "detuning",
                len="192",
                mute="0",
                pos="0",
                prog="1",
                tens="1",
                name="Note detuning",
            )
            for pos, val in bends:
                ET.SubElement(env, "time", pos=str(pos), value=li._f(val, 2))
            ET.SubElement(env, "object", id=str(1000000 + index * 1000000 + t))


def _score(doc, out):
    root, song, tc, bus = playable._session(doc["bpm"], None)
    guide = []
    bank = synth.bands()

    def add(tr, rows, power):
        if not rows:
            return
        idx = len(bus)
        tr.find("instrumenttrack").set("fxch", str(idx))
        bus.append(dict(num=idx, name=tr.get("name")))
        tc.append(tr)
        _patterns(tr, rows, doc)
        guide.append(power)

    for role, part in doc["parts"].items():
        log("-> designing " + part["name"])
        x = rebuild._load(out / "rebuild/parts" / (role + ".wav"))
        spec = synth.spectra(x, doc)
        power = (spec**2) @ bank
        if role == "drums":
            levels, rows = synth.thump(spec, part)
            low = power.copy()
            low[:, 6:] = 0
            add(synth.oscillator("Kick", levels, True), rows, low)
            tr, rows = synth.snap(spec, part)
            power[:, :11] = 0
            power[:, 22:] = 0
            add(tr, rows, power)
        else:
            levels, rows = synth.melody(spec, part, role == "bass")
            add(synth.oscillator(part["name"], levels, role == "bass"), rows, power)
        del spec, x
    if not guide:
        raise ValueError("No tonal notes or pitched drum attacks found.")
    lmms._fx_mixer(song, bus)
    return root, guide


def _calibrate(root, guide, ref, doc, temp):
    names = [t.get("name") for t in root.findall(".//track")]
    probe = temp / "voices.mmp"
    playable._save(probe, root)
    log("-> measuring the native oscillators in LMMS")
    files = li.render_tracks(probe, temp / "voices", names)
    if not files:
        raise ValueError("LMMS could not render the native instruments.")
    bank = synth.bands()
    target = (synth.spectra(ref, doc) ** 2) @ bank
    dry = []
    # LMMS stops each solo at its own last bar.
    aligned = np.zeros_like(ref)
    offset = round(doc["start"] * RATE)
    for name in names:
        wave = rebuild._load(files[name])
        n = min(len(wave), len(ref) - offset)
        aligned.fill(0)
        aligned[offset : offset + n] = wave[:n]
        dry.append((synth.spectra(aligned, doc) ** 2) @ bank)
    return synth.mix_curves(target, dry, guide, names, "drums" in doc["parts"])


def _noise():
    tr, it = synth.track("Cymbals", 100)
    osc = li.triple_osc(dict(wave=2, voices=1), None)
    osc[0].set("wavetype0", "6")
    it.append(osc)
    it.append(li.patch_envelopes(dict(attack_ms=0.2, decay_ms=300, sustain=0.94, release_ms=18)))
    return tr


def _automation(tc, name, ids, pts, end):
    lmms._automation_track(tc, name, False, ids, [(0, end, pts)])


def _noise_send(bus):
    """A single editable noise track fans out to native Dual Filter returns."""
    sender = len(bus)
    bus.append(dict(num=sender, name="Cymbals", effects=[lmms.width_effect(0.4)]))
    for hz, q, _ in synth.BANDS:
        c = ET.Element(
            "DualFilterControls",
            enabled1="1",
            enabled2="0",
            filter1="2",
            filter2="0",
            mix="-1",
            gain1="100",
            gain2="0",
            cut1=str(hz),
            cut2="2000",
            res1=str(q),
            res2=".71",
        )
        bus.append(dict(num=len(bus), name="Noise " + str(hz), effects=[lmms._effect("dualfilter", c)]))
    return sender


def _mix(root, doc, values, level=0.55):
    song = root.find("song")
    song.remove(song.find("fxmixer"))
    tc = song.find("trackcontainer")
    tracks = tc.findall("track")
    bus = [dict(num=0, name="Master", effects=[lmms.limiter_effect(0, limit_db=-0.8, release_s=0.038)])]
    gains = []
    for i, tr in enumerate(tracks):
        it = tr.find("instrumenttrack")
        scale = np.clip(np.percentile(values[i], 99.9) * 0.68, 0.04, 1.5)
        it.set("vol", li._f(min(200, float(it.get("vol")) * scale)))
        bus.append(dict(num=i + 1, name=tr.get("name")))
        gains.append((i + 1, (values[i] * level / scale).clip(0, 2)))
    sender = None
    if "drums" in doc["parts"]:
        sender = _noise_send(bus)
        tr = _noise()
        tr.find("instrumenttrack").set("fxch", str(sender))
        tc.append(tr)
        events = [(a, length, 42, 100, []) for a, length, _, _ in doc["parts"]["drums"]["notes"]]
        _patterns(tr, events, doc)
        for j, vol in enumerate(values[len(tracks) :]):
            gains.append((sender + 1 + j, (vol * level).clip(0, 2)))
    lmms._fx_mixer(song, bus)
    if sender:
        source = song.find(f'.//fxchannel[@num="{sender}"]')
        source.remove(source.find("send"))
        for i in range(len(synth.BANDS)):
            ET.SubElement(source, "send", channel=str(i + sender + 1), amount="1")
    for i, volume in gains:
        fx = song.find(f'.//fxchannel[@num="{i}"]')
        del fx.attrib["volume"]
        mid = 6100 + i
        ET.SubElement(fx, "volume", value="1", id=str(mid), scale_type="linear")
        pts = [(int(j * synth.STEP), li._f(volume[j], 4)) for j in _corners(volume, 0.002)]
        _automation(tc, fx.get("name") + " level", mid, pts, len(volume) * synth.STEP)
    return root


def _corners(y, threshold):
    keep = [0]
    last = 0
    for i in range(2, len(y)):
        if (
            abs(y[i - 1] - y[last] - (y[i] - y[last]) * (i - 1 - last) / (i - last)) > threshold
            or i - last >= 8
            and y[i] != y[last]
        ):
            keep.append(i - 1)
            last = i - 1
    keep.append(len(y) - 1)
    return keep


def _bell(freq, bw, ctrl):
    # LMMS ships SWH Single Band Parametric on Windows. Link the two mono
    # processors explicitly so stereo automation stays sample-aligned.
    controls = ET.Element("ladspacontrols", ports="6", link="1")
    for channel in range(2):
        for j, value in enumerate([0, freq, bw]):
            port = ET.SubElement(controls, f"port{channel}{j}")
            if j == 0:
                ET.SubElement(port, "data", value=str(value), id=str(ctrl + channel), scale_type="linear")
            else:
                port.set("data", str(value))
    key = ET.Element("key")
    ET.SubElement(key, "attribute", name="file", value="single_para_1203")
    ET.SubElement(key, "attribute", name="plugin", value="singlePara")
    return lmms._effect("ladspaeffect", controls, key)


def _master(root, ref, render, doc):
    centers, widths, gain = synth.master_eq(ref, render, doc)
    tc = root.find(".//trackcontainer")
    master = root.find('.//fxchannel[@num="0"]/fxchain')
    for j, (freq, width) in enumerate(zip(centers, widths)):
        mid = 7300 + 2 * j
        master.insert(j, _bell(round(freq, 2), round(width, 3), mid))
        pts = [(max(0, i * synth.STEP - 1), li._f(gain[i, j], 2)) for i in range(0, len(gain), 2)]
        _automation(tc, "EQ " + str(round(freq)) + " Hz", [mid, mid + 1], pts, len(gain) * synth.STEP)
    master.set("numofeffects", str(len(master)))


def _restore_dynamics(root, ref, wave, doc):
    """If EQ filled short rests, try a gentler pre-limiter gain envelope and refit the bells."""
    from scipy import ndimage

    centers, _, delta = synth.master_eq(ref, wave, doc)
    tracks = root.findall('.//track[@type="5"]')[-len(centers) :]
    for j, tr in enumerate(tracks):
        for i, pt in enumerate(tr.findall("automationpattern/time")):
            value = float(pt.get("value")) + 0.80 * delta[2 * i, j]
            pt.set("value", li._f(max(-15, min(15, value)), 2))
    tick = RATE * 60 / (doc["bpm"] * 48)
    positions = np.arange(doc["start"] * RATE, len(wave), tick).astype(int)

    def envelope(y):
        power = ndimage.uniform_filter1d(y.mean(1).astype(float) ** 2, 1090)
        return np.sqrt(np.maximum(1e-10, power[positions]))

    a, b = envelope(ref), envelope(wave)
    scale = np.clip(np.linalg.norm(b) / max(np.linalg.norm(a), 1e-9), 0.3, 1.2)
    floor = a.max() * 0.003
    ratio = np.minimum((a * scale + floor) / (b + floor), 1.18)
    ratio = np.where(ratio < 1, ratio**0.75, ratio**0.7)
    ratio = ndimage.gaussian_filter1d(np.where(a > floor, ratio, ratio * 0.5), 0.75)
    points = [(i, li._f(float(v * 100), 2)) for i, v in enumerate(ratio[1:])]
    amp = ET.Element("AmplifierControls", pan="0", left="100", right="100")
    ET.SubElement(amp, "volume", value="100", id="9700", scale_type="linear")
    master = root.find('.//fxchannel[@num="0"]/fxchain')
    master.insert(len(master) - 1, lmms._effect("amplifier", amp))
    master.set("numofeffects", str(len(master)))
    _automation(root.find(".//trackcontainer"), "Pulse", 9700, points, len(ratio))


def _improved(first, candidate):
    return (
        not candidate["clipped"]
        and candidate["mel_db"] < first["mel_db"]
        and candidate["env_r"] > first["env_r"]
        and candidate["onset_f"] >= first["onset_f"]
    )


def _bounce(path, temp, ref, doc):
    raw = li.render_mix(path, temp / "print.wav")
    if not raw:
        raise ValueError(f"LMMS could not render {path.name}.")
    stats = li.clip_stats(raw)
    wave = rebuild._load(raw)
    padded = np.zeros_like(ref)
    first = round(doc["start"] * RATE)
    n = min(len(wave), len(padded) - first)
    if n < 1 or not np.isfinite(wave).all() or not np.any(wave[:n]):
        raise ValueError("LMMS returned a silent or invalid mix.")
    padded[first : first + n] = wave[:n]
    return padded, stats


def _presets(root, folder, doc):
    """Save independent XPFs and a simple writing project without any mix automation."""
    lab, song, tc, bus = playable._session(doc["bpm"], 0)
    for i, src in enumerate(root.findall('.//track[@type="0"]')):
        name = src.get("name")
        tr = ET.Element("track", src.attrib)
        it = copy.deepcopy(src.find("instrumenttrack"))
        it.set("fxch", "0")
        tr.append(it)
        # The kit loses the mixer's filtering and gates outside the arrangement.
        # Give those standalone patches a playable decay and comfortable level.
        it.set("vol", str({"Bass": 52, "Kick": 47, "Rim": 57, "Cymbals": 40}.get(name, 95)))
        if name in ("Kick", "Rim", "Cymbals"):
            it.remove(it.find("eldata"))
            env = li.patch_envelopes(
                dict(
                    attack_ms=0.5,
                    decay_ms={"Kick": 228, "Rim": 134, "Cymbals": 260}[name],
                    sustain=0.02,
                    release_ms=26,
                    cutoff_hz={"Kick": 1800, "Rim": 8900, "Cymbals": 4800}[name],
                )
            )
            if name == "Cymbals":
                env.set("ftype", "1")
            it.append(env)
        playable._preset(folder / "presets" / (name + ".xpf"), tr)
        it.set("fxch", str(i + 1))
        bus.append(dict(name=name, num=i + 1))
        tc.append(tr)
        notes = src.findall("pattern/note")
        typical = round(float(np.median([int(n.get("key")) for n in notes])))
        pat = ET.SubElement(
            tr,
            "pattern",
            type="1",
            pos=str(384 * i),
            name=name,
            steps="32",
            muted="0",
            color=COLORS.get(name, "#30b4ab"),
        )
        for j, (a, length, diff) in enumerate(
            [
                (0, 34, 0),
                (48, 18, 3),
                (72, 44, 7),
                (144, 25, 10),
                (192, 17, 7),
                (216, 32, 5),
                (264, 40, 3),
                (312, 56, 0),
            ]
        ):
            key = typical + diff if name not in ("Kick", "Rim", "Cymbals") else typical
            ET.SubElement(pat, "note", key=str(min(107, key)), vol="100", pan="0", pos=str(a), len=str(length))
    lmms._fx_mixer(song, bus)
    playable._save(folder / "try-presets.mmp", lab)


def write_midi(root, path):
    """Keep the piano roll and relative note bends when moving to another DAW."""
    midi = mido.MidiFile(type=1, ticks_per_beat=480)
    tempo = mido.bpm2tempo(float(root.find("head").get("bpm")))
    midi.add_track().append(mido.MetaMessage("set_tempo", tempo=tempo))
    for channel, tr in enumerate(root.findall('.//track[@type="0"]')):
        # Each line is monophonic and uses a separate channel, even the pitched drums.
        mt = midi.add_track(tr.get("name"))
        for number, value in ((101, 0), (100, 0), (6, 12), (38, 0), (101, 127), (100, 127)):
            mt.append(mido.Message("control_change", channel=channel, control=number, value=value))
        events = []
        for pat in tr.findall("pattern"):
            for note in pat.findall("note"):
                start = int(pat.get("pos")) + int(note.get("pos"))
                end = start + int(note.get("len"))
                key = int(note.get("key")) + 12
                vel = min(127, max(1, round(int(note.get("vol")) * 0.63)))
                events.append((start, 3, mido.Message("note_on", channel=channel, note=key, velocity=vel)))
                events.append((end, 0, mido.Message("note_off", channel=channel, note=key, velocity=0)))
                bends = note.findall("automationpattern/detuning/time")
                for pt in bends:
                    amount = round(float(pt.get("value")) * 8192 / 12)
                    bend = mido.Message("pitchwheel", channel=channel, pitch=max(-8192, min(8191, amount)))
                    events.append((start + int(pt.get("pos")), 2, bend))
                if bends:
                    events.append((end, 1, mido.Message("pitchwheel", channel=channel, pitch=0)))
        last = 0
        for tick, _, msg in sorted(events, key=lambda e: e[:2]):
            msg.time = (tick - last) * 10
            mt.append(msg)
            last = tick
    midi.save(str(path))


def paths(folder):
    files = dict(
        project="native.mmp",
        midi="native.mid",
        light="light.mmp",
        presets="presets",
        keyboard="try-presets.mmp",
        preview="mix.wav",
        measurements="measurements.json",
        guide="START HERE.md",
    )
    return {k: str((folder / f).absolute()) for k, f in files.items() if (folder / f).exists()}


def _report(ref, wave, stats):
    metrics, errors = audition.measure(ref, wave)
    return dict(metrics, **stats, windows=audition.moments(errors, len(wave) / RATE))


def write(track, out, folder=None):
    """Fit and verify a standalone project. Never replace a musician's saved edits."""
    out = Path(out).absolute()
    folder = Path(folder).absolute() if folder else out / "native"
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise ValueError("Preserving existing files. Use native with --out and a new folder.")
    if not li.lmms_exe():
        raise ValueError("Install LMMS or set REA_AUDIO_LMMS to its executable to calibrate native presets.")
    if track.get("kind") != "song" or not track.get("bars") or track.get("rhythm", {}).get("meter", "4/4") != "4/4":
        raise ValueError("A 4/4 song with a beat grid is required.")
    proof = rebuild.current(track, out)
    if not proof:
        raise ValueError("A current oscillator score is required.")
    doc = _arrangement(track, out, proof)
    ref = rebuild._load(out / "work/master.wav")
    has_voice = "vocal stem excluded" in proof["omissions"].get("vocals", "")
    if has_voice:
        # Keep the missing voice out of the noise fit and the adaptive EQ.
        ref = rebuild._load(out / "rebuild/mix.wav")
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        temp = Path(tmp)
        root, guide = _score(doc, out)
        gains = _calibrate(root, guide, ref, doc, temp)
        _mix(root, doc, gains)
        write_midi(root, folder / "native.mid")
        _presets(root, folder, doc)
        playable._save(folder / "light.mmp", root)
        log("-> rendering the native synth mix")
        wave, stats = _bounce(folder / "light.mmp", temp, ref, doc)
        before = _report(ref, wave, stats)
        _master(root, ref, wave, doc)
        playable._save(folder / "native.mmp", root)
        log("-> checking the mastered project in LMMS")
        wave, stats = _bounce(folder / "native.mmp", temp, ref, doc)
        after = _report(ref, wave, stats)
        if after["env_r"] < before["env_r"] - 0.02:
            log("-> checking short rests after EQ")
            _restore_dynamics(root, ref, wave, doc)
            candidate = temp / "shaped.mmp"
            playable._save(candidate, root)
            trial, peaks = _bounce(candidate, temp, ref, doc)
            measured = _report(ref, trial, peaks)
            if _improved(after, measured):
                candidate.replace(folder / "native.mmp")
                wave, after = trial, measured
        if after["clipped"]:
            raise ValueError("LMMS clipped. Check the master limiter.")
        rebuild._write_wave(folder / "mix.wav", wave)
        write_json(
            folder / "measurements.json",
            dict(
                native=after,
                light=before,
                offset_seconds=doc["start"],
                reference="instrumental rebuild" if has_voice else "master",
                tracks={
                    tr.get("name"): len(tr.findall("pattern/note")) for tr in root.findall('.//track[@type="0"]')
                },
            ),
        )
        write_text(folder / "START HERE.md", GUIDE)
    return paths(folder)


GUIDE = """# Write with the native synths

Open **native.mmp** in LMMS. Use Save As for your version. All sounds come
from Watsyn oscillators and TripleOscillator noise. All oscillator shapes
are stored inside the project. No samples, SoundFonts or audio paths are needed.

## To change the melody

Double-click a Lead pattern on the top row. Move notes up and down. The pitch
bends belong to individual notes, so moving a note keeps its bends. The mixer
follows the recorded rhythm. Mute the Lead level automation lane for a steady
volume when you write a completely different rhythm.

## To change the instrument

Click the Lead instrument in the song editor and open Watsyn. The A and B
sections each contain two oscillators. Try changing the B2 level for the lower
octave, the A/B mix for color or the left and right tuning for width. Draw a
different wave in one oscillator, change filter cutoff, or edit the volume
envelope for shorter or longer notes. Use the save preset button to keep a patch.

## To start fresh

Open **try-presets.mmp**. This plays each instrument in turn without the song's
mix automation. The XPF files in presets/ are self-contained. The kit patches
have standalone envelopes. In the song, per-note pitch movements and filtered
noise also shape the hits.

**light.mmp** keeps the song and instrument automation and omits the master EQ
automation for easier editing on a slower computer. In the main project all
instrument rows come first, followed by level automation, noise faders and
the mix EQ curves. The master uses LMMS's bundled Single Band Parametric
effects and fast lookahead limiter. Check the limiter before exporting loud edits.

The tone is estimated from the recording. Dense parts can share a melody line
and the fitted mix follows the original arrangement. Keep projects derived
from a private recording private.

For another DAW, native.mid contains the notes and pitch bends. Set the bend
range to 12 semitones if the receiving instrument ignores MIDI range messages.
Use the MMP project to hear the patches and effects.
"""
