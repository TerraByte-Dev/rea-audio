"""Fit native LMMS presets against isolated prints. Export without a mixer or timeline."""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from .. import audition, rebuild
from ..dsynth import standalone as design
from ..util import log, write_json, write_text
from . import lmms_instruments as li, playable, native_lmms

RATE = design.syn.RATE
BAR = 192
PHRASE = 4 * BAR
DRUMS = {"Kick", "Rim", "Cymbals"}


def _read(path):
    """Read the same settings a user drops onto an empty Instrument Track."""
    tr = ET.parse(path).find("instrumenttracksettings")
    it = tr.find("instrumenttrack") if tr is not None else None
    if (
        it is None
        or it.get("fxch") != "0"
        or it.find("instrument") is None
        or it.find("eldata") is None
        or it.find("instrument").get("name") not in ("watsyn", "tripleoscillator", "kicker")
        or any(
            e.tag in ("pattern", "note", "sampletco", "automationpattern", "time", "controllerconnection")
            or any(v and (k in ("file", "src") or "userwavefile" in k) for k, v in e.items())
            for e in tr.iter()
        )
        or any(
            e.get("name") not in ("waveshaper", "reverbsc", "dualfilter", "stereomatrix") for e in tr.iter("effect")
        )
    ):
        raise ValueError(f"{path.name} is not a self-contained native synth.")
    tr.tag = "track"
    return tr


def _start(track):
    patterns = [p for p in track.findall("pattern") if len(p)]
    if not patterns:
        raise ValueError("No piano roll in " + track.get("name"))
    for p in patterns:
        if "chorus" in p.get("name", "").lower():
            return int(p.get("pos"))
    return int(max(patterns, key=len).get("pos"))


def _excerpt(root, name, start, length):
    """Keep the original master exclusively in the target render.

    Preserve values at both cut points, including ramps whose endpoints lie
    outside the excerpt. Retain note-relative pitch bends on the source notes.
    """
    root = copy.deepcopy(root)
    tc = root.find("song/trackcontainer")
    for tr in tc.findall("track"):
        if tr.get("type") == "0":
            if tr.get("name") != name:
                tc.remove(tr)
                continue
            tr.set("muted", "0")
            for p in tr.findall("pattern"):
                offset = int(p.get("pos")) - start
                p.set("pos", str(max(0, offset)))
                for note in p.findall("note"):
                    t = offset + int(note.get("pos"))
                    if t < 0 or t >= length:
                        p.remove(note)
                    else:
                        note.set("pos", str(t - max(0, offset)))
                if not len(p):
                    tr.remove(p)
        for lane in tr.findall("automationpattern"):
            points = lane.findall("time")
            if not points:
                continue
            x = [int(pt.get("pos")) + int(lane.get("pos")) - start for pt in points]
            y = [float(pt.get("value")) for pt in points]
            lane.set("pos", "0")
            lane.set("len", str(length))
            ticks = [0] + [t for t in x if 0 < t < length] + [length]
            trimmed = [
                ET.Element("time", pos=str(t), value=li._f(v, 6)) for t, v in zip(ticks, np.interp(ticks, x, y))
            ]
            lane[:] = trimmed + lane.findall("object")
    return root


def _dry(settings, track, stop=None):
    tr = copy.deepcopy(settings)
    for pattern in track.findall("pattern"):
        p = copy.deepcopy(pattern)
        if stop is not None:
            for n in p.findall("note"):
                if int(n.get("pos")) + int(p.get("pos")) >= stop:
                    p.remove(n)
        if len(p):
            tr.append(p)
    return tr


def _session(bpm, tracks):
    root, _, tc, _ = playable._session(bpm, None)
    tc.extend(tracks)
    return root


def _load(path, n=None):
    if not path:
        raise ValueError("LMMS could not print the instrument.")
    y = rebuild._load(path)[:n]
    if not np.isfinite(y).all() or not np.any(y):
        raise ValueError("Silent or invalid LMMS instrument print.")
    if n and len(y) < n:
        y = np.pad(y, ((0, n - len(y)), (0, 0)))
    return y


def _render(root, dest, n=None):
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / "session.mmp"
    playable._save(path, root)
    return _load(li.render_mix(path, dest / "print.wav"), n)


def _metrics(ref, y):
    m = audition.measure(ref, y)[0]
    side = np.std(y[:, 0] - y[:, 1]) * 0.5
    return dict(
        m, side_to_mid=round(float(side / max(1e-7, np.std(y.mean(1)))), 3), peak=round(float(abs(y).max()), 4)
    )


def _loss(m, width):
    return m["mel_db"] + 1.9 * (1 - m["env_r"]) + 0.85 * (1 - m["onset_f"]) + 0.7 * abs(m["side_to_mid"] - width)


def _reel(path, waves):
    # One constant level per excerpt. No EQ, compression or limiting.
    scaled = [y / max(np.std(y), 1e-7) for y in waves]
    pause = np.zeros((round(0.3 * RATE), 2), dtype="f")
    y = np.concatenate([v for x in scaled for v in (x, pause)][:-1])
    rebuild._write_wave(path, y * (0.89 / abs(y).max()))


def _playback_volume(it, gain, take):
    """Estimate level from the batch. Check every sample in the single-track render."""
    # LMMS rendertracks can add a one-sample spike in its first block.
    # It isn't in normal playback. It mustn't set the saved track volume.
    peak = max(1e-6, float(np.max(abs(take[int(li.CLICK_S * RATE) :]))))
    if it.find(".//waveshapercontrols") is not None and gain > 1:
        # The volume control drives the shaper. Compensate its softer slope.
        gain = gain**1.5
    scale = min(0.65 / peak, np.clip(gain, 0.55, 1.5))
    return li._f(min(150, float(it.get("vol")) * scale), 2)


def _fit(root, native, folder, temp, bpm, name):
    log("-> isolating " + name)
    start = _start(root.find(f'.//track[@name="{name}"]'))
    excerpt = _excerpt(root, name, start, 2 * PHRASE)
    src = excerpt.find('.//track[@type="0"]')
    tmp = temp / name
    size = round(PHRASE * RATE * 60 / (bpm * 48))
    ref = _render(excerpt, tmp / "target", size * 2)
    old = _read(native / "presets" / (name + ".xpf"))
    dry = _render(_session(bpm, [_dry(old, src)]), tmp / "before", size * 2)
    target = ref[:size]
    original = _dry(old, src, PHRASE)
    info, versions = design.candidates(original, bpm, target, dry[:size])
    # Evaluate the different patches as separate LMMS tracks. Never put
    # any of the reference mixer's controls in a candidate project.
    batch = []
    for label, tr in versions.items():
        if label != "original":
            tr.set("name", label)
            batch.append(tr)
    playable._save(tmp / "test.mmp", _session(bpm, batch))
    prints = li.render_tracks(tmp / "test.mmp", tmp / "takes", [tr.get("name") for tr in batch])
    if len(prints) != len(batch):
        raise ValueError("LMMS could not render all the " + name + " variants.")
    metrics = {"original": _metrics(target, dry[:size])}
    metrics.update({label: _metrics(target, _load(path, size)) for label, path in prints.items()})
    width = _metrics(target, target)["side_to_mid"]
    best = min(metrics, key=lambda v: _loss(metrics[v], width))
    patch = versions[best]
    patch.set("name", name)
    for p in patch.findall("pattern"):
        patch.remove(p)
    # Leave headroom for playing at full velocity in a new project.
    it = patch.find("instrumenttrack")
    take = _load(prints[best], size) if best in prints else dry[:size]
    it.set("vol", _playback_volume(it, metrics[best]["gain"], take))
    path = folder / "presets" / (name + ".xpf")
    playable._preset(path, patch)
    # Round-trip the saved XPF before checking the fit and the next phrase.
    final = _render(_session(bpm, [_dry(_read(path), src)]), tmp / "after", size * 2)
    if abs(final).max() > 0.89:
        it.set("vol", li._f(float(it.get("vol")) * 0.84 / abs(final).max(), 2))
        playable._preset(path, patch)
        final = _render(_session(bpm, [_dry(_read(path), src)]), tmp / "safe", size * 2)
    if abs(final).max() >= 1:
        raise ValueError(f"{name} exceeds available headroom.")
    stats = dict(
        start_tick=start,
        chosen=best,
        controls=info,
        candidates=metrics,
        reference_side_to_mid=width,
        before=metrics["original"],
        after=_metrics(target, final[:size]),
    )
    if any(
        int(p.get("pos")) + int(n.get("pos")) >= PHRASE for p in src.findall("pattern") for n in p.findall("note")
    ) and np.any(ref[size:]):
        stats["next_phrase"] = dict(before=_metrics(ref[size:], dry[size:]), after=_metrics(ref[size:], final[size:]))
    _reel(folder / "compare" / (name + ".wav"), [dry[:size], target, final[:size]])
    log(f"-> {name}   {best}   {stats['before']['mel_db']} to {stats['after']['mel_db']} dB")
    return stats


def _alternates(folder, names):
    """Keep the matched instruments and add options for different articulation."""
    for name in names:
        tr = _read(folder / "presets" / (name + ".xpf"))
        it = tr.find("instrumenttrack")
        if name == "Kick":
            # In the score each kick's falling pitch comes from its MIDI bend.
            # Kicker can do that on a plain key with no controller events.
            from ..dsynth import drums

            tr, it = design.syn.track("Kick Sweep", 36)
            it.append(
                drums.kicker_xml(
                    dict(
                        startfreq=181,
                        endfreq=48,
                        decay=183,
                        dist=3.3,
                        distend=1.7,
                        gain=1,
                        env=0.56,
                        noise=0.045,
                        click=0.18,
                        slope=0.27,
                    )
                )
            )
            it.append(li.eldata())
            label = "Kick Sweep"
        elif name == "Lead":
            label = "Lead Held"
            design._envelope(it, 23, 80, 165, 0.59, 115, 7600, 0.81, 4930)
        elif name == "Bass":
            label = "Bass Short"
            w = it.find("instrument/watsyn")
            w.attrib.update(abmix="0", envAmt="0")
            design._envelope(it, 4, 35, 96, 0.22, 38, 2050, 0.81, 2800)
        else:
            continue
        tr.set("name", label)
        playable._preset(folder / "presets" / (label + ".xpf"), tr)


def _phrase(tr, notes, pos=0, label=None):
    pat = ET.SubElement(
        tr,
        "pattern",
        pos=str(pos),
        type="1",
        steps="16",
        muted="0",
        name=label or tr.get("name"),
        color=native_lmms.COLORS.get(tr.get("name").split()[0], "#21b4a5"),
    )
    for t, length, key in notes:
        ET.SubElement(
            pat, "note", pos=str(t), len=str(length), key=str(int(np.clip(key, 0, 107))), vol="100", pan="0"
        )


def _proof(folder, temp, bpm, name, tracks):
    root = _session(bpm, tracks)
    path = folder / (name + ".mmp")
    playable._save(path, root)
    if root.findall(".//automationpattern") or root.findall(".//fxmixer"):
        raise ValueError("Expected a blank project.")
    scratch = temp / name
    scratch.mkdir()
    y = _load(li.render_mix(path, scratch / "preview.wav"))
    if abs(y).max() >= 1:
        raise ValueError(f"Clipping in {path.name}.")
    end = max(
        int(p.get("pos")) + int(n.get("pos")) + int(n.get("len"))
        for p in root.iter("pattern")
        for n in p.findall("note")
    )
    y = y[: round((end * 60 / (bpm * 48) + 0.48) * RATE)]
    rebuild._write_wave(path.with_suffix(".wav"), y)
    return dict(bpm=bpm, peak=float(abs(y).max()), notes=len(root.findall(".//note")))


def _demos(root, folder, temp, bpm, names):
    tests = []
    for i, path in enumerate(sorted((folder / "presets").glob("*.xpf"))):
        tr = _read(path)
        source = tr.get("name").split()[0]
        notes = root.find(f'.//track[@name="{source}"]').findall("pattern/note")
        key = round(np.median([int(n.get("key")) for n in notes]))
        line = [
            (0, 38, 0),
            (48, 15, 3),
            (72, 14, 5),
            (96, 34, 7),
            (144, 32, 3),
            (192, 35, 5),
            (240, 15, 3),
            (264, 15, 2),
            (288, 71, 0),
        ]
        _phrase(tr, [(t, n, key + (0 if source in DRUMS else d)) for t, n, d in line], i * BAR * 2)
        tests.append(tr)
    metrics = {"keyboard": _proof(folder, temp, bpm, "keyboard", tests)}
    if "Lead" in names:
        tr = _read(folder / "presets/Lead.xpf")
        src = root.find('.//track[@name="Lead"]')
        t0 = _start(src)
        # Simulate playing staccato on a keyboard. No bend or expression data.
        notes = []
        for p in src.findall("pattern"):
            for n in p.findall("note"):
                t = int(p.get("pos")) + int(n.get("pos")) - t0
                if 0 <= t < PHRASE:
                    length = int(n.get("len"))
                    gate = 0.67 if length < 0.6 * 48 else 0.9
                    notes.append((t, max(1, round(length * gate)), int(n.get("key"))))
        _phrase(tr, notes, label="Plain keys")
        metrics["hook"] = _proof(folder, temp, bpm, "hook", [tr])
        key = min(notes)[2]
        tr = _read(folder / "presets/Lead.xpf")
        # A new rhythm, different tempo and held notes on the very same preset.
        line = [
            (0, 34, 0),
            (48, 13, 7),
            (72, 14, 10),
            (96, 34, 12),
            (144, 13, 10),
            (168, 14, 7),
            (192, 40, 3),
            (264, 12, 5),
            (288, 35, 7),
            (336, 13, 2),
            (360, 11, 3),
            (384, 36, 5),
            (432, 13, 3),
            (456, 11, 5),
            (480, 38, 10),
            (528, 13, 7),
            (552, 14, 5),
            (576, 34, 3),
            (624, 15, 2),
            (648, 14, -2),
            (672, 86, 0),
        ]
        _phrase(tr, [(t, n, key + delta) for t, n, delta in line], label="New melody")
        metrics["new-melody"] = _proof(folder, temp, round(bpm * 0.91), "new-melody", [tr])
    return metrics


def paths(folder):
    files = dict(
        presets="presets",
        bundle="Presets.zip",
        test="keyboard.mmp",
        melody="new-melody.mmp",
        preview="new-melody.wav",
        compare="compare",
        measurements="measurements.json",
        guide="START HERE.md",
    )
    return {k: str((folder / f).absolute()) for k, f in files.items() if (folder / f).exists()}


def write(out, folder=None):
    out = Path(out).absolute()
    native = out / "native"
    folder = Path(folder).absolute() if folder else out / "standalone"
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise ValueError("Preserving existing files. Use standalone --out with a new folder.")
    if not (native / "native.mmp").is_file():
        raise ValueError("Run rea-audio native on this breakdown first.")
    if not li.lmms_exe():
        raise ValueError("Install LMMS or set REA_AUDIO_LMMS before fitting standalone patches.")
    root = ET.parse(native / "native.mmp").getroot()
    bpm = float(root.find("head").get("bpm"))
    names = [tr.get("name") for tr in root.findall('.//track[@type="0"]')]
    if not names or len(set(names)) != len(names) or not set(names) <= set(playable.NAMES.values()) | DRUMS:
        raise ValueError("Expected the original instrument tracks from rea-audio native.")
    for name in names:
        _read(native / "presets" / (name + ".xpf"))
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        temp = Path(tmp)

        def fit(name):
            return _fit(root, native, folder, temp, bpm, name)

        with ThreadPoolExecutor(2) as pool:
            results = dict(zip(names, pool.map(fit, names)))
        _alternates(folder, names)
        demos = _demos(root, folder, temp, bpm, names)
    return _bundle(folder, bpm, results, demos)


def _bundle(folder, bpm, results, demos):
    with ZipFile(folder / "Presets.zip", "w", compression=ZIP_DEFLATED) as archive:
        for file in sorted((folder / "presets").glob("*.xpf")):
            archive.write(file, file.name)
    write_json(
        folder / "measurements.json",
        dict(
            reference="Solo instrument through the native project mixer",
            bpm=bpm,
            fit_bars=4,
            tracks=results,
            projects=demos,
        ),
    )
    guide = GUIDE
    if "Lead" in results:
        guide += LEAD
    rows = ["| Patch | Original | New | Original on next phrase | New on next phrase |", "|---|---:|---:|---:|---:|"]
    for name, m in results.items():
        values = [str(m[k]["mel_db"]) for k in ("before", "after")]
        values.extend(str(m["next_phrase"][k]["mel_db"]) if "next_phrase" in m else "–" for k in ("before", "after"))
        rows.append("| " + " | ".join([name] + values) + " |")
    write_text(folder / "START HERE.md", guide + CHECK + "\n".join(rows) + "\n")
    return paths(folder)


GUIDE = """# Play the sounds in a new LMMS project

Open **presets/** and drag an XPF into LMMS's Song Editor. Each file contains
the instrument and its controls. No mixer channels, external files, automation
or other patches are needed. **Presets.zip** contains the instruments alone.

**keyboard.mmp** auditions the patches in alphabetical order, two bars each.
Every note has velocity 100. Double-click a pattern to change the notes. Click
the track's instrument button to change the synth. Check ENV/LFO for note
shape and FX for any local tone or space controls. Use Save As for your edits.

On kits with a kick, **Kick** takes pitch bends from the original piano roll.
**Kick Sweep** has its own pitch drop for playing on plain keys. On tracks
with bass, try **Bass Short** for fast lines.
"""

LEAD = """
## Play the lead

**hook.mmp** plays the hook with a single Lead XPF and plain notes.
For the short repeats, release the key about two thirds of the way to the
next note. **new-melody.mmp** plays a different tune at a different tempo
with the same patch. Both WAVs are straight LMMS prints.

Turn Watsyn's B2 volume up for more lower octave. Use A/B Mix and its envelope
to adjust the change in color after a key press. The waveshaper softens loud
peaks and ReverbSC adds room on patches with those effects. **Lead Held**
gives longer notes more body. All timing inside the presets is in milliseconds.
"""

CHECK = """
## Compare the sound

Each WAV in **compare/** plays the same four bars three times, with a short
gap between takes. Listen for the original dry preset, the solo through the
old project mixer, then the new XPF in a clean session. These comparisons
retain the original piano roll including its bends and velocities. Each take
gets a single volume adjustment. The middle example is the synthesized solo,
not a stem from the recording.

The table gives mean absolute log-mel spectral error in dB against that
middle example. Lower is closer. The next phrase was excluded from fitting.
An instrument envelope follows your key presses. It cannot anticipate the
next note or react to other parts like the original mix automation did.

"""
