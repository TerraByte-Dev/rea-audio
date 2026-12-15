"""One command for a portable LMMS transcription, edit and listening test."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
from pathlib import Path
import tempfile
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import soundfile as sf
from scipy import signal, optimize

from .. import audition, config, quick, rebuild
from ..dsynth import transcribe
from ..util import SR, decode, log, publish_folder, read_json, run_model, write_json, write_text
from . import lmms, lmms_instruments as li, native_lmms, playable, resynthesis
from .balance import balance

ROLES = {"vocals": "Voice", "other": "Lead", "guitar": "Guitar", "piano": "Keys", "bass": "Bass", "drums": "Kit"}
COLORS = {
    "vocals": "#6decc4",
    "other": "#58b6ef",
    "piano": "#dfbf70",
    "guitar": "#c3b4ff",
    "bass": "#ea7ba8",
    "drums": "#ee8959",
}
BAR = 192
HOOK = 4 * BAR


def _project(lines, bpm, gains=None, windows=None):
    root, song, tc, bus = playable._session(bpm, None)
    for i, line in enumerate(lines):
        tr = copy.deepcopy(line.track)
        tr.find("instrumenttrack").set("fxch", str(i + 1))
        bus.append(dict(num=i + 1, name=line.name, volume=1 if gains is None else float(gains[i])))
        tc.append(tr)
        if windows is None:
            events = line.rows
        else:
            events = []
            for j, (start, length) in enumerate(windows):
                for t, n, k, v, bends in line.rows:
                    if t + n <= start or t >= start + length:
                        continue
                    # A chord or lead can already be ringing at the downbeat.
                    # Include its remaining time in the isolated level probe.
                    skip = max(0, start - t)
                    dur = min(n, start + length - t) - skip
                    curve = [(u - skip, b) for u, b in bends if skip <= u < skip + dur]
                    if skip and bends and (not curve or curve[0][0]):
                        pos, values = zip(*bends)
                        curve.insert(0, (0, float(np.interp(skip, pos, values))))
                    events.append((j * HOOK + t + skip - start, dur, k, v, curve))
        # A cut through a held note would hide its tail in the piano roll.
        # Delay each pattern boundary until that note has finished.
        clips = []
        edge = -1
        for t, n, *_ in events:
            if not clips or (t >= clips[-1] + HOOK and t >= edge):
                clips.append(max(0, edge, t // HOOK * HOOK))
            edge = max(edge, t + n)
        native_lmms._patterns(tr, events, dict(clips=clips, labels={}))
        for pat in tr.findall("pattern"):
            pat.set("color", COLORS[line.role])
    lmms._fx_mixer(song, bus)
    return root


def _part(name):
    """A sung melody may move between different learned articulations."""
    return "Voice" if name.startswith("Voice ") and name[6:].isdigit() else name


def _windows(lines, total, downbeats):
    """Select a musical, active four-bar window from the input only."""
    # The voice presets partition one melody, with one shared loudness curve.
    part_rows = {}
    for voice in lines:
        part_rows.setdefault(_part(voice.name), []).extend(voice.rows)
    lines = [v for v in lines if v.name == _part(v.name)]
    starts = [int(t) for t in downbeats if 0 <= t <= total - HOOK]
    if len(starts) < 2:
        starts = list(range(0, max(1, total - HOOK + 1), BAR))
    if total > HOOK and total - HOOK not in starts:
        starts.append(total - HOOK)
    lead = [
        voice
        for voice in lines
        if voice.track.find(".//watsyn") is not None
        and voice.role != "bass"
        and not voice.name.endswith(" II")
        and _part(voice.name) == voice.name
    ]
    if not lead:
        lead = [voice for voice in lines if voice.role == "bass"]
    if not lead:
        raise ValueError("No sustained pitch line to edit.")
    power = np.array([[np.mean(voice.levels[t // 2 : t // 2 + HOOK // 2] ** 2) for t in starts] for voice in lines])
    activity = np.sqrt(power / np.maximum(1.0e-10, power.max(axis=1, keepdims=True)))
    backing = np.sqrt(power.sum(axis=0))
    ensemble = 0.45 * activity.mean(axis=0) + 0.55 * backing / (backing.max() + 1.0e-8)
    best = None
    for line in lead:
        idx = next(i for i, voice in enumerate(lines) if voice is line)
        for j, start in enumerate(starts):
            keys = [r[2] for r in part_rows[line.name] if start <= r[0] < start + HOOK]
            if not keys:
                continue
            variation = min(1, len(set(keys)) / 5) * min(1, len(keys) / 12)
            share = np.sqrt(power[idx, j]) / (backing[j] + 1.0e-8)
            score = (0.22 * ensemble[j] + 0.3 * activity[idx, j] + 0.31 * share + 0.17 * variation) * (
                0.6 + 0.4 * variation
            )
            if line.role == "vocals":
                score *= 1.14
            if best is None or score > best[0]:
                best = (score, start, line)
    if best is None:
        raise ValueError("No melody in any complete phrase.")
    _, start, line = best
    windows = [(start, min(HOOK, total - start))]
    # Include more of a long arrangement than just the loudest chorus.
    for _ in range(4 if total >= 12 * HOOK else 2):
        # Each new section should cover instruments that were quiet before.
        used = [starts.index(t) for t, _ in windows]
        candidates = [j for j, t in enumerate(starts) if all(abs(t - p) >= HOOK for p, _ in windows)]
        if not candidates:
            break
        weight = 1.04 - activity[:, used].max(axis=1)

        def coverage(i):
            distance = min(abs(starts[i] - starts[j]) for j in used)
            return float(weight @ activity[:, i]) + 0.25 * min(1.0, distance / (4 * HOOK))

        j = max(candidates, key=coverage)
        windows.append((starts[j], HOOK))
    return windows, line


def _bands(y):
    # Short windows for attacks and bass. Each row is measured power, not a filter.
    edges = [
        0,
        40,
        75,
        110,
        160,
        225,
        310,
        400,
        500,
        640,
        800,
        1020,
        1290,
        1650,
        2110,
        2700,
        3460,
        4480,
        5800,
        7500,
        9700,
        12500,
        16500,
        20300,
    ]
    out = 0
    for x in y.T:
        f, _, z = signal.stft(x, SR, nperseg=4096, noverlap=3072)
        ix = np.searchsorted(f, edges)
        out = out + np.add.reduceat(abs(z) ** 2, ix, axis=0)[:-1] * 0.5
    return out


def _fit(target, solo, roles, stem_rms, drum_floors=None):
    """One constant fader per real LMMS print. Anchor the fit to stem levels."""
    basis = np.stack([_bands(x) for x in solo], axis=-1).astype(float)
    ref = _bands(target).astype(float)
    powers = basis.mean(axis=(0, 1))
    by_role = list(dict.fromkeys(roles))
    groups = np.array([[role == item for role in roles] for item in by_role], float)
    wanted = np.array([stem_rms[r] for r in by_role])
    wanted *= np.sqrt(ref.mean()) / (np.linalg.norm(wanted) + 1e-10)
    unit = np.sqrt(ref.mean() + 1.0e-14)

    def loss(gain):
        p = basis @ (gain**2)
        a = (p / unit**2 + 0.016) ** 0.32 - (ref / unit**2 + 0.016) ** 0.32
        b = np.sqrt((p.mean(axis=1) + 1e-12)) - np.sqrt(ref.mean(axis=1) + 1e-12)
        c = np.sqrt(groups @ (powers * gain**2) + 1.0e-12) - wanted
        return np.concatenate(
            [a.ravel() / np.sqrt(a.size), 0.51 * b / (unit * np.sqrt(len(b))), 0.78 * c / unit, 0.005 * gain]
        )

    gains = optimize.least_squares(loss, np.ones(len(solo)), bounds=(0.012, 5), max_nfev=32).x
    for idx, floor in (drum_floors or {}).items():
        # Broad snare noise also lights up the high bands. Preserve cymbal
        # articulation even when that overlapping energy wins the global fit.
        gains[idx] = max(gains[idx], min(1.25, floor / (np.std(solo[idx]) + 1e-8)))
    peak = np.max(np.abs(sum(y * g for y, g in zip(solo, gains))))
    # Headroom for independent oscillator phases and noise on a second print.
    return gains * min(0.69 / max(peak, 1e-6), 1.88 / max(gains))


def _print_solos(lines, bpm, windows, length, temp):
    root = _project(lines, bpm, windows=windows)
    # A missing voice in an excerpt must not shift subsequent render indices.
    tracks = root.findall(".//track")
    missing = set()
    for i, tr in enumerate(tracks):
        if tr.find("pattern") is None:
            missing.add(i)
            t, n, k, v, bends = lines[i].rows[0]
            native_lmms._patterns(tr, [(0, n, k, v, bends)], dict(clips=[0], labels={}))

    def render(index):
        # Render separate groups with the same beat grid and independent LMMS settings.
        selected = tracks[index :: li.AUDITION_JOBS]
        if not selected:
            return {}
        part = copy.deepcopy(root)
        parent = part.find(".//trackcontainer")
        for tr in list(parent):
            if tr.get("name") not in {item.get("name") for item in selected}:
                parent.remove(tr)
        path = temp / f"bank{index}"
        project = path / "probe.mmp"
        playable._save(project, part)
        names = [tr.get("name") for tr in selected]
        return li.render_tracks(project, path / "solos", names)

    with ThreadPoolExecutor(max_workers=li.AUDITION_JOBS) as pool:
        files = {k: v for result in pool.map(render, range(li.AUDITION_JOBS)) for k, v in result.items()}
    if len(files) != len(lines):
        raise ValueError("LMMS could not measure the synth patches.")
    solo = []
    for i, voice in enumerate(lines):
        if i in missing:
            solo.append(np.zeros((length, 2), np.float32))
            continue
        y = rebuild._load(files[voice.name])[:length]
        solo.append(np.pad(y, ((0, length - len(y)), (0, 0))))
    return tracks, solo, missing


def _calibrate(lines, bpm, windows, x, stems, temp):

    def excerpt(y):
        step = SR * 60 / (48 * bpm)
        return np.concatenate([y[round(t * step) : round((t + n) * step)] for t, n in windows])

    ref = excerpt(x)
    targets = {k: excerpt(y) for k, y in stems.items()}
    tracks, solo, missing = _print_solos(lines, bpm, windows, len(ref), temp)
    roles = [v.role for v in lines]
    rms = {k: float(np.std(y)) for k, y in targets.items()}
    floors = {}
    if "drums" in stems:
        kit = targets["drums"]
        snare = next((solo[i] for i, v in enumerate(lines) if v.name == "Snare"), None)
        for idx, voice in enumerate(lines):
            if voice.name == "Hats":
                high = signal.sosfilt(signal.butter(3, 7000, fs=SR, btype="high", output="sos"), kit, axis=0)
                floors[idx] = 0.82 * float(np.std(high))
            elif voice.name == "Clap":
                floors[idx] = resynthesis.exposed_noise(kit, solo[idx], snare)
    gains = _fit(ref, solo, roles, rms, floors)
    trial = [copy.copy(v) for v in lines]
    for voice in trial:
        voice.track = copy.deepcopy(voice.track)
    resynthesis.retune(trial, tracks, bpm, solo, targets, gains)
    changed = [
        i
        for i in range(len(lines))
        if i not in missing and ET.tostring(trial[i].track) != ET.tostring(lines[i].track)
    ]
    if changed:
        log("-> testing the revised synth patches in LMMS")
        _, prints, _ = _print_solos([trial[i] for i in changed], bpm, windows, len(ref), temp / "revised")
        candidate = solo.copy()
        for i, wave in zip(changed, prints):
            candidate[i] = wave
        proposed = _fit(ref, candidate, roles, rms, floors)
        for role in dict.fromkeys(roles[i] for i in changed):
            group = [i for i, v in enumerate(lines) if v.role == role]
            before = sum(solo[i] * gains[i] for i in group)
            after = sum(candidate[i] * proposed[i] for i in group)
            if resynthesis.distance(targets[role], after) < resynthesis.distance(targets[role], before):
                for i in group:
                    lines[i].track = trial[i].track
                    solo[i] = candidate[i]
        gains = _fit(ref, solo, roles, rms, floors)
    gains = balance(lines, solo, targets, gains)
    # An articulation heard only outside the probe passages inherits the
    # level of its family instead of fitting an unrelated, invented onset.
    for i in missing:
        siblings = [
            gains[j] for j in range(len(lines)) if j not in missing and _part(lines[j].name) == _part(lines[i].name)
        ]
        gains[i] = (
            np.median(siblings) if siblings else np.median([g for j, g in enumerate(gains) if j not in missing])
        )
    return gains * min(1.0, 1.88 / max(gains))


def _variation(root, name, start):
    """Choose a neighbouring scale degree using measured pitch classes.

    Keep onsets, lengths and bends exactly intact, including on a pickup.
    The independent MIDI copy is exported from the resulting XML.
    """
    revised = copy.deepcopy(root)
    chroma = np.zeros(12)
    events = []
    for tr in revised.findall(".//track"):
        if tr.find(".//kicker") is not None or tr.find(".//tripleoscillator") is not None:
            continue
        for pat in tr.findall("pattern"):
            for n in pat.findall("note"):
                t = int(pat.get("pos")) + int(n.get("pos"))
                k = int(n.get("key"))
                weight = int(n.get("vol")) * min(96, int(n.get("len")))
                chroma[k % 12] += weight * (3 if start <= t < start + HOOK else 1)
                if _part(tr.get("name")) == name and start <= t < start + HOOK:
                    events.append((t, k, n))
    if not events:
        raise ValueError("No notes in the selected melody.")
    scale = np.sort(np.argsort(-chroma)[:7])
    mapping = {}
    edits = []
    for t, k, n in events:
        if k not in mapping:
            options = [p for p in range(max(0, k - 5), min(k + 6, 108)) if p % 12 in scale and 2 <= abs(p - k) <= 5]
            if not options:
                options = [k + 3 if k < 104 else k - 3]

            def score(p):
                return (
                    chroma[p % 12] / max(1, chroma.max())
                    - 0.12 * abs(abs(p - k) - 3)
                    + (0.56 if p > k and k < 75 else 0)
                )

            mapping[k] = max(options, key=score)
        new = mapping[k]
        n.set("key", str(new))
        edits.append([t, k + 12, new + 12])
    return revised, edits


def _guard(root, alternate, name, start, edits):
    """Fail closed on non-native content, hidden backing or extra edits."""
    if any(
        e.tag
        in {"automationtrack", "sampletrack", "sampletco", "sf2player", "audiofileprocessor", "controllerconnection"}
        or any(v and (k in ("file", "src") or "userwavefile" in k) for k, v in e.items())
        for e in root.iter()
    ):
        raise ValueError("Found an external source or mixer control.")
    if root.findall(".//fxchannel//effect") or any(t.get("type") != "0" for t in root.iter("track")):
        raise ValueError("Expected a plain mixer and only note tracks.")
    for inst in root.iter("instrument"):
        if inst.get("name") not in {"watsyn", "kicker", "tripleoscillator"}:
            raise ValueError("Unexpected synth.")
    if any(
        f.get("name") not in {"waveshaper", "reverbsc", "stereomatrix", "dualfilter"} for f in root.iter("effect")
    ):
        raise ValueError("Unexpected insert effect.")
    check = copy.deepcopy(alternate)
    changed = []
    for left, right in zip(root.iter("track"), check.iter("track"), strict=True):
        for p, q in zip(left.findall("pattern"), right.findall("pattern"), strict=True):
            for old, new in zip(p, q, strict=True):
                if old.get("key") == new.get("key"):
                    continue
                t = int(p.get("pos")) + int(old.get("pos"))
                if _part(left.get("name")) != name or not start <= t < start + HOOK:
                    raise ValueError("An accompaniment note changed.")
                changed.append([t, int(old.get("key")) + 12, int(new.get("key")) + 12])
                new.set("key", old.get("key"))
    if not changed or changed != edits or ET.tostring(check) != ET.tostring(root):
        raise ValueError("The alternate must change melody pitches only.")


def _analyze(src, temp, fast):
    x = decode(src)
    if len(x) < 4 * SR or not np.isfinite(x).all() or np.std(x) < 1e-6:
        raise ValueError("Need at least four seconds of audible music.")
    if fast:
        beat = quick.pulse(x.mean(axis=1))
        parts = temp / "stems"
        quick.split(x, parts)
    else:
        master = temp / "input.wav"
        sf.write(master, x, SR, subtype="FLOAT")
        run_model(config.TORCH_PY, [config.RUNNERS / "beats.py", master, temp / "beats.json"], temp, "tracking beats")
        beat = read_json(temp / "beats.json")
        parts = temp / "htdemucs_6s"
        run_model(
            config.TORCH_PY,
            [
                "-m",
                "demucs",
                "-n",
                "htdemucs_6s",
                "--segment",
                "7",
                "--shifts",
                "0",
                "--float32",
                "-o",
                temp,
                "--filename",
                "{stem}.{ext}",
                master,
            ],
            temp,
            "separating instruments",
        )
    return _observations(x, beat, parts)


def _observations(x, beat, parts):
    grid = np.asarray(beat["beats"])
    gaps = np.diff(grid)
    gaps = gaps[(gaps > 0.24) & (gaps < 1.3)]
    if len(gaps) < 3:
        raise ValueError("No clear beat grid. Use beat-led music or try the full analysis.")
    # Use an integer BPM in LMMS but absolute frame positions for every event.
    # This avoids accumulating timing error from the rounded tempo.
    median = np.median(gaps)
    bpm = int(round(60 / np.mean(gaps[abs(gaps - median) < 0.20 * median])))
    anchors = np.rint(np.array(beat.get("downbeats", [])) * 48 * bpm / 60).astype(int)
    stems = {}
    for role in ROLES:
        path = parts / (role + ".wav")
        if path.is_file():
            y = rebuild._load(path)
            if np.std(y) > 0.022 * np.std(x):
                stems[role] = y
    return x, stems, bpm, anchors


def _lines(stems, bpm):
    lines = []
    for role, y in stems.items():
        if role == "vocals":
            continue
        log("-> extracting " + role)
        new = transcribe.percussion(y, bpm) if role == "drums" else transcribe.pitched(y, role, ROLES[role], bpm)
        lines.extend(new)
    if "vocals" in stems:
        log("-> learning vocal articulations")
        # Keep a MIDI channel for the consonants and one for each distinct tone.
        voice_limit = max(1, min(5, 15 - len(lines)))
        lines[:0] = list(transcribe.pitched(stems["vocals"], "vocals", ROLES["vocals"], bpm, voice_limit=voice_limit))
    return lines


def _bounce(root, temp, label, length):
    path = temp / (label + ".mmp")
    playable._save(path, root)
    last = max(
        int(p.get("pos")) + int(k.get("pos")) + int(k.get("len"))
        for p in root.iter("pattern")
        for k in p.findall("note")
    )
    expected = min(length, round(last * SR * 60 / (48 * float(root.find("head").get("bpm")))))
    for _ in range(2):
        wav = li.render_mix(path, temp / (label + ".wav"))
        if wav:
            y = rebuild._load(wav)
            if len(y) + SR * 0.08 >= expected and np.isfinite(y).all() and np.max(abs(y)) > 1.0e-5:
                return np.pad(y, ((0, max(0, length - len(y))), (0, 0)))
    raise ValueError(f"LMMS did not complete the {label} render.")


def _peak(y):
    return max(
        float(np.max(abs(signal.resample_poly(y[max(0, j - 32) : j + 2 * SR + 32], 4, 1, axis=0))))
        for j in range(0, len(y), 2 * SR)
    )


def _compare(waves, offset, length):
    clips = []
    for y in waves:
        a = y[offset : offset + length].copy()
        if len(a) < SR * 0.5 or li.loudness(a, SR) is None:
            raise ValueError("No sound in a comparison excerpt.")
        a[:90] *= np.linspace(0, 1, 90)[:, None]
        a[-1200:] *= np.linspace(1, 0, 1200)[:, None]
        clips.append(a * 10 ** ((-15.5 - li.loudness(a, SR)) / 20))
    gain = min(1, 0.88 / max(_peak(a) for a in clips))
    clips = [a * gain for a in clips]
    pause = np.zeros((round((length / SR + 0.24) * 30) * (SR // 30) - length, 2), np.float32)
    return np.concatenate([clips[0], pause, clips[1], pause, clips[2], pause]), [li.loudness(a, SR) for a in clips]


def _make(src, folder, temp, fast, video):
    x, stems, bpm, beats = _analyze(src, temp, fast)
    return _arrange(src, folder, temp, fast, video, x, stems, bpm, beats)


def _arrange(src, folder, temp, fast, video, x, stems, bpm, beats):
    lines = _lines(stems, bpm)
    tick = SR * 60 / (48 * bpm)
    windows, line = _windows(lines, int(len(x) / tick), beats)
    del beats
    start = windows[0][0]
    offset = round(start * tick)
    length = min(len(x) - offset, round(HOOK * tick))
    log(f"-> measuring {len(lines)} synths at {bpm} BPM")
    gains = _calibrate(lines, bpm, windows, x, stems, temp)
    del stems
    for _ in range(4):
        root = _project(lines, bpm, gains)
        alt, edits = _variation(root, line.name, start)
        _guard(root, alt, line.name, start, edits)
        log(f"-> rendering both projects ({len(edits)} pitch edits on {line.name})")
        with ThreadPoolExecutor(max_workers=li.AUDITION_JOBS) as pool:
            prints = [
                pool.submit(_bounce, project, temp / label, label, len(x))
                for project, label in ((root, "Rebuilt"), (alt, "Melody"))
            ]
            y, z = [task.result() for task in prints]
        peaks = [_peak(y), _peak(z)]
        if max(peaks) < 0.92:
            break
        # Print again at reduced constant fader levels. Never process the master.
        gains *= 0.76 / max(peaks)
    else:
        raise ValueError("Could not render with safe headroom.")
    for label, wave, project in [("Rebuilt", y, root), ("Melody", z, alt)]:
        (temp / label / (label + ".mmp")).replace(folder / (label + ".mmp"))
        native_lmms.write_midi(project, folder / (label + ".mid"))
        rebuild._write_wave(folder / (label + ".wav"), wave)
    for i, voice in enumerate(lines, 1):
        playable._preset(folder / "Presets" / f"{i:02d} {voice.name}.xpf", voice.track)
    comparison, lufs = _compare((x, y, z), offset, length)
    rebuild._write_wave(folder / "Compare.wav", comparison)
    del z
    metrics, errors = audition.measure(x, y[: len(x)])
    section = slice(offset, offset + length)
    stride = len(comparison) / (3 * SR)
    with src.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    doc = dict(
        source_sha256=digest.hexdigest(),
        seconds=len(x) / SR,
        analysis="quick" if fast else "htdemucs_6s",
        bpm=bpm,
        notes=sum(len(voice.rows) for voice in lines),
        tracks=[
            dict(
                name=voice.name,
                role=voice.role,
                synth=voice.track.find(".//instrument").get("name"),
                notes=len(voice.rows),
                fader=float(g),
            )
            for voice, g in zip(lines, gains)
        ],
        edit=dict(track=line.name, units=["onset_ticks_48ppq", "from_midi", "to_midi"], changes=edits),
        comparison=dict(
            offset=offset / SR, length=length / SR, source=0, rebuilt=stride, alternate=2 * stride, lufs=lufs
        ),
        reconstructed=metrics,
        phrase=audition.measure(x[section], y[section])[0],
        windows=audition.moments(errors, len(x) / SR),
        peak_4x=peaks,
    )
    write_json(folder / "measurements.json", doc)
    write_text(
        folder / "Read me.txt",
        f"""Open Rebuilt.mmp in LMMS. Jump to {offset / SR:.2f} seconds and open the {line.name} piano roll.
Melody.mmp changes {len(edits)} pitches there. Both sessions have the same mix and patches.
Numbered Voice tracks share the sung line. Each note lives on just one of these tracks.
Drag any Presets/*.xpf onto a blank project. Each carries its own instrument and effects.
The MIDI files preserve note timing and bends. Load the patches in track order to restore the sounds.

This is an instrumental transcription. A Voice line plays an estimate of the sung melody.
Expect missed notes and different timbres, especially for lyrics, layered chords and busy drums.
The grid is {bpm} BPM in 4/4. Events keep the source timing even when the tempo drifts.
The ZIP contains the editable projects, MIDI, presets and this guide.
The local Compare files include a short excerpt of the input. Check rights before sharing.
""",
    )
    with ZipFile(folder / "Session.zip", "w", compression=ZIP_DEFLATED) as pack:
        for item in sorted(folder.rglob("*")):
            if item.suffix in (".mmp", ".mid", ".xpf", ".txt"):
                pack.write(item, item.relative_to(folder))
    if video:
        from . import remix_video

        log("-> drawing the comparison video")
        remix_video.write(folder, root, alt, comparison, start, length, line.name, len(edits))
    return doc


def write(src, folder, *, fast=False, video=True):
    """Build in isolation. A failed analysis never overwrites an existing session."""
    src, folder = Path(src).absolute(), Path(folder).absolute()
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir()) or folder.is_symlink()):
        raise ValueError(f"Choose an empty destination to preserve {folder}.")
    if not src.is_file():
        raise ValueError("Choose a local audio file.")
    if li.lmms_exe() is None:
        raise ValueError("LMMS is required. Set REA_AUDIO_LMMS to its executable.")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".remix-") as work:
        temp = Path(work)
        session = temp / "finished"
        session.mkdir()
        doc = _make(src, session, temp, fast, video)
        if folder.exists():
            folder.rmdir()
        publish_folder(session, folder)
    return doc
