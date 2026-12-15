"""The song's own sounds inside the LMMS project: one track per instrument the lab found.

lmms.py lays the project out; this module decides what each track SOUNDS like and proves it by
rendering with LMMS itself. Three ways to make an instrument's sound, all LMMS-native (no plugins):

  "sample"        Audio File Processor playing the hit the lab cut out of the song (sample.wav).
                  Drums and one-off sounds are always this: the real kick, the real snare.
  "synth"         TripleOscillator set from the rebuilt patch (patch.json): the measured single-cycle
                  wave (or saw / square / sine), unison spread over the three oscillators, the
                  low-pass + its envelope, the volume envelope. Every knob can be turned in LMMS.
  "synth-sample"  the rebuilt patch rendered by rea_audio.synth to one long note (7 unison voices,
                  drive, wavetable morph and all - things three oscillators cannot do) and played by
                  Audio File Processor. No audio from the song is in it.

The rebuild (instruments.rebuild: rea_audio.dsynth fitted to many hits) adds three more:
  "rebuilt"         TripleOscillator + filter / envelopes / Waveshaper set from the fitted params,
                    played at the level LMMS itself was checked at (rebuild.json "lmms_level")
  "rebuilt-sampler" Sf2 Player on the SoundFont of the fit's own key-by-key renders
  "rebuilt-hit"     the drum fit's one-shot (Audio File Processor; Kicker when it was verified)
  "rebuilt-kit"     the drum fit's one-shots as one Sf2 Player kit: round robins on keys that take
                    turns, velocity layers as velocity zones (kit_sound); plays wherever "rebuilt-hit" won
  "rebuilt-riser"   a riser as white noise through LMMS's filter, cutoff and level automated along the
                    curves fitted to the stem's noise (riser_fit)
Only sounds made by rea-audio PLAY; "sample" is the muted reference beside each rebuild. LIVE synths
("rebuilt", "synth") win over rendered audio within LIVE_MARGIN ear points (see choose()).

`stage()` sets the levels LMMS plays them at (each track <= HEADROOM_DB alone on its own mixer
channel, notes moved by the lag measured against the stem, sides narrowed to the stem's, parts that
explain nothing of their stem muted, the remake bus limiter at the master's loudness) and
`measure()` fails when any render clips. `plan()` pitch-checks the melody against its instrument's
stem (octave_check) and plays chords only where the song confirms them.

`audition()` puts every candidate of every instrument on its own track, has LMMS render each track
(`lmms rendertracks`), lines each render up with the song and scores it against the separated stem
where that instrument plays with rea_audio.ear (calibrated on a person's grades; the old log-mel
distance, onset F-measure at 30 ms and the level needed are kept beside it). The ear's pick wins; the result is cached in
work/lmms_sounds.json and lmms.py builds the project from it. Without that file (no lmms.exe, or
audition never ran) a default per kind is used and levels are left at unity.

Format facts, read from the LMMS v1.2.2 sources (github.com/LMMS/lmms, tag v1.2.2):
- audio_file_processor.cpp: <instrument name="audiofileprocessor"><audiofileprocessor src amp
  sframe eframe lframe looped reversed stutter interp/>. sframe / eframe are 0..1 shares of the file;
  amp is percent (0..500). SampleBuffer::play resamples by note frequency / 440 Hz, and a note's
  frequency is 440 * 2^((key - basenote) / 12), so the file plays at its own pitch on the track's
  `basenote` key. desiredReleaseFrames() = 128: a note cut short fades in 3 ms, no click.
- NotePlayHandle.cpp / MidiTime.h: a note with a NEGATIVE length is a "step note": its frame count
  is 0, so it lasts Instrument::beatLen() = the whole sample (getBeatLen). That is a one-shot: the
  drum rings out however short the step is. Pattern.cpp::checkType makes a clip whose notes are all
  step notes a Beat pattern (drawn as steps); 1.2.2 has no ensureBeatNotes(), so steps off the 16th
  grid survive loading.
- InstrumentTrack.cpp::processAudioBuffer: a note's `vol` is a LINEAR gain, vol / 100 (0..200).
- TripleOscillator.cpp: <tripleoscillator vol0..2 pan0..2 coarse0..2 finel0..2 finer0..2 phoffset0..2
  stphdetun0..2 wavetype0..2 modalgo1..3 userwavefile0..2/>. Oscillator.h: wavetype 0 sine,
  1 triangle, 2 saw, 3 square, 4 moog saw, 5 exponential, 6 white noise, 7 user wave; modalgo 2 =
  mix. coarse is semitones (-24..24) and DEFAULTS to -12 * osc index, so it is always written.
  finel / finer are cents (-100..100), separately for left and right: three oscillators give six
  detuned voices across the stereo field. SampleBuffer::userWaveSample reads the WHOLE file as one
  cycle (linear interpolation), so a 2048-sample single-cycle .wav is a wavetable oscillator.
- InstrumentSoundShaping.cpp: <eldata ftype fcut fres fwet> + <elvol/> <elcut/> <elres/>; ftype 0 =
  low-pass (12 dB), fcut 1..14000 Hz, fres = Q. The cutoff envelope ADDS 6000 Hz * level^2. The
  volume envelope multiplies by level^2 (so sustain 0.5 on the knob is -12 dB).
- EnvelopeAndLfoParameters.cpp: <el* pdel att hold dec sustain rel amt>; a time knob k lasts
  5 s * k^2 (k 0..2); the decay knob is multiplied by (1 - sustain) first; segments are straight lines.
- AudioPort.cpp: the track volume is applied to the summed notes per sample; AutomatableModel.cpp:
  a model written as a child element <vol value id/> can be driven by an <automationpattern>
  (<object id/>). That is the pump: the bass track's volume dips on every beat (LMMS 1.2.2 has no
  sidechain input on its compressors; the Peak Controller route needs a kick, and these drops have
  none). prog="1" = straight lines between points.
- RenderManager.cpp: `rendertracks` renders every UNMUTED instrument / sample track alone into
  <dir>/<n>_<track name>.wav; automation tracks stay active.
Not available in 1.2.2, so left out of the "synth" way: a pitch envelope / glide, distortion before
the track volume, more than three oscillators, a wavetable that moves. "synth-sample" has them.
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .. import config
from ..util import read_json, write_json, write_wav
from . import midi

VERSION = 5          # 4: every playing track is made by rea-audio, picked by rea_audio.ear; 5: declicked renders, rebuilt patches at their LMMS level, live synths preferred
LEVELS_VERSION = 1   # work/lmms_levels.json (stage()): FX-channel trims, note shifts, widths, the bus limiter
TPQ = 48
KEY_OFFSET = 12
NUM_KEYS = 108
SR = 44100
ONSET_TOL = 0.030
HOW_WORDS = {"sample": "cut from the song, reference", "synth": "rebuilt synth", "synth-sample": "rebuilt synth, as a sample",
             "gm": "stand-in sound", "rebuilt": "rebuilt synth", "rebuilt-sampler": "rebuilt synth, recorded key by key",
             "rebuilt-hit": "rebuilt", "synth-hit": "rebuilt", "rebuilt-kit": "rebuilt, round robins",
             "rebuilt-riser": "rebuilt noise sweep", "rebuilt-v1": "rebuilt synth, previous fit"}
MELODIC_STEMS = ("other", "piano", "guitar", "vocals")
# roles that hold chords. A lead or a screech plays a line: chords borrowed from it are a guess the
# song does not confirm (the-sun-will-rise: the chord notes caught 12% of the lead's hits)
CHORD_ROLES = ("pad", "piano/keys", "guitar", "stab", "pluck", "organ", "strings", "keys")
CHORD_STEMS = ("piano", "guitar")
CHORD_STEM_DB = -15.0          # a chord stem confirms chords at this share of the mix (dB) or more ...
CHORD_STEM_BARS = 0.25         # ... over at least this share of the bars
RISER_ROLES = ("riser", "riser-FX", "sweep", "uplifter", "noise riser")
# what plays when nothing was auditioned: the first of these the part has. "sample" (audio cut from
# the song) is never in it: that is the muted reference beside the rebuild
PREFER = ("rebuilt", "rebuilt-sampler", "rebuilt-v1", "rebuilt-kit", "rebuilt-hit", "rebuilt-riser", "synth", "synth-hit", "synth-sample")
LIVE = ("rebuilt", "rebuilt-v1", "synth", "rebuilt-riser")
# the TripleOscillator ways of playing a many-note fit: the current fit, and the fit it replaced (kept as
# a candidate the audition and the grade page weigh against it; rebuild.json "previous")
TOSC = ("rebuilt", "rebuilt-v1")    # sounds LMMS synthesises live (knobs turnable); the rest are audio rea-audio rendered
LIVE_MARGIN = 5.0              # ear points a live synth may trail a rendered sound by and still play (see choose())
KEEP_GRADE = 4                 # a sound a person graded this high keeps playing whatever the ear predicts
DROP_GRADE = 2                 # ... and one graded this low never wins while there is another
MAX_RENDER_S = 8.0
AUDITION_GAIN = 0.3            # candidates are rendered this quiet so stacked notes never clip the render
AUDITION_JOBS = 2              # LMMS processes rendering at once
LMMS_CORES = 3                 # CPU cores one LMMS process may run on (its mixer starts a thread per core)
CLIP = 0.999                   # a sample at or above this (float render) is a clipped sample
HEADROOM_DB = -6.0             # every track peaks at or under this in its own render (stage())
DEFAULT_TRIM = 0.4             # a track's mixer-channel fader before stage() measured it: the old projects played every
#                                track at mastervol 80; 80% x 0.5 = 0.4 is the same sound exactly 6.02 dB down (a power
#                                of two in float: a track that is not changed renders bit for bit as the old one / 2)
LIMIT_DB = -1.0                # the remake bus limiter's ceiling
LIMITER = ("fast_lookahead_limiter_1913", "fastLookaheadLimiter")   # SWH's LADSPA limiter, shipped with LMMS 1.2.2 (loads headless;
#                                measured: it delays what goes through it by ~5 ms and LMMS 1.2 has no delay compensation)
LIMIT_RETURN = 0.2             # LU of loudness the last dB of limiter input gain must still buy (stage())
VOL_CEIL = 190.0               # a track volume that automation drives stays at or under this (LMMS's knob ends at 200)
RANK_ONSET_DB = 12.0           # see rank()
EXE_CANDIDATES = ("C:/Program Files/LMMS/lmms.exe", "C:/Program Files (x86)/LMMS/lmms.exe",
                  "D:/cache/tools/lmms-1.2.2/lmms.exe")


def lmms_exe() -> Path | None:
    for c in (os.environ.get("REA_AUDIO_LMMS", ""),) + EXE_CANDIDATES + (shutil.which("lmms"),):
        if c and Path(c).is_file():
            return Path(c).absolute()
    return None


# ------------------------------------------------------------------------------------------ parts

def patterns_of(track: dict, out: Path) -> dict:
    """track["patterns"], else the cache the pattern layer wrote (work/patterns.json)."""
    pats = track.get("patterns")
    if pats:
        return pats
    return (read_json(Path(out) / "work" / "patterns.json") or {}).get("patterns") or {}


def lab_of(out: Path) -> list[dict]:
    out = Path(out)
    for p in (out / "work" / "instruments.json", out / "remake" / "instruments" / "instruments.json"):
        lab = read_json(p)
        if lab and lab.get("instruments"):
            return lab["instruments"]
    return []


def _midi_of(hz: float | None) -> float | None:
    return 69.0 + 12.0 * math.log2(hz / 440.0) if hz and hz > 0 else None


def load_parts(track: dict, out: Path, patch_root: Path | None = None) -> list[dict]:
    """One part per lab instrument that has notes to play and a sample on disk:
    {id, name, role, kind, stem, notes, ducks, sample, seconds, patch, root (MIDI pitch of the sample)}.
    `patch_root`: a folder holding <id>/patch.json that is read before out/remake/instruments."""
    out = Path(out)
    pats = patterns_of(track, out)
    parts = []
    try:
        from .. import instruments
        rebuilt = instruments.rebuilt_of(out)
    except Exception:
        rebuilt = {}
    for inst in lab_of(out):
        iid = inst.get("id")
        p = pats.get(iid) or {}
        notes = p.get("realised_notes") or []
        rel = (inst.get("sample") or {}).get("sample")
        sample = out / rel if rel else None
        if not notes or sample is None or not sample.exists():
            continue
        patch = None
        for root in ([Path(patch_root)] if patch_root else []) + [out / "remake" / "instruments"]:
            patch = read_json(root / iid / "patch.json")
            if patch:
                break
        kind = p.get("kind") or "unpitched"
        root_hz = (patch or {}).get("f0_hz") if (patch or {}).get("type") == "tonal" else None
        root_hz = root_hz or (inst.get("pitch") or {}).get("hz")
        try:
            import soundfile as sf
            info = sf.info(str(sample))
            seconds = info.frames / info.samplerate
        except Exception:
            seconds = 0.3
        # the lab's own drum patch as a one-shot with no audio from the song in it: recreated_synth.wav
        # when recreated.wav is a hybrid (it then starts with the real transient), else recreated.wav
        rec = inst.get("recreation") or {}
        hit = None
        if patch and kind != "pitched":
            for name in (("recreated_synth.wav",) if rec.get("hybrid") else ("recreated.wav",)):
                if (sample.parent / name).exists():
                    hit = sample.parent / name
        rb = rebuilt.get(iid)
        parts.append({"id": iid, "name": p.get("name") or iid, "role": inst.get("role"), "kind": kind,
                      "stem": inst.get("stem"), "notes": notes, "ducks": p.get("ducks") or [], "sample": sample,
                      "seconds": seconds, "patch": patch, "root": _midi_of(root_hz), "synth_hit": hit,
                      "rebuild": dict(rb, folder=out / rb["dir"]) if rb else None})
    return parts


# ------------------------------------------------------------------------------------------ sounds

def _attack_share(path: Path) -> float:
    """Where the hit starts inside the sample file, as a share of the file (AFP's start point), so a
    note on the grid sounds on the grid and not after the sample's lead-in. Only a lead-in of up to
    60 ms on a sound shorter than a second is skipped: a riser or a swell has no attack to find."""
    try:
        import soundfile as sf
        from .. import synth
        y, sr = sf.read(str(path), dtype="float32", always_2d=True)
        if len(y) > sr:
            return 0.0
        i = max(0, int(synth.onset(y.mean(axis=1), sr)) - int(0.002 * sr))
        return round(i / max(len(y), 1), 6) if i <= 0.06 * sr else 0.0
    except Exception:
        return 0.0


def _seconds(p: Path) -> float:
    import soundfile as sf
    try:
        info = sf.info(str(p))
        return info.frames / info.samplerate
    except Exception:
        return 0.5


def sample_sound(part: dict) -> dict:
    return {"how": "sample", "src": part["sample"], "base": part["root"] if part["kind"] == "pitched" else None,
            "start": _attack_share(part["sample"]), "oneshot": part["kind"] != "pitched", "release_ms": 30.0,
            "seconds": part["seconds"]}


def _tonal(part: dict) -> dict | None:
    p = part.get("patch")
    return p if p and p.get("type") == "tonal" else None


HELPER_DIR: Path | None = None      # tests point this at scratch so building from a real breakdown writes nothing into it


def lmms_dir(out: Path) -> Path:
    """Where the helper audio of a project goes (single cycles, rendered notes): out/remake/lmms."""
    return Path(HELPER_DIR) if HELPER_DIR else Path(out) / "remake" / "lmms"


def _tag(*what) -> str:
    """Eight hex digits naming what a helper file was made from: another patch makes another file,
    so a project written earlier keeps playing the audio it was built with."""
    return hashlib.sha256(repr(what).encode()).hexdigest()[:8]


def wavetable_file(part: dict, out: Path) -> Path | None:
    """The patch's measured single cycle as a 2048-sample .wav under remake/lmms/ (TripleOscillator's
    user wave). None when the patch has no wavetable."""
    patch = _tonal(part)
    wt = (patch or {}).get("wavetable")
    if not wt or int(round(patch.get("wave", 0))) != 3:
        return None
    from .. import synth
    p = lmms_dir(out) / f"{part['id']}-cycle-{_tag(wt)}.wav"
    if not p.exists():
        write_wav(p, synth.wavetable_cycle(wt), SR)
    return p


def synth_sound(part: dict, out: Path) -> dict | None:
    patch = _tonal(part)
    if not patch:
        return None
    return {"how": "synth", "patch": patch, "wavetable": wavetable_file(part, out), "oneshot": False}


def synth_sample_sound(part: dict, out: Path, notes: list[dict], tag: str = "") -> dict | None:
    """The rebuilt patch rendered as ONE held note at the median pitch of `notes`, long enough for the
    longest of them, stereo (the unison voices spread left to right)."""
    patch = _tonal(part)
    if not patch or not notes:
        return None
    from .. import synth
    pitches = sorted(int(n["pitch"]) for n in notes)
    center = pitches[len(pitches) // 2]
    longest = float(np.percentile([n["end"] - n["start"] for n in notes], 98))
    up = max(0, pitches[-1] - center)
    secs = min(MAX_RENDER_S, max(0.4, longest * 2 ** (up / 12) + 0.25))
    held = dict(patch, f0_hz=440.0 * 2 ** ((center - 69) / 12), length_ms=secs * 1000.0, gate_ms=0.0, tail_db=-60.0,
                release_ms=20.0)
    p = lmms_dir(out) / f"{part['id']}{tag}-note-{_tag(sorted(held.items(), key=str))}.wav"
    if not p.exists():
        write_wav(p, synth.render(held, SR, stereo=True), SR)
    return {"how": "synth-sample", "src": p, "base": float(center), "start": 0.0, "oneshot": False,
            "release_ms": float(patch.get("release_ms") or 60.0), "seconds": secs}


def rebuilt_sounds(part: dict) -> dict[str, dict]:
    """The ways the differentiable rebuild (instruments.rebuild) can play this part:
    "rebuilt"          pitched: TripleOscillator + LMMS's filter / envelopes / Waveshaper set from the
                       fitted params (dsynth.pitched.lmms_track); every knob can be turned in LMMS
    "rebuilt-sampler"  pitched: Sf2 Player on the SoundFont of our own key-by-key renders (what three
                       oscillators cannot do is in the audio: pitch envelope, key tracking, 7 voices)
    "rebuilt-hit"      drums: Audio File Processor (or Kicker, when dsynth.drums verified that it
                       matches) on the rendered one-shot, hardest layer
    A pitched patch that pumps carries its measured level-over-a-beat curve ("pump")."""
    rb = part.get("rebuild")
    if not rb:
        return {}
    folder = Path(rb["folder"])
    out_root = folder.parents[3]
    params = read_json(folder / "params.json") or {}
    opts: dict[str, dict] = {}
    # a pitched rebuild of a part the pattern layer reads as drum hits (dragonborn's "pitched kick
    # tail": its notes carry a drum key, 35, not the 49 Hz it rings at) plays those hits retuned to
    # the pitch the lab measured, each held until the next hit or the rebuild's own note length
    retune = part.get("root") if rb["kind"] == "pitched" and part["kind"] != "pitched" else None
    if rb["kind"] == "pitched" and (part["kind"] == "pitched" or retune is not None):
        post = float(params.get("post_mix") or 0) > 0.05 and float(params.get("post_drive_db") or 0) > 1.0
        more = {}
        if retune is not None:
            note = out_root / ((rb.get("files") or {}).get("note") or "-")
            more = {"retune": float(retune), "hold_s": _seconds(note) if note.is_file() else 0.5}
        if (folder / "cycle.wav").exists():
            opts["rebuilt"] = {"how": "rebuilt", "params": params, "folder": folder, "oneshot": False,
                               "law": "flat" if post else "level", "pump": params.get("pump"),
                               "level": float(rb.get("lmms_level") or 10 ** (float(params.get("level_db") or 0.0) / 20)), **more}
        prev = rb.get("previous") or {}
        pf = out_root / prev["dir"] if prev.get("dir") else None
        if pf is not None and (pf / "cycle.wav").exists() and (pf / "params.json").exists():
            pp = read_json(pf / "params.json") or {}
            ppost = float(pp.get("post_mix") or 0) > 0.05 and float(pp.get("post_drive_db") or 0) > 1.0
            opts["rebuilt-v1"] = {"how": "rebuilt-v1", "params": pp, "folder": pf, "oneshot": False,
                                  "law": "flat" if ppost else "level", "pump": pp.get("pump"),
                                  "level": float(prev.get("lmms_level") or 10 ** (float(pp.get("level_db") or 0.0) / 20)), **more}
        sf = (rb.get("files") or {}).get("sf2")
        if sf and (out_root / sf).exists():
            opts["rebuilt-sampler"] = {"how": "rebuilt-sampler", "sf2": out_root / sf, "oneshot": False, "law": "sf2",
                                       "pump": params.get("pump"), **more}
    elif rb["kind"] == "drum" and part["kind"] != "pitched":
        shot = (rb.get("files") or {}).get("oneshot")
        if shot and (out_root / shot).exists():
            src = out_root / shot
            opts["rebuilt-hit"] = {"how": "rebuilt-hit", "src": src, "base": None, "start": _attack_share(src), "oneshot": True,
                                   "kicker": (rb.get("lmms") or {}).get("kicker")}
            kit = kit_sound(part["id"], src.parent, out_root)
            if kit:
                opts["rebuilt-kit"] = kit
    return opts


# ------------------------------------------------------------------------------------------ riser

RISER_HOP_S = 0.02             # one automation point per this much of the sweep
RISER_BANDS = 25.0 * 2 ** (np.arange(0, 30) / 3.0)          # third-octave edges the sweep is fitted on
RISER_FTYPES = {"0": "low-pass", "2": "band-pass"}          # LMMS filter types tried (BasicFilters.h: LowPass, BandPass_CSG)


def _biquad_power(ftype: str, fc: float, q: float, f: np.ndarray, sr: int) -> np.ndarray:
    """|H(f)|^2 of LMMS's 2-pole filter (BasicFilters.h uses the RBJ cookbook biquads)."""
    w0 = 2 * math.pi * min(fc, 0.49 * sr) / sr
    al = math.sin(w0) / (2 * q)
    c = math.cos(w0)
    if ftype == "0":
        b = [(1 - c) / 2, 1 - c, (1 - c) / 2]
    else:                                   # band-pass, constant skirt gain (peak gain = Q)
        b = [q * al, 0.0, -q * al]
    a = [1 + al, -2 * c, 1 - al]
    z = np.exp(-1j * 2 * math.pi * f / sr)
    h = (b[0] + b[1] * z + b[2] * z * z) / (a[0] + a[1] * z + a[2] * z * z)
    return np.abs(h) ** 2


def riser_fit(y: np.ndarray, sr: int, spans: list[tuple[float, float]]) -> dict | None:
    """Fit an LMMS noise sweep to the noise in the stem over each span (song seconds): the stem's
    STFT minus what HPSS calls harmonic or percussive (margin 2: a held lead and the drums stay out),
    in third-octave bands; per frame, white noise through LMMS's low-pass or band-pass at the cutoff
    whose band shape fits best (level-free), and the level that is left. One filter type and Q for
    the whole sound. Returns {ftype, q, segments: [{start, end, points: [(t, cutoff Hz, dB under the
    loudest)]}], rms: [stem noise RMS per span], fit_db (mean band error), centroid_r}."""
    import librosa
    n_fft, hop = 2048, 512
    f = np.fft.rfftfreq(n_fft, 1.0 / sr)
    edges = RISER_BANDS[RISER_BANDS < min(14000.0, 0.45 * sr)]
    band_of = np.digitize(f, edges) - 1
    nb = len(edges) - 1
    grid = 150.0 * 2 ** (np.arange(0, 64) / 9.0)
    grid = grid[grid <= 14000.0]
    frames = []
    for a, b in spans:
        i0, i1 = max(0, int((a - 0.05) * sr)), min(len(y), int((b + 0.05) * sr))
        if i1 - i0 < n_fft * 2:
            return None
        S = librosa.stft(y[i0:i1].astype(np.float32), n_fft=n_fft, hop_length=hop)
        H, P = librosa.decompose.hpss(np.abs(S), margin=2.0)
        R = np.maximum(np.abs(S) - H - P, 0.0) ** 2
        B = np.array([R[band_of == k].sum(axis=0) for k in range(nb)])          # bands x frames
        t = (i0 + np.arange(R.shape[1]) * hop) / sr
        keep = (t >= a) & (t <= b)
        resid = librosa.istft(np.maximum(np.abs(S) - H - P, 0.0) * np.exp(1j * np.angle(S)), hop_length=hop, length=i1 - i0)
        ra, rb = int((a * sr) - i0), int((b * sr) - i0)
        frames.append((t[keep], B[:, keep], float(np.sqrt(np.mean(resid[ra:rb] ** 2)) + 1e-12)))
    best = None
    for ftype in RISER_FTYPES:
        for q in (0.7, 1.4, 2.8):
            model = np.array([[_biquad_power(ftype, fc, q, f, sr)[band_of == k].sum() for k in range(nb)] for fc in grid])
            Md = 10 * np.log10(model + 1e-20)                                      # grid x bands
            err, picks = 0.0, []
            for _, B, _ in frames:
                Td = 10 * np.log10(B + 1e-20)
                for j in range(Td.shape[1]):
                    w = Td[:, j] > Td[:, j].max() - 30.0
                    d = Td[None, w, j] - Md[:, w]
                    e = np.mean((d - d.mean(axis=1, keepdims=True)) ** 2, axis=1)
                    k = int(np.argmin(e))
                    err += float(e[k])
                    picks.append((k, float(np.mean(d[k]))))
            if best is None or err < best[0]:
                best = (err, ftype, q, picks)
    err, ftype, q, picks = best
    segs, i = [], 0
    allc, allt = [], []
    for (t, B, rms), (a, b) in zip(frames, spans):
        n = B.shape[1]
        k = np.array([p[0] for p in picks[i:i + n]], float)
        g = np.array([p[1] for p in picks[i:i + n]])
        i += n
        k = np.round(np.convolve(np.r_[k[:2], k, k[-2:]], np.ones(5) / 5, mode="valid"))      # no zipper
        fc = grid[k.astype(int)]
        g = g - g.max()
        step = max(1, int(round(RISER_HOP_S * sr / hop)))
        pts = [(float(t[j]), round(float(fc[j]), 1), round(float(max(-40.0, g[j])), 2)) for j in range(0, n, step)]
        segs.append({"start": float(a), "end": float(b), "points": pts})
        cen = (B * np.sqrt(edges[:-1] * edges[1:])[:, None]).sum(0) / (B.sum(0) + 1e-20)
        allc += list(np.log2(cen)); allt += list(np.log2(fc))
    r = float(np.corrcoef(allc, allt)[0, 1]) if np.std(allc) > 0 and np.std(allt) > 0 else 0.0
    return {"ftype": ftype, "q": q, "segments": segs, "rms": [fr[2] for fr in frames],
            "fit_db": round(math.sqrt(err / max(1, len(picks))), 2), "centroid_r": round(r, 3)}


def riser_sound(part: dict, out: Path) -> dict | None:
    """The riser rebuilt INSIDE LMMS: white noise (TripleOscillator) through LMMS's filter, its cutoff
    and the track volume automated along the curves riser_fit measured in the stem at each of the
    part's notes. Cached under remake/lmms/ by what it was fitted on."""
    notes = [n for n in part["notes"] if n["end"] - n["start"] >= 0.2]
    if not notes:
        return None
    stem = Path(out) / "work" / "stems" / f"{part['stem']}.wav"
    if not stem.exists():
        return None
    spans = [(float(n["start"]), float(n["end"])) for n in notes]
    p = lmms_dir(out) / f"{part['id']}-riser-{_tag(spans, stem.stat().st_size, int(stem.stat().st_mtime), RISER_HOP_S)}.json"
    fit = read_json(p)
    if not fit:
        import soundfile as sf
        y, sr = sf.read(str(stem), dtype="float32", always_2d=True)
        fit = riser_fit(y.mean(axis=1), sr, spans)
        if not fit:
            return None
        write_json(p, fit)
    return {"how": "rebuilt-riser", "riser": fit, "oneshot": False, "law": "level", "base": None}


def riser_osc(vol: float) -> ET.Element:
    """TripleOscillator: oscillator 1 white noise (Oscillator.h wavetype 6), the other two silent."""
    a = {}
    for i in range(3):
        a.update({f"vol{i}": _f(vol if i == 0 else 0.0, 2), f"pan{i}": "0", f"coarse{i}": "0", f"finel{i}": "0", f"finer{i}": "0",
                  f"phoffset{i}": "0", f"stphdetun{i}": "0", f"wavetype{i}": "6" if i == 0 else "0", f"modalgo{i + 1}": "2",
                  f"userwavefile{i}": ""})
    inst = ET.Element("instrument", {"name": "tripleoscillator"})
    ET.SubElement(inst, "tripleoscillator", a)
    return inst


def riser_eldata(fit: dict) -> ET.Element:
    """The filter the sweep moves (its cutoff starts where the first fitted point is) and a flat
    volume envelope (the level is automated, a 30 ms release ends it)."""
    first = fit["segments"][0]["points"][0][1] if fit.get("segments") else 1000.0
    el = eldata(_env("elvol", sustain=1.0, rel=_knob(0.03), amt=1.0), None, first, fit.get("q", 0.7))
    el.set("ftype", str(fit.get("ftype", "0")))
    return el


def sound_automation(sound: dict, clock: midi.Clock, vol: float) -> list[tuple[str, str, list]]:
    """The automation a sound brings itself: [(model "fcut" | "vol", label, [(start tick, end tick,
    [(tick, value)])])]. A rebuilt riser: its filter sweep and its level, one pattern per note.
    Volume points never pass VOL_CEIL, cutoffs stay in LMMS's 1..14000 Hz."""
    fit = sound.get("riser") if sound.get("how") == "rebuilt-riser" else None
    if not fit:
        return []
    tick = lambda t: int(round(clock.tick(t) * TPQ / midi.PPQ))
    cut, lev = [], []
    for s in fit["segments"]:
        pts = [(max(0, tick(t)), fc, db) for t, fc, db in s["points"]]
        a, b = pts[0][0], max(pts[-1][0], tick(s["end"]))
        seen, pc, pl = set(), [], []
        for k, fc, db in pts:
            if k in seen:
                continue
            seen.add(k)
            pc.append((k, round(min(14000.0, max(1.0, fc)), 1)))
            pl.append((k, round(min(VOL_CEIL, vol * 10 ** (db / 20.0)), 2)))
        cut.append((a, b, pc))
        lev.append((a, b, pl))
    return [("fcut", "filter sweep (fitted to the song)", cut), ("vol", "level (fitted to the song)", lev)]


# ------------------------------------------------------------------------------------------ round robins

KIT_KEY = 48                   # LMMS key of the first round robin (MIDI 60); the next ones take the keys above it
KIT_SF2_LEVEL = 0.5143         # measured (LMMS 1.2.2, 2026-12-12): the Sf2 Player at gain 1 plays a sample at velocity 126
#                                0.5143 x as loud as the Audio File Processor plays it at note volume 100
KIT_CAL = (127.0 / 112.0) ** 2 / KIT_SF2_LEVEL      # Sf2 gain that plays velocity v as loud as AFP plays note_vol(v)
KIT_LAYERS = ((1, 42), (43, 85), (86, 127))           # velocity ranges of the soft / mid / hard layers (as in the rebuilt .sfz)


def _kit_files(folder: Path, iid: str) -> dict[int, list[Path]]:
    """{layer: [round robin files]} of a drum rebuild's one-shot folder (<id>_v<layer>_rr<n>.wav)."""
    import re
    got: dict[int, list[tuple[int, Path]]] = {}
    for f in Path(folder).glob(f"{iid}_v*_rr*.wav"):
        m = re.fullmatch(re.escape(iid) + r"_v(\d+)_rr(\d+)\.wav", f.name)
        if m:
            got.setdefault(int(m.group(1)), []).append((int(m.group(2)), f))
    return {k: [f for _, f in sorted(v)] for k, v in sorted(got.items())}


def kit_velocity(v: int) -> int:
    """The MIDI velocity the Sf2 Player sends for a pattern velocity v under the "kit" law
    (Note::midiVelocity: vol * 63 / 100, vol = note_vol(v, "kit"))."""
    return min(127, note_vol(v, "kit") * 63 // 100)


def kit_sound(iid: str, folder: Path, out_root: Path) -> dict | None:
    """The drum rebuild's one-shots as ONE Sf2 Player instrument: round robin n on key KIT_KEY + n - 1
    (rows() deals the notes over them in turn) and the velocity layers as velocity zones, so every hit
    picks its own one-shot inside LMMS. Soft layers are brought to the hard layer's level first: the
    note's velocity already sets how loud a hit is (the same law as the single-file track), the layer
    only changes its colour. None when there is only one file."""
    files = _kit_files(folder, iid)
    if sum(len(v) for v in files.values()) < 2:
        return None
    import soundfile as sf
    from ..dsynth import sf2
    layers = sorted(files)
    n_rr = max(len(v) for v in files.values())
    keys = [KIT_KEY + i for i in range(n_rr)]
    sig = _tag(iid, [(f.name, f.stat().st_size, int(f.stat().st_mtime)) for v in files.values() for f in v], KIT_LAYERS, KIT_KEY)
    p = lmms_dir(out_root) / f"{iid}-kit-{sig}.sf2"
    loud = lambda y: float(np.sqrt(np.mean(y.astype(np.float64) ** 2)) + 1e-12)
    audio = {L: [sf.read(str(f), dtype="float32", always_2d=True) for f in files[L]] for L in layers}
    ref = np.mean([loud(y) for y, _ in audio[layers[-1]]])
    seconds = max(len(y) / sr for v in audio.values() for y, sr in v)
    if not p.exists():
        zones = []
        bounds = KIT_LAYERS[-len(layers):] if len(layers) <= len(KIT_LAYERS) else [(1, 127)] * len(layers)
        for L, (lo, hi) in zip(layers, bounds):
            ys = audio[L]
            g = ref / np.mean([loud(y) for y, _ in ys])
            g = min(g, 0.999 / max(float(np.abs(y).max()) for y, _ in ys))
            for r, key in enumerate(keys):
                y, sr = ys[r % len(ys)]
                zones.append({"key": key + KEY_OFFSET, "lokey": key + KEY_OFFSET, "hikey": key + KEY_OFFSET,
                              "lovel": 0 if L == layers[0] else kit_velocity(lo - 1) + 1,
                              "hivel": 127 if L == layers[-1] else kit_velocity(hi), "wav": (y * g, sr)})
        sf2.write(p, iid, zones, release_s=0.03)
    return {"how": "rebuilt-kit", "sf2": p, "oneshot": False, "law": "kit", "base": None,
            "kit": {"keys": keys, "seconds": round(seconds, 4), "layers": len(layers), "round_robins": n_rr}}


def octave_split(sound: dict, notes: list[dict]) -> list[tuple[dict, list[dict], str | None]]:
    """[(sound, its notes, a label for the track name or None)]: a TOSC sound whose fit wrote one
    band-limited cycle per octave of keys (dsynth.pitched.octave_cycles; fit.json made.cycles beside
    params.json) is played by one track per octave, each on its own octave's cycle, so every note keeps
    every partial LMMS can play without aliasing (cycle.wav alone is cut for the part's TOP note: on
    the-sun-will-rise's lead that left 13 harmonics on every note). lmms.build puts those tracks on one
    mixer channel and one pump; render_many sums their renders. Anything else: one track, unchanged.
    Not for a patch that pumps on its own (params pump: one volume to automate) or a retuned drum part.
    Measured side effect: LMMS 1.2.2 starts a note's oscillators at another phase when its neighbours
    sit on another track, so detuned unison voices beat at other moments than on one track (the level
    per 100 ms moved up to 1.7 dB on a 3-voice 9-cent test bass; with one voice under 1 dB)."""
    if sound.get("how") not in TOSC or sound.get("retune") is not None or (sound.get("params") or {}).get("pump") or not notes:
        return [(sound, notes, None)]
    from ..dsynth import pitched
    cyc = pitched.octave_cycles(Path(sound["folder"]))
    if not cyc:
        return [(sound, notes, None)]
    got, used = [], set()
    for c in cyc:
        lo, hi = int(c["keys"][0]), int(c["keys"][1])
        ns = [n for n in notes if lo <= int(round(float(n["pitch"]))) <= hi]
        if ns:
            got.append((dict(sound, cycle=Path(sound["folder"]) / c["file"]), ns, f"keys {lo}-{hi}"))
            used.update(id(n) for n in ns)
    rest = [n for n in notes if id(n) not in used]
    if rest:                                   # keys the fit never cut a cycle for: cycle.wav (cut for the top note)
        got.append((sound, rest, "other keys"))
    if len(got) == 1:
        return [(got[0][0], notes, None)]
    return got


FIT_NAME_S = 0.06              # a note takes the fit's octave name from a fitted hit starting this close to it


def fit_named(notes: list[dict], sound: dict) -> list[dict]:
    """The notes named the way the fit that plays them names its own (dsynth.pitched octave_layers:
    a lead stacked in octaves is named by its LOUDEST layer and its wave carries the layer under it, so
    the patch sounds right only on notes named that way). Each note with a fitted hit (rebuilt/
    notes.json) starting within FIT_NAME_S that is the same note one or two octaves away takes the
    hit's octave; every other note is left alone. A fit that renamed nothing: the notes unchanged."""
    how = sound.get("how")
    if how in TOSC:
        folder = Path(sound["folder"])
    elif how == "rebuilt-sampler" and sound.get("sf2"):
        folder = Path(sound["sf2"]).parent
    else:
        return notes
    lay = (((read_json(folder / "params.json") or {}).get("fit") or {}).get("octave_layers") or {})
    if not (int(lay.get("moved_up") or 0) + int(lay.get("moved_down") or 0)):
        return notes
    hits = sorted(((float(h["t"]), int(h["midi"])) for h in (read_json(folder / "notes.json") or {}).get("notes") or []
                   if h.get("midi") is not None), key=lambda x: x[0])
    if not hits:
        return notes
    ts = np.array([h[0] for h in hits])
    out_ = []
    for n in notes:
        p = int(round(float(n["pitch"])))
        i = int(np.searchsorted(ts, float(n["start"])))
        near = [hits[j] for j in (i - 1, i, i + 1) if 0 <= j < len(hits) and abs(hits[j][0] - float(n["start"])) <= FIT_NAME_S]
        m = next((h[1] for h in sorted(near, key=lambda h: abs(h[0] - float(n["start"])))
                  if h[1] != p and (h[1] - p) % 12 == 0 and abs(h[1] - p) <= 24), None)
        out_.append(dict(n, pitch=m, fit_named_from=p) if m is not None else n)
    return out_


def options(part: dict, out: Path) -> dict[str, dict]:
    """Every way this part can sound, by name. "sample" (the hit cut from the song) is the reference;
    everything else is made by rea-audio."""
    opts = {"sample": sample_sound(part)}
    opts.update(rebuilt_sounds(part))
    if part["kind"] == "pitched":
        for s in (synth_sound(part, out), synth_sample_sound(part, out, part["notes"])):
            if s:
                opts[s["how"]] = s
    elif part.get("synth_hit"):
        src = part["synth_hit"]
        opts["synth-hit"] = {"how": "synth-hit", "src": src, "base": None, "start": _attack_share(src), "oneshot": True}
    if part.get("role") in RISER_ROLES and part["kind"] != "pitched":
        try:
            s = riser_sound(part, out)
        except Exception:
            s = None
        if s:
            opts["rebuilt-riser"] = s
    return opts


def playing(opts: dict[str, dict], how: str | None = None) -> dict | None:
    """The sound that plays: `how` when the part has it and it is made by rea-audio, else the first
    of PREFER. None: the part has only its cut sample (it then gets no playing track)."""
    if how and how != "sample" and how in opts:
        return opts[how]
    return next((opts[h] for h in PREFER if h in opts), None)


def pump_ducks(sound: dict, ducks: list[dict], notes: list[dict]) -> list[dict]:
    """The pump of a rebuilt patch in the pattern layer's `ducks` form: the curve the fit measured
    (and fitted the patch around), over the stretches where the pattern layer found the part
    pumping - else wherever its notes are."""
    pump = sound.get("pump")
    if not pump or not pump.get("curve_db") or not notes:
        return ducks
    spans = [(d["start"], d["end"]) for d in ducks] or [(min(n["start"] for n in notes), max(n["end"] for n in notes))]
    curve = [round(float(v), 1) for v in pump["curve_db"]]
    return [{"start": a, "end": b, "depth_db": round(float(pump.get("depth_db") or -min(curve)), 1), "profile_db": curve,
             "by": "measured by the rebuild's fit"} for a, b in spans]


# ------------------------------------------------------------------------------------------ XML

def _f(x: float, nd: int = 4) -> str:
    s = f"{float(x):.{nd}f}".rstrip("0").rstrip(".")
    return s if s not in ("", "-0") else "0"


def _knob(seconds: float) -> float:
    """Envelope time knob for a segment of `seconds` (EnvelopeAndLfoParameters: 5 s * knob^2)."""
    return min(2.0, math.sqrt(max(seconds, 0.0) / 5.0))


def _env(tag: str, att=0.0, dec=0.0, sustain=1.0, rel=0.0, amt=0.0, hold=0.0) -> ET.Element:
    return ET.Element(tag, {"pdel": "0", "att": _f(att), "hold": _f(hold), "dec": _f(dec), "sustain": _f(sustain),
                            "rel": _f(rel), "amt": _f(amt), "lshp": "0", "lpdel": "0", "latt": "0", "lspd": "0.1",
                            "lamt": "0", "x100": "0", "ctlenvamt": "0", "userwavefile": ""})


def eldata(vol_env: ET.Element | None = None, cut_env: ET.Element | None = None, cutoff: float | None = None,
           q: float = 0.5) -> ET.Element:
    on = cutoff is not None
    el = ET.Element("eldata", {"ftype": "0", "fcut": _f(min(14000.0, max(1.0, cutoff or 14000.0)), 1),
                               "fres": _f(min(10.0, max(0.01, q)), 2), "fwet": "1" if on else "0"})
    el.append(vol_env if vol_env is not None else _env("elvol"))
    el.append(cut_env if cut_env is not None else _env("elcut"))
    el.append(_env("elres"))
    return el


def patch_envelopes(patch: dict) -> ET.Element:
    """<eldata> for a tonal patch: its ADSR and its low-pass, in LMMS's units.
    LMMS envelopes are straight lines whose level is squared, the patch's are exponential: a straight
    line squared is 90% of the way down after 0.68 of its length, so segment length = (the patch's
    90% time) / 0.68. Sustain s on the patch is sqrt(s) on the knob. The attack is 0.7 of the patch's
    (both are then at half level at the same moment)."""
    s = float(min(1.0, max(0.0, patch.get("sustain", 0.7))))
    sk = math.sqrt(s)
    a = _knob(float(patch.get("attack_ms", 5.0)) / 1000.0 * 0.7)     # level^2 is at half 0.7 of the way up; the patch at 0.5
    d90 = float(patch.get("decay_ms", 300.0)) / 1000.0 / 2.0          # exp(-t / (d / ln 100)) = 0.1 at d / 2
    d = 0.0 if sk > 0.98 else min(2.0, _knob(d90 / 0.68) / (1.0 - sk))
    r = _knob(float(patch.get("release_ms", 50.0)) / 1000.0)
    vol = _env("elvol", att=a, dec=d, sustain=sk, rel=r, amt=1.0)
    cutoff = float(patch.get("cutoff_hz", 16000.0))
    ce = float(patch.get("cutoff_env_oct", 0.0))
    q = float(patch.get("resonance", 0.7071))
    cut_env = None
    filt = cutoff < 13500.0 or abs(ce) > 0.05 or q > 0.9
    if filt and abs(ce) > 0.05:
        add = min(14000.0, cutoff * 2 ** ce) - cutoff                 # Hz above (+) / below (-) rest at the note start
        amt = math.copysign(min(1.0, math.sqrt(abs(add) / 6000.0)), add)
        cut_env = _env("elcut", att=0.0, dec=_knob(float(patch.get("cutoff_decay_ms", 100.0)) / 1000.0 / 0.68),
                       sustain=0.0, rel=r, amt=amt)
    return eldata(vol, cut_env, cutoff if filt else None, q)


def triple_osc(patch: dict, wavetable: Path | None, gain: float = 1.0) -> ET.Element:
    """TripleOscillator from a tonal patch. One voice = oscillator 1 alone; more = three oscillators,
    each tuned differently left and right (six voices) across +-detune cents. A noise layer the patch
    measured (> -30 dB) takes oscillator 3."""
    wave = int(round(patch.get("wave", 0)))
    wt = {0: 2, 1: 3, 2: 0}.get(wave, 2)
    user = ""
    if wave == 3 and wavetable is not None:
        wt, user = 7, Path(wavetable).absolute().as_posix()
    v = max(1, int(round(patch.get("voices", 1))))
    d = float(patch.get("detune_cents", 0.0)) if v > 1 else 0.0
    noise = float(patch.get("noise_db", -60.0))
    if v == 1:
        vols, fine = [100.0, 0.0, 0.0], [(0, 0), (0, 0), (0, 0)]
    elif v == 2:
        vols, fine = [70.0, 70.0, 0.0], [(-d, -d), (d, d), (0, 0)]
    else:
        vols, fine = [58.0, 58.0, 58.0], [(-d, d), (0.6 * d, -0.6 * d), (-0.2 * d, 0.2 * d)]
    waves, users = [wt, wt, wt], [user, user, user]
    if noise > -30.0 and v <= 2:
        vols[2], waves[2], users[2] = 100.0 * 10 ** (noise / 20.0) * 0.5, 6, ""
    a = {}
    for i in range(3):
        a[f"vol{i}"] = _f(min(200.0, vols[i] * gain), 2)
        a[f"pan{i}"] = "0"
        a[f"coarse{i}"] = "0"
        a[f"finel{i}"] = _f(max(-100.0, min(100.0, fine[i][0])), 1)
        a[f"finer{i}"] = _f(max(-100.0, min(100.0, fine[i][1])), 1)
        a[f"phoffset{i}"] = str((i * 137) % 360)
        a[f"stphdetun{i}"] = str((i * 61) % 360) if v > 2 else "0"
        a[f"wavetype{i}"] = str(waves[i])
        a[f"modalgo{i + 1}"] = "2"
        a[f"userwavefile{i}"] = users[i]
    inst = ET.Element("instrument", {"name": "tripleoscillator"})
    ET.SubElement(inst, "tripleoscillator", a)
    return inst


def afp(src: Path, start: float = 0.0, amp: float = 100.0) -> ET.Element:
    inst = ET.Element("instrument", {"name": "audiofileprocessor"})
    ET.SubElement(inst, "audiofileprocessor", {
        "src": Path(src).absolute().as_posix(), "amp": _f(min(500.0, max(0.0, amp)), 1), "sframe": _f(start, 6),
        "eframe": "1", "lframe": _f(start, 6), "looped": "0", "reversed": "0", "stutter": "0", "interp": "1"})
    return inst


def split_gain(gain: float) -> tuple[float, float]:
    """(track volume 0..200, what is left for the instrument's own level) for a linear gain."""
    vol = min(200.0, max(0.0, 100.0 * gain))
    rest = (100.0 * gain) / vol if vol > 0 else 1.0
    return vol, rest


MAX_PLAIN = {"rebuilt": 6.0, "rebuilt-v1": 6.0, "synth": 2.0, "gm": 2.0, "rebuilt-sampler": 10.0, "rebuilt-kit": 2.0,
             "rebuilt-riser": 2.0}      # linear gain each way takes without help (others: 10)


def boost(it: ET.Element, factor: float) -> None:
    """Make-up gain at the end of a track's effect chain: a Waveshaper whose curve is a straight
    line (output = input at every level; WaveShaper.cpp scales anything over full scale by the
    curve's last point, 1) with its input and output gain knobs (0..5 each) set to `factor`.
    For a sound that is quiet at LMMS's own top settings (a rebuilt patch that is one short blip)."""
    import base64
    import struct
    fx = it.find("fxchain")
    if fx is None:
        fx = ET.SubElement(it, "fxchain", {"numofeffects": "0", "enabled": "1"})
    fx.set("enabled", "1")
    gin = min(5.0, max(1.0, factor))
    e = ET.SubElement(fx, "effect", {"name": "waveshaper", "on": "1", "wet": "1", "gate": "0", "autoquit": "1",
                                     "autoquit_numerator": "4", "autoquit_denominator": "4", "syncmode": "0"})
    ET.SubElement(e, "waveshapercontrols", {"inputGain": _f(gin, 3), "outputGain": _f(min(5.0, factor / gin), 3), "clipInput": "0",
                                            "waveShape": base64.b64encode(struct.pack("<200f", *[(j + 1) / 200 for j in range(200)])).decode("ascii")})
    ET.SubElement(e, "key")
    fx.set("numofeffects", str(len(fx.findall("effect"))))


def instrument_track(sound: dict, gain: float = 1.0, vol_id: int | None = None) -> tuple[ET.Element, float]:
    """(<instrumenttrack> with its instrument and envelopes, the track volume written). A gain past
    what the instrument's own knobs take (MAX_PLAIN) goes into a make-up stage (boost)."""
    top = MAX_PLAIN.get(sound["how"], 10.0)
    # a rebuilt patch has its own level (the one LMMS was checked at): `gain` is relative to it, so a
    # gain of 1 plays it where it sits in the song. Track + oscillator volumes take up to ~6x of it
    gain = gain * float(sound.get("level") or 1.0) if sound["how"] in TOSC else gain
    extra = gain / top if gain > top else 1.0
    gain = min(gain, top)
    it, vol = _instrument_track(sound, gain, vol_id)
    if extra > 1.01:
        boost(it, extra)
    return it, vol


def instrument_track_staged(sound: dict, gain: float = 1.0, vol_id: int | None = None) -> tuple[ET.Element, float, float]:
    """instrument_track for a track whose volume automation drives (vol_id): its volume is kept at or
    under VOL_CEIL so no automation point sits on LMMS's 200% stop; the gain that does not fit there
    comes back as `post` (third value), a factor for the track's mixer-channel fader, after every
    effect of the track (so a shaper in the chain is driven exactly as before)."""
    it, vol = instrument_track(sound, gain, vol_id)
    if vol_id is None or vol <= VOL_CEIL:
        return it, vol, 1.0
    want = 100.0 * gain * (float(sound.get("level") or 1.0) if sound["how"] in TOSC else 1.0)
    post = max(vol, want) / VOL_CEIL
    it, vol = instrument_track(sound, gain / post, vol_id)
    if vol > VOL_CEIL + 0.01:                    # a chain whose volume does not follow the gain (a shaper after it)
        raise ValueError(f"track volume {vol} over {VOL_CEIL} with automation on it")
    return it, vol, post


def _instrument_track(sound: dict, gain: float, vol_id: int | None) -> tuple[ET.Element, float]:
    if sound["how"] in TOSC:
        # the whole chain is dsynth.pitched's: TripleOscillator on cycle.wav (or, per octave of keys, that
        # octave's own band-limited cycle: octave_split) -> filter + envelopes -> track volume (what a
        # pump automates) -> Waveshaper -> ReverbSC -> Amplifier
        from ..dsynth import pitched
        tr, _ = pitched.lmms_track(sound["params"], sound["folder"], "x", gain, vol_id, cycle=sound.get("cycle"))
        it = tr.find("instrumenttrack")
        return it, float(it.get("vol") or it.find("vol").get("value"))
    vol, rest = split_gain(gain)
    vol = round(vol, 2)
    base, cents = 57, 0
    if sound.get("base") is not None:
        near = int(round(sound["base"]))
        base = min(NUM_KEYS - 1, max(0, near - KEY_OFFSET))
        cents = -int(round((sound["base"] - near) * 100))          # a sample 20 cents sharp is played 20 cents down
    it = ET.Element("instrumenttrack", {"pan": "0", "pitch": str(cents), "pitchrange": "1", "fxch": "0",
                                        "basenote": str(base), "usemasterpitch": "0" if sound.get("oneshot") else "1"})
    if vol_id is None:
        it.set("vol", _f(vol, 2))
    else:
        ET.SubElement(it, "vol", {"value": _f(vol, 2), "id": str(vol_id), "scale_type": "linear"})
    how = sound["how"]
    if how == "synth":
        it.append(triple_osc(sound["patch"], sound.get("wavetable"), rest))
        it.append(patch_envelopes(sound["patch"]))
    elif how == "gm":
        from . import lmms
        it.append(lmms._sf2(sound["bank"], sound["patch_no"]))
    elif how == "rebuilt-sampler":
        from . import lmms
        el = lmms._sf2(0, 0)
        el.find("sf2player").set("src", Path(sound["sf2"]).absolute().as_posix())
        el.find("sf2player").set("gain", _f(min(5.0, max(0.01, rest)), 3))
        it.append(el)
    elif how == "rebuilt-kit":
        from . import lmms
        el = lmms._sf2(0, 0)
        el.find("sf2player").set("src", Path(sound["sf2"]).absolute().as_posix())
        el.find("sf2player").set("gain", _f(min(5.0, max(0.01, rest * KIT_CAL)), 4))
        it.append(el)
    elif how == "rebuilt-riser":
        vol = 100.0                               # the sweep's level automation drives the track volume (0..100)
        it.set("vol", "100")
        it.append(riser_osc(min(200.0, 100.0 * gain)))
        it.append(riser_eldata(sound["riser"]))
    elif sound.get("kicker"):
        from ..dsynth import drums
        it.append(drums.kicker_xml({k: v for k, v in sound["kicker"].items() if k in drums.KICKER_RANGE}))
    else:
        it.append(afp(sound["src"], sound.get("start", 0.0), 100.0 * rest))
        if not sound.get("oneshot"):
            it.append(eldata(_env("elvol", sustain=1.0, rel=_knob(float(sound.get("release_ms", 30.0)) / 1000.0), amt=1.0)))
    return it, vol


# ------------------------------------------------------------------------------------------ notes

def note_vol(vel, law: str = "level") -> int:
    """Note volume (LMMS: linear gain in percent). The pattern layer wrote velocity = 112 * 10^(dB / 40),
    so gain = (vel / 112)^2: a 6 dB accent in the song is a 6 dB accent here."""
    v = max(1, min(127, int(vel if vel is not None else 100)))
    if law == "gm":
        return int(round(v * 200 / 127))
    if law == "flat":                 # a patch with a shaper after the amp: the level going in must not move
        return 100
    if law == "sf2":                  # Sf2 Player: velocity = vol * 63 / 100 and a SoundFont's gain is (velocity / 127)^2,
        return int(max(6, min(200, round(200.0 * v / 112.0))))      # so the same (v / 112)^2 needs vol = 200 * v / 112
    if law == "kit":                  # the round-robin kit: velocity ~ v over the whole range (127 -> vol 200 -> velocity 126),
        return int(max(2, min(200, round(200.0 * v / 127.0))))      # so the layers split where the .sfz splits; KIT_CAL sets the level
    return int(max(3, min(200, round(100.0 * (v / 112.0) ** 2))))


def lmms_key(pitch: float) -> int:
    k = int(round(pitch)) - KEY_OFFSET
    while k < 0:
        k += 12
    while k >= NUM_KEYS:
        k -= 12
    return k


def pumped_split(notes: list[dict], clock: midi.Clock) -> list[dict]:
    """A held, ducked bass note cut into one note per beat: for the "sample" way, where the sample
    itself is one swell of the pump and has to be fired again on every beat."""
    out = []
    for n in notes:
        a, b = midi.note_ticks(n, clock)
        k = a - a % midi.PPQ
        cuts = [a] + [t for t in range(k + midi.PPQ, b, midi.PPQ)] + [b]
        for x, y in zip(cuts, cuts[1:]):
            if y - x >= midi.PPQ // 4:
                out.append({**n, "_ticks": (x, y)})
    return out


def rows(notes: list[dict], sound: dict, clock: midi.Clock, law: str = "level", shift_s: float = 0.0) -> list[tuple[int, int, int, int, float]]:
    """[(LMMS tick, length, key, vol, song seconds)] sorted. One-shots are step notes (length -192)
    on the track's base key; a round-robin kit ("rebuilt-kit") plays its keys in turn, each note held
    for the longest one-shot; everything else keeps its pitch and length. `shift_s`: every note
    moves this much EARLIER (stage() measured the track that late against its stem)."""
    out = []
    base_key = None
    if sound.get("oneshot"):
        base_key = 57 if sound.get("base") is None else lmms_key(sound["base"])
    kit = sound.get("kit")
    if sound.get("retune") is not None:              # drum hits played by a pitched rebuild: its pitch, held to the next hit
        ns = sorted(notes, key=lambda n: n["start"])
        hold = float(sound.get("hold_s") or 0.5)
        notes = [{**n, "pitch": int(round(sound["retune"])), "end": min(n["start"] + hold, ns[i + 1]["start"] if i + 1 < len(ns) else 1e9),
                  "bar": None, "step": None} for i, n in enumerate(ns)]
    for i, n in enumerate(sorted(notes, key=lambda n: n["start"]) if kit else notes):
        a, b = n.get("_ticks") or midi.note_ticks(n, clock)
        if shift_s:
            d = clock.tick(n["start"]) - clock.tick(n["start"] - shift_s)       # the shift in MIDI ticks, here
            a, b = a - d, b - d
        a, b = max(0, int(round(a * TPQ / midi.PPQ))), max(1, int(round(b * TPQ / midi.PPQ)))
        if kit:
            hold = int(math.ceil((clock.tick(n["start"] + kit["seconds"]) - clock.tick(n["start"])) * TPQ / midi.PPQ)) + 1
            out.append((a, max(2, hold), kit["keys"][i % len(kit["keys"])], note_vol(n.get("vel"), "kit"), float(n["start"])))
        elif base_key is not None and sound.get("kicker"):      # Kicker stops at note-off: hold the note for its decay
            hold = int(round((clock.tick(n["start"] + float(sound["kicker"].get("decay", 300.0)) / 1000.0) - clock.tick(n["start"])) * TPQ / midi.PPQ))
            out.append((a, max(6, hold), base_key, note_vol(n.get("vel"), law), float(n["start"])))
        elif base_key is not None:
            out.append((a, -192, base_key, note_vol(n.get("vel"), law), float(n["start"])))
        else:
            out.append((a, max(1, b - a), lmms_key(n["pitch"]), note_vol(n.get("vel"), law), float(n["start"])))
    return sorted(out)


def duck_points(ducks: list[dict], clock: midi.Clock, vol: float, per_beat: int | None = None) -> list[tuple[int, int, list[tuple[int, float]]]]:
    """[(start tick, end tick, [(tick, volume)])] per ducked stretch: the measured level-over-a-beat
    profile (dB under the beat's peak) repeated on every beat, as track-volume values. 8 points per
    beat, 16 for a curve measured finer than 16 steps."""
    out = []
    fixed = per_beat
    for d in ducks or []:
        prof = d.get("profile_db") or []
        if len(prof) < 2:
            continue
        per_beat = fixed or (16 if len(prof) > 16 else 8)
        a = int(round(clock.tick(d["start"]) / midi.PPQ)) * TPQ
        b = int(round(clock.tick(d["end"]) / midi.PPQ)) * TPQ
        if b <= a:
            continue
        pts = []
        for beat in range(a, b, TPQ):
            for j in range(per_beat):
                db = min(0.0, float(prof[int(j * len(prof) / per_beat)]))
                pts.append((beat + j * TPQ // per_beat, round(vol * 10 ** (db / 20.0), 2)))
        pts.append((b, round(vol, 2)))
        out.append((a, b, pts))
    return out


# ------------------------------------------------------------------------------------------ the plan

def _overlap(a: list[dict], b: list[dict]) -> float:
    """Share of the time `a`'s notes sound during which some note of `b` sounds too."""
    if not a or not b:
        return 0.0
    ev = sorted((n["start"], n["end"]) for n in b)
    starts = np.array([e[0] for e in ev])
    ends = np.maximum.accumulate(np.array([e[1] for e in ev]))
    tot = got = 0.0
    for n in a:
        tot += n["end"] - n["start"]
        i = int(np.searchsorted(starts, n["end"]))
        j = int(np.searchsorted(ends, n["start"]))
        for k in range(j, i):
            got += max(0.0, min(n["end"], ev[k][1]) - max(n["start"], ev[k][0]))
    return min(1.0, got / tot) if tot > 0 else 0.0


def melody_source(parts: list[dict], melody: list[dict]) -> dict | None:
    """The lab instrument that plays where the melody plays (a rebuilt tonal patch, not a voice)."""
    best, score = None, 0.0
    for p in parts:
        if p["kind"] != "pitched" or p["stem"] not in MELODIC_STEMS or p["role"] == "vocal" or not _tonal(p):
            continue
        s = _overlap(melody, p["notes"]) + (0.1 if p["role"] == "lead" else 0.0)
        if s > score:
            best, score = p, s
    return best


def chord_source(parts: list[dict]) -> dict | None:
    cands = [p for p in parts if p["kind"] == "pitched" and _tonal(p) and p["role"] in CHORD_ROLES
             and p["stem"] in MELODIC_STEMS]
    cands.sort(key=lambda p: (CHORD_ROLES.index(p["role"]), -len(p["notes"])))
    return cands[0] if cands else None


def octave_fit(melody: list[dict], src: dict | None) -> int:
    """Whole octaves (in semitones) to move the melody so it sits where the lab MEASURED the lead.
    The melody reader names the right notes but can put them an octave or two off (a sine an octave
    up still reads as the same tune); the lab's pitches come from the stem's own fundamental. A
    shift is used only when it makes at least 30% of the overlapping notes agree exactly and clearly
    more than leaving the melody where it is."""
    if not melody or not src:
        return 0
    ev = sorted((n["start"], n["end"], int(n["pitch"])) for n in src["notes"])
    starts = np.array([e[0] for e in ev])
    votes: dict[int, int] = {}
    seen = 0
    for n in melody:
        mid = 0.5 * (n["start"] + n["end"])
        i = int(np.searchsorted(starts, mid)) - 1
        for k in (i, i + 1):
            if 0 <= k < len(ev) and ev[k][0] - 0.06 <= mid <= ev[k][1] + 0.06:
                seen += 1
                d = ev[k][2] - int(n["pitch"])
                if d % 12 == 0:
                    votes[d] = votes.get(d, 0) + 1
                break
    if not votes or seen < 8:
        return 0
    best = max(votes, key=lambda d: (votes[d], -abs(d)))
    if best != 0 and abs(best) <= 36 and votes[best] >= 0.3 * seen and votes[best] >= 1.5 * votes.get(0, 0):
        return best
    return 0


def same_tune(melody: list[dict], src: dict | None) -> float:
    """Share of the melody's notes during which `src` plays the same note name (any octave): near 1
    when the instrument IS the melody (a lead), low when it only plays under it (a guitar under a voice)."""
    if not melody or not src or not src["notes"]:
        return 0.0
    ev = sorted((n["start"], n["end"], int(n["pitch"]) % 12) for n in src["notes"])
    starts = np.array([e[0] for e in ev])
    hit = 0
    for n in melody:
        mid = 0.5 * (n["start"] + n["end"])
        i = int(np.searchsorted(starts, mid)) - 1
        if any(0 <= k < len(ev) and ev[k][0] - 0.06 <= mid <= ev[k][1] + 0.06 and ev[k][2] == int(n["pitch"]) % 12
               for k in (i, i + 1)):
            hit += 1
    return hit / len(melody)


def melody_notes(track: dict, src: dict | None) -> tuple[list[dict], int]:
    """(the melody's notes in the lead's measured register, the shift applied in semitones)."""
    mel = (track.get("_notes") or {}).get("melody") or []
    k = octave_fit(mel, src)
    return ([{**n, "pitch": int(n["pitch"]) + k} for n in mel] if k else mel), k


OCTAVE_TOL = 0.6               # a stem pitch within this many semitones of the note, an octave or two away, is an octave error
WITNESS_S = 0.05               # a lab hit starting this close to a note measured the stem's pitch at that note
SAME_LINE = 0.6                # the stem's pitch names the note (any octave) on at least this share of the checked notes,
#                                or the instrument plays another line than the melody and nothing is moved


def _pyin_midi(y: np.ndarray, sr: int, a: float, b: float) -> float | None:
    """Median pYIN pitch (MIDI) of y between a and b seconds (voiced frames only), None if unvoiced."""
    import librosa
    i0, i1 = max(0, int((a - 0.03) * sr)), min(len(y), int((b + 0.03) * sr))
    if i1 - i0 < 2048:
        i1 = min(len(y), i0 + 2048)
        if i1 - i0 < 2048:
            return None
    f0, vf, _ = librosa.pyin(np.asarray(y[i0:i1], np.float32), fmin=50.0, fmax=2500.0, sr=sr, frame_length=2048,
                             hop_length=256, center=False)
    k = vf & np.isfinite(f0)
    return float(np.median(69 + 12 * np.log2(f0[k] / 440.0))) if k.sum() >= 2 else None


def octave_check(notes: list[dict], y: np.ndarray | None, sr: int, witnesses: list[tuple[float, float]] | None = None
                 ) -> tuple[list[dict], dict]:
    """Pitch-check every note against the stem of the instrument that plays it, at the note's centre:
    the stem's pitch there is the lab's measurement of the hit that starts within WITNESS_S of the
    note (`witnesses`: [(time, MIDI pitch)], the lab's pitch track of that stem), else pYIN on the
    stem over the middle half of the note. A note whose stem pitch is the same note one or two
    octaves away (within OCTAVE_TOL) is moved there (a melody reader often names the right note in
    the wrong octave); one where the stem plays another note is FLAGGED and left; one where the stem
    is unvoiced is left unchecked. When the stem names the note (any octave) on fewer than SAME_LINE
    of the checked notes, the instrument plays another line: nothing moves ("not_the_melody"). Returns (notes, {checked, agree, moved_up, moved_down, flagged,
    unchecked, by_lab, by_pyin, moves: [(start, from, to)]})."""
    wt = np.array([w[0] for w in witnesses or []], float)
    wp = np.array([w[1] for w in witnesses or []], float)
    rep = {"checked": 0, "agree": 0, "moved_up": 0, "moved_down": 0, "flagged": 0, "unchecked": 0, "by_lab": 0,
           "by_pyin": 0, "moves": []}
    out = []
    for n in notes:
        p = int(n["pitch"])
        est = None
        if len(wt):
            j = int(np.argmin(np.abs(wt - n["start"])))
            if abs(wt[j] - n["start"]) <= WITNESS_S and np.isfinite(wp[j]):
                est, src = float(wp[j]), "by_lab"
        if est is None and y is not None:
            a, b = n["start"] + 0.25 * (n["end"] - n["start"]), n["end"] - 0.25 * (n["end"] - n["start"])
            est, src = _pyin_midi(y, sr, a, max(b, a + 0.05)), "by_pyin"
        if est is None:
            rep["unchecked"] += 1
            out.append(n)
            continue
        rep["checked"] += 1
        rep[src] += 1
        k = int(round((est - p) / 12.0))
        if abs(est - p) <= OCTAVE_TOL:
            rep["agree"] += 1
            out.append(n)
        elif k != 0 and abs(k) <= 2 and abs(est - (p + 12 * k)) <= OCTAVE_TOL:
            rep["moved_up" if k > 0 else "moved_down"] += 1
            rep["moves"].append((round(float(n["start"]), 3), p, p + 12 * k))
            out.append({**n, "pitch": p + 12 * k, "octave_checked": "moved"})
        else:
            rep["flagged"] += 1
            out.append({**n, "octave_checked": f"flagged: the stem plays {est:.1f} here"})
    if rep["checked"] and (rep["agree"] + rep["moved_up"] + rep["moved_down"]) < SAME_LINE * rep["checked"]:
        # the stem mostly plays other notes than the melody (a screech under a sung line): its pitch
        # is no witness for the melody's octave, so every note stays where the reader put it
        rep["not_the_melody"] = True
        rep["moved_up"] = rep["moved_down"] = 0
        rep["moves"] = []
        out = [{k: v for k, v in n.items() if k != "octave_checked"} for n in notes]
    return out, rep


_CHECKED: dict = {}


def checked_melody(track: dict, out: Path, src: dict | None) -> tuple[list[dict], int, dict]:
    """melody_notes, then every note pitch-checked against the stem of the instrument that plays the
    melody (octave_check, with the lab's measured hit pitches of that instrument as witnesses).
    (notes, the whole-octave shift, the check's report). Without that stem and those hits the notes
    are returned as melody_notes gives them."""
    mel, k = melody_notes(track, src)
    if not mel or not src or track.get("analysis", {}).get("quick"):
        return mel, k, {}
    key = (str(Path(out).absolute()), src["stem"], k, len(mel), round(sum(n["start"] for n in mel), 3))
    if key not in _CHECKED:
        y = stem_audio(out, src["stem"], midi.Clock(track).shift)
        hl = next((i.get("hit_list") or [] for i in lab_of(out) if i.get("id") == src["id"]), [])
        wit = [(float(h["t"]), _midi_of(h.get("f0"))) for h in hl if h.get("f0")]
        _CHECKED[key] = (mel, {}) if y is None and not wit else octave_check(mel, y, MSR, wit)
    notes, rep = _CHECKED[key]
    return notes, k, rep


def _borrowed(src: dict, out: Path, notes: list[dict], how: str | None, tag: str) -> dict:
    """The sound of `src` for another set of notes (the melody, the chords): the way that won (a synth
    or a sampler plays any note), else the first of PREFER; the lab's patch "as a sample" is
    rendered at these notes' own pitch."""
    opts = {h: s for h, s in options(src, out).items() if h not in ("sample", "synth-sample")}
    if how in opts:
        return opts[how]
    if how != "synth-sample":
        s = playing(opts)
        if s:
            return s
    return synth_sample_sound(src, out, notes, tag) or synth_sound(src, out) or sample_sound(src)


def _sample_fits(src: dict, notes: list[dict]) -> bool:
    """A cut-out hit can stand in for these notes when most of them are no longer than it is."""
    return bool(notes) and src.get("root") is not None and \
        float(np.median([n["end"] - n["start"] for n in notes])) <= src["seconds"]


def chord_stem_confirms(track: dict) -> str | None:
    """The separated stem that holds chords (piano, guitar) when it carries at least CHORD_STEM_DB of
    the mix over CHORD_STEM_BARS of the bars, else None."""
    pres = (track.get("stems") or {}).get("presence") or {}
    for name in CHORD_STEMS:
        pr = pres.get(name) or {}
        if pr.get("share_db", -99) >= CHORD_STEM_DB and pr.get("bars_on", 0) >= CHORD_STEM_BARS:
            return name
    return None


def chord_lender(track: dict, parts: list[dict]) -> tuple[dict | None, str | None]:
    """(the instrument whose sound plays the chords, the chord stem that confirmed them): a chord
    instrument of the inventory, else a rebuilt tonal instrument on a chord stem that confirms
    chords; (None, None) when neither: the chords are then only a muted sketch."""
    csrc = chord_source(parts)
    cstem = chord_stem_confirms(track)
    if csrc:
        return csrc, cstem
    if cstem:
        return next((p for p in parts if p["kind"] == "pitched" and _tonal(p) and p["stem"] == cstem), None), cstem
    return None, None


def frozen(out: Path) -> set[str]:
    """Parts whose playing sound a person graded KEEP_GRADE or more: stage() changes nothing about
    them but the exact 6.02 dB of headroom (no note shift, no width)."""
    return {k for k, g in human_grades(Path(out).name).items() if max(g.values(), default=0) >= KEEP_GRADE}


def levels_of(out: Path) -> dict:
    """The staged levels (stage()): HELPER_DIR/lmms_levels.json when tests point HELPER_DIR at
    scratch, else work/lmms_levels.json; {} when never staged (DEFAULT_TRIM everywhere)."""
    p = Path(HELPER_DIR) / "lmms_levels.json" if HELPER_DIR else Path(out) / "work" / "lmms_levels.json"
    return read_json(p) or {}


def _merge_ducks(own: list[dict], borrowed: list[dict], notes: list[dict], sections: list[dict]) -> list[dict]:
    """The melody's pump: its own measurement where it has one, and in every other section where the
    instrument it borrows its sound from was measured pumping (on its own notes) and the melody
    plays, that pump over the melody's stretch of the section."""
    def sec_of(d):
        return d.get("sec") or next((s.get("id") for s in sections if s["start"] - 1e-3 <= d["start"] < s["end"]), None)
    have = {sec_of(d) for d in own}
    got = list(own)
    for d in borrowed or []:
        sec = sec_of(d)
        if sec in have or not d.get("profile_db"):
            continue
        ns = [n for n in notes if d["start"] - 1e-3 <= n["start"] < d["end"]]
        if len(ns) < 4:
            continue
        got.append(dict(d, start=float(max(d["start"], min(n["start"] for n in ns))), end=float(d["end"]),
                        by=f"{d.get('by', 'measured')}; the borrowed instrument's pump in this section"))
        have.add(sec)
    return sorted(got, key=lambda d: d["start"])


def plan(track: dict, out: Path, sounds: dict | None = None, patch_root: Path | None = None,
         levels: dict | None = None) -> list[dict]:
    """The instrument tracks of the project, in order:
    {key, name, sound, notes, gain, muted, ducks, stem, group, trim, width, shift_s}. `sounds` = the
    audition's choices ({key: {how, gain}}); without it defaults are used. `levels` = stage()'s
    numbers (mixer trims, widths, note shifts, parts muted by the fit check); None reads them from
    levels_of(out). Empty when the lab found no instruments.
    - Melody: the melody's notes, each pitch-checked against the stem of the instrument that plays
      it (checked_melody: octave errors are corrected), pumping in every section where it or the
      instrument it borrows from was measured pumping.
    - Chords play only with a chord instrument (CHORD_ROLES) or a chord stem that confirms them
      (chord_stem_confirms); otherwise they are a MUTED chord sketch.
    - A drum rebuild with round robins / velocity layers plays them ("rebuilt-kit")."""
    out = Path(out)
    parts = load_parts(track, out, patch_root)
    if not parts:
        return []
    sounds = sounds or {}
    levels = levels_of(out) if levels is None else levels
    clock = midi.Clock(track)
    notes = track.get("_notes") or {}
    chords = midi.chord_notes(track) if (track.get("harmony") or {}).get("chords") else []
    msrc, csrc = melody_source(parts, notes.get("melody") or []), chord_source(parts)
    melody, shift, mcheck = checked_melody(track, out, msrc)
    doubles = same_tune(melody, msrc) >= 0.5
    ice = frozen(out)
    plan_: list[dict] = []

    def add(key, name, sound, ns, stem, group, muted=False, ducks=None, default_gain=1.0, law="level", choice=None,
            gain_how=None, **more):
        ch = (sounds.get(key) or {}) if choice is None else choice
        how = sound["how"]
        gh = gain_how or how
        if not ducks and ch.get("how") == gh:
            ducks = ch.get("ducks")                   # the pump the audition measured under this sound
        if sound.get("pump"):
            ducks = pump_ducks(sound, ducks or [], ns)
        gain = (ch.get("gains") or {}).get(gh) or (ch.get("gain") if ch.get("how") == gh else None) or default_gain
        why_off = (levels.get("muted") or {}).get(key)
        ns = fit_named(ns, sound)
        plan_.append({"key": key, "name": f"{name} ({HOW_WORDS[how]})", "sound": sound, "notes": ns,
                      "gain": float(gain), "muted": bool(muted or why_off), "ducks": ducks or [], "stem": stem,
                      "group": group, "law": sound.get("law") or law,
                      "trim": float((levels.get("trims") or {}).get(key, DEFAULT_TRIM)),
                      "width": (levels.get("width") or {}).get(key),
                      "shift_s": float((levels.get("shift_ms") or {}).get(key, 0.0)) / 1000.0,
                      "frozen": (more.get("part") or key) in ice, **({"muted_by": why_off} if why_off else {}), **more})

    if melody:
        if msrc:
            how = (sounds.get("melody") or sounds.get(msrc["id"]) or {}).get("how")
            how = how if how != "sample" else None
            snd = _borrowed(msrc, out, melody, how, "-melody")
            own = (sounds.get("melody") or {}).get("ducks") if (sounds.get("melody") or {}).get("how") == snd["how"] else None
            src_ducks = (sounds.get(msrc["id"]) or {}).get("ducks") or msrc.get("ducks") or []
            add("melody", f"Melody: {msrc['name'].lower()} sound", snd, melody, msrc["stem"], "melody", default_gain=0.8,
                part=msrc["id"], ducks=_merge_ducks(own or [], src_ducks, melody, track.get("sections") or []),
                octave_check=mcheck)
            plan_[-1]["octaves"] = shift // 12
        else:
            add("melody", "Melody", {"how": "gm", "bank": 0, "patch_no": midi.PARTS["melody"][1]}, melody, "other",
                "melody", default_gain=0.9, law="gm")
    if chords:
        lend, cstem = chord_lender(track, parts)
        if lend:
            how = (sounds.get("chords") or sounds.get(lend["id"]) or {}).get("how")
            how = how if how != "sample" else None
            add("chords", f"Chords: {lend['name'].lower()} sound", _borrowed(lend, out, chords, how, "-chords"), chords,
                lend["stem"], "chords", default_gain=0.35, part=lend["id"],
                chords_by=("a chord instrument" if csrc else f"the {cstem} stem holds chords"))
        else:
            # no instrument of the song plays chords and no chord stem confirms them: the chord reading
            # stays in the project as a sketch to try, MUTED, never playing over the song's own parts
            add("chords", "Chord sketch, no chord instrument in the song", {"how": "gm", "bank": 0,
                "patch_no": midi.PARTS["chords"][1]}, chords, "other", "chords", muted=True, default_gain=0.6,
                law="gm", sketch=True)
    order = {"bass": 0, "drums": 1}
    for p in sorted(parts, key=lambda p: (order.get(p["stem"], 2), p["id"])):
        ch = sounds.get(p["id"]) or {}
        opts = options(p, out)
        sound = playing(opts, ch.get("how"))
        gain_how = None
        heard = set((ch.get("ear") or {}).keys())
        if sound is not None and ch.get("how") and heard and "rebuilt" in opts and "rebuilt" not in heard \
                and sound["how"] in ("synth-hit", "synth-sample", "synth"):
            sound = opts["rebuilt"]      # the audition ran before this rebuild existed: it plays at the level LMMS checked it at
        if sound is not None and sound["how"] == "rebuilt-hit" and "rebuilt-kit" in opts and not sound.get("kicker"):
            sound, gain_how = opts["rebuilt-kit"], "rebuilt-hit"      # the same one-shots, every hit its own (round robins, layers)
        # an instrument that plays the melody itself (the same notes at least half the time) would
        # double the Melody track: kept as a muted alternative. One that only lends the Melody its
        # sound keeps playing its own part. A voice cannot be rebuilt from one chop: no rebuild at all.
        alt = msrc is not None and p["id"] == msrc["id"] and doubles
        group = "bass" if p["stem"] == "bass" else "drums" if p["stem"] == "drums" else "melodic"
        if sound is not None and p["role"] != "vocal":
            add(p["id"], p["name"] + (", its own notes" if alt else ""), sound, p["notes"], p["stem"], group,
                muted=alt, ducks=p["ducks"], part=p["id"], gain_how=gain_how)
            other = (ch.get("alt") or {}).get("how")
            if other in opts and other not in ("sample", sound["how"]):      # what the ear would have picked, to try
                add(f"{p['id']}~alt", f"{p['name']}, the ear's pick", opts[other], p["notes"], p["stem"], group, muted=True,
                    ducks=p["ducks"], choice=dict(ch, how=other, ducks=(ch.get("alt") or {}).get("ducks")), alternative=True,
                    part=p["id"])
        # the hit cut from the song, on the same notes: MUTED, beside its rebuild, to solo against it
        ns = pumped_split(p["notes"], clock) if p["ducks"] else p["notes"]      # the sample is one swell: fire it on every beat
        add(f"{p['id']}~ref", p["name"], opts["sample"], ns, p["stem"], group, muted=True, ducks=[],
            choice=dict(ch, how="sample", ducks=None), reference=True, part=p["id"])
    return plan_


def audition_plan(track: dict, out: Path, patch_root: Path | None = None) -> list[dict]:
    """Every candidate sound of every part on its own unmuted track, at AUDITION_GAIN (key "<id>~<how>")."""
    out = Path(out)
    parts = load_parts(track, out, patch_root)
    clock = midi.Clock(track)
    notes = track.get("_notes") or {}
    chords = midi.chord_notes(track) if (track.get("harmony") or {}).get("chords") else []
    msrc, (csrc, _) = melody_source(parts, notes.get("melody") or []), chord_lender(track, parts)
    melody, _, _ = checked_melody(track, out, msrc)
    cands = []

    def add(key, how, sound, ns, stem, ducks=None):
        cands.append({"key": f"{key}~{how}", "name": f"{key}~{how}", "sound": sound, "notes": fit_named(ns, sound), "gain": AUDITION_GAIN,
                      "muted": False, "ducks": ducks or [], "stem": stem, "group": "audition", "law": "level"})

    for p in parts:
        opts = options(p, out)
        if len(opts) > 2:
            opts.pop("synth-sample", None)        # one rendered note as a sample: only when there is nothing else
        if p["role"] == "vocal":
            opts = {"sample": opts["sample"]}     # a voice is never rebuilt
        for how, sound in opts.items():
            ns, ducks = p["notes"], p["ducks"]
            if ducks and how == "sample":
                ns, ducks = pumped_split(ns, clock), []
            if sound.get("pump"):
                ducks = pump_ducks(sound, ducks, ns)
            add(p["id"], how, sound, ns, p["stem"], ducks)
            cands[-1].update(law=sound.get("law") or "level", part=p["id"])
    for key, src, ns in (("melody", msrc, melody), ("chords", csrc, chords)):
        if src and ns:
            hows = [h for h in PREFER if h in options(src, out)]
            for how in ([h for h in hows if h != "synth-sample"] or hows):
                s = _borrowed(src, out, ns, how, f"-{key}")
                if s["how"] == how:
                    add(key, how, s, ns, src["stem"], pump_ducks(s, [], ns) if s.get("pump") else None)
                    cands[-1].update(law=s.get("law") or "level", part=src["id"])
    return cands


# ------------------------------------------------------------------------------------------ LMMS runs

PIDS: list[int] = []          # every LMMS process this module started (all are waited for or killed)


def run_lmms(args: list[str], cwd: Path, timeout: float = 900.0, exe: Path | None = None) -> int:
    """Run lmms.exe headless with its own config file (never ~/.lmmsrc.xml). Returns the exit code;
    the process is killed on timeout."""
    exe = exe or lmms_exe()
    if exe is None:
        raise FileNotFoundError("lmms.exe not found (set REA_AUDIO_LMMS)")
    cwd = Path(cwd)
    cwd.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="2")
    with open(cwd / "lmms.log", "ab") as log:
        p = subprocess.Popen([str(exe), "-c", str(cwd / "lmmsrc.xml")] + args, stdout=log, stderr=subprocess.STDOUT,
                             env=env, cwd=str(cwd), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        PIDS.append(p.pid)
        _limit_cores(p)
        try:
            return p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            return -9


def _limit_cores(p: subprocess.Popen) -> None:
    """Keep one LMMS process on LMMS_CORES cores (Windows affinity; LMMS 1.2.2 has no thread-count
    setting and starts a mixer thread per core). Processes started one after another get the next
    group of cores, so two renders at once do not share theirs."""
    if os.name != "nt":
        return
    try:
        import ctypes
        n = os.cpu_count() or LMMS_CORES
        groups = max(1, n // LMMS_CORES)
        first = ((len(PIDS) - 1) % groups) * LMMS_CORES
        mask = sum(1 << (first + i) for i in range(min(LMMS_CORES, n)))
        ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(int(p._handle)), ctypes.c_size_t(mask))
    except Exception:
        pass


def render_mix(mmp: Path, wav: Path, exe: Path | None = None, timeout: float = 900.0, float_: bool = True) -> Path | None:
    """`lmms render`: the whole project into `wav`. float_: 32-bit float samples (`-a`), so a sample
    over full scale is seen as such instead of being cut at the 16-bit ceiling."""
    Path(wav).unlink(missing_ok=True)
    status = run_lmms(["render", str(mmp.absolute()), "-o", str(wav.absolute()), "-f", "wav"]
                      + (["-a"] if float_ else []), Path(wav).parent, timeout, exe)
    return wav if status == 0 and wav.is_file() and wav.stat().st_size > 44 else None


def clip_stats(wav: Path) -> dict:
    """{peak, peak_db, clipped (samples at or over CLIP in any channel), first_s}: the numbers the
    measure step fails on."""
    import soundfile as sf
    y, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    a = np.abs(y).max(axis=1) if len(y) else np.zeros(1, np.float32)
    over = np.flatnonzero(a >= CLIP)
    peak = float(a.max()) if len(a) else 0.0
    return {"peak": round(peak, 5), "peak_db": round(20 * math.log10(peak + 1e-12), 2), "clipped": int(len(over)),
            "first_s": round(float(over[0]) / sr, 3) if len(over) else None}


CLICK_S = 0.008                # see declick()


def declick(wav: Path, head_s: float = CLICK_S) -> bool:
    """Remove the start-of-file click of `lmms rendertracks`. Measured on LMMS 1.2.2 (2026-12-12, 36
    track renders of the-sun-will-rise): every track after the first in one process can start with a
    one- or two-sample spike in ONE channel at about 2.5 ms, up to full scale, while no note plays.
    It ruled the peak-limited level (level_for capped a sub bass 18 dB too quiet) and the onset
    numbers. The first `head_s` are zeroed when their peak is over 4x the peak of the next 50 ms (a
    note that really starts at 0 s rings on into that window and is left alone). True if it wrote."""
    import soundfile as sf
    try:
        info = sf.info(str(wav))
        y, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    except Exception:
        return False
    n = int(head_s * sr)
    if len(y) <= n:
        return False
    head = float(np.abs(y[:n]).max())
    after = float(np.abs(y[n:n + int(0.05 * sr)]).max()) if len(y) > n else 0.0
    if head < 1e-3 or head <= 4.0 * after:
        return False
    y[:n] = 0.0
    tmp = Path(wav).with_name(Path(wav).name + ".tmp.wav")
    sf.write(str(tmp), y, sr, subtype=info.subtype)
    os.replace(tmp, wav)
    return True


def render_tracks(mmp: Path, folder: Path, names: list[str], exe: Path | None = None, timeout: float = 3600.0,
                  float_: bool = True) -> dict[str, Path]:
    """`lmms rendertracks`: {track name: wav} for the unmuted tracks in `names` (project order).
    LMMS names each file "<n>_<track name>.wav" with the characters it does not like removed, so the
    files are matched to `names` by their number. float_: 32-bit float files (see render_mix)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    def numbered():
        got = [(int(f.name.split("_", 1)[0]), f) for f in folder.glob("*.wav") if f.name.split("_", 1)[0].isdigit()]
        return sorted(got)

    sha = hashlib.sha256(Path(mmp).read_bytes() + (b"float" if float_ else b"")).hexdigest()
    mark = folder / "rendered.sha256"
    files = numbered()
    if not (mark.exists() and mark.read_text() == sha and len(files) == len(names)):   # else: this very project is already rendered
        mark.unlink(missing_ok=True)
        for _, old in files:
            old.unlink()
        run_lmms(["rendertracks", str(mmp), "-o", str(folder), "-f", "wav"] + (["-a"] if float_ else []), folder, timeout, exe)
        files = numbered()
        if len(files) == len(names):
            mark.write_text(sha)
    for _, f in files:
        declick(f)
    return {n: f for n, (_, f) in zip(names, files)} if len(files) == len(names) else {}


def render_many(track: dict, out: Path, tracks: list[dict], folder: Path, exe: Path | None = None,
                jobs: int | None = None) -> dict[str, Path]:
    """Each plan track rendered alone: the tracks are dealt over `jobs` projects and that many LMMS
    processes run at once (one process renders its tracks one after the other)."""
    from concurrent.futures import ThreadPoolExecutor
    from . import lmms
    folder = Path(folder)
    live = [t for t in tracks if not t["muted"]]
    jobs = max(1, min(jobs or AUDITION_JOBS, len(live)))
    groups = [live[i::jobs] for i in range(jobs)]

    def one(i: int) -> dict[str, Path]:
        d = folder / f"job{i}"
        d.mkdir(parents=True, exist_ok=True)
        mmp = d / "tracks.mmp"
        xml = lmms.build(track, out, tracks=groups[i], reference=False, master=False)
        mmp.write_text(xml, encoding="utf-8")
        # a part played on one cycle per octave (octave_split) is several LMMS tracks: render them all,
        # then sum each part's tracks (they share one mixer channel, whose chain is linear without the bus)
        names = [e.get("name") for e in ET.fromstring(xml.split("\n", 2)[2]).iter("track")
                 if e.get("type") == "0" and e.get("muted") == "0"]
        got = render_tracks(mmp, d / "tracks", names, exe)
        if not got:
            return {}
        res: dict[str, Path] = {}
        for j, t in enumerate(groups[i]):
            subs = [got[n] for n in names if n in got and (n == t["name"] or n.startswith(t["name"] + " keys ")
                                                            or n == t["name"] + " other keys")]
            if len(subs) == 1:
                res[t["name"]] = subs[0]
            elif subs:
                import soundfile as sf
                ys = [sf.read(str(f), dtype="float32", always_2d=True) for f in subs]
                n_ = max(len(y) for y, _ in ys)
                acc = np.zeros((n_, ys[0][0].shape[1]), np.float32)
                for y, _ in ys:
                    acc[:len(y)] += y
                dst = d / "summed" / f"{j:02d}.wav"
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.stem + ".tmp.wav")
                sf.write(str(tmp), acc, ys[0][1], subtype="FLOAT")
                os.replace(tmp, dst)
                res[t["name"]] = dst
        return res

    got: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        for r_ in ex.map(one, range(jobs)):
            got.update(r_)
    return got


# ------------------------------------------------------------------------------------------ measuring

MSR = 22050
HOP = 512


def to_song_time(y: np.ndarray, sr: int, track: dict, n_out: int) -> np.ndarray:
    """An LMMS render moved onto the song's own timeline (mono, MSR): LMMS plays whole BPM only and
    starts with lead-in bars, so render second s is song second t where the LMMS clock reaches the
    tick the song's clock gives t."""
    from . import lmms
    clock = midi.Clock(track)
    tmap = lmms.tempo_map(clock)
    t = np.arange(0.0, n_out / MSR + 1.0, 0.25)
    s = np.array([_lmms_seconds(tmap, clock.tick(x) * TPQ / midi.PPQ) for x in t])
    if clock.segs:                                   # before the first tick the clock clamps: run straight back
        t0 = clock.segs[0][0]
        k = t < t0
        s[k] = _lmms_seconds(tmap, 0) + (t[k] - t0)
    want = np.interp(np.arange(n_out) / MSR, t, s) * sr
    return np.interp(want, np.arange(len(y)), y, left=0.0, right=0.0).astype(np.float32)


def _lmms_seconds(tmap, tick: float) -> float:
    secs = 0.0
    for i, (k0, bpm) in enumerate(tmap):
        k1 = tmap[i + 1][0] if i + 1 < len(tmap) else math.inf
        if tick <= k0:
            break
        secs += (min(tick, k1) - k0) * 60.0 / (bpm * TPQ)
    return secs


def load_mono(p: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf
    y, sr = sf.read(str(p), dtype="float32", always_2d=True)
    return y.mean(axis=1), sr


def _song_file(out: Path, work_rel: str, kit_name: str, shift: float) -> np.ndarray | None:
    """An audio file of the breakdown on SONG time, mono at MSR: the work/ copy, else the kit's copy
    with its lead-in padding (the clock's audio offset) taken off again."""
    import librosa
    for p, pad in ((Path(out) / "work" / work_rel, 0.0), (Path(out) / "remake" / "kit" / kit_name, shift)):
        if p.exists():
            y, sr = load_mono(p)
            y = y[int(round(pad * sr)):]
            return librosa.resample(y, orig_sr=sr, target_sr=MSR) if sr != MSR else y
    return None


def stem_audio(out: Path, names, shift: float = 0.0) -> np.ndarray | None:
    """The sum of the named stems, mono at MSR, on song time (`shift` = midi.Clock.shift, used only
    when a stem has to be read from the padded kit copy)."""
    tot = None
    for n in ([names] if isinstance(names, str) else names):
        y = _song_file(out, f"stems/{n}.wav", f"stem-{n}.wav", shift)
        if y is not None:
            tot = y if tot is None else tot[:min(len(tot), len(y))] + y[:min(len(tot), len(y))]
    return tot


def joint_gains(cols: dict[str, np.ndarray], target: np.ndarray) -> dict[str, float]:
    """Gains that make several renders TOGETHER sit where one stem sits: non-negative least squares
    of the renders' mel magnitudes against the stem's. Matching each render to the stem on its own
    would give a quiet hat the level of the whole kit wherever it plays."""
    from scipy.optimize import nnls
    keys = list(cols)
    T = min([target.shape[1]] + [cols[k].shape[1] for k in keys])
    on = np.zeros(T, bool)
    for k in keys:
        e = cols[k][:, :T].sum(axis=0)
        on |= e > e.max() * 1e-3
    if on.sum() < 8:
        return {}
    A = np.stack([cols[k][:, :T][:, on].reshape(-1) for k in keys], axis=1).astype(np.float64)
    x, _ = nnls(A, target[:, :T][:, on].reshape(-1).astype(np.float64))
    return {k: float(v) for k, v in zip(keys, x)}


def note_mask(notes: list[dict], n_frames: int, pad: float = 0.12) -> np.ndarray:
    """Frames (HOP at MSR) in which these notes sound."""
    m = np.zeros(n_frames, bool)
    for n in notes:
        a = int(max(0.0, n["start"] - 0.02) * MSR / HOP)
        b = int((max(n["end"], n["start"] + 0.05) + pad) * MSR / HOP) + 1
        m[a:b] = True
    return m


def _mel_db(y: np.ndarray) -> np.ndarray:
    import librosa
    S = librosa.feature.melspectrogram(y=y, sr=MSR, n_fft=2048, hop_length=HOP, n_mels=64, fmin=30.0, power=2.0)
    return S


def _onsets(y: np.ndarray) -> np.ndarray:
    import librosa
    return librosa.onset.onset_detect(y=y, sr=MSR, hop_length=256, backtrack=False, units="time")


def onset_f(ref: np.ndarray, est: np.ndarray, tol: float = ONSET_TOL) -> tuple[float, float, float]:
    """(F, precision, recall): each reference onset matches at most one estimated onset within tol."""
    ref, est = np.sort(np.asarray(ref, float)), np.sort(np.asarray(est, float))
    if not len(ref) or not len(est):
        return 0.0, 0.0, 0.0
    hit, j = 0, 0
    for r_ in ref:
        while j < len(est) and est[j] < r_ - tol:
            j += 1
        if j < len(est) and abs(est[j] - r_) <= tol:
            hit += 1
            j += 1
    p, r = hit / len(est), hit / len(ref)
    return (2 * p * r / (p + r) if p + r else 0.0), p, r


def score(ren: np.ndarray, stem: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """How close a render (already on song time, MSR) is to a stem, over the masked frames:
    mel_db   mean |difference| of the two log-mel spectrograms (64 bands, 60 dB range under the
             stem's loudest band) after the render is scaled to the stem's energy there. 0 = the same.
    onset_f  F-measure of the render's detected onsets against the stem's, +-30 ms.
    env_r    correlation of the two loudness curves (does it get loud and quiet where the stem does).
    gain     linear gain that gives the render the stem's RMS over those frames."""
    n = min(len(ren), len(stem))
    ren, stem = ren[:n], stem[:n]
    A, B = _mel_db(ren), _mel_db(stem)
    T = min(A.shape[1], B.shape[1])
    m = np.ones(T, bool) if mask is None else mask[:T].copy()
    if m.sum() < 8:
        return {"mel_db": None, "onset_f": None, "env_r": None, "gain": 1.0, "frames": int(m.sum())}
    ea, eb = float(A[:, :T][:, m].sum()), float(B[:, :T][:, m].sum())
    gain = math.sqrt(eb / ea) if ea > 1e-12 and eb > 1e-12 else 1.0
    Ad = 10 * np.log10(A[:, :T][:, m] * gain * gain + 1e-12)
    Bd = 10 * np.log10(B[:, :T][:, m] + 1e-12)
    top = float(Bd.max())
    Ad, Bd = np.clip(Ad, top - 60, None), np.clip(Bd, top - 60, None)
    mel = float(np.mean(np.abs(Ad - Bd)))
    la, lb = 10 * np.log10(A[:, :T].sum(axis=0)[m] * gain * gain + 1e-9), 10 * np.log10(B[:, :T].sum(axis=0)[m] + 1e-9)
    la, lb = np.clip(la, lb.max() - 50, None), np.clip(lb, lb.max() - 50, None)
    env_r = float(np.corrcoef(la, lb)[0, 1]) if la.std() > 1e-6 and lb.std() > 1e-6 else 0.0
    ft = np.arange(T) * HOP / MSR
    keep = lambda on: np.array([t for t in on if m[min(T - 1, int(np.searchsorted(ft, t)))]])
    f, p, r = onset_f(keep(_onsets(stem)), keep(_onsets(ren)))
    return {"mel_db": round(mel, 2), "onset_f": round(f, 3), "onset_p": round(p, 3), "onset_r": round(r, 3),
            "env_r": round(env_r, 3), "gain": round(gain, 4), "frames": int(m.sum())}


def beat_times(track: dict) -> np.ndarray:
    out = []
    for b in track.get("bars") or []:
        k = int(b.get("beats") or (track.get("rhythm") or {}).get("beats_per_bar") or 4)
        out += [b["t0"] + i * (b["t1"] - b["t0"]) / k for i in range(k)]
    return np.array(out, float)


def _beat_profile(y: np.ndarray, beats: np.ndarray, mask: np.ndarray, bins: int = 16) -> np.ndarray | None:
    """Mean level (dB) in each 16th of a beat, over the beats in which the part plays throughout."""
    rows_ = []
    for b0, b1 in zip(beats[:-1], beats[1:]):
        i0, i1 = int(b0 * MSR), int(b1 * MSR)
        if i1 - i0 < bins * 8 or i1 > len(y) or not mask[int(b0 * MSR / HOP): int(b1 * MSR / HOP) + 1].all():
            continue
        e = np.linspace(i0, i1, bins + 1).astype(int)
        rows_.append([10 * np.log10(float(np.mean(y[e[k]:e[k + 1]] ** 2)) + 1e-10) for k in range(bins)])
    return np.mean(rows_, axis=0) if len(rows_) >= 8 else None


def duck_shaped(d: np.ndarray) -> bool:
    """Is a level-over-a-beat curve (16 steps, dB, 0 = its top) the shape of a sidechain: lowest on
    the beat (the last 16th before it to the second after), back up at least 3/8 of a beat later,
    climbing all the way (one stumble of > 1.5 dB allowed)? A plucked note is the opposite shape
    (loud on the beat, fading), and a rhythm the notes got wrong dips anywhere."""
    i = int(np.argmin(d))
    if i not in (15, 0, 1, 2):
        return False
    rel = (int(np.argmax(d)) - i) % 16
    if rel < 6:
        return False
    seq = [float(d[(i + k) % 16]) for k in range(rel + 1)]
    return sum(1 for a, b in zip(seq, seq[1:]) if b < a - 1.5) <= 1


def pump_residual(stem: np.ndarray, ren: np.ndarray, track: dict, notes: list[dict], min_db: float = 8.0) -> list[dict]:
    """The pump the notes do not explain. Per section, the stem's level over a beat (16 steps) minus
    the same curve of the render of these notes: what is left is a volume move that happens on every
    beat whatever is played. It is used only when it is the SAME move section after section: >= min_db
    deep, its curve correlating >= 0.8 with the median curve of all such sections, in at least two
    sections and at least half of those where the part plays long enough to measure. A band whose
    notes simply swell and fade differently from the render leaves a residue of a different shape in
    every section, and that is left alone. Returned in the pattern layer's `ducks` form
    ({sec, start, end, depth_db, dip_at, peak_at, profile_db, sidechain_shaped}); `sidechain_shaped`
    says whether the curve is lowest on the beat and climbs back (`duck_shaped`) - a curve that is
    full on the beat and falls away before the next one is a beat-synced volume move too, but
    something other than a kick-keyed duck made it."""
    beats = beat_times(track)
    if len(beats) < 16:
        return []
    mask = note_mask(notes, len(stem) // HOP + 2, pad=0.3)
    out, measured = [], 0
    for sec in track.get("sections") or []:
        bs = beats[(beats >= sec["start"] - 1e-3) & (beats <= sec["end"] + 1e-3)]
        if len(bs) < 9:
            continue
        ps, pr = _beat_profile(stem, bs, mask), _beat_profile(ren, bs, mask)
        if ps is None or pr is None:
            continue
        d = (ps - ps.max()) - (pr - pr.max())
        on = pr >= pr.max() - 12.0                    # steps where these notes actually sound: elsewhere
        if on.sum() < 6:                              # a volume move cannot be told from a rest
            continue
        idx = np.arange(16)
        near = lambda i: min(idx[on], key=lambda j: min(abs(i - j), 16 - abs(i - j)))
        d = np.array([d[i] if on[i] else d[near(i)] for i in idx])
        d = np.convolve(np.r_[d[-1], d, d[0]], [0.2, 0.6, 0.2], mode="valid")       # the curve wraps: beat to beat
        d = np.clip(d - d.max(), -30.0, 0.0)
        depth = float(-d.min())
        measured += 1
        if depth >= min_db:
            out.append({"sec": sec.get("id"), "start": float(bs[0]), "end": float(sec["end"]), "depth_db": round(depth, 1),
                        "dip_at": round(float(np.argmin(d)) / 16, 2), "peak_at": round(float(np.argmax(d)) / 16, 2),
                        "profile_db": [round(float(v), 1) for v in d], "sidechain_shaped": duck_shaped(d),
                        "by": "stem minus render"})
    if len(out) < 2:
        return []
    med = np.median([o["profile_db"] for o in out], axis=0)
    same = [o for o in out if np.std(o["profile_db"]) > 0 and float(np.corrcoef(o["profile_db"], med)[0, 1]) >= 0.8]
    return same if len(same) >= max(2, 0.5 * measured) else []


def rank(s: dict) -> float:
    """One number to pick a candidate by (lower = closer): the spectral distance in dB plus
    RANK_ONSET_DB for a render none of whose onsets meet the stem's. The weight is a choice, not a
    measurement: a hit cut out of a stem carries that stem's bleed (the pad under the lead), which
    flatters its spectrum, while a part whose note starts cannot be found is a blur whatever its
    spectrum - so rhythm is priced at 12 dB. Every candidate's raw numbers are kept in the cache."""
    if s.get("mel_db") is None:
        return 1e9
    return s["mel_db"] + RANK_ONSET_DB * (1.0 - (s.get("onset_f") or 0.0))


# ------------------------------------------------------------------------------------------ audition

def _signature(track: dict, out: Path, patch_root: Path | None) -> str:
    h = hashlib.sha256()
    parts = load_parts(track, out, patch_root)
    h.update(repr((VERSION, [(p["id"], len(p["notes"]), round(p["seconds"], 3), repr(sorted((p["patch"] or {}).items(), key=str))[:4000],
                              (p.get("rebuild") or {}).get("signature"), (p.get("rebuild") or {}).get("loss_db"))
                             for p in parts], len((track.get("_notes") or {}).get("melody") or []),
                   len((track.get("harmony") or {}).get("chords") or []))).encode())
    return h.hexdigest()[:16]


def cached_sounds(track: dict, out: Path, patch_root: Path | None = None, stale_ok: bool = True) -> dict | None:
    """The last audition's choices. An audition of other patches or notes (signature differs) is
    still used with stale_ok: a level measured for last week's kick beats no level at all; a sound
    that no longer exists falls back to the default in plan()."""
    c = read_json(Path(out) / "work" / "lmms_sounds.json")
    if c and c.get("sounds") and (stale_ok or c.get("signature") == _signature(track, out, patch_root)):
        return c["sounds"]
    return None


def chosen_by(out: Path) -> str | None:
    """Who picked the cached sounds ("rea_audio.ear v2"), None for a cache older than the ear."""
    return (read_json(Path(out) / "work" / "lmms_sounds.json") or {}).get("judge")


def cache_is_fresh(track: dict, out: Path, patch_root: Path | None = None) -> bool:
    c = read_json(Path(out) / "work" / "lmms_sounds.json")
    return bool(c and c.get("signature") == _signature(track, out, patch_root))


def human_grades(slug: str) -> dict[str, dict[str, float]]:
    """{instrument id: {how: grade 1-5}}: what a person said about this song's sounds (the grade page
    and what was said about a project, ~/.rea-audio/grades.jsonl; a later grade replaces an earlier one)."""
    got: dict[str, dict[str, float]] = {}
    try:
        from .. import ear
        for r_ in ear.read_grades():
            how = (r_.get("candidate") or {}).get("how")
            if r_.get("slug") == slug and r_.get("instrument") and how and r_.get("grade") is not None:
                got.setdefault(str(r_["instrument"]), {})[str(how)] = float(r_["grade"])
    except Exception:
        pass
    return got


def ear_of(track: dict, out: Path, wav: Path, part: str, notes: list[dict] | None = None, warp: dict | None = None) -> dict:
    """rea_audio.ear's verdict on an LMMS render of the whole song against the lab instrument `part`
    (its stem, judged where the stem holds most of the mix, on its measured hits). `notes`: judge on
    these notes instead (the Melody / Chords tracks borrow an instrument's sound for other notes)."""
    from .. import ear
    ref, ctx = ear.reference_for(out, part, track)
    if notes is not None:
        ctx["hits"] = [{"t": n["start"], "end": n["end"], "pitch": n["pitch"]} for n in notes]
        ctx["sibling_hits"] = []
    ctx["warp"] = warp or ear.lmms_warp(track)
    e = ear.compare(str(wav), ref, ctx)
    return {"score": e.get("score"), "grade": e.get("grade"), "verdict": e.get("verdict"), "words": (e.get("words") or [])[:3],
            "errs": e.get("errs"), "independent": e.get("independent"), "confidence": e.get("confidence"),
            "confidence_words": e.get("confidence_words"), "warnings": e.get("warnings") or None}


def choose(scores: dict, ears: dict, grades: dict | None = None) -> tuple[str | None, str, str | None]:
    """(the how that plays, why, the ear's own pick when a person's grade overrode it).
    Only sounds made by rea-audio can play ("sample" is the reference). The ear's score decides
    (the old spectral rank only when the ear could not run); a note of the lab's patch rendered once
    and played as a sample is taken only when there is nothing else. A LIVE synth (LIVE: every knob
    turnable in LMMS) within LIVE_MARGIN ear points of a rendered pick plays instead of it: the listener's
    verdicts (2026-12-12) put a live TripleOscillator + its measured pump at the top and a rendered
    note played as a sample at the bottom, and the ear cannot tell a few points apart. A person's
    grade outranks the ear: a sound graded KEEP_GRADE or more keeps playing, one graded DROP_GRADE or
    less is out while another is left."""
    grades = grades or {}
    hows = [h for h in scores if h != "sample"]
    if not hows:
        return None, "nothing but the cut sample", None
    pool = [h for h in hows if grades.get(h, 3) > DROP_GRADE] or hows
    pool = [h for h in pool if h != "synth-sample"] or pool
    by_ear = all((ears.get(h) or {}).get("score") is not None for h in pool)
    val = (lambda h: ears[h]["score"]) if by_ear else (lambda h: -rank(scores[h]))
    best = max(pool, key=val)
    why = "the ear's score" if by_ear else "the spectral rank (the ear did not run)"
    if by_ear and best not in LIVE:
        live = [h for h in pool if h in LIVE and val(h) >= val(best) - LIVE_MARGIN]
        if live:
            pick = max(live, key=val)
            why = (f"a live synth within {LIVE_MARGIN:g} points of the ear's pick ({HOW_WORDS.get(best, best)} "
                   f"{val(best):.0f}, this {val(pick):.0f})")
            best = pick
    kept = max((h for h in hows if grades.get(h, 0) >= KEEP_GRADE), key=lambda h: grades[h], default=None)
    if kept and kept != best:
        return kept, f"a person graded it {grades[kept]:g} of 5", best
    return best, why + (f"; a person graded it {grades[best]:g} of 5" if best in grades else ""), None


PEAK_CAP = 1.0                 # no candidate is asked to peak over full scale in the audition (stage() then sets the real headroom)


def level_for(sc: dict) -> float:
    """The track gain for a candidate: the gain that gives its render the stem's energy where it
    plays, but never one that takes the track's own peak past full scale. A part that is all short
    peaks (a pump 40 dB deep) cannot carry a sustained stem's energy without clipping; it is then as
    loud as a track can be and no louder."""
    g = float(sc.get("gain") or 1.0) * AUDITION_GAIN
    peak = float(sc.get("peak") or 0.0)
    if peak > 1e-6:
        g = min(g, PEAK_CAP * AUDITION_GAIN / peak)
    return round(max(0.02, min(500.0, g)), 4)


def audition_dir(out: Path) -> Path:
    """Where the audition's LMMS renders stay (the grade page plays them): out/work/lmms-audition."""
    return Path(HELPER_DIR) / "audition" if HELPER_DIR else Path(out) / "work" / "lmms-audition"


def audition(track: dict, out: Path, patch_root: Path | None = None, exe: Path | None = None,
             keep: Path | None = None, save: bool = True, log=print) -> dict:
    """Render every candidate with LMMS, judge it with rea_audio.ear against the instrument in the
    song, pick one per part (choose()). Returns {key: {how, why, gain, gains: {how}, ear: {how:
    {score, verdict, words}}, scores: {how: the old spectral numbers + level}, [alt], [ducks]}} and
    (save=True) caches it in work/lmms_sounds.json, keeps the renders in work/lmms-audition/ and lists
    them in work/candidates.json for the grade page. `keep`: another folder for the renders."""
    from .. import ear
    out = Path(out)
    exe = exe or lmms_exe()
    if exe is None:
        raise FileNotFoundError("lmms.exe not found (set REA_AUDIO_LMMS)")
    cands = audition_plan(track, out, patch_root)
    if not cands:
        return {}
    scratch = None if (keep or save) else Path(tempfile.mkdtemp(prefix="lmms-audition-", dir=str(_scratch())))
    tmp = Path(keep) if keep else (audition_dir(out) if save else scratch)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        files = render_many(track, out, cands, tmp, exe)
        if len(files) < len(cands):
            raise RuntimeError(f"LMMS did not render the audition tracks (see the lmms.log files under {tmp})")
        stems: dict[str, np.ndarray | None] = {}
        res: dict[str, dict] = {}
        pumps: dict[tuple, list] = {}
        mags: dict[tuple, np.ndarray] = {}
        shift = midi.Clock(track).shift
        warp = ear.lmms_warp(track)
        grades = human_grades(out.name)
        listed: dict[str, list] = {}
        for c in cands:
            key, how = c["key"].split("~")
            if c["stem"] not in stems:
                stems[c["stem"]] = stem_audio(out, c["stem"], shift)
            st = stems[c["stem"]]
            if st is None:
                continue
            y, sr = load_mono(files[c["name"]])
            ren = to_song_time(y, sr, track, len(st))
            s = score(ren, st, note_mask(c["notes"], len(st) // HOP + 1))
            s["peak"] = round(float(np.max(np.abs(y))) if len(y) else 0.0, 5)
            mags[(key, how)] = np.sqrt(_mel_db(ren)).astype(np.float32)
            v = res.setdefault(key, {"scores": {}, "ear": {}})
            v["scores"][how] = s
            try:
                v["ear"][how] = ear_of(track, out, files[c["name"]], c["part"], c["notes"] if key in ("melody", "chords") else None, warp)
            except Exception as e:
                v["ear"][how] = {"score": None, "error": f"{type(e).__name__}: {e}"}
            if c["stem"] != "drums" and not c["ducks"] and not c["sound"].get("oneshot"):
                pumps[(key, how)] = pump_residual(st, ren, track, c["notes"])
            if key == c["part"]:
                listed.setdefault(key, []).append({"id": how, "label": HOW_WORDS.get(how, how), "how": how,
                                                   "wav": str(files[c["name"]]), "time": "lmms"})
            e_ = v["ear"][how]
            log(f"  {key:22s} {how:15s} ear {e_.get('score')} ({e_.get('verdict')})  mel {s['mel_db']} dB  onset F {s['onset_f']}  gain {s['gain']}")
        for key, v in res.items():
            how, why, other = choose(v["scores"], v["ear"], grades.get(key))
            v["gains"] = {h: level_for(sc) for h, sc in v["scores"].items()}
            v.update({"how": how, "why": why})
            if how is None:
                continue
            v["gain_alone"] = v["gains"][how]
            v.update({"gain": v["gains"][how], "rank": round(rank(v["scores"][how]), 2)})
            if other:
                v["alt"] = {"how": other, "why": "the ear scored it highest", "ducks": pumps.get((key, other)) or None}
            if pumps.get((key, how)):
                v["ducks"] = pumps[(key, how)]
                log(f"  {key}: the stem pumps under these notes in {len(v['ducks'])} section(s), "
                    f"up to {max(d['depth_db'] for d in v['ducks'])} dB per beat")
            log(f"  {key}: plays {how} ({why})")
        # levels: the tracks that will play together on one stem are levelled together
        by_stem: dict[str, list[str]] = {}
        for t in plan(track, out, res, patch_root):
            if not t["muted"] and (t["key"], t["sound"]["how"]) in mags:
                by_stem.setdefault(t["stem"], []).append(t["key"])
        for stem, keys in by_stem.items():
            if len(keys) < 2 or stems.get(stem) is None:
                continue
            got = joint_gains({k: mags[(k, res[k]["how"])] for k in keys}, np.sqrt(_mel_db(stems[stem])))
            for k, x in got.items():
                alone = res[k]["gain_alone"]
                # never more than its own level + 3.5 dB, never buried more than 20 dB (a part) / 12 dB (melody, chords) under it
                floor = 0.25 if k in ("melody", "chords") else 0.1          # a tune is kept audible; a hat may sit low
                res[k]["gain"] = round(float(min(alone * 1.5, max(alone * floor, x * AUDITION_GAIN))), 4)
                res[k]["gains"][res[k]["how"]] = res[k]["gain"]
                res[k]["gain_by"] = f"levelled with {len(keys) - 1} other track(s) on the {stem} stem"
        # a sound a person graded KEEP_GRADE or more keeps the level and pump it was graded at: a new
        # joint levelling (other tracks changed) would otherwise move it (the Pumping bass must not regress)
        prev = (read_json(out / "work" / "lmms_sounds.json") or {}).get("sounds") or {}
        for k in frozen(out):
            old, new = prev.get(k) or {}, res.get(k)
            if not new or not old.get("how") or old.get("how") != new.get("how"):
                continue
            g = (old.get("gains") or {}).get(old["how"], old.get("gain"))
            if g is not None:
                new["gain"] = g
                new["gains"][new["how"]] = g
            for f in ("gain_alone", "gain_by", "ducks"):
                if f in old:
                    new[f] = old[f]
                else:
                    new.pop(f, None)
            new["kept"] = "a person graded this sound 4 or 5: the level and pump it was graded at are kept"
            log(f"  {k}: keeps the level a person graded it at ({g})")
        if save:
            write_json(out / "work" / "lmms_sounds.json", {"version": VERSION, "signature": _signature(track, out, patch_root),
                                                           "lmms": str(exe), "judge": f"rea_audio.ear v{ear.VERSION}", "sounds": res})
            if not keep:
                write_json(out / "work" / "candidates.json", {"version": 1, "by": "lmms_instruments.audition", "instruments": listed})
        return res
    finally:
        if scratch:
            shutil.rmtree(scratch, ignore_errors=True)


# ------------------------------------------------------------------------------------------ gain staging

LAG_MIN_MS = 3.0               # a measured lag under this is left alone (half an LMMS tick at 170 BPM is 3.7 ms)
LAG_MAX_MS = 40.0              # ... and one over this is not trusted (the next beat's hit is closer)
WIDTH_TOL_DB = 1.5             # sides this close to the stem's are left alone
FIT_LOSS_R = 0.01              # the fit check mutes a part when the group fits its stem no worse than this without it ...
FIT_ALONE_R = 0.1              # ... and the part alone follows the stem's low band less than this where it plays


def _stereo_song(p: Path, track: dict, n_out: int) -> np.ndarray:
    """A render (any channels) on song time at MSR: (2, n) float32."""
    import soundfile as sf
    y, sr = sf.read(str(p), dtype="float32", always_2d=True)
    ch = [y[:, 0], y[:, 1 if y.shape[1] > 1 else 0]]
    return np.stack([to_song_time(c, sr, track, n_out) for c in ch])


def _stem_stereo(out: Path, name: str) -> np.ndarray | None:
    """work/stems/<name>.wav on song time at MSR, (2, n)."""
    import soundfile as sf
    import librosa
    p = Path(out) / "work" / "stems" / f"{name}.wav"
    if not p.exists():
        return None
    y, sr = sf.read(str(p), dtype="float32", always_2d=True)
    ch = [y[:, 0], y[:, 1 if y.shape[1] > 1 else 0]]
    return np.stack([librosa.resample(c, orig_sr=sr, target_sr=MSR) if sr != MSR else c for c in ch])


def _band_of(y: np.ndarray, lo_q: float = 0.2, hi_q: float = 0.8) -> tuple[float, float]:
    """The band holding the middle of a render's energy (20th-80th percentile of its power over
    frequency, widened by half an octave each way), in Hz."""
    n = min(len(y), MSR * 30)
    # the loudest 30 s (a part that enters after the first 30 s left this all zeros: dragonborn's Screech 2)
    a0 = 0
    if len(y) > n:
        starts = np.arange(0, len(y) - n + 1, MSR * 10)
        a0 = int(starts[int(np.argmax([float(np.sum(y[s_:s_ + n] ** 2)) for s_ in starts]))])
    F = np.abs(np.fft.rfft(y[a0:a0 + n])) ** 2
    f = np.fft.rfftfreq(n, 1.0 / MSR)
    if not F.sum() > 0:
        return 20.0, 0.45 * MSR
    c = np.cumsum(F) / F.sum()
    lo, hi = f[min(len(f) - 1, np.searchsorted(c, lo_q))], f[min(len(f) - 1, np.searchsorted(c, hi_q))]
    return max(20.0, lo / 1.41), min(0.45 * MSR, max(hi * 1.41, lo * 2.0))


def _band_env(y: np.ndarray, band: tuple[float, float], hop: int = 22) -> np.ndarray:
    """|band-passed y| smoothed over 2 ms, one value per `hop` samples (1 ms at MSR), zero phase."""
    import scipy.signal as ss
    sos = ss.butter(2, band, btype="bandpass", fs=MSR, output="sos")
    e = np.abs(ss.sosfiltfilt(sos, y))
    k = max(1, int(0.002 * MSR))
    e = np.convolve(e, np.ones(k) / k, mode="same")
    return e[::hop]


def track_lag(ren: np.ndarray, stem: np.ndarray, notes: list[dict], band: tuple[float, float] | None = None) -> dict:
    """How late a render (song time, MSR) plays against its stem, per note: the band-envelope
    cross-correlation in a +-60 ms window around each note start, searched over +-LAG_MAX_MS. The
    median over the notes where it is clear (r > 0.5; at least 8) is the lag; > 0 = the render is
    later. {lag_ms, notes, band}."""
    band = band or _band_of(ren)
    hop = 22
    a, b = _band_env(ren, band, hop), _band_env(stem, band, hop)
    fs = MSR / hop
    w, L = int(0.06 * fs), int(LAG_MAX_MS / 1000 * fs)
    lags = []
    for n in notes:
        i = int(n["start"] * fs)
        if i - w - L < 0 or i + w + L >= min(len(a), len(b)):
            continue
        x = a[i - w:i + w]
        if x.std() < 1e-9:
            continue
        best = (-2.0, 0)
        for k in range(-L, L + 1):
            yv = b[i - w + k:i + w + k]
            if yv.std() < 1e-9:
                continue
            r = float(np.corrcoef(x, yv)[0, 1])
            if r > best[0]:
                best = (r, k)
        if best[0] > 0.5:
            lags.append(-best[1] / fs * 1000.0)
    if len(lags) < 8:
        return {"lag_ms": None, "notes": len(lags), "band": [round(band[0]), round(band[1])]}
    return {"lag_ms": round(float(np.median(lags)), 2), "notes": len(lags), "band": [round(band[0]), round(band[1])],
            "spread_ms": round(float(np.percentile(lags, 75) - np.percentile(lags, 25)), 2)}


def sides_db(y2: np.ndarray, mask: np.ndarray | None = None) -> float | None:
    """Side energy against middle energy (dB) of a (2, n) signal over the masked HOP frames."""
    m, s = 0.5 * (y2[0] + y2[1]), 0.5 * (y2[0] - y2[1])
    n = len(m) // HOP
    em = (m[:n * HOP].reshape(n, HOP) ** 2).mean(1)
    es = (s[:n * HOP].reshape(n, HOP) ** 2).mean(1)
    k = np.ones(n, bool) if mask is None else mask[:n]
    if k.sum() < 8 or em[k].sum() < 1e-12:
        return None
    return round(10 * math.log10(es[k].sum() / em[k].sum() + 1e-12), 2)


def low_env(y: np.ndarray, band=(25.0, 150.0)) -> np.ndarray:
    """10 ms level (dB) of a band of a song-time signal, floored 40 dB under its top."""
    import scipy.signal as ss
    sos = ss.butter(4, band, btype="bandpass", fs=MSR, output="sos")
    hop = int(0.01 * MSR)
    e = ss.sosfiltfilt(sos, y) ** 2
    n = len(e) // hop
    d = 10 * np.log10(e[:n * hop].reshape(n, hop).mean(1) + 1e-12)
    return np.maximum(d, d.max() - 40.0)


def _r(a: np.ndarray, b: np.ndarray, k: np.ndarray | None = None) -> float:
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    if k is not None:
        a, b = a[k[:n]], b[k[:n]]
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 8 and a.std() > 1e-9 and b.std() > 1e-9 else 0.0


def fit_check(renders: dict[str, np.ndarray], notes: dict[str, list[dict]], stem: np.ndarray,
              keep: set[str] = frozenset(), band=(25.0, 150.0)) -> tuple[dict, dict]:
    """Do the parts on one stem explain it? (song time, MSR, mono). The stem's band level (low_env)
    against the sum of the renders (r_all), against the sum without each part (r_without), and
    against each part alone over the frames where its notes sound (r_alone_where_it_plays). A part
    (not in `keep`) that alone follows the stem under FIT_ALONE_R and without which the others fit no
    worse (FIT_LOSS_R) is returned in `muted` {key: why}. Returns ({r_all, parts}, muted)."""
    target = low_env(stem, band)
    whole = low_env(np.sum(list(renders.values()), axis=0), band)
    r_all = _r(whole, target)
    fit, muted = {"r_all": round(r_all, 3), "parts": {}}, {}
    for k, y in renders.items():
        rest = [v for kk, v in renders.items() if kk != k]
        r_wo = _r(low_env(np.sum(rest, axis=0), band), target)
        nm = np.zeros(len(target), bool)
        for n in notes.get(k) or []:
            nm[int(n["start"] * 100):int(n["end"] * 100) + 10] = True
        r_k = _r(low_env(y, band), target, nm)
        fit["parts"][k] = {"r_without": round(r_wo, 3), "r_alone_where_it_plays": round(r_k, 3)}
        if k not in keep and r_wo >= r_all - FIT_LOSS_R and r_k < FIT_ALONE_R:
            muted[k] = (f"it does not follow the {band[0]:g}-{band[1]:g} Hz level of its stem where it plays (r {r_k:.2f}) and the "
                        f"other parts on that stem fit it as well without it (r {r_all:.2f} with, {r_wo:.2f} without)")
    return fit, muted


def loudness(wav_or_y, sr: int | None = None) -> float | None:
    """Integrated loudness (LUFS, ITU BS.1770 via pyloudnorm) of a file or an array."""
    import pyloudnorm
    import soundfile as sf
    if sr is None:
        y, sr = sf.read(str(wav_or_y), dtype="float64", always_2d=True)
    else:
        y = np.asarray(wav_or_y, np.float64)
    v = pyloudnorm.Meter(sr).integrated_loudness(y)
    return None if not np.isfinite(v) else round(float(v), 2)


def stage(track: dict, out: Path, folder: Path, sounds: dict | None = None, exe: Path | None = None, log=print,
          save: Path | None = None) -> dict:
    """Gain-stage the project with LMMS's own renders and return the levels (lmms.build plays them):
    1. every playing track rendered alone at DEFAULT_TRIM (32-bit float, no bus limiter);
    2. per track (not the ones a person graded KEEP_GRADE: they keep their exact sound): the lag
       against its stem (track_lag; notes move earlier by it when the moved render follows the
       stem's level better and loses no onsets), the width (sides against the stem's
       where it plays; a Stereo Matrix scales them), a rebuilt riser's level (its fitted noise RMS);
       per part on the bass stem, the fit check: a part that alone follows the stem's 25-150 Hz level
       less than FIT_ALONE_R where it plays, and without which the bass parts fit the stem no worse
       (FIT_LOSS_R), explains nothing of the stem: it is muted (one click away), with the numbers;
    3. renders again with those, and sets each track's mixer fader so it peaks at or under
       HEADROOM_DB alone (repeated until every track does);
    4. the remake bus limiter's input gain: the full mix is rendered with the limiter at LIMIT_DB
       and the gain moved until the mix's integrated loudness is the master's (within 0.5 LU), or
       the limiter's +20 dB input gain is used up (a master louder than that is louder than a
       clean -1 dBFS limiter makes it: the remaining gap is reported, never made up by clipping).
    `save`: write the levels there (work/lmms_levels.json is the project's)."""
    import soundfile as sf
    from . import lmms
    out, folder = Path(out), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sounds = sounds if sounds is not None else cached_sounds(track, out)
    lv = {"version": LEVELS_VERSION, "trims": {}, "width": {}, "shift_ms": {}, "muted": {},
          "bus": {"gain_db": 0.0, "limit_db": LIMIT_DB, "release_s": 0.06}, "measured": {}}
    master = _song_file(out, "master.wav", "00-original.wav", midi.Clock(track).shift)
    n_song = len(master) if master is not None else int(float((track.get("source") or {}).get("duration") or 60) * MSR)
    # 1 + 2
    pl = plan(track, out, sounds, levels=lv)
    live = [t for t in pl if not t["muted"]]
    files = render_many(track, out, pl, folder / "pass1", exe)
    stems: dict[str, np.ndarray | None] = {}
    ren: dict[str, np.ndarray] = {}
    meas = lv["measured"]
    for t in live:
        f = files.get(t["name"])
        if not f:
            continue
        y2 = _stereo_song(f, track, n_song)
        ren[t["key"]] = y2
        st = stems.setdefault(t["stem"], _stem_stereo(out, t["stem"]))
        row = meas.setdefault(t["key"], {"name": t["name"]})
        if st is None:
            continue
        mono, smono = y2.mean(0), st.mean(0)
        mask = note_mask(t["notes"], len(smono) // HOP + 2)
        if t["sound"]["how"] == "rebuilt-riser":
            fit = t["sound"]["riser"]
            rr = [float(np.sqrt(np.mean(mono[int(s_["start"] * MSR):int(s_["end"] * MSR)] ** 2)) + 1e-12) for s_ in fit["segments"]]
            k = float(np.median([tg / r_ for tg, r_ in zip(fit["rms"], rr)]))       # stem noise / render, where it sweeps
            lv["trims"][t["key"]] = DEFAULT_TRIM * DEFAULT_TRIM * k
            row["riser_level_x"] = round(k, 4)
        if t["frozen"]:
            row["frozen"] = "a person graded it 4 or 5: only the exact 6.02 dB of headroom"
            continue
        lag = track_lag(mono, smono, t["notes"])
        row["lag_before"] = lag
        if lag["lag_ms"] is not None and LAG_MIN_MS <= abs(lag["lag_ms"]) <= LAG_MAX_MS:
            # kept only when moving the render by it brings its level curve closer to the stem's
            # without costing onsets (a slow attack reads as lateness: moving a swell earlier by its
            # attack puts every note start early)
            k = int(round(lag["lag_ms"] / 1000.0 * MSR))
            moved_ = np.concatenate([mono[k:], np.zeros(k, mono.dtype)]) if k > 0 else np.concatenate([np.zeros(-k, mono.dtype), mono[:k or None]])
            s0, s1 = score(mono, smono, mask), score(moved_, smono, mask)
            row["lag_test"] = {"env_r": [s0["env_r"], s1["env_r"]], "onset_f": [s0["onset_f"], s1["onset_f"]]}
            if (s1["env_r"] or 0) >= (s0["env_r"] or 0) and (s1["onset_f"] or 0) >= (s0["onset_f"] or 0) - 0.02:
                lv["shift_ms"][t["key"]] = lag["lag_ms"]
        sd_r, sd_s = sides_db(y2, mask), sides_db(st[:, :y2.shape[1]], mask)
        row["sides_db"] = {"render": sd_r, "stem": sd_s}
        if sd_r is not None and sd_s is not None and sd_r > -40.0 and sd_r - sd_s > WIDTH_TOL_DB:
            # only ever narrower: the Stereo Matrix's knobs end at 1, so it cannot widen without
            # lowering the middle (measured: w = 2 halves it)
            lv["width"][t["key"]] = round(float(10 ** ((sd_s - sd_r) / 20.0)), 4)
    # the fit check, on the bass stem's low band
    bass = [t for t in live if t["stem"] == "bass" and t["key"] in ren]
    if stems.get("bass") is not None and len(bass) >= 2:
        fit, muted = fit_check({t["key"]: ren[t["key"]].mean(0) for t in bass}, {t["key"]: t["notes"] for t in bass},
                               stems["bass"].mean(0), {t["key"] for t in bass if t["frozen"]})
        lv["muted"].update(muted)
        meas["_bass_fit"] = fit
        log(f"  bass fit: {fit}")
    # 3: peaks, until every track is at or under the headroom
    peak_cap = 10 ** (HEADROOM_DB / 20.0)
    for rnd in range(4):
        pl = plan(track, out, sounds, levels=lv)
        files = render_many(track, out, pl, folder / f"pass{rnd + 2}", exe)
        over = 0
        for t in pl:
            if t["muted"] or t["name"] not in files:
                continue
            cs = clip_stats(files[t["name"]])
            meas.setdefault(t["key"], {"name": t["name"]})["peak_db"] = cs["peak_db"]
            if cs["peak"] > peak_cap * 1.0005:
                lv["trims"][t["key"]] = t["trim"] * peak_cap / cs["peak"] * 0.999
                over += 1
            elif t["key"] not in lv["trims"]:
                lv["trims"][t["key"]] = t["trim"]
        log(f"  stage pass {rnd + 2}: {over} track(s) over {HEADROOM_DB:g} dBFS")
        if not over:
            break
    # 4: the bus limiter's gain, to the master's loudness
    target = loudness(out / "work" / "master.wav") if (out / "work" / "master.wav").exists() else None
    lv["bus"]["target_lufs"] = target
    if target is not None:
        g, last = 0.0, None
        for i in range(6):
            lv["bus"]["gain_db"] = round(g, 2)
            mmp = folder / f"mix{i}.mmp"
            mmp.write_text(lmms.build(track, out, tracks=plan(track, out, sounds, levels=lv), reference=False, levels=lv),
                           encoding="utf-8")
            wav = render_mix(mmp, folder / f"mix{i}.wav", exe)
            if not wav:
                break
            L = loudness(wav)
            lv["bus"]["mix_lufs"] = L
            log(f"  bus gain {g:+.2f} dB -> mix {L} LUFS (master {target})")
            if L is None or abs(target - L) < 0.5:
                break
            # a limiter gives back less loudness per dB the harder it works: step by the slope measured
            # so far, and stop where one more dB of input buys under LIMIT_RETURN LU (past that it only
            # squashes: on the-sun-will-rise +14.8 -> +20 dB bought 0.5 LU and cost the mix's level
            # curve r 0.73 -> 0.67 and 4 ear points)
            slope = (L - last[1]) / (g - last[0]) if last and abs(g - last[0]) > 0.1 else 1.0
            if last and slope < LIMIT_RETURN:
                lv["bus"].update(gain_db=round(last[0], 2), mix_lufs=last[1],
                                 stopped=f"+1 dB into the limiter bought {slope:.2f} LU (under {LIMIT_RETURN:g})")
                break
            if g >= 20.0:
                break
            last = (g, L)
            g = float(min(20.0, max(-20.0, g + (target - L) / max(0.2, min(1.0, slope)))))
    if save:
        write_json(Path(save), lv)
    return lv


def hit_landing(times, y: np.ndarray, band: tuple[float, float], tol: float = ONSET_TOL) -> float | None:
    """Share of `times` (song seconds) within tol of an onset of the band (a 1 ms envelope's rise
    of 6 dB over 10 ms, at least 30 ms apart) in y (song time, MSR)."""
    times = np.asarray([float(t) for t in times], float)
    if not len(times):
        return None
    e = 20 * np.log10(_band_env(y, band) + 1e-9)
    rise = e[10:] - e[:-10]
    pk = np.flatnonzero((rise[1:-1] > 6.0) & (rise[1:-1] >= rise[:-2]) & (rise[1:-1] >= rise[2:])) + 1 + 10
    on = []
    for i in pk:
        if not on or i - on[-1] > 30:
            on.append(i)
    on = np.asarray(on, float) * 22 / MSR          # _band_env: one value per 22 samples
    if not len(on):
        return 0.0
    d = np.abs(times[:, None] - on[None, :]).min(axis=1)
    return round(float((d <= tol).mean()), 3)


DRUM_BANDS = {"kick": (30.0, 150.0), "snare-clap": (200.0, 2000.0), "hat": (5000.0, 10500.0), "ride-crash": (4000.0, 10500.0),
              "perc": (300.0, 4000.0), "tom": (60.0, 500.0)}


def hit_check(track: dict, out: Path) -> dict:
    """Do the drum hit lists land on real onsets of the drum stem? Per drum part: the share of the
    lab's hit_list and of the project's notes within ONSET_TOL of an onset in the part's band
    (DRUM_BANDS). A lab list that lands clearly worse than the notes (under 0.7 and 0.15 below) is
    not a fair yardstick: measure() then judges that part on its notes."""
    st = stem_audio(out, "drums", midi.Clock(track).shift)
    if st is None:
        return {}
    lab = {i["id"]: i for i in lab_of(out)}
    res = {}
    for p in load_parts(track, out):
        if p["stem"] != "drums":
            continue
        band = DRUM_BANDS.get(p["role"] or "", (200.0, 8000.0))
        hl = (lab.get(p["id"]) or {}).get("hit_list") or []
        a = hit_landing([h["t"] for h in hl], st, band)
        b = hit_landing([n["start"] for n in p["notes"]], st, band)
        res[p["id"]] = {"band_hz": list(band), "lab_hits_on_onsets": a, "notes_on_onsets": b, "lab_hits": len(hl),
                        "notes": len(p["notes"]),
                        "judge_on": "notes" if a is not None and b is not None and a < 0.7 and b >= a + 0.15 else "lab hits"}
    return res


def measure(track: dict, out: Path, folder: Path, sounds: dict | None = None, exe: Path | None = None, log=print,
            levels: dict | None = None) -> dict:
    """The project as it is written, heard by the ear: every PLAYING track rendered alone by LMMS
    (32-bit float, as it leaves its own mixer channel) and judged against its instrument in the song,
    and the full mix (through the remake bus limiter) against the master. Also per track: its peak,
    its lag against its stem, its sides; the melody's octave check; the drum hit-list check (a part
    whose lab hit list misses the stem's onsets is judged on its notes). Writes `folder`/measure.json
    and returns {"tracks": {key: {...}}, "mix": {...}, "clips": {...}}.
    FAILS (RuntimeError, after writing measure.json) when any render has a clipped sample or a track
    peaks over HEADROOM_DB alone."""
    from .. import ear
    from . import lmms
    out, folder = Path(out), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    levels = levels_of(out) if levels is None else levels
    pl = plan(track, out, sounds if sounds is not None else cached_sounds(track, out), levels=levels)
    live = [t for t in pl if not t["muted"]]
    files = render_many(track, out, pl, folder, exe)
    warp = ear.lmms_warp(track)
    checks = hit_check(track, out)
    res: dict = {"tracks": {}, "mix": {}, "clips": {}, "hit_check": checks}
    master = _song_file(out, "master.wav", "00-original.wav", midi.Clock(track).shift)
    n_song = len(master) if master is not None else None
    stems: dict = {}
    for t in live:
        f = files.get(t["name"])
        if not f:
            continue
        part = t.get("part") or t["key"]
        on_notes = t["key"] in ("melody", "chords") or (checks.get(part) or {}).get("judge_on") == "notes"
        try:
            e = ear_of(track, out, f, part, t["notes"] if on_notes else None, warp)
        except Exception as ex:
            e = {"score": None, "error": f"{type(ex).__name__}: {ex}"}
        cs = clip_stats(f)
        row = {"name": t["name"], "how": t["sound"]["how"], "file": str(f), **e, "peak_db": cs["peak_db"],
               "clipped": cs["clipped"], "judged_on": "notes" if on_notes else "lab hits"}
        res["clips"][t["name"]] = cs
        if n_song:
            st = stems.setdefault(t["stem"], _stem_stereo(out, t["stem"]))
            if st is not None:
                y2 = _stereo_song(f, track, n_song)
                mask = note_mask(t["notes"], st.shape[1] // HOP + 2)
                row["lag"] = track_lag(y2.mean(0), st.mean(0), t["notes"])
                row["sides_db"] = {"render": sides_db(y2, mask), "stem": sides_db(st[:, :y2.shape[1]], mask)}
                row.update({k: v for k, v in score(y2.mean(0), st.mean(0), mask).items() if k in ("onset_f", "env_r", "mel_db")})
        if t.get("octave_check"):
            row["octave_check"] = {k: v for k, v in t["octave_check"].items() if k != "moves"}
        res["tracks"][t["key"]] = row
        log(f"  {t['name']:48s} ear {e.get('score')} ({e.get('verdict')})  peak {cs['peak_db']} dBFS  clipped {cs['clipped']}")
    mmp = folder / "mix.mmp"
    mmp.write_text(lmms.build(track, out, tracks=pl, reference=False, levels=levels), encoding="utf-8")
    wav = render_mix(mmp, folder / "mix.wav", exe)
    res["mix"] = mix_numbers(track, out, wav)
    if wav:
        res["clips"]["mix"] = clip_stats(wav)
        res["mix"]["lufs"] = loudness(wav)
        res["mix"]["master_lufs"] = loudness(out / "work" / "master.wav") if (out / "work" / "master.wav").exists() else None
    log(f"  mix {res['mix']}")
    write_json(folder / "measure.json", res)
    bad = {k: v for k, v in res["clips"].items() if v["clipped"]}
    hot = {k: v["peak_db"] for k, v in res["clips"].items() if k != "mix" and v["peak_db"] > HEADROOM_DB + 0.05}
    if bad or hot:
        raise RuntimeError(f"measure failed: clipped samples in {sorted(bad)}" * bool(bad)
                           + (f"; tracks over {HEADROOM_DB:g} dBFS alone: {hot}" if hot else ""))
    return res


def mix_numbers(track: dict, out: Path, wav: Path | None) -> dict:
    """A full-mix render against the master: the ear (on the master's own onsets) + the old spectral numbers."""
    from .. import ear
    out = Path(out)
    if not wav or not Path(wav).exists():
        return {"error": "no mix render"}
    master = _song_file(out, "master.wav", "00-original.wav", midi.Clock(track).shift)
    if master is None:
        return {"error": "no master"}
    y, sr = load_mono(Path(wav))
    row = dict(score(to_song_time(y, sr, track, len(master)), master))
    row.pop("gain", None)
    try:
        e = ear.compare(str(wav), str(out / "work" / "master.wav"), {"warp": ear.lmms_warp(track), "beats": [float(b) for b in beat_times(track)],
                                                                    "pitched": False})
        row.update(ear=e.get("score"), verdict=e.get("verdict"), words=(e.get("words") or [])[:3])
    except Exception as ex:
        row["ear_error"] = f"{type(ex).__name__}: {ex}"
    return row


def _scratch() -> Path:
    d = Path(getattr(config, "SCRATCH", "D:/cache/tmp"))
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------------------------------ before / after

PART_STEMS = {"drums": ("drums",), "bass": ("bass",), "melody": ("other", "vocals"), "chords": ("other", "piano", "guitar")}


def compare(track: dict, out: Path, folder: Path, patch_root: Path | None = None, exe: Path | None = None,
            sounds: dict | None = None, log=print) -> dict:
    """BEFORE (the General MIDI project: Sf2 Player parts) against AFTER (the song's own sounds),
    each part rendered alone by LMMS and scored against its stem(s), plus the full mix against the
    master. Writes both projects and every render under `folder`; returns
    {part: {before: {...}, after: {...}}, "mix": {...}}."""
    from . import lmms
    out, folder = Path(out), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    exe = exe or lmms_exe()
    if sounds is None:
        sounds = (cached_sounds(track, out, patch_root, stale_ok=False)
                  or audition(track, out, patch_root, exe, save=False, log=log))
    n_song = None
    res: dict[str, dict] = {}
    shift = midi.Clock(track).shift
    stems = {k: stem_audio(out, v, shift) for k, v in PART_STEMS.items()}
    master = _song_file(out, "master.wav", "00-original.wav", shift)
    n_song = len(master) if master is not None else max(len(s) for s in stems.values() if s is not None)

    def part_mask(part: str, notes_by: dict) -> np.ndarray:
        return note_mask(notes_by.get(part) or [], n_song // HOP + 1)

    old_notes = lmms.part_notes(track)
    # BEFORE
    b = folder / "before"
    b.mkdir(exist_ok=True)
    mmp = b / "before.mmp"
    mmp.write_text(lmms.build_gm(track, out, reference=False), encoding="utf-8")
    names = [lmms.NAMES[p] for p in lmms.PART_ORDER if old_notes.get(p)]
    files = render_tracks(mmp, b / "tracks", names, exe)
    mix_b = render_mix(mmp, b / "mix.wav", exe)
    ren_b = {}
    for p in lmms.PART_ORDER:
        f = files.get(lmms.NAMES[p])
        if f:
            y, sr = load_mono(f)
            ren_b[p] = to_song_time(y, sr, track, n_song)
    # AFTER
    a = folder / "after"
    a.mkdir(exist_ok=True)
    pl = plan(track, out, sounds, patch_root)
    live = [t for t in pl if not t["muted"]]
    mmp = a / "after.mmp"
    mmp.write_text(lmms.build(track, out, tracks=pl, reference=False), encoding="utf-8")
    files = render_many(track, out, pl, a, exe)
    mix_a = render_mix(mmp, a / "mix.wav", exe)
    ren_a: dict[str, np.ndarray] = {}
    notes_a: dict[str, list] = {}
    for t in live:
        f = files.get(t["name"])
        if not f:
            continue
        y, sr = load_mono(f)
        r_ = to_song_time(y, sr, track, n_song)
        g = t["group"]
        ren_a[g] = r_ if g not in ren_a else ren_a[g] + r_
        notes_a.setdefault(g, []).extend(t["notes"])
    allmel = [g for g in ("melody", "chords", "melodic")]
    stems["melodic parts together"] = stem_audio(out, MELODIC_STEMS, shift)
    for side, groups in ((ren_b, ("melody", "chords")), (ren_a, allmel)):
        got = [side[g] for g in groups if g in side]
        if got:
            side["melodic parts together"] = np.sum(got, axis=0)
    old_notes["melodic parts together"] = (old_notes.get("melody") or []) + (old_notes.get("chords") or [])
    notes_a["melodic parts together"] = sum((notes_a.get(g) or [] for g in allmel), [])
    for part in ("drums", "bass", "melody", "chords", "melodic parts together"):
        st = stems.get(part)
        if st is None:
            continue
        row = {}
        # one mask for both sides: wherever either version of the part plays
        mask = part_mask(part, old_notes) | part_mask(part, notes_a)
        if part in ren_b:
            row["before"] = score(ren_b[part], st, mask)
        if part in ren_a:
            row["after"] = score(ren_a[part], st, mask)
        if row:
            res[part] = row
            log(f"  {part} before {row.get('before')}\n  {part} after  {row.get('after')}")
    if master is not None:
        row = {}
        for tag, f in (("before", mix_b), ("after", mix_a)):
            if f:
                y, sr = load_mono(f)
                row[tag] = score(to_song_time(y, sr, track, n_song), master)
        res["mix"] = row
        log(f"  mix     before {row.get('before')}\n          after  {row.get('after')}")
    write_json(folder / "compare.json", {"sounds": sounds, "parts": res,
                                         "tracks": [{"name": t["name"], "muted": t["muted"], "gain": t["gain"],
                                                     "how": t["sound"]["how"], "notes": len(t["notes"])} for t in pl]})
    return res


def main(argv: list[str] | None = None) -> int:
    import argparse
    from . import lmms
    ap = argparse.ArgumentParser(description="Pick each LMMS track's sound by rendering it and comparing it to the stem.")
    ap.add_argument("out", help="a breakdown folder (out/<slug>)")
    ap.add_argument("--patches", help="folder with <id>/patch.json to use before out/remake/instruments")
    ap.add_argument("--compare", metavar="DIR", help="also render before/after per part into DIR and print the table")
    ap.add_argument("--no-write", action="store_true", help="do not rewrite out/<slug>.mmp or the cache")
    ap.add_argument("--measure", metavar="DIR", help="render every playing track + the mix into DIR and judge them with the ear")
    a = ap.parse_args(argv)
    out = Path(a.out)
    track = read_json(out / "track.json")
    root = Path(a.patches) if a.patches else None
    sounds = audition(track, out, root, save=not a.no_write)
    if a.compare:
        compare(track, out, Path(a.compare), root, sounds=sounds)
    if not a.no_write:
        print(lmms.write(track, out, patch_root=root))
    if a.measure:
        measure(track, out, Path(a.measure), sounds)
    print("lmms pids:", PIDS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
