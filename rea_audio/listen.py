"""'Hear it alone' audio for report.html: every part on its own, as small MP3s in out/listen/.

- chords / bass / melody / drums: the remake MIDI (out/remake/midi/<part>.mid) played by FluidSynth on
  the General MIDI soundfont. These are the transcriptions, so they sound plain: they show the notes.
- stem-<name>: each separated stem (out/work/stems/*.wav), as heard by the separation model.
- original: the decoded master (out/work/master.wav), falling back to the source file.
- kick: 4 seconds of the drums stem from just before the loudest drop starts (drums + bass stems when
  the kick's low end was split into the bass stem), only when track["sound"]["kick"] was measured.
- inst-<id>: each extracted instrument heard in the song: a few seconds of the original mix around the
  hit its sample was cut from (remake/instruments/instruments.json, sample.best_hit_at_s), so the page
  can play original-in-context / extracted sample / rebuild side by side.
- sound effects (kind "sfx") only:
  - split-<name>: each BandIt track (out/work/bandit/speech|music|effects.wav).
  - family-<X>-original: the family's representative event (best recipe match, the same one
    remake/prompts.md names) cut from the audio the events were measured on, with a little padding.
  - family-<X>-recipe: that event's synthesis recipe rendered by events.render, level-matched to the
    original cut and padded the same way, so the two A/B fairly.
- speech (kind "speech") only:
  - voice: the voice alone (work/voice.wav when part of the voice was moved back from the effects track,
    else BandIt's speech track).
  - bed: BandIt's music track, only when the breakdown counts it as a layer (not separator residue).
  - crowd: BandIt's effects track: applause, the room, noise.
  - pauses: only the pauses, cut from the original and joined (rea_audio.speech.pauses_clip): what is left
    when the voice stops.

- every kind, when remake/chain.json exists:
  - medium-clean / medium-rebuilt: a clean phrase (piano, guitar, hi-hat; FluidSynth; for a speech a voice-like phrase made
    here, no words and no one's voice), and the same phrase through the breakdown's medium chain (rea_audio.remake.chain),
    level-matched (peak-matched when the chain ends in a limiter, so a loud master is heard loud): what this recording's
    carrier does to a clean source.
  - medium-carrier: the same phrase through the chain's as-carrier~ variant (what a restorer took out put back at
    typical values for the carrier the reading names), only when that variant exists. Inferred.

Each file is skipped when it already exists and is newer than its source, so re-running is cheap.
Every write is temp + rename: a failed render never leaves a truncated MP3 behind.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from . import config
from .util import log

PARTS = ("chords", "bass", "melody", "drums")
BITRATE = "128k"
KICK_SECONDS = 4.0
KICK_LEAD_S = 0.5  # start a hair before the section so the first kick of the drop is heard whole
PAD_BEFORE_S = 0.03  # family clips: a little air around the event so its attack is heard whole
PAD_AFTER_S = 0.15
FAMILY_SR = 44100
INST_BEFORE_S = 1.0  # instrument-in-context clips: this much of the song before the hit ...
INST_MIN_S, INST_MAX_S = 3.0, 10.0  # ... and the clip lasts the sample + 2 s, within these bounds
INST_MANIFESTS = ("remake/instruments/instruments.json", "work/instruments.json")


def _rel(p: Path, out: Path) -> str:
    return str(p.relative_to(out)).replace("\\", "/")


def _fresh(dst: Path, src: Path) -> bool:
    return dst.exists() and dst.stat().st_size > 0 and dst.stat().st_mtime >= src.stat().st_mtime


def kick_window(track: dict) -> dict | None:
    """Where listen/kick.mp3 is cut from: KICK_SECONDS from just before the loudest drop section (a
    section named drop or entered by a drop; else the loudest section where the drums play). None when
    no kick was measured. report.py calls this too, so the page names the same window."""
    kick = (track.get("sound") or {}).get("kick")
    if not kick:
        return None
    secs = track.get("sections") or []
    drops = [s for s in secs if s.get("label") == "drop" or (s.get("transition_in") or {}).get("type") == "drop"]
    pool = drops or [s for s in secs if ((s.get("stems") or {}).get("drums") or {}).get("on")] or secs
    if not pool:
        return None
    s = max(pool, key=lambda x: x.get("energy", 0))
    return {"t0": round(max(0.0, float(s["start"]) - KICK_LEAD_S), 2), "seconds": KICK_SECONDS, "section": s["id"],
            "drop": bool(drops), "with_bass": "bass" in (kick.get("measured_on") or "")}


def instruments_manifest(out: Path) -> tuple[dict | None, Path | None]:
    """The instrument lab's manifest (rea_audio.instruments): the remake copy, else the work cache.
    report.py reads it too, so the page and the clips describe the same instruments."""
    import json
    for rel in INST_MANIFESTS:
        p = Path(out) / rel
        if p.exists():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(d, dict) and isinstance(d.get("instruments"), list):
                return d, p
    return None, None


def instrument_window(inst: dict) -> tuple[float, float] | None:
    """(t0, seconds) of the song around the hit an instrument's sample came from; None when unknown."""
    smp = inst.get("sample") or {}
    at = smp.get("best_hit_at_s")
    if at is None:
        at = (inst.get("where") or {}).get("first")
    if at is None:
        return None
    t0 = max(0.0, float(at) - INST_BEFORE_S)
    seconds = min(INST_MAX_S, max(INST_MIN_S, float(smp.get("length_ms") or 0) / 1000 + 2.0))
    return round(t0, 3), round(seconds, 3)


def family_reps(track: dict) -> dict[str, tuple[int, dict]]:
    """{family letter: (index in events, representative event)}: the event whose recipe matched best,
    the same pick as remake/prompts.md. report.py calls this too, so the page names the same event."""
    reps: dict[str, tuple[int, dict]] = {}
    for i, e in enumerate((track.get("events") or {}).get("events") or []):
        f = e.get("family") or "?"
        if f not in reps or e.get("recipe_match", 0) > reps[f][1].get("recipe_match", 0):
            reps[f] = (i, e)
    return reps


def events_source(track: dict, out: Path) -> Path:
    """The audio the events were measured on: BandIt's effects track or the decoded master."""
    if "effects track" in ((track.get("events") or {}).get("measured_on") or ""):
        return Path(out) / "work" / "bandit" / "effects.wav"
    return Path(out) / "work" / "master.wav"


def _family_window(e: dict) -> tuple[float, float]:
    t0 = max(0.0, float(e["start"]) - PAD_BEFORE_S)
    return t0, float(e["end"]) + PAD_AFTER_S - t0


def _recipe_clip(e: dict, seed: int, src: Path, dst: Path) -> None:
    """The recipe render, padded like the original cut and scaled to the original's sample peak."""
    import numpy as np
    import soundfile as sf
    from . import events
    t0, seconds = _family_window(e)
    info = sf.info(str(src))
    seg, _ = sf.read(str(src), start=int(t0 * info.samplerate), stop=int((t0 + seconds) * info.samplerate),
                     dtype="float32", always_2d=True)
    peak = float(np.abs(seg).max()) if seg.size else 0.0
    y = events.render(e["recipe_params"], FAMILY_SR, seed=seed)
    y = y * ((peak or 0.5) / (float(np.abs(y).max()) or 1.0))
    n = min(len(y), int(0.005 * FAMILY_SR))  # the render stops at length_s: fade its last 5 ms so it does not click
    y[len(y) - n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
    lead = int((float(e["start"]) - t0) * FAMILY_SR)
    y = np.concatenate([np.zeros(lead, np.float32), y.astype(np.float32), np.zeros(int(PAD_AFTER_S * FAMILY_SR), np.float32)])
    wav = dst.with_name(dst.stem + ".tmp.wav")
    try:
        sf.write(str(wav), y, FAMILY_SR, subtype="PCM_16")
        _mp3(wav, dst)
    finally:
        wav.unlink(missing_ok=True)


def _render_sfx(track: dict, out: Path, d: Path, files: dict, errors: dict) -> None:
    """BandIt split tracks, then an original/recipe pair per event family."""
    for wav in sorted((out / "work" / "bandit").glob("*.wav")):
        name = f"split-{wav.stem}"
        dst = d / f"{name}.mp3"
        try:
            if not _fresh(dst, wav):
                log(f"-> listen: {dst.name}")
                _mp3(wav, dst)
            files[name] = _rel(dst, out)
        except (subprocess.CalledProcessError, RuntimeError, OSError) as e:
            errors[name] = " ".join(str(getattr(e, "stderr", None) or e).split())[:300]
    src = events_source(track, out)
    tj = [p for p in (out / "track.json",) if p.exists()]  # family picks come from track.json
    for fam, (i, e) in family_reps(track).items():
        for kind in ("original", "recipe"):
            name = f"family-{fam}-{kind}"
            dst = d / f"{name}.mp3"
            try:
                if not src.exists():
                    raise RuntimeError(f"no audio to cut from ({_rel(src, out)})")
                if not all(_fresh(dst, s) for s in [src] + tj):
                    log(f"-> listen: {dst.name}")
                    if kind == "original":
                        _clip([src], *_family_window(e), dst)
                    else:
                        _recipe_clip(e, i, src, dst)
                files[name] = _rel(dst, out)
            except (subprocess.CalledProcessError, RuntimeError, OSError, KeyError, ValueError) as e_:
                errors[name] = " ".join(str(getattr(e_, "stderr", None) or e_).split())[:300]


def _render_speech(track: dict, out: Path, d: Path, files: dict, errors: dict) -> None:
    """voice / bed / crowd alone, and the pauses joined end to end."""
    import soundfile as sf
    from . import speech
    bd = out / "work" / "bandit"
    layers = {x.get("stem"): x for x in (track.get("speech") or {}).get("layers") or []}
    jobs = [("voice", speech.voice_file(out) if (bd / "speech.wav").exists() else None), ("crowd", bd / "effects.wav")]
    if (layers.get("music") or {}).get("status") not in (None, "absent"):
        jobs.append(("bed", bd / "music.wav"))
    for name, src in jobs:
        dst = d / f"{name}.mp3"
        try:
            if src is None or not src.exists():
                raise RuntimeError("no speech/music/effects split (work/bandit) to cut it from")
            if not _fresh(dst, src):
                log(f"-> listen: {dst.name}")
                _mp3(src, dst)
            files[name] = _rel(dst, out)
        except (subprocess.CalledProcessError, RuntimeError, OSError) as e:
            errors[name] = " ".join(str(getattr(e, "stderr", None) or e).split())[:300]
    dst = d / "pauses.mp3"
    master = out / "work" / "master.wav"
    try:
        deps = [q for q in (master, out / "track.json") if q.exists()]  # the pause times come from track.json
        if not (deps and all(_fresh(dst, q) for q in deps)):
            got = speech.pauses_clip(track, out)
            if got is None:
                raise RuntimeError("under 1.5 s of pause to join (or no work/master.wav)")
            log(f"-> listen: {dst.name}")
            wav = dst.with_name(dst.stem + ".tmp.wav")
            try:
                sf.write(str(wav), got[0], got[1], subtype="PCM_16")
                _mp3(wav, dst)
            finally:
                wav.unlink(missing_ok=True)
        files["pauses"] = _rel(dst, out)
    except (subprocess.CalledProcessError, RuntimeError, OSError, KeyError, ValueError) as e:
        errors["pauses"] = " ".join(str(getattr(e, "stderr", None) or e).split())[:300]


# The clean reference for the medium A/B: two bars of piano with a steel-string guitar doubling the tune and a
# closed hi-hat on the eighths, at 96 BPM, then silence so the hiss is heard alone. A soft piano alone stops near
# 2.4 kHz (measured: -20 dB edge), under the top of most old carriers, so their band limit would do nothing to
# it; the guitar and the hat give the phrase energy up to the top of the file for the chain to take away.
MEDIUM_PHRASE = [  # (start beat, beats, MIDI notes)
    (0.0, 1.9, (48, 55, 64)), (0.0, 0.9, (72,)), (1.0, 0.9, (76,)), (2.0, 1.9, (53, 57, 65)), (2.0, 0.9, (77,)),
    (3.0, 0.9, (72,)), (4.0, 1.9, (55, 59, 62)), (4.0, 0.45, (74,)), (4.5, 0.45, (76,)), (5.0, 0.9, (79,)),
    (6.0, 3.0, (48, 52, 55, 60)), (6.0, 3.0, (84,)),
]
MEDIUM_PHRASE_BPM = 96
MEDIUM_PHRASE_TAIL_S = 2.0


def _medium_phrase_wav(wav: Path) -> None:
    """The clean reference: a short piano + guitar + hi-hat phrase (FluidSynth, General MIDI) with a silent tail."""
    import mido
    import numpy as np
    import soundfile as sf
    if not config.FLUIDSYNTH.exists():
        raise RuntimeError(f"FluidSynth missing: {config.FLUIDSYNTH} (set REA_AUDIO_FLUIDSYNTH)")
    if not config.SOUNDFONT.exists():
        raise RuntimeError(f"soundfont missing: {config.SOUNDFONT} (set REA_AUDIO_SF2)")
    ppq = 480
    ev = []
    for b0, nb, notes in MEDIUM_PHRASE:
        for n in notes:
            ev.append((int(b0 * ppq), mido.Message("note_on", note=n, velocity=84 if n >= 72 else 70)))
            ev.append((int((b0 + nb) * ppq), mido.Message("note_off", note=n, velocity=0)))
            if n >= 72:   # the tune, doubled an octave down on a steel-string guitar (channel 2)
                ev.append((int(b0 * ppq), mido.Message("note_on", channel=1, note=n - 12, velocity=96)))
                ev.append((int((b0 + nb) * ppq), mido.Message("note_off", channel=1, note=n - 12, velocity=0)))
    for k in range(12):   # closed hi-hat on the eighths of the first six beats (General MIDI drums, channel 10)
        ev.append((int(k * 0.5 * ppq), mido.Message("note_on", channel=9, note=42, velocity=78 if k % 2 == 0 else 58)))
        ev.append((int((k * 0.5 + 0.2) * ppq), mido.Message("note_off", channel=9, note=42, velocity=0)))
    ev.sort(key=lambda e: (e[0], e[1].type == "note_on"))
    tr = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(MEDIUM_PHRASE_BPM), time=0),
                         mido.Message("program_change", program=0, time=0),
                         mido.Message("program_change", channel=1, program=25, time=0)])
    last = 0
    for t, m in ev:
        tr.append(m.copy(time=t - last))
        last = t
    mf = mido.MidiFile(type=0, ticks_per_beat=ppq)
    mf.tracks.append(tr)
    mid = wav.with_suffix(".mid")
    try:
        mf.save(str(mid))
        cmd = [str(config.FLUIDSYNTH), "-ni", "-q", "-F", str(wav), "-r", "44100", str(config.SOUNDFONT), str(mid)]
        subprocess.run(cmd, capture_output=True, check=True, text=True, encoding="utf-8", errors="replace")
        if not wav.exists() or wav.stat().st_size < 1024:
            raise RuntimeError("FluidSynth wrote no audio for the reference phrase")
        y, sr = sf.read(str(wav), dtype="float32", always_2d=True)
        n = int((9.0 * 60 / MEDIUM_PHRASE_BPM + MEDIUM_PHRASE_TAIL_S) * sr)
        y = np.concatenate([y, np.zeros((max(0, n - len(y)), y.shape[1]), np.float32)])[:n]
        pk = float(np.abs(y).max()) or 1.0
        sf.write(str(wav), y * (10 ** (-3 / 20) / pk), sr, subtype="PCM_16")
    finally:
        mid.unlink(missing_ok=True)


# A speech's medium is heard on a voice, not on a band: its clean reference is a voice-like phrase made here
# (a glottal-pulse buzz with a falling-then-rising pitch through five vowel formants, with gaps like syllables and a
# breathy onset), so the band, hum, hiss and colour act on a voice's spectrum. It is no one's voice and no words.
VOICE_VOWELS = [(730, 1090, 2440), (270, 2290, 3010), (570, 840, 2410), (530, 1840, 2480), (300, 870, 2240)]  # a i o e u
VOICE_SYL_S, VOICE_GAP_S, VOICE_F0 = 0.22, 0.06, 120.0


def _medium_voice_wav(wav: Path, sr: int = 44100) -> None:
    """The clean reference for a speech: ~4 s of voice-like syllables then a silent tail (so the hiss is heard alone)."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import lfilter
    rng = np.random.default_rng(0)
    parts = []
    n_syl = 14
    for k in range(n_syl):
        n = int(VOICE_SYL_S * sr)
        t = np.arange(n) / sr
        f0 = VOICE_F0 * (1.15 - 0.3 * k / n_syl + 0.08 * np.sin(2 * np.pi * 1.5 * t))   # a phrase that falls, a little lilt
        ph = np.cumsum(f0 / sr)
        src = (ph % 1.0 < 0.08).astype(np.float64) - 0.08                                # a pulse train, DC removed
        src = lfilter([1.0], [1.0, -0.95], src)                                          # glottal tilt (-6 dB/oct)
        src += 0.02 * rng.standard_normal(n)                                             # breath
        y = np.zeros(n)
        for fc, bw in zip(VOICE_VOWELS[k % len(VOICE_VOWELS)], (80, 100, 140)):
            r = np.exp(-np.pi * bw / sr)
            a = [1.0, -2 * r * np.cos(2 * np.pi * fc / sr), r * r]
            y += lfilter([1 - r], a, src)
        y *= np.hanning(n) ** 0.5
        parts += [y, np.zeros(int(VOICE_GAP_S * sr * (3 if k % 5 == 4 else 1)))]
    y = np.concatenate(parts + [np.zeros(int(MEDIUM_PHRASE_TAIL_S * sr))])
    y = y / (np.abs(y).max() or 1.0) * 10 ** (-3 / 20)
    sf.write(str(wav), np.stack([y, y], axis=1).astype(np.float32), sr, subtype="PCM_16")


PHRASE_WORDS = {
    "tts": "a clean voice (the system's own text-to-speech voice reading one neutral sentence: not the speaker's voice, "
           "none of the speaker's words)",
    "synthetic voice": "a clean voice-like phrase (made here: a buzz through vowel shapes, no words and no one's voice)",
    "band": "a clean phrase (piano, guitar, hi-hat)",
}


def _clean_source(track: dict, wav: Path) -> str:
    """Write the A/B's clean source to `wav`; returns which one (a key of PHRASE_WORDS). A speech is heard on a voice
    (medium_words.ab_source / write_clean_voice: the system TTS voice; this module's voice-like phrase when the machine
    has none), everything else on the piano + guitar + hi-hat phrase."""
    if track.get("kind") == "speech":
        from . import medium_words
        tts = getattr(medium_words, "write_clean_voice", None)
        if callable(tts):
            try:
                tts(wav)
                return "tts"
            except (RuntimeError, OSError) as e:
                log(f"   no system voice for the clean reference ({e}): using a voice-like phrase")
        _medium_voice_wav(wav)
        return "synthetic voice"
    _medium_phrase_wav(wav)
    return "band"


def medium_phrase_words(track: dict, out: Path | None = None) -> str:
    """What listen/medium-clean.mp3 holds, in the words AUDIO.md uses (from listen/medium.json, which says which clean
    source the last render used)."""
    from .util import read_json as _rj
    made = (_rj(Path(out) / "listen" / "medium.json") or {}).get("source") if out else None
    if made in PHRASE_WORDS:
        return PHRASE_WORDS[made]
    return PHRASE_WORDS["tts" if track.get("kind") == "speech" else "band"]


def _peak_matched(out: Path) -> bool:
    """The chain pushes the level into a limiter (a loud modern master): the A/B is then peak-matched, so the density
    the limiter adds is heard as loudness, as it is on the record. Otherwise both play at one programme level."""
    from .util import read_json as _rj
    ch = _rj(Path(out) / "remake" / "chain.json") or {}
    return any(isinstance(st, dict) and st.get("op") == "limit" and st.get("enabled", True) is not False
               for st in ch.get("steps") or [])


def _render_medium(track: dict, out: Path, d: Path, files: dict, errors: dict) -> None:
    """medium-clean / medium-rebuilt: one clean phrase, then the same phrase through this breakdown's
    medium chain (remake/chain.json). Skipped when there is no chain; redone when the chain is newer."""
    import numpy as np
    import soundfile as sf
    chain_json = out / "remake" / "chain.json"
    if not chain_json.is_file():
        return
    clean, rebuilt, carrier = d / "medium-clean.mp3", d / "medium-rebuilt.mp3", d / "medium-carrier.mp3"
    from .util import read_json as _rj
    has_carrier = bool(((_rj(chain_json) or {}).get("as_carrier~") or {}).get("available"))
    how = {"phrase": "voice" if track.get("kind") == "speech" else "band", "peak_matched": _peak_matched(out)}
    stamp = d / "medium.json"   # how the pair was made: a new phrase or level rule re-renders it
    old = _rj(stamp) or {}
    if {k: old.get(k) for k in how} == how and old.get("source") in PHRASE_WORDS and _fresh(clean, chain_json) and _fresh(rebuilt, chain_json) \
            and (not has_carrier or _fresh(carrier, chain_json)):
        files["medium-clean"], files["medium-rebuilt"] = _rel(clean, out), _rel(rebuilt, out)
        if has_carrier:
            files["medium-carrier"] = _rel(carrier, out)
        return
    if not has_carrier:
        carrier.unlink(missing_ok=True)   # a chain that lost its as-carrier variant must not leave the old clip
    a, b, c = d / "medium-clean.tmp.wav", d / "medium-rebuilt.tmp.wav", d / "medium-carrier.tmp.wav"
    try:
        from .remake import chain
        from .util import read_json
        log("-> listen: medium-clean.mp3 + medium-rebuilt.mp3 (a clean phrase through the chain)")
        how["source"] = _clean_source(track, a)
        x, sr = sf.read(str(a), dtype="float32", always_2d=True)
        if x.shape[1] == 1:
            x = np.repeat(x, 2, axis=1)
        ch = read_json(chain_json)
        y, _ = chain.process(ch, x, sr, seed=0)
        yc = chain.process(chain.variant(ch, "carrier"), x, sr, seed=0)[0] if has_carrier else None
        # fair A/B: the clean phrase is played at the rebuilt one's programme level (the chain sets a level),
        # then both get one common gain so the louder peaks at -1 dB. The noise-to-programme ratio is untouched
        k = max(1, len(x) - int(MEDIUM_PHRASE_TAIL_S * sr))   # the programme, without the silent tail
        rms = lambda z: float(np.sqrt(np.mean(z[:k] ** 2))) or 1e-9  # noqa: E731
        pk = lambda z: float(np.abs(z).max()) or 1e-9  # noqa: E731
        if _peak_matched(out):   # a limited master: each clip peaks at -1 dB, so the louder one IS louder
            top = 10 ** (-1 / 20)
            x, y = x * (top / pk(x)), y * (top / pk(y))
            yc = yc * (top / pk(yc)) if yc is not None else None
            g = 1.0
        else:
            x = x * (rms(y) / rms(x))
            g = 10 ** (-1 / 20) / max(pk(x), pk(y), pk(yc) if yc is not None else 0.0, 1e-9)
        sf.write(str(a), x * g, sr, subtype="PCM_16")
        sf.write(str(b), y * g, sr, subtype="PCM_16")
        _mp3(a, clean)
        _mp3(b, rebuilt)
        files["medium-clean"], files["medium-rebuilt"] = _rel(clean, out), _rel(rebuilt, out)
        if yc is not None:   # the as-carrier~ chain: what a restorer took out put back (inferred)
            sf.write(str(c), yc * g, sr, subtype="PCM_16")
            _mp3(c, carrier)
            files["medium-carrier"] = _rel(carrier, out)
        from .util import write_json
        write_json(stamp, how)
    except Exception as e:  # the players say why; the rest of the page does not depend on this pair
        msg = getattr(e, "stderr", None) or str(e)
        errors["medium"] = " ".join(str(msg).split())[:300]
    finally:
        a.unlink(missing_ok=True)
        b.unlink(missing_ok=True)
        c.unlink(missing_ok=True)


def _clip(srcs: list[Path], t0: float, seconds: float, dst: Path) -> None:
    """A few seconds of one stem (or the sum of two) -> MP3, atomically. Short fades stop edge clicks."""
    tmp = dst.with_name(dst.stem + ".tmp.mp3")
    cmd = [config.ffmpeg(), "-v", "error", "-y"]
    for src in srcs:
        cmd += ["-ss", f"{t0:.3f}", "-t", f"{seconds:.3f}", "-i", str(src)]
    fades = f"afade=t=in:d=0.01,afade=t=out:st={max(0.0, seconds - 0.05):.3f}:d=0.05"
    if len(srcs) > 1:
        cmd += ["-filter_complex", f"amix=inputs={len(srcs)}:normalize=0,alimiter=limit=0.98,{fades}"]
    else:
        cmd += ["-af", fades]
    cmd += ["-vn", "-c:a", "libmp3lame", "-b:a", BITRATE, "-threads", "1", str(tmp)]
    try:
        subprocess.run(cmd, capture_output=True, check=True, text=True, encoding="utf-8", errors="replace")
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def _mp3(src: Path, dst: Path) -> None:
    """Any audio file -> 128k MP3, atomically."""
    tmp = dst.with_name(dst.stem + ".tmp.mp3")
    cmd = [config.ffmpeg(), "-v", "error", "-y", "-i", str(src), "-vn", "-c:a", "libmp3lame", "-b:a", BITRATE,
           "-threads", "1", str(tmp)]
    try:
        subprocess.run(cmd, capture_output=True, check=True, text=True, encoding="utf-8", errors="replace")
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def _synth(mid: Path, dst: Path) -> None:
    """MIDI -> WAV (FluidSynth, not on PATH: absolute config path) -> MP3."""
    if not config.FLUIDSYNTH.exists():
        raise RuntimeError(f"FluidSynth missing: {config.FLUIDSYNTH} (set REA_AUDIO_FLUIDSYNTH)")
    if not config.SOUNDFONT.exists():
        raise RuntimeError(f"soundfont missing: {config.SOUNDFONT} (set REA_AUDIO_SF2)")
    wav = dst.with_name(dst.stem + ".tmp.wav")
    try:
        cmd = [str(config.FLUIDSYNTH), "-ni", "-q", "-F", str(wav), "-r", "44100", str(config.SOUNDFONT), str(mid)]
        subprocess.run(cmd, capture_output=True, check=True, text=True, encoding="utf-8", errors="replace")
        if not wav.exists() or wav.stat().st_size < 1024:
            raise RuntimeError(f"FluidSynth wrote no audio for {mid.name}")
        _normalize(wav)
        _mp3(wav, dst)
    finally:
        wav.unlink(missing_ok=True)


def _normalize(wav: Path, peak_db: float = -1.0) -> None:
    """FluidSynth's default gain renders ~25 dB below a mastered song: peak-normalise the render so the
    'hear it alone' parts play at a usable level. Stems are left as separated (their level is data)."""
    import numpy as np
    import soundfile as sf
    y, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    pk = float(np.abs(y).max()) if y.size else 0.0
    if pk > 1e-6:
        sf.write(str(wav), y * (10 ** (peak_db / 20) / pk), sr, subtype="PCM_16")


def _original(track: dict, out: Path) -> Path | None:
    master = out / "work" / "master.wav"
    if master.exists():
        return master
    src = Path(track.get("source", {}).get("path") or "")
    return src if src.is_file() else None


def render(track: dict, out: Path) -> dict:
    """Render everything that is missing or stale. Returns {name: path relative to out} for every file
    that exists afterwards, plus {"errors": {name: message}} when something could not be rendered."""
    out = Path(out)
    d = out / "listen"
    d.mkdir(parents=True, exist_ok=True)
    files: dict = {}
    errors: dict = {}

    midi_dir = out / "remake" / "midi"
    if not all((midi_dir / f"{p}.mid").exists() for p in PARTS if _has_part(track, p)):
        from .remake import midi
        midi.write_all(track, out)

    jobs: list[tuple[str, Path, Path, str]] = []  # (name, src, dst, how)
    orig = _original(track, out)
    if orig is not None:
        jobs.append(("original", orig, d / "original.mp3", "mp3"))
    else:
        errors["original"] = "no decoded master (work/master.wav) and the source file is not on disk"
    for stem in sorted((out / "work" / "stems").glob("*.wav")):
        jobs.append((f"stem-{stem.stem}", stem, d / f"stem-{stem.stem}.mp3", "mp3"))
    for part in PARTS:
        mid = midi_dir / f"{part}.mid"
        if mid.exists():
            jobs.append((part, mid, d / f"{part}.mp3", "synth"))
        elif _has_part(track, part):
            errors[part] = f"remake/midi/{part}.mid was not written"

    for name, src, dst, how in jobs:
        try:
            if not _fresh(dst, src):
                log(f"-> listen: {dst.name}")
                (_synth if how == "synth" else _mp3)(src, dst)
            files[name] = _rel(dst, out)
        except (subprocess.CalledProcessError, RuntimeError, OSError) as e:
            msg = getattr(e, "stderr", None) or str(e)
            errors[name] = " ".join(str(msg).split())[:300]

    if track.get("kind") == "sfx":
        _render_sfx(track, out, d, files, errors)
    if track.get("kind") == "speech":
        _render_speech(track, out, d, files, errors)

    win = kick_window(track)
    if win:
        stems = out / "work" / "stems"
        srcs = [stems / "drums.wav"] + ([stems / "bass.wav"] if win["with_bass"] else [])
        dst = d / "kick.mp3"
        try:
            if not all(s.exists() for s in srcs):
                raise RuntimeError("no drums stem (work/stems/drums.wav)")
            # the window comes from track.json, so a newer track.json makes the clip stale too
            deps = srcs + [p for p in (out / "track.json",) if p.exists()]
            if not all(_fresh(dst, s) for s in deps):
                log(f"-> listen: {dst.name}")
                _clip(srcs, win["t0"], win["seconds"], dst)
            files["kick"] = _rel(dst, out)
        except (subprocess.CalledProcessError, RuntimeError, OSError) as e:
            msg = getattr(e, "stderr", None) or str(e)
            errors["kick"] = " ".join(str(msg).split())[:300]
    _render_instruments(track, out, d, files, errors)
    _render_medium(track, out, d, files, errors)
    # listen/ holds this run's clips only: a part that is gone (chords under a drone, a kick no longer measured,
    # an instrument the lab dropped) or failed to render must not keep last run's clip, which the page would play
    keep = {v for k, v in files.items() if isinstance(v, str)}
    gone = [_rel(p, out) for p in sorted(d.glob("*.mp3")) if _rel(p, out) not in keep]
    for rel in gone:
        (out / rel).unlink(missing_ok=True)
    if gone:
        files["removed_stale"] = gone
    if errors:
        files["errors"] = errors
    return files


def _render_instruments(track: dict, out: Path, d: Path, files: dict, errors: dict) -> None:
    """inst-<id>.mp3: each instrument's source hit heard in the original mix (or the clip, for sfx)."""
    man, man_path = instruments_manifest(out)
    if not man:
        return
    src = _original(track, out)
    for inst in man["instruments"]:
        win = instrument_window(inst)
        if not win or not inst.get("id"):
            continue
        name = f"inst-{inst['id']}"
        dst = d / f"{name}.mp3"
        try:
            if src is None:
                raise RuntimeError("no decoded master (work/master.wav) to cut from")
            # the hit time comes from the manifest, so a newer manifest makes the clip stale too
            if not all(_fresh(dst, s) for s in (src, man_path)):
                log(f"-> listen: {dst.name}")
                _clip([src], win[0], win[1], dst)
            files[name] = _rel(dst, out)
        except (subprocess.CalledProcessError, RuntimeError, OSError) as e:
            msg = getattr(e, "stderr", None) or str(e)
            errors[name] = " ".join(str(msg).split())[:300]


def _has_part(track: dict, part: str) -> bool:
    if part == "chords":
        return bool(track.get("harmony", {}).get("chords"))
    return bool(track.get("_notes", {}).get(part))


write = render  # same signature as the other writers, so cli.write_outputs can call it directly
