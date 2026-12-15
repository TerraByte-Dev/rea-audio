"""The two passes, as in rea-video:

decompose(): the expensive part, once per file. Download (URLs), master WAV, probe, loudness, beats,
             then the ROUTER names the kind (song | speech | sfx, see kind_of) and the kind picks the
             separation: 6 stems + SheetSage2 for a song, BandIt's speech / music / effects for
             speech and sfx. Everything lands in out/<slug>/work/ and is reused by later runs.
finalize():  cheap and repeatable. Re-derives every decision (tempo map, form, key, chords, notes,
             flags) from work/ + agent review answers + user corrections, and writes track.json.
             Change a rule, re-run finalize; nothing is decoded or separated again.
             Dispatch: song -> the song path here (free time when kind_hint.pulse is "free");
             speech -> rea_audio.speech.finalize_speech(out, state); sfx -> finalize_sfx.
             Every kind then gets the MEDIUM layer (medium_block / attach_medium): how the audio
             was recorded and carried (band, hiss, hum, crackle, wobble, the reading~) as
             track["medium"], and the chain that rebuilds it as remake/chain.json + track["chain"].
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

import numpy as np

from . import SCHEMA, __version__, config, events, form, harmony, mix, notes, probe, rhythm, strains
from .util import ASR, SR, decode, log, r, read_json, run_model, sha256_head, to_mono, write_json, write_wav

STEMS6 = ["vocals", "drums", "bass", "guitar", "piano", "other"]
EMPTY_STEM_DB = 40.0   # same figure as instruments.EMPTY_STEM_DB (there: under the loudest stem; here: under the mix)
AUDIO_EXT = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".aiff", ".aif", ".mp4", ".webm", ".mkv", ".mov"}


def slugify(s: str) -> str:
    s = re.sub(r"[^\w\s-]", "", s, flags=re.UNICODE).strip().lower()
    return re.sub(r"[\s_-]+", "-", s)[:60] or "track"


def is_url(s: str) -> bool:
    return bool(re.match(r"^https?://", s.strip()))


def download(url: str, work: Path) -> tuple[Path, dict]:
    """yt-dlp (in PianoReel's venv) -> best audio stream as-is, plus its info.json."""
    work.mkdir(parents=True, exist_ok=True)
    tpl = str(work / "download.%(ext)s")
    run_model(config.TORCH_PY, ["-m", "yt_dlp", "-f", "bestaudio/best", "--no-playlist", "--write-info-json",
                                "--ffmpeg-location", str(Path(config.ffmpeg()).parent), "-o", tpl, url],
              work, "downloading (yt-dlp)", timeout=900)
    got = [p for p in work.glob("download.*") if p.suffix.lower() in AUDIO_EXT]
    if not got:
        raise RuntimeError("yt-dlp produced no audio file. Save the audio yourself and pass the file path.")
    info = read_json(next(work.glob("download*.info.json"), work / "none.json"), {}) or {}
    meta = {k: info.get(k) for k in ("title", "uploader", "channel", "webpage_url", "duration", "acodec", "abr", "extractor")}
    return got[0], meta


def sidecar_meta(audio: Path) -> dict:
    """Title and uploader for a local file: from `<stem>.info.json` beside it when there is one (what
    `yt-dlp --write-info-json` leaves next to a download), else the file name. A name for the page
    and the card only: the router never reads it."""
    audio = Path(audio)
    info = read_json(audio.with_name(audio.stem + ".info.json"), None)
    if isinstance(info, dict) and info.get("title"):
        return {k: info.get(k) for k in ("title", "uploader", "channel", "webpage_url", "duration")}
    return {"title": audio.stem}


# ---------------------------------------------------------------------------------------- the router
#
# Three kinds, decided from measurements and never from a title, a tag or a genre word:
#   song    music: anything organised by pitch or rhythm. A steady beat is not required: rubato
#           opera, a cappella, chant and loose field recordings are songs in FREE time.
#   speech  spoken word: speeches, broadcasts, podcasts, interviews. Speech over a music bed is speech.
#   sfx     foley, effects, ambience: events are the spine.
#
# Step 1, the pulse test (cheap, beats.json only). A clip of 15 s or more whose tracked beats form
# one pulse is a song, and BandIt never runs. "One pulse" is measured on the gaps between tracked
# beats: the share that sit at the usual gap (within 10%), or at double or half of it (a tracker
# that drops a beat or switches level is still following a pulse). Measured on 16 breakdowns:
#   steady songs (11)     0.78 - 1.00   (dragonborn 0.78, fiddle-stepp 0.83, the rest >= 0.92)
#   old-caruso (rubato)   0.32
#   speech (3)            no beats at all;  gravel-footsteps: 4 beats
# PULSE_MIN = 0.55 is the midpoint of that 0.32 - 0.78 gap. The old test (gaps at the usual gap
# only, >= 0.50) sat 0.07 from thumper-triangle (0.57) and 0.12 from fiddle-stepp (0.62), both of
# which have a real pulse the tracker lost for a beat at a time; it is kept as regularity_strict.
# Beats must also span the clip: gaps no longer than 2.2 x the usual gap add up to "pulsed time",
# and COVER_MIN = 0.50 of the duration is required (songs measured 0.72 - 0.99, caruso 0.50), so
# a speech with a jingle at the top does not take the fast path.
#
# Step 2, when there is no steady pulse (or the clip is short): BandIt v2 splits the clip into
# speech / music / effects and the energy shares decide, with two cheap pitch readings as a check.
# Measured shares (speech / music / effects):
#   speech-jfk        0.85 / 0.03 / 0.12      radio-hindenburg  0.67 / 0.00 / 0.33
#   speech-fdr        0.46 / 0.05 / 0.49      (the hiss and crackle of an old disc land in effects)
#   old-caruso        0.00 / 0.99 / 0.01      gravel-footsteps  0.00 / 0.00 / 1.00
#   60 s cuts of six steady songs, to see where BandIt puts singing and unfamiliar instruments:
#   Tuvan throat singing, Bessie Smith 1925, two solo fiddles, a navy band: 0.00 / 1.00 / 0.00 each;
#   a J-rock opening with a lead vocal 0.05 / 0.95 / 0.00. Singing goes to music, not to speech.
# Rules, in order:
#   speech  speech share >= SPEECH_MIN (0.30: fdr is the lowest real speech at 0.46, the highest
#           non-speech is 0.00) AND speech >= music (a bed quieter than the voice is still speech)
#           AND the speech track is not sung (see SUNG_MIN).
#   song    not short, music share >= MUSIC_MIN (0.35: an old noisy disc loses up to half its
#           energy to the effects track, as fdr shows) and music > speech, AND the music track is
#           pitched: TONAL_MIN = 0.40 of its sounding frames have a clear period (autocorrelation
#           peak >= 0.5 between 65 and 1000 Hz). Measured: caruso's music track 0.96, the masters
#           of seven steady songs 0.50 - 0.98, fdr's effects track (hiss, crackle) 0.26, gravel 0.02.
#           This is what sends a rubato aria to song and keeps a noise bed that BandIt called
#           "music" out. It is a noise veto only: a crowd (hindenburg's effects track, 0.46) and a
#           drum stem (0.67) pass it, so it never overrules BandIt on anything with a period.
#   sfx     everything else.
# Clips under 15 s are never songs (a sting or a one-bar loop is dissected as a sound, as before);
# they can be speech.
# SUNG_MIN: share of the speech track's sounding frames inside a held note (pitch within half a
# semitone for 0.28 s or more). Speech measured 0.07 / 0.09 / 0.10 (jfk, hindenburg, fdr); slow
# sung voice stems 0.22 (Bessie Smith) and 0.49 (Tuvan throat singing); fast sung leads 0.09 and
# 0.17, which this reading cannot tell from speech. 0.20 is twice the highest speech value. It is a
# guard for chant and slow a cappella that BandIt might put on the speech track; no file in the
# corpus triggers it (BandIt put no more than 5% of any sung track on speech), so it is UNPROVEN.
#
# pulse: "steady" when the pulse numbers pass (with or without BandIt), else "free". A song with
# pulse "free" is analysed in free time (rhythm.free_time): no BPM, no meter, no bar lines.

ROUTER = 2
SHORT_S = 15.0
PULSE_MIN_BEATS = 8
PULSE_MIN = 0.55
COVER_MIN = 0.50
SPEECH_MIN = 0.30
MUSIC_MIN = 0.35
TONAL_MIN = 0.40
SUNG_MIN = 0.20
KINDS = ("song", "speech", "sfx")
FREE_TRANSITION = {"drop": "rise", "lift": "rise", "breakdown": "fall", "dip": "fall"}   # free-time songs only


def pulse_of(duration: float, beat_json: dict | None) -> dict:
    """The pulse numbers from tracked beat times: {beats, regularity, regularity_strict, cover, steady}."""
    b = np.sort(np.asarray((beat_json or {}).get("beats") or [], dtype=float))
    reg = strict = cover = 0.0
    if len(b) > 3:
        ibi = np.diff(b)
        med = float(np.median(ibi))
        if med > 0:
            q = ibi / med
            strict = float(np.mean(np.abs(q - 1) < 0.1))
            reg = float(np.mean((np.abs(q - 1) < 0.1) | (np.abs(q - 2) < 0.2) | (np.abs(q - 0.5) < 0.05)))
            cover = float(ibi[q < 2.2].sum() / max(duration, 1e-6))
    steady = bool(len(b) >= PULSE_MIN_BEATS and reg >= PULSE_MIN)
    return {"beats": int(len(b)), "regularity": r(reg, 2), "regularity_strict": r(strict, 2),
            "cover": r(min(cover, 1.0), 2), "steady": steady}


def pitch_evidence(y: np.ndarray, sr: int = ASR, max_frames: int = 3000) -> dict:
    """Two cheap pitch readings of a mono track (93 ms frames, autocorrelation, 65-1000 Hz):
    tonal = share of sounding frames with a clear period (peak >= 0.5); held = share of sounding
    frames inside a note held for 3 frames or more (0.28 s within half a semitone). "Sounding" = within
    30 dB of the track's loud level. Evenly thinned to max_frames, so it costs about a second."""
    N, H = 2048, 1024
    y = np.asarray(y, dtype=np.float64)
    n = 1 + (len(y) - N) // H if len(y) >= N else 0
    if n < 4:
        return {"tonal": 0.0, "held": 0.0, "sounding": 0.0}
    rows = np.arange(n)
    idx = np.arange(N)[None, :] + H * rows[:, None]
    rms = np.sqrt(np.mean(y[idx[:, ::8]] ** 2, axis=1))      # level from every 8th sample: enough for a gate
    act = rms > max(float(np.percentile(rms, 95)) * 10 ** (-30 / 20), 1e-4)
    if not act.any():
        return {"tonal": 0.0, "held": 0.0, "sounding": 0.0}
    step = max(1, int(np.ceil(n / max_frames)))
    keep = (rows % (8 * step)) < 8          # thinned in blocks of 8 neighbouring frames, so "held" still sees runs
    w = np.hanning(N)
    wac = np.fft.irfft(np.abs(np.fft.rfft(w, 2 * N)) ** 2)[:N]
    wac = np.maximum(wac / wac[0], 1e-3)
    lo, hi = int(sr / 1000), int(sr / 65)
    per = np.zeros(n)
    f0 = np.zeros(n)
    sel = np.flatnonzero(keep & act)
    for a in range(0, len(sel), 512):
        rr = sel[a:a + 512]
        fr = y[idx[rr]]
        fr = fr - fr.mean(axis=1, keepdims=True)
        ac = np.fft.irfft(np.abs(np.fft.rfft(fr * w, 2 * N, axis=1)) ** 2, axis=1)[:, :N] / wac
        ac = ac / np.maximum(ac[:, :1], 1e-12)
        seg = ac[:, lo:hi]
        per[rr] = seg.max(axis=1)
        f0[rr] = sr / (seg.argmax(axis=1) + lo)
    used = keep & act
    tonal = float(np.mean(per[used] >= 0.5))
    p = used & (per >= 0.6)
    st = 12 * np.log2(np.maximum(f0, 1e-6))
    held = np.r_[False, p[1:] & p[:-1] & (np.abs(np.diff(st)) < 0.5)]
    long = np.zeros(n, bool)
    run = 0
    for i in range(n + 1):
        if i < n and held[i]:
            run += 1
            continue
        if run >= 3:
            long[i - run:i] = True
        run = 0
    return {"tonal": r(tonal, 2), "held": r(float(long[used].sum() / max(1, used.sum())), 2),
            "sounding": r(float(act.mean()), 2)}


def split_evidence(bandit_dir: Path) -> dict | None:
    """What the router needs from a BandIt split on disk: the three energy shares and the pitch
    readings of the music and speech tracks. None when the split is not there."""
    if not all((bandit_dir / f"{k}.wav").exists() for k in ("speech", "music", "effects")):
        return None
    parts = {k: decode(bandit_dir / f"{k}.wav", ASR, mono=True) for k in ("speech", "music", "effects")}
    e = {k: float(np.mean(v.astype(np.float64) ** 2)) if len(v) else 0.0 for k, v in parts.items()}
    tot = sum(e.values()) or 1e-12
    shares = {k: r(e[k] / tot, 3) for k in e}
    return {"shares": shares,
            "music": pitch_evidence(parts["music"]) if shares["music"] >= 0.05 else None,
            "speech": pitch_evidence(parts["speech"]) if shares["speech"] >= 0.05 else None}


def kind_of(duration: float, beat_json: dict | None, split: dict | None = None, split_error: str | None = None) -> dict:
    """The router (rules and thresholds: the comment block above). `split` is split_evidence() or,
    in tests, {"shares": {...}, "music": {"tonal", "held"}, "speech": {...}}; it is only read when
    the pulse test does not settle it. Returns kind_hint:
      {kind, why, pulse: steady|free, beats, regularity, regularity_strict, cover,
       shares: {speech, music, effects} | None, pitch: {music_tonal, speech_held} | None,
       decided_by: pulse | split | fallback, router: 2}"""
    p = pulse_of(duration, beat_json)
    pct = lambda x: f"{x * 100:.0f}%"
    base = {"pulse": "steady" if p["steady"] else "free", "beats": p["beats"], "regularity": p["regularity"],
            "regularity_strict": p["regularity_strict"], "cover": p["cover"], "shares": None, "pitch": None,
            "router": ROUTER}
    pulse_words = (f"{p['beats']} beats tracked, {pct(p['regularity'])} of the gaps between them fit one pulse, "
                   f"beats span {pct(p['cover'])} of the clip")
    if duration >= SHORT_S and p["steady"] and p["cover"] >= COVER_MIN:
        return {"kind": "song", "why": f"steady pulse: {pulse_words}", **base, "decided_by": "pulse"}
    no_pulse = (f"shorter than {SHORT_S:.0f} s" if duration < SHORT_S else
                f"fewer than {PULSE_MIN_BEATS} beats tracked ({p['beats']})" if p["beats"] < PULSE_MIN_BEATS else
                f"no steady pulse ({pulse_words}; a steady pulse needs {pct(PULSE_MIN)} of the gaps to fit one pulse)"
                if not p["steady"] else
                f"a pulse, but only over {pct(p['cover'])} of the clip ({pulse_words})")
    if not split or not split.get("shares"):
        # no speech / music / effects split to decide with: the old behaviour, said plainly
        why = (f"{no_pulse}; the speech / music / effects split is missing"
               + (f" ({split_error})" if split_error else "") +
               ", so speech, free-time music and sound effects could not be told apart: treated as a sound "
               "(unconfirmed). Fix: rea-audio setup --only bandit, then decompose again")
        return {"kind": "sfx", "why": why, **base, "decided_by": "fallback"}
    sh = {k: float(split["shares"].get(k, 0.0)) for k in ("speech", "music", "effects")}
    mt = (split.get("music") or {}).get("tonal")
    shd = (split.get("speech") or {}).get("held")
    base.update(shares={k: r(v, 3) for k, v in sh.items()}, pitch={"music_tonal": mt, "speech_held": shd})
    share_words = (f"BandIt puts {pct(sh['speech'])} of the energy on the speech track, {pct(sh['music'])} on music, "
                   f"{pct(sh['effects'])} on effects")
    short = duration < SHORT_S
    sung = shd is not None and shd >= SUNG_MIN
    if sh["speech"] >= SPEECH_MIN and sh["speech"] >= sh["music"] and not sung:
        bed = f" (speech over a music bed: the voice is the louder of the two)" if sh["music"] >= 0.15 else ""
        return {"kind": "speech", "why": f"{no_pulse}; {share_words}{bed}", **base, "decided_by": "split"}
    voice_is_sung = sh["speech"] >= SPEECH_MIN and sh["speech"] >= sh["music"] and sung
    musical = sh["music"] + (sh["speech"] if voice_is_sung else 0.0)
    tonal_ok = voice_is_sung or (mt is not None and mt >= TONAL_MIN)
    if not short and musical >= MUSIC_MIN and (voice_is_sung or sh["music"] > sh["speech"]) and tonal_ok:
        ev = (f"the voice on the speech track is sung ({pct(shd)} of it is held notes; speech measures under {pct(SUNG_MIN)})"
              if voice_is_sung else f"{pct(mt)} of the music track has a clear pitch")
        time_words = "music in free time (no bar grid is claimed)" if not p["steady"] else "music with a pulse over part of the clip"
        return {"kind": "song", "why": f"{no_pulse}; {share_words}; {ev}: {time_words}", **base, "decided_by": "split"}
    if short and musical >= MUSIC_MIN and tonal_ok:
        tail = f"it is music, but a clip under {SHORT_S:.0f} s is dissected as a sound"
    elif sh["music"] >= MUSIC_MIN and sh["music"] > sh["speech"] and not tonal_ok:
        tail = (f"only {pct(mt or 0)} of the music track has a clear pitch (music needs {pct(TONAL_MIN)}): "
                "noise or texture, not notes")
    else:
        tail = "neither speech nor pitched music leads"
    return {"kind": "sfx", "why": f"{no_pulse}; {share_words}; {tail}", **base, "decided_by": "split"}


def needs_split(duration: float, beat_json: dict | None) -> bool:
    """True when the pulse test alone cannot name the kind (BandIt has to run)."""
    p = pulse_of(duration, beat_json)
    return not (duration >= SHORT_S and p["steady"] and p["cover"] >= COVER_MIN)


def reroute(out: Path) -> dict:
    """Run the router again on what decompose already cached (state.json, beats.json, work/bandit/):
    no model runs. Writes kind_hint into state.json and returns it, with `missing`: what the new kind
    still needs from decompose (["split"], ["stems"], ["sheetsage"]), [] when finalize can run."""
    work = out / "work"
    state = read_json(work / "state.json")
    if not state:
        raise RuntimeError(f"{out} has no work/state.json: run decompose first")
    state["audible"] = audible_of(out, state)
    duration = state["audible"]["audible_s"]   # the router judges the sound, not an upload's padding
    beat_json = read_json(work / "beats.json") or {"beats": [], "downbeats": []}
    split = split_evidence(work / "bandit") if needs_split(duration, beat_json) else None
    hint = kind_of(duration, beat_json, split, (state.get("bandit") or {}).get("reason"))
    missing = []
    if needs_split(duration, beat_json) and split is None:
        missing.append("split")
    if hint["kind"] == "song":
        if not all((work / "stems" / f"{s}.wav").exists() for s in STEMS6):
            missing.append("stems")
        if not (work / "sheetsage" / "chord.lab").exists():
            missing.append("sheetsage")
    state["kind_hint"] = hint
    write_json(work / "state.json", state)
    return {**hint, "missing": missing}


def out_dir_for(src: str, out_root: Path, slug: str | None = None) -> Path:
    """Where `decompose` puts a source's breakdown (the same rule it uses)."""
    if is_url(src):
        return Path(out_root) / (slug or slugify(re.sub(r"^https?://(www\.)?", "", src))[:40])
    return Path(out_root) / (slug or slugify(Path(src).expanduser().resolve().stem))


def model_seconds(out: Path, skip_lines: int = 0) -> list[dict]:
    """[{label, seconds, exit}] of every model process run for `out` (work/runs.jsonl, written by util.run_model),
    after the first `skip_lines` lines: the heavy stages of one run, for the run summary."""
    p = Path(out) / "work" / "runs.jsonl"
    rows = []
    try:
        lines = p.read_text(encoding="utf-8").splitlines()[skip_lines:]
    except OSError:
        return rows
    for ln in lines:
        try:
            x = json.loads(ln)
        except ValueError:
            continue
        if isinstance(x, dict) and "seconds" in x:
            rows.append({"label": x.get("label"), "seconds": x.get("seconds"), "exit": x.get("exit")})
    return rows


def decompose(src: str, out_root: Path, slug: str | None = None, force: bool = False, *, quick=False) -> Path:
    t_start = time.monotonic()
    url = src if is_url(src) else None
    if url:
        out = out_dir_for(src, out_root, slug)
        work = out / "work"
        audio, meta = (next((p for p in work.glob("download.*") if p.suffix.lower() in AUDIO_EXT), None), None) if not force else (None, None)
        if audio is None:
            audio, meta = download(url, work)
            write_json(work / "download.json", meta)
        meta = meta or read_json(work / "download.json", {})
    else:
        audio = Path(src).expanduser().resolve()
        if not audio.exists():
            raise FileNotFoundError(audio)
        out = out_root / (slug or slugify(audio.stem))
        work = out / "work"
        meta = sidecar_meta(audio)
    work.mkdir(parents=True, exist_ok=True)
    state = read_json(work / "state.json", {}) or {}

    if state and bool(state.get("quick")) != quick:
        raise ValueError("Quick and full results use different estimates. Choose another --slug.")
    if state and not url and state.get("source", {}).get("sha256_head") and sha256_head(audio) != state["source"]["sha256_head"]:
        raise ValueError("A different recording already uses this folder. Choose another --slug.")
    if quick:
        state["quick"] = True
    master = work / "master.wav"
    if force or not master.exists():
        log("-> decoding master (44.1 kHz stereo)")
        y = decode(audio)
        write_wav(master, y)
    else:
        y = decode(master)
    duration = len(y) / SR
    if force or "probe" not in state:
        log("-> probing file + measuring loudness")
        state["source"] = {"path": str(audio), "filename": audio.name, "url": url, "title": meta.get("title"),
                           "uploader": meta.get("uploader") or meta.get("channel"), "page": meta.get("webpage_url"),
                           "sha256_head": sha256_head(audio), "duration": r(duration, 3), "sr": SR, "channels": 2}
        state["probe"] = probe.probe(audio, y, SR, url)
        state["mix"] = mix.measure(master, y, SR, source=audio)   # the original file: state.json is not written yet
        mono22 = decode(master, ASR, mono=True)
        state["mix"]["tuning_cents"] = mix.tuning_cents(mono22, ASR)
        write_json(work / "state.json", state)
    if force or "audible" not in state:
        state["audible"] = rhythm.audible_span(y, SR)   # leading / trailing silence: never music, never a section
        write_json(work / "state.json", state)
    duration = state["audible"]["audible_s"]   # kind and pulse coverage are judged on the audible part

    if quick:
        from .quick import prepare
        if force or "kind_hint" not in state or not (work / "beats.json").exists() or not all(
                (work / "stems" / f"{s}.wav").exists() for s in ("drums", "bass", "other")):
            prepare(work, state, y)
        state["decompose_seconds"] = r(time.monotonic() - t_start, 1)
        write_json(work / "state.json", state)
        return out

    if force or not (work / "beats.json").exists():
        run_model(config.TORCH_PY, [config.RUNNERS / "beats.py", master, work / "beats.json"], work,
                  "tracking beats + downbeats (Beat This!)")
    beat_json = read_json(work / "beats.json") or {"beats": [], "downbeats": []}
    split = None
    if needs_split(duration, beat_json):
        # no steady pulse: speech, free-time music or a sound. BandIt's three tracks decide, and stay
        # on disk as the stems of a speech / sfx breakdown (and as evidence for a free-time song)
        bd = work / "bandit"
        if force or not all((bd / f"{k}.wav").exists() for k in ("speech", "music", "effects")):
            from .lifted import bandit
            state["bandit"] = bandit.run(master, bd)
            write_json(work / "state.json", state)
        split = split_evidence(bd)
    hint = kind_of(duration, beat_json, split, (state.get("bandit") or {}).get("reason"))
    state["kind_hint"] = hint
    log(f"   kind: {hint['kind']} ({hint['why']})")
    if hint["kind"] == "song":
        sep = work / "stems"
        if force or not all((sep / f"{s}.wav").exists() for s in STEMS6):
            run_model(config.TORCH_PY, ["-m", "demucs", "-n", "htdemucs_6s", "--segment", "7", "-o", work / "sep",
                                        "--filename", "{stem}.{ext}", master], work, "separating 6 stems (htdemucs_6s)")
            sep.mkdir(exist_ok=True)
            for s_ in STEMS6:
                shutil.move(str(work / "sep" / "htdemucs_6s" / f"{s_}.wav"), str(sep / f"{s_}.wav"))
            shutil.rmtree(work / "sep", ignore_errors=True)
        ss = work / "sheetsage"
        if force or not (ss / "chord.lab").exists():
            if config.SHEETSAGE_OK.exists():
                run_model(config.SHEETSAGE_PY, [config.RUNNERS / "sheetsage.py", master, ss, "--offline"], work,
                          "reading the lead sheet (SheetSage2: melody, chords, key, sections)")
            else:
                log("   SheetSage2 env not ready (no .setup-ok); continuing with template chords + novelty sections")
    state["decompose_seconds"] = r(time.monotonic() - t_start, 1)
    write_json(work / "state.json", state)
    return out


def _bar_chroma(inst22: np.ndarray, tuning: float, bars: list[dict]) -> np.ndarray:
    C, dt = harmony.chroma(inst22, ASR, tuning)
    return np.array([harmony.segment_chroma(C, dt, b["t0"], b["t1"]) for b in bars]) if bars else np.zeros((0, 12))


def medium_block(out: Path, state: dict | None = None) -> dict:
    """The medium layer of a breakdown (rea_audio.medium, format medium/1), measured once and cached
    in work/medium.json: reused while it is newer than work/master.wav and carries the analyser's
    current version. No model, no GPU (numpy / scipy, 1-30 s). Never fatal: a failure returns
    {"error": ...} and the breakdown goes on without the layer."""
    out = Path(out)
    work = out / "work"
    master, cache = work / "master.wav", work / "medium.json"
    try:
        from . import medium
        got = read_json(cache)
        if (isinstance(got, dict) and "bandwidth" in got and got.get("format") == medium.FORMAT
                and got.get("version") == medium.VERSION and master.exists()
                and cache.stat().st_mtime >= master.stat().st_mtime):
            return got
        if not master.exists():
            return {"error": "no work/master.wav to measure"}
        log("-> medium (how it was recorded: band, hiss, hum, crackle, wobble)")
        t0 = time.monotonic()
        md = medium.analyse_breakdown(out)
        md["seconds"] = r(time.monotonic() - t0, 1)
        write_json(cache, md)
        return md
    except Exception as e:  # a layer never breaks a breakdown
        return {"error": f"{type(e).__name__}: {e}"[:300]}


def attach_medium(track: dict, out: Path, md: dict) -> dict:
    """Put the medium block and its rebuild chain on a finished track of ANY kind, write
    remake/chain.json, and rewrite track.json. track["chain"] has one shape for every kind."""
    from . import medium_words
    out = Path(out)
    track["medium"] = md
    if medium_words.ok(md):
        try:
            from .remake import chain
            ch = chain.build(md, name=out.name)
            write_json(out / medium_words.CHAIN_FILE, ch)
            track["chain"] = medium_words.chain_summary(ch, out)
        except Exception as e:
            track["chain"] = {"status": "failed", "why": f"{type(e).__name__}: {e}"[:300], "file": medium_words.CHAIN_FILE}
    else:
        track["chain"] = {"status": "not built", "why": "the medium was not measured: " + str(md.get("error") or "no descriptors"),
                          "file": medium_words.CHAIN_FILE}
    if isinstance(track.get("analysis"), dict):
        track["analysis"]["medium_seconds"] = md.get("seconds")
    fl = medium_flag(md, track.get("kind"))
    if fl and isinstance(track.get("flags"), list):
        track["flags"] = [f for f in track["flags"] if f.get("what") != fl["what"]] + [fl]
    write_json(out / "track.json", track)
    return track


def medium_flag(md: dict, kind: str | None = None) -> dict | None:
    """The one medium finding that changes how the OTHER layers should be read: mains hum that sits off
    50 / 60 Hz was recorded with the programme and then played back off-speed, so the tempo (a speech: the
    speaking rate) and every pitch of this copy are off by the same factor. Inferred, and never one-sided: the
    other reading (the recorder ran on an off-frequency supply) and any reference that disagrees (the tuning, in
    md["speed~"]) are in the same sentence."""
    import math
    hum = (md or {}).get("hum") or {}
    sp = hum.get("speed_error_pct~")
    if not isinstance(sp, (int, float)) or abs(sp) < 0.5:
        return None
    cents = 1200 * math.log2(1 + sp / 100)
    speech = kind == "speech"
    what, pace = ("the voice", "speaking rate") if speech else ("the music", "tempo")
    fast = sp > 0
    why = (f"the mains hum sits {sp:+.1f}% off {hum.get('mains_hz')} Hz. If that hum was recorded with {what}, this copy "
           f"plays {abs(sp):.1f}% {'fast' if fast else 'slow'}~: the {pace} reads that much {'high' if fast else 'low'} "
           f"and every pitch about {abs(cents):.0f} cents {'sharp' if fast else 'flat'}. Or the recorder ran on a supply "
           "that was itself off frequency (a field set, a generator) and the copy is at speed; hum added by a later "
           "transfer says nothing either way")
    others = [x for x in ((md.get("speed~") or {}).get("references") or []) if isinstance(x, dict) and x.get("source") != "hum"]
    if others:
        agree = (md.get("speed~") or {}).get("agree")
        why += ("; " + ("the other reference agrees: " if agree else "the other reference disagrees, so none is a fact: ")
                + "; ".join(str(x.get("reading") or "") for x in others))
    return {"what": "speed", "priority": "low", "why": why}


def finalize(out: Path) -> dict:
    """Re-derive every decision for `out` and write track.json: the kind's own spine, then the medium
    layer, which every kind gets."""
    out = Path(out)
    state = read_json(out / "work" / "state.json")
    if not state:
        raise RuntimeError(f"{out} has no work/state.json: run decompose first")
    if isinstance(state.get("mix"), dict) and "lufs_s" not in state["mix"]:
        refresh_mix(out, state)     # an older mix block (int16 copy, two meters): re-measured once, written back
    if state.get("quick"):
        track = _finalize_kind(out, state)
        track["audible"] = state["audible"]
        write_json(out / "track.json", track)
        return track
    md = medium_block(out, state)   # before the kind's pass: speech builds its chain from the cached block
    state["audible"] = audible_of(out, state)
    track = _finalize_kind(out, state)
    track["audible"] = state["audible"]
    return attach_medium(track, out, md)


def refresh_mix(out: Path, state: dict) -> None:
    """Re-measure state["mix"] with the current mix.measure (one float32 decode of the original file: LUFS-I and
    LUFS-S from one meter, PLR / PSR, codec overshoot, flat-top clipping) for a breakdown whose mix block predates
    it, keep the tuning offset, and write state.json back. Never fatal: a failure leaves the old block."""
    work = Path(out) / "work"
    master = work / "master.wav"
    if not master.exists():
        return
    try:
        log("-> mix: re-measuring loudness and peaks on a float decode of the original")
        old = state["mix"]
        new = mix.measure(master, decode(master), SR)
        new["tuning_cents"] = mix.tuning_cents(decode(master, ASR, mono=True), ASR)
        new["remeasured_from"] = {"tuning_cents": old.get("tuning_cents"), "clipped_samples": old.get("clipped_samples"),
                                  "true_peak_dbtp": old.get("true_peak_dbtp")}
        state["mix"] = new
        write_json(work / "state.json", state)
    except Exception as e:  # keep the old numbers rather than lose the breakdown
        state["mix"]["refresh_error"] = f"{type(e).__name__}: {e}"[:300]


def audible_of(out: Path, state: dict) -> dict:
    """rhythm.audible_span of work/master.wav (cached in state.json by decompose; measured here for older
    breakdowns, not written back). Every kind gets it as track["audible"]."""
    got = state.get("audible")
    if isinstance(got, dict) and "line" in got:
        return got
    master = Path(out) / "work" / "master.wav"
    if not master.exists():
        d = float(state["source"]["duration"])
        return {"start": 0.0, "end": d, "file_s": d, "audible_s": d, "lead_silence_s": 0.0, "tail_silence_s": 0.0,
                "lead_kind": None, "tail_kind": None, "trimmed": False, "floor_db": rhythm.SILENCE_DB,
                "line": f"audio {rhythm.mmss(0)}-{rhythm.mmss(d)}"}
    return rhythm.audible_span(decode(master), SR)


def recover_why(why: str | None, cover: float, basis: str) -> str | None:
    """The router's sentence with the beat coverage measured again on the audible part: `beats span 72% of the clip`
    becomes `beats span 92% of the 110 s of audio (silence left out)`, so the Kind line and track.json agree."""
    if not why:
        return why
    why = re.sub(r"beats span \d+% of the clip", f"beats span {cover * 100:.0f}% of {basis}", why)
    # an older router sentence ends "; a steady pulse needs 55%)", right after the coverage, so it read as a coverage
    # threshold (old-caruso: 62% of the audio covered, "needs 55%"); PULSE_MIN is the share of gaps that fit one pulse
    return re.sub(r"; a steady pulse needs (\d+%)\)", r"; a steady pulse needs \1 of the gaps to fit one pulse)", why)


def _finalize_kind(out: Path, state: dict) -> dict:
    quick = bool(state.get("quick"))
    t0 = time.monotonic()
    work = out / "work"
    duration = state["source"]["duration"]
    tuning = state["mix"].get("tuning_cents", 0.0)
    ss = work / "sheetsage" if (work / "sheetsage" / "chord.lab").exists() else None
    hint = state.get("kind_hint") or {}
    kind = hint.get("kind", "song")
    if kind == "speech":
        try:
            from . import speech  # lazy: the speech module is optional
        except ImportError:
            return finalize_sfx(out, state, kind="speech")
        return speech.finalize_speech(out, state)
    if kind == "sfx":
        return finalize_sfx(out, state)
    free = hint.get("pulse") == "free"
    span = state.get("audible") or audible_of(out, state)
    # trailing silence is cut off the end: no bar, section, tempo or stem level is measured on it. Leading
    # silence stays inside section 1 (sections tile [0, end]), but no beat or bar starts in it
    duration = float(span["end"])
    if span.get("trimmed"):
        p = pulse_of(span["audible_s"], read_json(work / "beats.json") or {})
        basis = f"the {span['audible_s']:.0f} s of audio (silence left out)"
        hint = {**hint, "cover": p["cover"], "cover_basis": basis,
                "why": recover_why(hint.get("why"), p["cover"], basis)}
        state["kind_hint"] = hint
    mono22 = decode(work / "master.wav", ASR, mono=True)
    stems22 = {s: decode(work / "stems" / f"{s}.wav", ASR, mono=True) for s in STEMS6 if (work / "stems" / f"{s}.wav").exists()}
    if not stems22:
        raise RuntimeError(f"{out} is routed as a song but has no work/stems: run decompose on it again "
                           "(the router changed its kind; cached steps are reused)")

    # time grid: tracked bars for a steady pulse; in free time 2-second windows stand in for bars
    # (rhythm.free_time) and nothing below may call them bars, a tempo or a meter
    beat_json = read_json(work / "beats.json") or {"beats": [], "downbeats": []}
    if free:
        rh = rhythm.free_time(beat_json, mono22, ASR, duration, hint)
    else:
        rh = rhythm.analyse(beat_json, ss, mono22, ASR, duration)
        rh["pulse"] = "steady"
        if quick:
            rh.update(downbeat_reader={"used": "spectral flux", "consistency": {}}, tempo_stability="assumed steady",
                      grid="estimated constant")
    bars = rh["bars"]

    # stems per bar + presence
    stem_db = {s: form.per_bar_db(v, ASR, bars) for s, v in stems22.items()}
    mix_db = form.per_bar_db(mono22, ASR, bars)
    presence = {}
    for s, v in stems22.items():
        rms_all = float(np.sqrt(np.mean(mono22 ** 2))) or 1e-9
        rms_s = float(np.sqrt(np.mean(v ** 2)))
        presence[s] = {"share_db": r(20 * np.log10(max(rms_s, 1e-9) / rms_all), 1),
                       "bars_on": r(np.mean(np.array(stem_db[s]) - max(stem_db[s]) > -18), 2) if stem_db[s] else 0.0}

    # form
    inst = sum((stems22[s] for s in ("bass", "guitar", "piano", "other") if s in stems22), np.zeros_like(mono22))
    features = None
    if quick:
        from .quick import pitches, note_chroma
        low_notes = pitches(stems22["bass"], ASR, bass=True, tuning=tuning)
        lead_notes = pitches(stems22["other"], ASR, tuning=tuning)
        features = note_chroma(low_notes, lead_notes, duration)
    else:
        C, dt = harmony.chroma(inst if np.abs(inst).max() > 1e-5 else mono22, ASR, tuning)
        features = C, dt, harmony.chroma(stems22["bass"], ASR, tuning)[0] if "bass" in stems22 else None
    C, dt, _ = features
    bar_feat = np.array([harmony.segment_chroma(C, dt, b["t0"], b["t1"]) for b in bars])
    # free time: boundaries from novelty + level only. SheetSage2's structure rides on its own beat
    # grid, which is not there to be trusted
    structure = harmony.read_lab(ss / "structure.lab") if ss and not free else None
    secs = form.sections_from(bars, duration, structure, bar_feat)
    if not free:
        form.split_on_parts(secs, bars, stem_db, mix_db, approximate=quick)
    splits = 0
    for _ in range(4):  # a section can hide more than one level change (quiet -> drop -> fade)
        n = form.split_on_energy(secs, bars, mix_db)
        splits += n
        if not n:
            break
    # strains: tune-based music (a fiddle tune, a march) is parts in rounds, not intro / verse / chorus
    st_read = None
    if not free and not quick:
        pitched = sum((stems22[k] for k in ("bass", "guitar", "piano", "other") if k in stems22), np.zeros_like(mono22))
        st_read = strains.analyse(np.asarray(rh["beats"]), pitched, ASR, stems22.get("vocals"), 0.0, duration)
        if st_read["applies"]:
            secs = strains.to_sections(st_read, bars, duration)
    if not (st_read and st_read["applies"]):
        form.pattern_ids(secs, bar_feat, bar_db=mix_db)
    for s in secs:
        rows = range(s["bar0"] - 1, s["bar1"])
        s["energy_db"] = r(float(np.mean([mix_db[i] for i in rows if i < len(mix_db)])), 1)
    form.energy_rank(secs)
    form.arrangement(secs, stem_db, bars)
    form.transitions(secs, mix_db, stem_db)
    if st_read and st_read["applies"]:
        pass   # named by the strain reader: no pop names, no verse / chorus / drop rules
    elif free:
        form.free_labels(secs)   # no verse / chorus / drop names: those rules assume a beat-led song
        for s in secs:           # ... and the same for how a section starts: a level change is a rise or a fall,
            tr = s.get("transition_in") or {}   # not a "drop" or a "breakdown" (dance-music words for an aria)
            if tr.get("type") in FREE_TRANSITION:
                tr["type"] = FREE_TRANSITION[tr["type"]]
    else:
        form.roles(secs)
        form.instrumental_labels(secs, (presence.get("vocals") or {}).get("share_db"), EMPTY_STEM_DB)   # a chorus nobody sings
    form.measured_silence(secs)          # "silence" only from the measured level

    # the room: applause, crowd and talk where the music has stopped (never instruments)
    m16 = decode(work / "master.wav", events.AUD_SR, mono=True)
    s16 = {k: decode(work / "stems" / f"{k}.wav", events.AUD_SR, mono=True) for k in stems22}
    aud = events.audience(m16, s16, rh["beats"] if not free else [])
    form.audience_labels(secs, aud["events"])
    del m16, s16

    # harmony (tonality gate is set per section inside)
    hm = harmony.analyse(inst, stems22.get("bass"), ASR, tuning, bars, secs, ss, features=features)
    for s in secs:  # each chord belongs to exactly one section: the one it starts in (50 ms grace)
        cs = [c for c in hm["chords"] if s["start"] - 0.05 <= c["t0"] < s["end"] - 0.05]
        s["chords"] = [c["label"] for c in cs]
        s["romans"] = [c["roman"] for c in cs]
    if free:
        for c in hm["chords"]:   # timed in seconds only: a window number is not a bar
            c["bar"] = None
    # one chord loop under most of the song: harmony cannot tell its sections apart, the sung melody can
    loop = form.loop_share(hm["chords"])
    if not free and not (st_read and st_read["applies"]) and loop["share"] >= form.LOOP_MIN and "vocals" in stems22:
        form.vocal_patterns(secs, form.melody_beats(stems22["vocals"], ASR, np.asarray(rh["beats"])),
                            np.asarray(rh["beats"]), bar_feat)
    if not free:   # how the accents group, per section (on the drums stem when there is one, else the mix)
        has_drums = "drums" in presence and presence["drums"]["share_db"] > -EMPTY_STEM_DB
        rh["accents"] = rhythm.accents(stems22["drums"] if has_drums else mono22, ASR, np.asarray(rh["beats"]), bars, secs,
                                       rh["bpm"], "drums stem" if has_drums else "the mix (no drums stem)")

    # notes (bass transcription is cached: it is the slow CPU step)
    # a stem 40 dB or more under the mix holds separation residue, not a part: no notes are read from
    # it (old-caruso: 661 "drum hits" and 312 "bass notes" came out of stems at -58 and -68 dB)
    silent = {s: f"the {s} stem is {-presence[s]['share_db']:.0f} dB under the mix: nothing is playing there, no notes read"
              for s in ("bass", "drums") if s in presence and presence[s]["share_db"] < -EMPTY_STEM_DB}
    bass_cache = work / "bass_notes.json"
    nb = {"notes": [], "skipped": silent["bass"]} if "bass" in silent else read_json(bass_cache)
    if quick:
        nb = nb if "bass" in silent else low_notes
        write_json(bass_cache, nb, compact=True)
    if nb is None and "bass" in stems22:
        log("-> transcribing bass (Basic Pitch on the bass stem)")
        nb = notes.bass(decode(work / "stems" / "bass.wav", 22050, mono=True), 22050, hm["chords"])
        write_json(bass_cache, nb, compact=True)
    drum_cache = work / "drum_notes.json"
    nd = {"notes": [], "skipped": silent["drums"]} if "drums" in silent else read_json(drum_cache)
    if nd is None and "drums" in stems22:
        log("-> finding drum hits (kick / snare / hat)")
        nd = notes.drums(stems22["drums"], ASR)
        write_json(drum_cache, nd, compact=True)
    nm = lead_notes if quick else notes.melody(ss)

    # sound design (proxies): kick anatomy, reverse bass, sidechain pump, lead synth class
    snd_cache = work / "sound.json"
    snd = read_json(snd_cache)
    if snd is None:
        try:
            from . import sound
            log("-> measuring sound design (kick, sidechain, synth)")
            tonic = hm["key"]["tonic_pc"] if hm["key"].get("confidence", 0) > 0 else None
            snd = sound.analyse(stems22, ASR, (nd or {}).get("notes", []), rh["beats"], secs, tonic)
            write_json(snd_cache, snd)
        except Exception as e:  # a proxy layer never breaks a breakdown
            snd = {"proxy": True, "error": f"{type(e).__name__}: {e}"}

    # character: dance-music words (drop, breakdown, lift, dip) only with evidence of electronic production
    drums_on = "drums" in presence and presence["drums"]["share_db"] > -EMPTY_STEM_DB
    tight = rhythm.grid_tightness(stems22["drums"], ASR, np.asarray(rh["beats"])) if not free and drums_on else None
    character = events.character(rh, tight, snd)
    character["grid_tightness"] = tight
    form.plain_words(secs, character["electronic~"])

    track = assemble(state, rh, secs, hm, presence, stem_db, mix_db, nb or {}, nd or {}, nm, out)
    track["sound"] = snd
    track["character"] = character
    track["audience"] = aud
    track["strains"] = st_read
    track["harmony"]["loop_share"] = loop
    # style / genre names (Essentia Discogs-EffNet, CPU, ~2 s). Cached; per_section uses the sections
    # as they were when first tagged: delete work/style.json to re-tag.
    sty = read_json(work / "style.json")
    if quick:
        sty = {"skipped": "quick music pass"}
    elif not sty or "top" not in sty:
        try:
            from . import style
            log("-> tagging style (Essentia Discogs-EffNet, 400 Discogs styles)")
            sty = style.analyse(work / "master.wav", secs)
            if "top" in sty:
                write_json(work / "style.json", sty)
        except Exception as e:  # a tag layer never breaks a breakdown
            sty = {"skipped": f"{type(e).__name__}: {e}"}
    track["style"] = sty
    track["analysis"]["finalize_seconds"] = r(time.monotonic() - t0, 1)
    apply_readers(track, out)
    from . import tuning  # reference pitch, per-degree cents, speed flag, voice ranges, tuned drums (work/pitch.json)
    if quick:
        track["analysis"]["quick"] = True
        track["stems"]["model"] = "spectral masks (estimated transients, low and upper pitched parts)"
    else:
        tuning.attach(track, out)
    k = track["harmony"]["key"]
    kick = (track.get("sound") or {}).get("kick")
    if kick and kick.get("tail_hz"):
        from . import sound
        # against the FINAL key (readers, review and corrections may have moved it since the sound pass)
        kick["tail_in_key"] = sound.tail_vs_key(kick["tail_hz"], k["tonic_pc"] if k.get("confidence", 0) > 0 else None)
        kick["tail_in_key_of"] = k["name"]
    from . import instruments  # the sounds themselves: kit + fitted synth patches (cached in work/instruments.json)
    instruments.attach(track, out)
    if not free:   # loops on a step grid need a beat; free-time parts stay as notes timed in seconds
        from . import patterns  # what each instrument plays, as loops: work/patterns.json -> track["patterns"]
        patterns.attach(track, out)
    track["flags"] = flags(track)
    if quick:
        track["flags"].insert(0, dict(what="quick music pass", why="Assumes steady 4/4. Drums, bass and other are overlapping spectral estimates. The lead follows a dominant pitch. Use the full run for separated instruments, voice and a second opinion."))
    write_json(out / "track.json", track)
    return track


def assemble(state, rh, secs, hm, presence, stem_db, mix_db, nb, nd, nm, out: Path) -> dict:
    src, pr, mx = state["source"], state["probe"], state["mix"]
    kind = (state.get("kind_hint") or {}).get("kind", "song")
    tonal_share = np.mean([s["tonality"]["tonal"] for s in secs]) if secs else 0.0
    return {
        "schema": SCHEMA,
        "tool": {"name": "rea-audio", "version": __version__},
        "kind": kind,
        "kind_evidence": state.get("kind_hint") or {},
        "source": src,
        "probe": pr,
        "mix": mx,
        "rhythm": {k: v for k, v in rh.items() if k not in ("bars",)},
        "bars": rh["bars"],
        "sections": secs,
        "form": form.form_string(secs),
        "harmony": {**hm, "tonal_share": r(tonal_share, 2)},
        "stems": {"model": "htdemucs_6s", "files": {s: f"work/stems/{s}.wav" for s in stem_db},
                  "presence": presence, "per_bar_db": stem_db},
        "mix_per_bar_db": mix_db,
        "notes": {"bass": {k: v for k, v in nb.items() if k != "notes"}, "drums": {k: v for k, v in nd.items() if k != "notes"},
                  "melody": {k: v for k, v in nm.items() if k != "notes"}},
        "_notes": {"bass": nb.get("notes", []), "drums": nd.get("notes", []), "melody": nm.get("notes", [])},
        "readers": ["tools"],
        "analysis": {"decompose_seconds": state.get("decompose_seconds")},
    }


def apply_readers(track: dict, out: Path) -> None:
    """Agent review answers and user corrections are fused here, never into the tools' own fields.
    (Implemented in review.py / memory.py; phase 1 keeps the hook so finalize is the one place.)"""
    try:
        from . import review
        review.apply(track, out)
    except ImportError:
        pass


def flags(t: dict) -> list[dict]:
    """Open questions: what a reader (agent or the listener) should look at, worst first."""
    out = []
    k = t["harmony"]["key"]
    if k["confidence"] == 0.0:
        out.append({"what": "key", "why": "no section has a clear tonal centre: rhythm and texture only, no key",
                    "priority": "low"})
    elif k.get("drone"):
        out.append({"what": "key", "why": f"{k['drone']}: music over a held note has a centre, not a key in the chord-to-chord "
                    f"sense; '{k.get('readers_name') or k['name']}' is the readers' label for the notes over it", "priority": "low"})
    elif k.get("between"):
        out.append({"what": "key", "why": f"this copy sits far off A440, so the key reads between {k['between'][0]} and "
                    f"{k['between'][1]}~ (likely played off speed); using {k['name']}", "priority": "high"})
    elif k["confidence"] < 0.7:
        hist = k["histogram_top"][0]["name"] if k["histogram_top"] else "?"
        cr = (k.get("chords_reader") or {})
        chords_part = f", the chords say {cr['name']} (first/last/most-held: {', '.join(cr['tells'].values())})" \
            if cr.get("name") else ""
        why = (f"key readers disagree: note histogram says {hist}, SheetSage2 says {k['sheetsage2']}{chords_part}; "
               f"using {k['name']} ({k['decided_by']})"
               if k.get("sheetsage2") else f"one reader only (note histogram: {hist}){chords_part}; relative major/minor "
               "share the same notes, so the home chord is unconfirmed")
        out.append({"what": "key", "why": why, "priority": "high"})
    if t["rhythm"].get("pulse") == "free":
        tr = t["rhythm"].get("tracked") or {}
        out.append({"what": "tempo", "why": f"free time: no steady pulse ({tr.get('beats', 0)} beats tracked, "
                    f"{(tr.get('regularity') or 0) * 100:.0f}% of the gaps fit one pulse), so there is no BPM, meter or bar "
                    "grid. Sections, chords and notes are timed in seconds; the MIDI runs on a nominal 120 BPM clock "
                    "(1 bar = 2 s) that is a ruler, not the music's tempo", "priority": "low"})
    ke = t.get("kind_evidence") or {}
    if t["rhythm"].get("pulse") == "steady" and ke.get("cover") is not None and ke["cover"] < 0.8:
        out.append({"what": "tempo", "why": f"loose pulse: beats were tracked over {ke['cover'] * 100:.0f}% of the clip "
                    f"({(ke.get('regularity') or 0) * 100:.0f}% of the gaps fit one pulse). In the rest the bar lines are carried "
                    "through from the steady stretches, not heard", "priority": "medium"})
    alt = t["rhythm"].get("alt_tempo")
    if alt and alt["relation"] in ("double", "half"):
        out.append({"what": "tempo", "why": f"Beat This! hears {t['rhythm']['bpm']:.1f} BPM, SheetSage2 hears "
                    f"{alt['bpm']:.1f} ({alt['relation']} time). Both are the same music; which one a DAW should use "
                    "is a feel decision.", "priority": "medium"})
    ag = t["harmony"]["agreement"]
    if ag["segments"] and ag.get("no") is not None and ag["no"] / ag["segments"] >= 0.1:
        rate = ag["no"] / ag["segments"]
        out.append({"what": "chords", "why": f"{ag['no']} of {ag['segments']} chords have readers that disagree on the "
                    f"root ({rate*100:.0f}%); run review", "priority": "high" if rate >= 0.3 else "medium"})
    elif ag["segments"] and ag.get("no") is None:
        out.append({"what": "chords", "why": "one chord reader only (SheetSage2 did not run): chords are a "
                    "chroma-template sketch, triads only", "priority": "medium"})
    nt = sum(1 for s in t["sections"] if not s["tonality"]["tonal"])
    if nt:
        out.append({"what": "tonality", "why": f"{nt} section(s) have no clear chords (rhythm/texture); no chords written there",
                    "priority": "low"})
    acc = t.get("review_unsure") or 0
    if acc:
        out.append({"what": "review", "why": f"{acc} review item(s) answered 'unsure': still unconfirmed", "priority": "medium"})
    # chords_in_key_share counts natural-scale chords only; a raised 7th (V7 in minor) or a borrowed chord is
    # still the key, so the alarm reads chord_fit (in + raised + borrowed) when harmony measured it
    cf = k.get("chord_fit") or {}
    ck = (cf.get("in", 0) + cf.get("raised", 0) + cf.get("borrowed", 0)) if cf else k.get("chords_in_key_share")
    if ck is not None and ck < 0.5 and k["confidence"] > 0 and k.get("functional", True):
        out.append({"what": "key", "why": f"only {ck*100:.0f}% of chord time fits {k['name']} (its scale, a raised 7th or a "
                    "borrowed chord): the key or the chords are wrong", "priority": "high"})
    kick = (t.get("sound") or {}).get("kick") or {}
    bass_notes = t.get("_notes", {}).get("bass", [])
    if kick.get("tail_hz") and bass_notes:
        import math
        kpc = int(round(69 + 12 * math.log2(kick["tail_hz"] / 440.0))) % 12
        share = sum(1 for n in bass_notes if n["pitch"] % 12 == kpc) / len(bass_notes)
        if share > 0.5:
            out.append({"what": "bass", "why": f"{share*100:.0f}% of 'bass' notes are the kick's tail note "
                        f"({kick.get('tail_note')}): the bass stem is partly the kick, so the bass MIDI there is the kick",
                        "priority": "medium"})
    rh = t["rhythm"]
    odd = len(rh.get("irregular_bars") or [])
    if odd and odd >= max(4, 0.05 * len(t.get("bars", []))):
        tm = [x["bpm"] for x in rh.get("tempo_map", []) if x.get("bpm")]
        rng = f" (bar tempos range {min(tm):.0f}-{max(tm):.0f} BPM)" if tm else ""
        out.append({"what": "tempo", "why": f"{odd} bars have an odd beat count{rng}: the beat tracker struggled there, "
                    "so MIDI and the REAPER tempo map can drift against the audio in those bars", "priority": "medium"})
    ov = (t["mix"].get("overshoot") or {}) if isinstance(t["mix"].get("overshoot"), dict) else {}
    if t["probe"].get("transcoded") and (ov.get("samples") or 0) > 0:
        out.append({"what": "clipping", "why": f"{ov['samples']} samples of this lossy copy decode above full scale "
                    f"(peak {ov.get('peak_dbfs')} dBFS): the codec rebuilds the peaks, so an int16 copy would clip them; "
                    "whether the master itself clipped is not measurable from this copy", "priority": "low"})
    elif t["probe"].get("transcoded") and "overshoot" not in t["mix"] and t["mix"].get("clipped_samples", 0) > 1000:
        out.append({"what": "clipping", "why": f"{t['mix']['clipped_samples']} clipped samples measured on a lossy copy: "
                    "lossy decoders overshoot, so part of this is the copy, not the master", "priority": "low"})
    if t["probe"].get("transcoded"):
        out.append({"what": "source", "why": "lossy or platform-transcoded file: high-frequency and loudness numbers "
                    "describe this copy, not the original master", "priority": "low"})
    b = t["notes"]["bass"]
    if b.get("root_agreement") is not None and b["root_agreement"] < 0.5:
        out.append({"what": "bass", "why": f"only {b['root_agreement']*100:.0f}% of bass notes sit on the chord root/bass "
                    "note: either the bass line is melodic or a reader is wrong", "priority": "medium"})
    return out


def finalize_sfx(out: Path, state: dict, kind: str = "sfx") -> dict:
    """Sound effects / foley / ambience: events are the spine. The song-only fields are present but
    empty, so every writer still runs (one bar spanning the clip, no chords, no sections to name).
    kind="speech" is the fallback when rea_audio.speech is not importable: same event spine, measured
    on the whole clip, labelled speech."""
    from . import events as ev
    t0 = time.monotonic()
    work = out / "work"
    duration = state["source"]["duration"]
    bd = work / "bandit"
    split = None
    src_wav, used = work / "master.wav", "the whole clip"
    if (bd / "effects.wav").exists():
        parts = {k: decode(bd / f"{k}.wav", ASR, mono=True) for k in ("speech", "music", "effects")}
        tot = sum(float(np.mean(v ** 2)) for v in parts.values()) or 1e-12
        split = {k: {"share": r(float(np.mean(v ** 2)) / tot, 3)} for k, v in parts.items()}
        if kind == "sfx" and split["effects"]["share"] >= 0.15 and split["effects"]["share"] < 0.9:
            src_wav, used = bd / "effects.wav", "the effects track (speech and music removed)"
    y = decode(src_wav, 44100, mono=True)
    evs = ev.analyse(y, 44100)
    hint = state.get("kind_hint") or {}
    track = {
        "schema": SCHEMA, "tool": {"name": "rea-audio", "version": __version__}, "kind": kind,
        "kind_evidence": hint, "source": state["source"], "probe": state["probe"], "mix": state["mix"],
        "rhythm": {"pulse": "free", "bpm": None, "meter": None, "beats_per_bar": 4, "beats": [], "downbeats": [],
                   "tempo_map": [], "tempo_stability": "none",
                   "note": "no steady beat: this is " + ("speech" if kind == "speech" else "a sound") + ", not a song"},
        "bars": [{"n": 1, "t0": 0.0, "t1": r(duration, 3), "beats": 4}],
        "sections": [{"id": "sec_01", "bar0": 1, "bar1": 1, "start": 0.0, "end": r(duration, 3), "label": "clip",
                      "label_by": "sfx", "pattern": "A", "pattern_sim": None, "energy": 1.0, "energy_db": None,
                      "stems": {}, "transition_in": {"type": "start"}, "tonality": {"tonal": False, "chordness": None,
                      "key_strength": None}, "chords": [], "romans": []}],
        "form": "clip",
        "harmony": {"key": {"name": "none (sound effect)", "tonic": "C", "tonic_pc": 0, "mode": "major", "confidence": 0.0,
                            "decided_by": "sfx", "spell_as": "C", "histogram_top": [], "sheetsage2": None, "relation": None},
                    "chords": [], "readers": [], "agreement": {"full": None, "root": None, "no": None, "segments": 0},
                    "tonal_share": 0.0},
        "stems": {"model": "bandit-v2 (speech/music/effects)" if split else None,
                  "files": {k: f"work/bandit/{k}.wav" for k in ("speech", "music", "effects")} if split else {},
                  "presence": {}, "per_bar_db": {}, "split": split},
        "mix_per_bar_db": [],
        "events": {**evs, "measured_on": used},
        "notes": {"bass": {}, "drums": {}, "melody": {}},
        "_notes": {"bass": [], "drums": [], "melody": []},
        "readers": ["tools"],
        "analysis": {"decompose_seconds": state.get("decompose_seconds"), "finalize_seconds": r(time.monotonic() - t0, 1)},
    }
    apply_readers(track, out)
    fl = []
    if hint.get("why"):
        what = "speech (the speech module is missing, so only its sound events are listed)" if kind == "speech" \
            else "a sound effect / foley clip"
        fl.append({"what": "kind", "why": f"treated as {what}: {hint['why']}", "priority": "low"})
    weak = [e["id"] for e in evs["events"] if e["recipe_match"] < 0.8]
    if weak:
        fl.append({"what": "recipes", "why": f"{len(weak)} of {evs['n']} events are not well matched by their simple "
                   "synthesis recipe (layered or processed sounds): recipes there are a starting point only",
                   "priority": "low"})
    if evs.get("capped"):
        fl.append({"what": "events", "why": f"{evs['detected']} events found; only the first 60 were analysed", "priority": "low"})
    track["flags"] = fl
    from . import instruments
    instruments.attach(track, out)
    write_json(out / "track.json", track)
    return track
