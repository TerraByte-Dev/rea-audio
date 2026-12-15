"""The medium layer in words: one place that turns a `medium/1` block (rea_audio.medium) and a
`chain/1` chain (rea_audio.remake.chain) into the rows AUDIO.md and report.html print.

Nothing is measured here. The rules the words follow:
- a measured descriptor is printed bare; an inferred one (the reading, the era, the room, a tone's
  label) carries `~`;
- a descriptor the analyser could not measure says so, with the analyser's own reason. It is never
  filled in;
- a step the chain left out says why, so "no crackle" is read as "none was measured", not as an
  oversight.

Used by pipeline.finalize (attach), audiomd (audio/medium.md, the card), report (How it was
recorded) and listen (the A/B pair).
"""

from __future__ import annotations

from pathlib import Path

CHAIN_FILE = "remake/chain.json"
MEDIUM_CACHE = "work/medium.json"

# what each chain step does, for a person who has never opened an equaliser
OP_WORDS = {
    "mono": "fold the two channels into one",
    "room": "add the ring of the room",
    "bandlimit": "cut the lows and the highs down to the band the recording has",
    "resonance": "give it the carrier's own colour inside the band (a horn's dips and peaks, a newsreel's thin lows)",
    "tilt": "lean the tone darker or brighter to match",
    "compress": "squeeze the loud and quiet parts closer together",
    "saturate": "flatten the peaks the way the recording's are",
    "level": "set the level, so the noise sits the right distance under it",
    "wow_flutter": "add the pitch wobble of the mechanism",
    "hum": "add the mains hum",
    "sprocket": "add the buzz of the film's perforations",
    "noise_bed": "add the hiss, shaped like the recording's own",
    "crackle": "add crackle and pops at the measured rate and size",
    "tones": "add the steady whistle",
    "ceiling": "cut everything above the recording's hard top",
    "resample": "pass it through the older, lower sample rate",
    "bitcrush": "reduce it to the older, coarser bit depth",
    "widen": "spread the one channel over two, the way the remaster did",
    "limit": "push it up to the master's loudness and hold every peak under the top",
    "guard": "turn the result down only if it would clip",
}


def ok(md) -> bool:
    """True for a measured medium block (an error stub or a missing block is not one)."""
    return isinstance(md, dict) and "bandwidth" in md and "reading" in md


def _hz(v) -> str:
    if v is None:
        return "?"
    v = float(v)
    return f"{v / 1000:.1f} kHz" if v >= 1000 else f"{v:.0f} Hz"


def top(md: dict) -> dict | None:
    """The first candidate the reading NAMES (a carrier the stated date rules out is never one), else None."""
    c = ((md.get("reading") or {}).get("candidates") or []) if ok(md) else []
    return c[0] if c else None


def _unnamed(md: dict) -> bool:
    """True when the reading names no carrier: no carrier-specific evidence, or every candidate ruled out by date."""
    rd = (md.get("reading") or {}) if ok(md) else {}
    if not rd:
        return False
    return bool(rd.get("no_carrier~")) or (not rd.get("candidates") and bool(rd.get("ruled_out")))


def short(md: dict) -> str | None:
    """`acoustic-era 78~` : the named carrier without its parenthesis; `modern or unknown~` when the reading names none."""
    if _unnamed(md):
        return "modern or unknown~"
    t = top(md)
    return (t["medium~"].split(" (")[0] + "~") if t else None


def card(md: dict) -> dict | None:
    """The card field `medium~`: the reading in a few tokens, the same words as the prose headline. None when nothing
    was measured."""
    s = short(md)
    if not s:
        return None
    rd = md["reading"]
    out = {"reading": s.rstrip("~"), "confidence": rd.get("confidence")}
    if rd.get("era~") and not _unnamed(md):
        out["era"] = f"{rd['era~'][0]}-{rd['era~'][1]}"   # one short string: the card has 300 tokens for everything
    return out


def one_line(md: dict) -> str:
    """One sentence for an overview: the reading, then the three or four facts a listener hears."""
    if not ok(md):
        return "not measured" + (f" ({md.get('error')})" if isinstance(md, dict) and md.get("error") else "")
    rd = md["reading"]
    bits = [f"reading~ ({rd.get('confidence')}): {rd.get('summary~')}"]
    heard = [x["value"] for x in rows(md) if x["key"] in ("band", "floor", "hum", "clicks", "stereo") and x["state"] == "measured"]
    return ". ".join(bits) + ". Measured: " + "; ".join(heard) + "."


def rows(md: dict, kind: str | None = None) -> list[dict]:
    """One row per descriptor: {key, name, value, plain, state}. state is `measured`, `inferred`,
    `upper bound` or `not measurable`. `value` is plain text; `plain` says what the thing is.
    `kind` "sfx" adds the one caveat that kind needs (sharp grains count as clicks)."""
    if not ok(md):
        return []
    R: list[dict] = []

    def add(key, name, value, plain, state="measured"):
        R.append({"key": key, "name": name, "value": value, "plain": plain, "state": state})

    bw, fl, hum, ck = md["bandwidth"], md["floor"], md["hum"], md["clicks"]
    lo, hi = bw.get("low_20db_hz"), bw.get("high_20db_hz")
    ends = []
    if lo and bw.get("low_slope_db_per_oct"):
        ends.append(f"falls {bw['low_slope_db_per_oct']:.0f} dB per octave at the bottom")
    if hi and bw.get("high_slope_db_per_oct"):
        ends.append(f"{bw['high_slope_db_per_oct']:.0f} dB per octave at the top")
    band = (f"{_hz(lo) if lo else 'the bottom of the file'} to {_hz(hi) if hi else 'the top of the file'}"
            + (f" ({', '.join(ends)})" if ends else ""))
    add("band", "frequency band", band,
        "where the sound starts and stops, low to high. A narrow band with steep ends is the equipment; a gentle "
        "fall-off is just what the performer sounds like")
    if fl.get("measurable") and fl.get("exposed"):
        add("floor", "hiss under the sound", f"{fl['level_dbfs']:.1f} dBFS, {fl['snr_db']:.0f} dB under the programme"
            + (f", up to {_hz(fl['noise_ceiling_hz'])}" if fl.get("noise_ceiling_hz") else "") + f" (read from: {fl.get('basis')})",
            "the steady noise that is there when nothing is playing: tape hiss, disc surface, a radio line")
    elif fl.get("measurable"):
        add("floor", "hiss under the sound", f"at most {fl['level_dbfs']:.1f} dBFS: the sound never stops long enough to show it",
            "the steady noise that is there when nothing is playing. Here the quietest moments still hold the "
            "performance, so the number is a ceiling on the hiss, not the hiss", "upper bound")
    else:
        add("floor", "hiss under the sound", fl.get("why") or "none found", "the steady noise that is there when nothing is playing",
            "not measurable")
    if hum.get("present"):
        off = hum.get("offset_pct")
        add("hum", "mains hum", f"{hum['mains_hz']} Hz with {hum['harmonics']} harmonic(s), {hum['level_dbfs']:.1f} dBFS"
            + (f", at {hum.get('fundamental_hz')} Hz: {off:+.1f}% off mains frequency" if off is not None and abs(off) >= 0.3 else ""),
            "electricity leaking into the audio: 50 Hz in most of the world, 60 Hz in the Americas. Off-frequency hum "
            "means either the transfer runs fast or slow, or the recorder ran from a supply off frequency: two readings")
    else:
        add("hum", "mains hum", "none found", "electricity leaking into the audio (50 or 60 Hz and its multiples)")
    if ck.get("peak_dbfs") and ck.get("rate_per_s", 0) > 0:
        est = ck.get("rate_est_per_s~")
        add("clicks", "crackle and pops", f"{ck['rate_per_s']:.2f} per second counted"
            + (f" (about {est:.2f} per second~ once the ones hidden under loud passages are allowed for)" if est else "")
            + f", typical size {ck['peak_dbfs']['p50']:.0f} dBFS"
            + ("; in a sound made of sharp grains (gravel, glass, static) these are the sound itself, not damage" if kind == "sfx" else ""),
            "short ticks from a disc surface or a damaged tape. The count is a lower bound: a click quieter than the "
            "sound around it cannot be seen")
    else:
        add("clicks", "crackle and pops", f"{ck.get('rate_per_s', 0):.2f} per second: none to speak of",
            "short ticks from a disc surface or a damaged tape")
    spk = md.get("sprocket") or {}
    if spk.get("detected"):
        add("sprocket", "film perforations", f"{spk['frame_rate_hz']} frames per second ({spk.get('gauge~')})"
            + (f": {spk['matches~']}~" if spk.get("matches~") else (f"; {spk['note']}" if spk.get("note") else "")),
            "a low buzz at the film's frame rate and its multiples (96 Hz on 35 mm sound film): the perforations "
            "passing the sound head. Its exact rate says how fast this copy runs")
    elif spk.get("candidate_hz"):
        add("sprocket", "film perforations", f"none: {spk.get('why')}", "a low buzz at a film's frame rate and its multiples")
    rot = md.get("rotation") or {}
    if rot.get("detected"):
        add("rotation", "disc turning", f"{rot.get('rpm')} rpm ({rot.get('matches~') or 'no standard speed'}~), read from the {rot.get('from')}",
            "surface noise that comes round once per turn of a disc")
    else:
        add("rotation", "disc turning", rot.get("why") or "not found", "surface noise that comes round once per turn of a disc",
            "measured" if rot.get("measurable") else "not measurable")
    wf = md.get("wow_flutter") or {}
    if wf.get("measurable"):
        hits = [f"{k} {wf[k]['line_depth_pct']:.2f}% at {wf[k]['line_hz']:.1f} Hz" for k in ("wow", "flutter") if (wf.get(k) or {}).get("detected")]
        hits += [f"wow {t['line_depth_pct']:.2f}% at {t['line_hz']:.1f} Hz (on the {t.get('source')})" for t in wf.get("reference_tones") or [] if t.get("detected")]
        add("wow", "pitch wobble", "; ".join(hits) if hits else
            "no steady wobble stands clear of the performer's own pitch movement "
            f"(all movement: {(wf.get('wow') or {}).get('rms_pct', 0):.2f}% slow, {(wf.get('flutter') or {}).get('rms_pct', 0):.2f}% fast)",
            "slow (wow) or fast (flutter) pitch drift from a disc or tape mechanism. A mechanism wobbles at one steady "
            "rate; a performer does not")
    else:
        add("wow", "pitch wobble", wf.get("why") or "not measurable", "pitch drift from a disc or tape mechanism", "not measurable")
    for t in md.get("tones") or []:
        add("tone", "steady whistle", f"{t['hz']:.0f} Hz, {t['dbfs']:.1f} dBFS" + (f": {t['label~']}~" if t.get("label~") else
                                                                                  f": {t['near~']}~" if t.get("near~") else ""),
            "a thin constant tone that is not music: a TV line whistle, a radio pilot or a neighbouring station")
    dyn = md.get("dynamics") or {}
    gr = dyn.get("gain_riding") or {}
    add("dynamics", "loud-quiet range", f"{dyn.get('lufs_i')} LUFS, loudness range {dyn.get('lra_lu')} LU, peaks {dyn.get('crest_db')} dB over the average"
        + (f"; the noise moves {gr['noise_mod_db']:.1f} dB over time" if gr.get("measurable") and gr.get("noise_mod_db") is not None else ""),
        "how much the level moves. Noise that swells when the sound drops means something was riding the volume")
    cl = md.get("clipping") or {}
    over = cl.get("over_full_scale_samples") or 0
    add("clipping", "clipping", f"{cl.get('reading')}" + (f" ({cl.get('flat_runs')} flat-topped runs)" if cl.get("flat_runs") else "")
        + (f"; {over} samples over full scale, sample peak {cl.get('peak_dbfs'):+.2f} dBFS, true peak "
           f"{dyn.get('true_peak_dbtp'):+.2f} dBTP" if over and isinstance(dyn.get("true_peak_dbtp"), (int, float)) else "")
        + (" (read on the float decode of the source file)" if str(cl.get("decode") or "").startswith("float") else
           " (read on the 16-bit master, which clamps at full scale)" if cl.get("decode") else ""),
        "peaks cut flat because the level was pushed past the top. Samples over full scale in a float decode of a "
        "lossy file are the codec's overshoot, not clipping in the master")
    st = md.get("stereo") or {}
    add("stereo", "channels", f"{st.get('reading')}" + (f" (the sides sit {abs(st['side_mid_db']):.0f} dB under the middle)"
                                                        if isinstance(st.get("side_mid_db"), (int, float)) else ""),
        "one channel, two, or one source spread over two after the fact")
    dg = md.get("digital") or {}
    dig = [f"top of the file {_hz(dg['ceiling_hz'])}" + (" (a hard cliff)" if dg.get("cliff") else "")] if dg.get("ceiling_hz") else []
    if dg.get("ceiling_is"):
        dig.append(dg["ceiling_is"])
    if dg.get("prior_rate_hz~"):
        dig.append(f"an earlier stage at {dg['prior_rate_hz~']} Hz sample rate~")
    if (dg.get("bits_used") or 16) < 16:
        dig.append(f"{dg['bits_used']} bits in use")
    add("digital", "digital traces", "; ".join(dig) or "none", "marks left by a low sample rate, a low bit depth or an encoder's own cut")
    cd = md.get("codec") or {}
    add("codec", "delivered as", f"{cd.get('codec') or '?'}" + (f" {cd['bitrate_kbps']} kbps" if cd.get("bitrate_kbps") else "")
        + (" (lossy)" if cd.get("lossy") else ""), "the last hop: the file format this copy arrived in")
    dn = md.get("denoise") or {}
    if dn.get("gate_drop_db") is not None:
        add("denoise", "restoration traces", f"the hiss drops {dn['gate_drop_db']:.1f} dB when the sound stops"
            + (" (a clean-up pass is closing the gaps)" if dn["gate_drop_db"] >= 10 else " (steady noise does this by itself up to about 5 dB)"),
            "signs of a noise-removal pass: hiss that is pushed down in the pauses, or a narrow band with no hiss around it")
    col = md.get("colour") or {}
    if col.get("measurable"):
        cv = col.get("curve") or []
        lo_ = min(cv, key=lambda q: q[1]) if cv else None
        hi_ = max(cv, key=lambda q: q[1]) if cv else None
        add("colour", "colour~", f"{col['range_db']:.0f} dB from the deepest dip ({_hz(lo_[0])}, {lo_[1]:+.0f} dB) to the "
            f"highest peak ({_hz(hi_[0])}, {hi_[1]:+.0f} dB), read from the {', '.join(col.get('sources') or [])} track(s)"
            if lo_ else "flat", "the tone colour every part of the recording shares: a horn's or a film track's dips and "
            "peaks. Inferred: " + str(col.get("attributed~") or ""), "inferred")
    sp = md.get("speed~") or {}
    if sp.get("references"):
        add("speed", "speed~", sp.get("summary~") or "", "how fast this copy plays against the original. Each reference "
            "rests on an assumption, printed with it; when they disagree none is a fact", "inferred")
    ctx = md.get("context~") or {}
    if ctx:
        rd_ = md.get("reading") or {}
        bits = []
        if ctx.get("stated_year~"):
            bits.append(f"the source says {ctx['stated_year~']} (in its {ctx.get('from')})")
        if ctx.get("uploader"):
            bits.append(f"uploaded by {ctx['uploader']}" + (f" in {ctx['uploaded']}" if ctx.get("uploaded") else ""))
        if rd_.get("conflict~"):
            bits.append("CONFLICT: " + rd_["conflict~"])
        add("context", "context~", "; ".join(bits) or "nothing", "what the title and description say about the "
            "recording. It adds nothing to the reading; a conflict with the reading is printed", "inferred")
    rm = md.get("room") or {}
    if rm.get("measurable"):
        add("room", "room~", f"sound hangs for up to {rm['rt60_s~']:.2f} s~ (read from the {rm.get('source')} track, {rm.get('n_decays')} endings)",
            "how long a sound rings after it stops. An upper bound: a note can ring longer than the room does", "inferred")
    else:
        add("room", "room~", rm.get("why") or "not measurable", "how long a sound rings after it stops", "not measurable")
    return R


def chain_rows(ch: dict | None) -> list[dict]:
    """One row per chain step, in signal order, then the left-out ones: {op, state, what, from, note}.
    state is `on`, `off` (in the chain but disabled by default) or `left out` (nothing measured)."""
    if not (isinstance(ch, dict) and ch.get("steps")):
        return []
    R = [{"op": s["op"], "state": "on" if s.get("enabled", True) else "off", "what": OP_WORDS.get(s["op"], s["op"]),
          "from": s.get("from") or "", "note": s.get("note") or ""} for s in ch["steps"]]
    R += [{"op": o["op"], "state": "left out", "what": OP_WORDS.get(o["op"], o["op"]), "from": "", "note": o.get("why") or ""}
          for o in ch.get("omitted") or []]
    return R


def chain_summary(ch: dict, out: Path) -> dict:
    """track["chain"]: the same shape for every kind (speech.medium_chain wrote it first)."""
    ac = ch.get("as_carrier~") or {}
    return {"status": "ok", "file": CHAIN_FILE, "format": ch.get("format"), "reading": (ch.get("target") or {}).get("reading~"),
            "variants": ["as-this-copy"] + (["as-carrier~"] if ac.get("available") else []),
            "carrier~": ac.get("carrier~"),
            "steps": [s["op"] for s in ch["steps"] if s.get("enabled", True)],
            "off": [s["op"] for s in ch["steps"] if not s.get("enabled", True)],
            "omitted": [o["op"] for o in ch.get("omitted") or []],
            "apply": f"rea-audio chain apply out/{Path(out).name} <your-recording.wav>",
            "apply_carrier": (f"rea-audio chain apply out/{Path(out).name} <your-recording.wav> --as carrier"
                              if ac.get("available") else None)}


# ------------------------------------------------------------------------------ prompt words (for remake/prompts)

def prompt_words(track: dict) -> str | None:
    """The words an AI-music prompt may use for the recording's sound (`recording sound~: ...`), taken from the
    rebuild chain's ENABLED steps (chain.build on track["medium"], the chain remake/chain.json holds), never from raw
    descriptors: a step the chain left out or turned off gives no words (no "surface crackle" when crackle is off as
    the performance's own transients, no "narrow band" when a gentle edge is the music's own fall). E.g.
    "acoustic-era 78 sound, mono, narrow band (213 Hz to 5.0 kHz), no deep bass or air, steady hiss under the sound".
    None when the chain rebuilds nothing a generator could hear. For the writers (remake/prompts.py)."""
    got = _prompt_parts(track)
    return ", ".join(got["bits"]) or None


def master_words(track: dict) -> str:
    """The level words for a prompt: `loud modern master (-6.0 LUFS)` only on a modern reading whose chain has a
    `limit` step (loud AND limited); `level of this transfer (-10.5 LUFS)` on an old carrier (that number is the
    upload's normalisation, not a master's); else `master (-14.2 LUFS)`."""
    return _prompt_parts(track)["master"]


def _prompt_parts(track: dict) -> dict:
    md = track.get("medium") or {}
    lufs = ((md.get("dynamics") or {}).get("lufs_i") if ok(md) else None)
    if lufs is None:
        lufs = (track.get("mix") or {}).get("lufs")
    lv = f" ({lufs} LUFS)" if lufs is not None else ""
    if not ok(md):
        return {"bits": [], "master": "master" + lv}
    try:
        from .remake import chain as _chain
        ch = _chain.build(md, name=None, kind=track.get("kind"))
    except Exception:  # no chain, no words: say less
        return {"bits": [], "master": "master" + lv}
    on = {s["op"]: s.get("params") or {} for s in ch["steps"] if s.get("enabled", True)}
    carrier = (ch.get("target") or {}).get("carrier~")
    rd = md.get("reading") or {}
    old = carrier in ("acoustic_78", "electrical_78", "transcription_disc", "am_broadcast", "film_tv", "tape", "vinyl")
    if old:
        master = "level of this transfer" + lv
    elif "limit" in on:
        master = ("loud modern master" if carrier in ("modern_digital", "early_digital") else "loud limited master") + lv
    else:
        master = "master" + lv
    bits = []
    s_ = short(md)
    if old and rd.get("confidence") == "fair" and s_ and not _unnamed(md):
        nm = s_.rstrip("~")
        bits.append(nm if nm.endswith("sound") else nm + " sound")
    if "mono" in on:
        bits.append("mono")
    bl = on.get("bandlimit")
    if bl:
        lo, hi = bl.get("low_20db_hz"), bl.get("high_20db_hz")
        if hi and hi < 9000:
            bits.append(f"narrow band ({_hz(lo) if lo else 'the bottom'} to {_hz(hi)})"
                        + (", no deep bass or air" if lo and lo >= 100 else ", no air"))
        elif lo and lo >= 100:
            bits.append(f"no deep bass (starts at {_hz(lo)})")
    if ("resample" in on or "bitcrush" in on) and not old:   # on an old carrier that is a later transfer's step
        bits.append("lo-fi early digital")
    fl = md.get("floor") or {}
    if "noise_bed" in on and fl.get("exposed") and isinstance(fl.get("snr_db"), (int, float)):
        if fl["snr_db"] < 40:
            bits.append("steady hiss under the sound")
        elif fl["snr_db"] < 55:
            bits.append("faint hiss")
    if "hum" in on:
        bits.append("mains hum")
    if "sprocket" in on:
        bits.append("low film-projector buzz")
    if "wow_flutter" in on:
        bits.append("slight pitch wobble")
    if "crackle" in on:
        bits.append("surface crackle" if (on["crackle"].get("rate_per_s") or 0) >= 1.0 else "light surface crackle")
    return {"bits": bits, "master": master}


# --------------------------------------------------------------------------------- the clean source for the A/B

CLEAN_VOICE_TEXT = ("This is a clean recording of a speaking voice. It has no room, no noise, and the whole frequency "
                    "band. Listen to what the old equipment does to it.")


def ab_source(kind: str | None) -> dict:
    """What the medium A/B (listen/medium-clean.mp3 -> medium-rebuilt.mp3) should play through the chain, per kind.
    A speech is heard as a voice, never as a piano phrase: a voice is what the carrier did its work on.

        {"source": "voice" | "music", "label": ..., "plain": ..., "text": (voice only)}

    "voice": render it with write_clean_voice(wav). "music": listen.py's own piano + guitar + hi-hat phrase."""
    if kind == "speech":
        return {"source": "voice", "label": "a clean voice",
                "plain": "A neutral computer voice reading one sentence: no room, no noise, the full band. It is not "
                         "the speaker's voice and reads none of the speaker's words.",
                "text": CLEAN_VOICE_TEXT}
    return {"source": "music", "label": "a clean phrase",
            "plain": "Piano, guitar and a hi-hat from a software instrument: no room, no noise, the full band."}


_SAPI = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
         "$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(44100, "
         "[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono); "
         "$s.SetOutputToWaveFile($env:REA_TTS_OUT, $f); $s.Speak($env:REA_TTS_TEXT); $s.Dispose()")


def write_clean_voice(wav: Path | str, text: str = CLEAN_VOICE_TEXT, tail_s: float = 2.0) -> Path:
    """Write the clean voice for a speech A/B: the system's own text-to-speech voice (Windows SAPI, or `say` on a Mac)
    reading `text`, mono 44.1 kHz 16-bit, peak -3 dBFS, then `tail_s` of digital silence so the chain's hiss is heard
    alone. A generic voice reading a neutral sentence: never a clone, never the target's words. Atomic. Raises
    RuntimeError (with the reason) when the machine has no system voice."""
    import os
    import shutil
    import subprocess
    import sys
    import numpy as np
    import soundfile as sf
    wav = Path(wav)
    wav.parent.mkdir(parents=True, exist_ok=True)
    raw = wav.with_name(wav.stem + ".tts.tmp" + (".aiff" if sys.platform == "darwin" else ".wav"))
    try:
        if sys.platform.startswith("win"):
            env = dict(os.environ, REA_TTS_OUT=str(raw), REA_TTS_TEXT=text)
            subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _SAPI], env=env,
                           capture_output=True, check=True, timeout=60)
        elif sys.platform == "darwin" and shutil.which("say"):
            subprocess.run(["say", "-o", str(raw), "--data-format=LEI16@44100", text], capture_output=True, check=True,
                           timeout=60)
        else:
            raise RuntimeError("no system text-to-speech voice on this machine (Windows SAPI or macOS say)")
        if not raw.is_file() or raw.stat().st_size < 4096:
            raise RuntimeError("the system voice wrote no audio")
        y, sr = sf.read(str(raw), dtype="float32", always_2d=True)
        m = y.mean(axis=1)
        if sr != 44100:
            from scipy.signal import resample_poly
            m = resample_poly(m, 44100, sr).astype(np.float32)
            sr = 44100
        m = np.concatenate([m, np.zeros(int(tail_s * sr), np.float32)])
        m = m * (10 ** (-3 / 20) / (float(np.abs(m).max()) or 1.0))
        tmp = wav.with_name(wav.stem + ".part.wav")
        sf.write(str(tmp), m, sr, subtype="PCM_16")
        os.replace(tmp, wav)
        return wav
    except subprocess.CalledProcessError as e:
        raise RuntimeError("the system voice failed: " + " ".join(str(e.stderr or e).split())[:200]) from e
    finally:
        raw.unlink(missing_ok=True)
