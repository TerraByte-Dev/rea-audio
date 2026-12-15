"""AI-music prompt plan: the remake as words, per section. TEXT ONLY.

rea-audio never calls a generator. This writes out/remake/prompts.md: one global style line plus
one line per section in the shape music generators take (style tags + a structure tag per section),
built from MEASURED facts (BPM, meter, form, energy, which stems play) and INFERRED ones marked
as such (key~, chords~, instruments~). Paid generation needs the listener's explicit yes and a stated cost.
"""

from __future__ import annotations

from pathlib import Path

from ..util import write_text

TAG = {"intro": "Intro", "verse": "Verse", "pre-chorus": "Pre-Chorus", "chorus": "Chorus", "bridge": "Bridge",
       "interlude": "Instrumental", "outro": "Outro", "solo": "Solo", "inst": "Instrumental", "instrumental": "Instrumental",
       "audience": "Applause", "talk": "Spoken", "audience and talk": "Applause and talk", "before the tune": "Lead-in",
       "after the tune": "Ending", "first half": "First half", "second half": "Second half"}
STEM_WORDS = {"vocals": "vocals", "drums": "drums", "bass": "bass", "guitar": "guitar", "piano": "piano/keys",
              "other": "synths/other"}
# Off electronic music the separator's buckets are ranges, not instruments (a fiddle lands in guitar and other):
# only drums and bass are named, and only when they are a main part of the mix (within this many dB of it)
ACOUSTIC_NAMED = {"drums": "drums/percussion", "bass": "bass"}
MAIN_PART_DB = -15.0
EMPTY_DB = -40.0          # a stem this far under the mix is not in the recording (= pipeline.EMPTY_STEM_DB)
NO_STEMS = ("audience", "talk", "audience and talk", "silence")   # no parts, energy or bars for the room or silence


def _energy_word(e: float) -> str:
    return "sparse" if e < 0.3 else "medium" if e < 0.7 else "full, high-energy"


def _share(track: dict, stem: str) -> float:
    v = (((track.get("stems") or {}).get("presence") or {}).get(stem) or {}).get("share_db")
    return float(v) if isinstance(v, (int, float)) else -99.0


def _electronic(track: dict) -> bool:
    from .. import audiomd
    return audiomd.electronic(track)


SUNG_NEAR_DB = -10.0      # a bar where the vocal stem is within this of the mix: a voice carries it
SUNG_MIN_BARS = 3         # ... for this many bars of a section: someone sings there (a few seconds at least)
SUNG_RUN_MIN_S = 5.0      # form's sung_runs in a section add up to this: a couplet, not 4 s of a fiddle in the vocal bucket
SUNG_SONG_MIN_S = 10.0    # "sung verses" for the whole song: at least two sung sections, or this much sung time


def _sung(track: dict, s: dict) -> bool:
    """Someone sings in this section: the vocal stem comes within 10 dB of the mix for SUNG_MIN_BARS of its bars, or the
    strain reader marked a sung passage of 2 s or more inside it. A low share of bars does not mean nobody sings (an
    old-time song has a couplet every few rounds); a vocal stem 20-30 dB under the mix is leakage (a fiddle in the
    vocal bucket), not a voice. Never in a room / talk section, never when the stem is not in the recording."""
    if _share(track, "vocals") <= EMPTY_DB or (s.get("label") or "") in NO_STEMS or s.get("room~"):
        return False
    runs = (((s.get("stems") or {}).get("vocals") or {}).get("sung_runs")) or []
    if sum(b - a for a, b in runs) >= SUNG_RUN_MIN_S:   # form.arrangement: the voice carried the mix this long in all
        return True
    v = ((track.get("stems") or {}).get("per_bar_db") or {}).get("vocals") or []
    m = track.get("mix_per_bar_db") or []
    rows = range(int(s.get("bar0") or 1) - 1, int(s.get("bar1") or 0))
    near = sum(1 for i in rows if i < len(v) and i < len(m) and v[i] - m[i] > SUNG_NEAR_DB)
    if near >= SUNG_MIN_BARS:
        return True
    segs = (track.get("strains") or {}).get("segments") or []
    return any(g.get("sung") and min(g["end"], s["end"]) - max(g["start"], s["start"]) >= 2.0 for g in segs
               if isinstance(g.get("start"), (int, float)) and isinstance(g.get("end"), (int, float)))


def vocal_words(track: dict) -> str:
    """`with lead vocals` only when the vocal stem is in the recording (the same 40 dB test AUDIO.md uses) and on in
    a fifth of the bars; sung passages between long instrumental stretches (an old-time song: a couplet every few
    rounds) say so; else `instrumental`."""
    st = ((track.get("stems") or {}).get("presence") or {}).get("vocals") or {}
    if _share(track, "vocals") <= EMPTY_DB:
        return "instrumental"
    if (st.get("bars_on") or 0) > 0.2:
        return "with lead vocals"
    secs = [s for s in track.get("sections") or [] if _sung(track, s)]
    sung_s = sum(b - a for s in secs for a, b in (((s.get("stems") or {}).get("vocals") or {}).get("sung_runs") or []))
    if len(secs) >= 2 or sung_s >= SUNG_SONG_MIN_S or (secs and not any(
            ((s.get("stems") or {}).get("vocals") or {}).get("sung_runs") for s in secs)):
        return "with sung verses between instrumental passages~"
    return "instrumental"


def part_words(track: dict, stems: list[str]) -> list[str]:
    """Generator words for separated parts. Electronic music (track["character"]): every bucket, `other` as synths.
    Anything else: only drums and bass, and only as main parts; the rest are not named (a bucket is not an
    instrument, and a wrong instrument is worse than none)."""
    if _electronic(track):
        return [STEM_WORDS[x] for x in stems if x in STEM_WORDS and x != "vocals" and _share(track, x) > EMPTY_DB]
    return [ACOUSTIC_NAMED[x] for x in stems if x in ACOUSTIC_NAMED and _share(track, x) > MAIN_PART_DB]


def old_carrier(track: dict) -> bool:
    """The medium reading names an old carrier (a disc, film, tape...): not modern digital, not 'no carrier-specific
    evidence: modern or unknown', and something was measured."""
    from .. import medium_words
    md = track.get("medium") or {}
    top = medium_words.top(md) or {}
    rd = md.get("reading") or {}
    summary = str(rd.get("summary~") or "")
    return bool(top) and top.get("key") != "modern_digital" and not rd.get("no_carrier~") \
        and not summary.startswith(("no carrier-specific", "modern or unknown"))


def master_words(track: dict) -> str:
    """The medium layer's level words (medium_words.master_words: `loud modern master` only on a modern reading whose
    chain limits) when it has them; else `loud modern master (-6.0 LUFS)` only when the medium reading is not an old
    carrier and the level is loud, and on a historical carrier `level of this transfer (-10.5 LUFS)`."""
    from .. import medium_words
    mw = getattr(medium_words, "master_words", None)
    if callable(mw):
        try:
            got = mw(track)
            if isinstance(got, str) and got:
                return got
        except Exception:
            pass
    loud = (track.get("mix") or {}).get("lufs")
    if old_carrier(track):
        return f"level of this transfer ({loud} LUFS)"
    return f"{'loud modern master' if (loud or -99) > -12 else 'master'} ({loud} LUFS)"


def plan(track: dict) -> str:
    from .. import audiomd
    rh, k = track["rhythm"], track["harmony"]["key"]
    st = track["stems"]["presence"]
    order = [x for x in ("drums", "bass", "guitar", "piano", "other") if x in st]
    playing = [w for w in part_words(track, [x for x in order if (st[x].get("bars_on") or 0) >= 0.2])]
    feel = feel_words(track)
    bpm = rh.get("feel_tempo", {}).get("bpm") or rh.get("bpm")
    free = rh.get("pulse") == "free" or not bpm
    tt = rh.get("tempo_trend") or {}
    # free time has no BPM or meter to give a generator: the words say so, and sections are timed in seconds
    pace = ("free time (rubato: no steady beat, no fixed tempo)" if free else
            f"{round(bpm)} BPM ({tt['words']}), {rh['meter']}" if tt.get("trend") and tt.get("words") else
            f"{round(bpm)} BPM, {rh['meter']}") + (f", {feel}" if feel and not free else "")
    drone = k.get("drone")
    centre = f"over a {drone}" if drone else f"key~ {k['name']}"
    form_words = ((track.get("strains") or {}).get("words") if (track.get("strains") or {}).get("applies") else None)
    med = _medium_words(track)
    named = _electronic(track)
    lines = [
        "# AI-music prompt plan",
        "",
        "Text only. rea-audio never sends anything to a generator; paste these yourself, or ask the agent "
        "to, after it states the cost. Do not upload the original audio. Measured values are bare; values "
        "marked ~ are inferred and may be wrong.",
        "",
        "## Style line (paste as the style / description)",
        "",
        f"{pace}, {centre}, {vocal_words(track)}, "
        + (f"instruments~: {', '.join(playing) or 'unclear'}, " if named else
           (f"{', '.join(playing)}~, " if playing else ""))
        + master_words(track) + (f", recording sound~: {med}" if med else ""),
        "",
    ]
    if not named:
        lines += ["Instruments are not named here: the separator's buckets (guitar, piano, other) are pitch ranges, not "
                  "instruments, and this is not electronic music. Name the instruments you hear yourself.", ""]
    lines += ["## Structure (one line per section; paste the tags into the lyrics box)", ""] \
        + ([f"A tune in parts, played in rounds: {form_words}. Use [Part A] / [Part B] tags, not verse / chorus.", ""]
           if form_words else [])
    for n, s in enumerate(track["sections"], 1):
        lab = s.get("label") or ""
        sung = _sung(track, s)
        tag = TAG.get(lab) or (lab.title() if lab.startswith("part ") else f"Section {s.get('pattern', '?')}")
        if tag == "Instrumental" and sung:
            tag = "Interlude" if lab == "interlude" else "Instrumental + sung verses~"
        bars = isinstance(s.get("bar0"), int) and isinstance(s.get("bar1"), int) and s["bar1"] >= s["bar0"]
        where = f"{s['start']:.0f}-{s['end']:.0f} s" if free or lab in NO_STEMS or not bars else f"bars {s['bar0']}-{s['bar1']}"
        if lab in NO_STEMS or s.get("room~"):
            lines.append(f"- [{tag}] {where} | {'the room after the music stops' if lab != 'silence' else 'silence'}")
            continue
        on = [x for x, v in (s.get("stems") or {}).items() if v.get("on") and x in STEM_WORDS and x != "vocals"]
        on = part_words(track, on) + (["vocals"] if sung else [])
        chords = " ".join(dict.fromkeys(s.get("chords") or []))[:80]
        t = audiomd.transition(track, n)
        lines.append(f"- [{tag}] {where} | {_energy_word(s.get('energy', 0.5))}"
                     + (f" | {', '.join(on)}" if on else "" if not named else " | texture only")
                     + (f" | chords~ {chords}" if chords else " | over the drone" if drone and s.get("drone") else
                        " | no clear chords")
                     + (f" | enters as a {t['type']}" if t["type"] not in ("start", "continue", None) else ""))
    lines += ["", "## Per-target notes", "",
              "- Suno / Udio: style line in the style box; the [Tag] lines in the lyrics box (write your own lyrics "
              "under each tag; never paste the original lyrics).",
              "- ACE-Step (local, free): the style line as comma tags, the [tag] lines as structure.",
              "- MiniMax Music / Lyria (paid APIs): needs the owner's approval with the measured cost first.", ""]
    return "\n".join(lines)


def feel_words(track: dict) -> str | None:
    """The groove as a generator reads it, from the MEASURED feel only: `swing feel` only when the off-beat was
    measured late (rhythm.feel starts 'light swing' or 'long-short'); nothing when the feel was not measured."""
    f = ((track.get("rhythm") or {}).get("feel") or {}).get("feel")
    if not f:
        return None
    if f.startswith("long-short"):
        return "swung (long-short) feel"
    if f.startswith("light swing"):
        return "light swing feel"
    return "straight feel"


def _medium_words(track: dict) -> str | None:
    """The carrier in generator words (`mono, narrow band 213 Hz to 5.0 kHz, steady hiss`). The medium layer's own
    words (medium_words.prompt_words) when it has them; else only what the medium READING and the rebuild chain
    both stand behind: nothing for a modern or unknown reading (a music's own tilt is not a band), the band only
    when the chain cuts it, crackle only when the chain adds it. None for a clean modern recording."""
    from .. import medium_words
    md = track.get("medium") or {}
    pw = getattr(medium_words, "prompt_words", None)
    if callable(pw):
        try:
            got = pw(track)
        except TypeError:
            got = pw(md)
        except Exception:
            got = None
        if got is None or isinstance(got, str):
            return got or None
        if isinstance(got, (list, tuple)):
            return ", ".join(str(x) for x in got) or None
    if "bandwidth" not in md:
        return None
    if not old_carrier(track):
        return None
    ch = track.get("chain") or {}
    steps = set(ch.get("steps") or []) if isinstance(ch.get("steps"), list) else None
    bw, fl, st = md["bandwidth"], md.get("floor") or {}, md.get("stereo") or {}
    bits = []
    if (st.get("reading") or "").startswith(("mono", "near-mono")):
        bits.append("mono")
    hi, lo = bw.get("high_20db_hz"), bw.get("low_20db_hz")
    narrow = bool(hi and hi < 9000) and (steps is None or "bandlimit" in steps)
    if narrow:
        bits.append(f"narrow band ({lo or 20:.0f} Hz to {hi / 1000:.1f} kHz), no deep bass or air")
    if fl.get("exposed") and (fl.get("snr_db") or 99) < 40 and (steps is None or "noise_bed" in steps):
        bits.append("steady hiss under the sound")
    if steps is not None and "crackle" in steps and track.get("kind") != "sfx":
        bits.append("light surface crackle")
    return ", ".join(bits) if narrow or len(bits) >= 2 else None


def plan_sfx(track: dict) -> str:
    """Sound effects: one prompt per family of similar events (same spectral shape), plus the
    measured synthesis recipe that recreates it from noise + tones."""
    ev = track.get("events") or {}
    fams: dict[str, list[dict]] = {}
    for e in ev.get("events", []):
        fams.setdefault(e.get("family", "?"), []).append(e)
    lines = ["# Sound-effect remake plan", "",
             "Text only. Two routes per sound: a prompt for a sound-effect generator (paste it yourself; paid "
             "generators need a stated cost and your yes), or the measured synthesis recipe (free: any synth or a "
             "noise generator + envelope + filter). The match score says how close the recipe's own render got "
             "(spectral-shape cosine, 1.0 = identical).", ""]
    for fam, es in sorted(fams.items(), key=lambda kv: -len(kv[1])):
        e = max(es, key=lambda x: x.get("recipe_match", 0))
        words = ", ".join(e.get("character") or [])
        at = ", ".join(f"{x['start']:.2f}s" for x in es[:12]) + (" ..." if len(es) > 12 else "")
        lines += [f"## Family {fam}: {len(es)} event(s), e.g. {e['id']} at {e['start']:.2f} s", "",
                  f"- Prompt: \"{words or 'short sound'}, about {e['length_ms']:.0f} ms, centred near "
                  f"{e['centroid_hz']/1000:.1f} kHz" + (f", pitched at {e['f0_hz']:.0f} Hz" if e.get('f0_hz') else "")
                  + (", with a room tail" if (e.get('rt60_proxy_s') or 0) > 0.5 else ", dry") + "\"",
                  f"- Recipe~: {e['recipe']} (match {e.get('recipe_match', 0):.2f})",
                  f"- Repeats at: {at}", ""]
    return "\n".join(lines)


def write(track: dict, out: Path) -> str | None:
    if track.get("kind") == "speech":
        return None   # a speech is performed from remake/delivery.md; a generator prompt would be a voice imitation
    p = out / "remake" / "prompts.md"
    write_text(p, plan_sfx(track) if track.get("kind") == "sfx" else plan(track))
    return str(p.relative_to(out)).replace("\\", "/")
