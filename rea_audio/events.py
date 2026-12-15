"""Sound effects and foley: the spine is EVENTS, not sections.

Each event is an onset with its own anatomy (MEASURED): attack, decay, length, a transient / body /
tail split, spectral shape (centroid, flatness, band shares), pitch when tonal, and a decay-slope
reverb proxy. From those comes a synthesis RECIPE (inferred: "noise burst band-passed around 2.4 kHz,
5 ms attack, 180 ms decay") which is rendered and compared with the original event. The comparison
score (log-mel cosine) is the recipe's own confidence: no ground truth needed.

Character words are descriptions of numbers, never a claim about what made the sound ("a footstep
on gravel" is not something these measurements can know; that is a reader's call).

Two song-level readers live here too, because they are about single events rather than sections:
  audience()   applause, crowd voices and talk where the music has stopped (fiddle-jarrell: the "clap~"
               in the kit and the "silence" section at 3:59 are applause and talk). Reuses speech.py's
               crowd detector words (read-only import).
  character()  is this electronic production? From measurable evidence only (quantised grid,
               sample-identical hits, sidechain pump), so the dance-music words stay off a fiddle tune.
"""

from __future__ import annotations

import numpy as np

from .util import r

FLOOR_DB = -50.0


def _db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-9))


def _env(y: np.ndarray, sr: int, hop: int) -> np.ndarray:
    n = len(y) // hop
    return np.sqrt(np.mean(y[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)


def detect(y: np.ndarray, sr: int, min_gap: float = 0.08) -> list[tuple[float, float]]:
    """(start, end) of each event: librosa onsets, end where the level falls 40 dB under the event's
    peak or the next event starts."""
    import librosa
    hop = 256
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    on = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=hop, units="time", backtrack=True,
                                    wait=int(min_gap * sr / hop), normalize=True, delta=0.08)
    lvl = _db(_env(y, sr, hop))
    peak_all = float(lvl.max()) if len(lvl) else -120
    out = []
    starts = list(on) + [len(y) / sr]
    for a, nxt in zip(starts[:-1], starts[1:]):
        ia, ib = int(a * sr / hop), int(nxt * sr / hop)
        if ib <= ia + 1:
            continue
        seg = lvl[ia:ib]
        pk = int(np.argmax(seg))
        if seg[pk] < max(FLOOR_DB, peak_all - 45):
            continue
        below = np.where(seg[pk:] < seg[pk] - 40)[0]
        end = ia + pk + (below[0] if len(below) else len(seg) - pk)
        out.append((float(a), float(end * hop / sr)))
    return out


def anatomy(e: np.ndarray, sr: int) -> dict:
    import librosa
    hop = 64
    env = _env(e, sr, hop)
    if len(env) < 4:
        return {}
    ldb = _db(env)
    pk = int(np.argmax(env))
    pk_db = float(ldb[pk])
    above10 = np.where(env[: pk + 1] >= 0.1 * env[pk])[0]
    attack = (pk - (above10[0] if len(above10) else 0)) * hop / sr
    d20 = np.where(ldb[pk:] < pk_db - 20)[0]
    decay = (d20[0] * hop / sr) if len(d20) else (len(env) - pk) * hop / sr
    # decay slope over the tail (dB per second) -> RT60-style proxy: 60 / slope
    tail = ldb[pk:]
    t = np.arange(len(tail)) * hop / sr
    mask = (tail < pk_db - 5) & (tail > pk_db - 45)
    rt60 = None
    if mask.sum() > 6:
        slope = -np.polyfit(t[mask], tail[mask], 1)[0]
        rt60 = 60.0 / slope if slope > 1 else None
    S = np.abs(librosa.stft(e, n_fft=2048, hop_length=256)) + 1e-12
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    spec = S.mean(axis=1)
    cen = float((freqs * spec).sum() / spec.sum())
    flat = float(np.exp(np.mean(np.log(spec))) / np.mean(spec))
    bands = {"low": (20, 250), "mid": (250, 2000), "high": (2000, 8000), "air": (8000, sr / 2)}
    tot = float((spec ** 2).sum())
    share = {k: r(float((spec[(freqs >= lo) & (freqs < hi)] ** 2).sum() / tot), 2) for k, (lo, hi) in bands.items()}
    # transient vs body: is the click brighter than what follows (a layered design)?
    n30 = int(0.03 * sr)
    tr, body = e[:n30], e[n30:n30 + int(0.2 * sr)]
    def centroid(x):
        if len(x) < 512:
            return None
        s = np.abs(np.fft.rfft(x * np.hanning(len(x)))) + 1e-12
        f = np.fft.rfftfreq(len(x), 1 / sr)
        return float((f * s).sum() / s.sum())
    ct, cb = centroid(tr), centroid(body)
    f0 = None
    if flat < 0.1:
        try:
            yin = librosa.yin(e, fmin=45, fmax=2000, sr=sr, frame_length=2048)
            f0 = float(np.median(yin[np.isfinite(yin)]))
        except Exception:
            f0 = None
    length = len(e) / sr
    words = []
    if length < 0.06:
        words.append("click")
    if share["low"] > 0.6:
        words.append("low thump")
    if cen > 4000:
        words.append("bright")
    words.append("noisy / broadband" if flat > 0.3 else "tonal" if flat < 0.05 else "mixed tone + noise")
    if ct and cb and ct > 2 * cb:
        words.append("bright transient over a darker body (layered)")
    if rt60 and rt60 > 0.8:
        words.append("long room/reverb tail")
    return {"length_ms": r(length * 1000, 0), "peak_db": r(pk_db, 1), "attack_ms": r(attack * 1000, 1),
            "decay_ms": r(decay * 1000, 0), "rt60_proxy_s": r(rt60, 2) if rt60 else None,
            "centroid_hz": r(cen, 0), "flatness": r(flat, 3), "bands": share,
            "transient_centroid_hz": r(ct, 0) if ct else None, "body_centroid_hz": r(cb, 0) if cb else None,
            "f0_hz": r(f0, 1) if f0 else None, "character": words}


def recipe(a: dict) -> dict:
    """A synthesis recipe from the measured anatomy (inferred; the score below says how close it gets)."""
    noise = a["flatness"] > 0.05
    tone = a.get("f0_hz") and a["flatness"] < 0.3
    bw = max(200.0, a["centroid_hz"] * 0.8)
    parts = []
    if tone:
        parts.append(f"sine/harmonic tone at {a['f0_hz']:.0f} Hz")
    if noise:
        parts.append(f"noise band-passed around {a['centroid_hz']/1000:.1f} kHz (width ~{bw/1000:.1f} kHz)")
    if not parts:
        parts.append(f"noise band-passed around {a['centroid_hz']/1000:.1f} kHz")
    env = f"{a['attack_ms']:.0f} ms attack, {a['decay_ms']:.0f} ms decay to -20 dB"
    if a.get("rt60_proxy_s") and a["rt60_proxy_s"] > 0.5:
        env += f", reverb ~{a['rt60_proxy_s']:.1f} s"
    return {"text": " + ".join(parts) + "; " + env, "tone_hz": a.get("f0_hz") if tone else None,
            "noise_center_hz": a["centroid_hz"] if (noise or not tone) else None, "noise_width_hz": bw,
            "attack_s": max(0.001, a["attack_ms"] / 1000), "decay_s": max(0.01, a["decay_ms"] / 1000),
            "length_s": a["length_ms"] / 1000}


def render(rc: dict, sr: int, seed: int = 0) -> np.ndarray:
    from scipy.signal import butter, sosfilt
    n = max(16, int(rc["length_s"] * sr))
    t = np.arange(n) / sr
    y = np.zeros(n)
    rng = np.random.default_rng(seed)
    if rc.get("noise_center_hz"):
        lo = max(30.0, rc["noise_center_hz"] - rc["noise_width_hz"] / 2)
        hi = min(sr / 2 * 0.95, rc["noise_center_hz"] + rc["noise_width_hz"] / 2)
        if hi > lo + 10:
            y += sosfilt(butter(2, [lo, hi], btype="band", fs=sr, output="sos"), rng.standard_normal(n))
    if rc.get("tone_hz"):
        y += sum(np.sin(2 * np.pi * rc["tone_hz"] * h * t) / h for h in range(1, 5))
    att = np.clip(t / rc["attack_s"], 0, 1)
    dec = np.exp(-np.maximum(t - rc["attack_s"], 0) / (rc["decay_s"] / 2.3))  # -20 dB at decay_s
    y = y * att * dec
    return (y / (np.abs(y).max() or 1) * 0.9).astype(np.float32)


def similarity(a: np.ndarray, b: np.ndarray, sr: int) -> float:
    """Log-mel spectral-shape cosine between two sounds (time-averaged), 0..1."""
    import librosa
    def prof(x):
        M = librosa.feature.melspectrogram(y=x, sr=sr, n_fft=1024, hop_length=256, n_mels=48)
        v = np.log1p(M.mean(axis=1) * 1e4)
        return v / (np.linalg.norm(v) or 1)
    return float(np.clip(prof(a) @ prof(b), 0, 1))


def analyse(y: np.ndarray, sr: int, max_events: int = 60) -> dict:
    spans = detect(y, sr)
    events = []
    for i, (a, b) in enumerate(spans[:max_events]):
        e = y[int(a * sr): int(b * sr)]
        if len(e) < int(0.01 * sr):
            continue
        an = anatomy(e, sr)
        if not an:
            continue
        rc = recipe(an)
        sim = similarity(e, render(rc, sr, seed=i), sr)
        events.append({"id": f"ev_{len(events) + 1:03d}", "start": r(a), "end": r(b), **an,
                       "recipe": rc["text"], "recipe_params": {k: v for k, v in rc.items() if k != "text"},
                       "recipe_match": r(sim, 3)})
    # events that sound alike (same spectral shape): a repeated sound (footsteps, a loop)
    groups: list[list[int]] = []
    for i, ev in enumerate(events):
        v = np.array([ev["bands"][k] for k in ("low", "mid", "high", "air")] + [ev["flatness"]])
        for g in groups:
            w = np.array([events[g[0]]["bands"][k] for k in ("low", "mid", "high", "air")] + [events[g[0]]["flatness"]])
            if np.linalg.norm(v - w) < 0.12 and abs(ev["length_ms"] - events[g[0]]["length_ms"]) < 0.5 * events[g[0]]["length_ms"] + 30:
                g.append(i)
                break
        else:
            groups.append([i])
    for gi, g in enumerate(groups):
        for i in g:
            events[i]["family"] = chr(ord("A") + gi) if gi < 26 else f"Z{gi}"
    return {"events": events, "n": len(events), "detected": len(spans), "capped": len(spans) > max_events,
            "families": {events[g[0]]["family"]: len(g) for g in groups}}


# ------------------------------------------------------------------------------- audience on songs

AUD_SR = 16000          # speech.py's analysis rate (its helpers assume it)
AUD_GAP_DB = 25.0       # the pitched stems this far under their own loud level (p90) = the music has stopped
AUD_BURSTS = 3.0        # a few people clapping: unpitched bursts at this rate or more (a crowd also passes on flatness)
AUD_LOUD_DB = 35.0      # ... while the mix is still within this of its loud level (p95): something is sounding
AUD_MIN_S = 1.0
AUD_JOIN_S = 0.5
AUD_SUNG_HELD = 0.20    # a voice this much held notes sings (pipeline.SUNG_MIN: speech measures under it)
AUD_STOP_DB = 12.0      # the music has stopped (for the room's start) where the pitched stems last hold within this of
#                         their loud level: fiddle-jarrell's last chord falls from -7 to -14 dB under it at 4:00.5-4:00.8,
#                         and only reaches the AUD_GAP_DB floor 2 s later, through the first talk
LEAD_FULL_DB = 6.0      # the music proper starts where the pitched stems first hold within this of their loud level ...
LEAD_FULL_S = 4.0       # ... for this long
LEAD_QUIET_DB = 12.0    # before that, a voice over pitched stems this far under their loud level ...
LEAD_VOICE_DB = 8.0     # ... that comes within this of the mix and does not sing is talk (fiddle-jarrell 0:04-0:12)



def audience(mix: np.ndarray, stems: dict[str, np.ndarray], beats, sr: int = AUD_SR) -> dict:
    """Applause, crowd voices and talk on a SONG, where the music has stopped: frames where the mix still
    sounds but the pitched stems (bass, guitar, piano, other) are AUD_GAP_DB under their loud level, no
    tracked beat is near (a drum break keeps its beats, so it is never audience), and it lies BEFORE the
    music starts or AFTER it ends (first / last tracked beat; in free time the first / last tenth): a voice
    alone in the middle of a song is a sung line, never talk.
    Each stretch of AUD_MIN_S or more is split by which stem leads: the vocal stem leading = "talk~"; the
    drums stem (where the separator puts claps and crowd noise) leading = speech.crowd_kind on it
    ("applause~", "crowd voices~", or "noise~"). Inputs are mono at `sr` (16 kHz: speech.py's helpers).
    Applause UNDER the music is not detected. One exception to "the music has stopped": in the LEAD-IN, before the
    pitched stems first hold within LEAD_FULL_DB of their loud level for LEAD_FULL_S, a voice that comes within
    LEAD_VOICE_DB of the mix over pitched stems LEAD_QUIET_DB or more under that level, and does not sing, is talk~
    (fiddle-jarrell 0:04-0:12: talk over a tune-up, the band 13-18 dB under its playing level); those events carry
    `lead_in` True. Only in a recording that also has the room AFTER the music (an audience or talk event once the music
    has stopped): talk before a tune is a live-set thing, and a studio song's soft sung intro over quiet playing reads
    the same way (anime-unravel 0:00-0:07, TK's half-whispered opening line, measured 7% held, was named talk). Each event also carries `room` (None for lead-in talk): the whole stretch on its side of the
    music, {side: "after" / "before", start, end, level_db}, from where the pitched stems last hold within AUD_STOP_DB of
    their loud level (the band's last chord rings past the last beat: fiddle-jarrell's music stops at ~4:00.8, its first
    talk at 4:02.5) to the end of the file (or from the start to where they first do; never past the first / last
    tracked beat), with the mix level measured over that whole stretch
    (power mean, dBFS): form.audience_labels starts the section there and takes its energy from it.
    Returns {events: [{id, start, end, kind, why, level_db, flatness, pitched, room}], n, total_s, rooms, note}."""
    from . import speech as sp
    fps = sp.FPS
    db_mix = sp.frame_db(mix)
    n = len(db_mix)
    tonal = [stems[k] for k in ("bass", "guitar", "piano", "other") if k in stems]
    empty = {"events": [], "n": 0, "total_s": 0.0,
             "note": "applause / crowd / talk where the music has stopped; applause under the music is not detected"}
    if not tonal or n < fps:
        return empty
    L = min(len(mix), *(len(x) for x in tonal))
    db_ton = sp.frame_db(np.sum([x[:L] for x in tonal], axis=0))[:n]
    n = min(n, len(db_ton))
    db_mix, db_ton = db_mix[:n], db_ton[:n]
    live = db_ton[db_ton > -100]
    if len(live) < fps:
        return empty
    music_on = sp.close_gaps(db_ton > float(np.percentile(live, 90)) - AUD_GAP_DB, int(AUD_JOIN_S * fps))
    loud = db_mix > float(np.percentile(db_mix, 95)) - AUD_LOUD_DB
    b = np.asarray(beats, dtype=float)
    pulse = np.zeros(n, bool)
    if len(b) > 2:
        reach = 1.5 * float(np.median(np.diff(b)))
        t = np.arange(n) / fps
        j = np.clip(np.searchsorted(b, t), 1, len(b) - 1)
        pulse = np.minimum(np.abs(t - b[j - 1]), np.abs(b[j] - t)) <= reach
    t = np.arange(n) / fps
    lo, hi = (b[0], b[-1]) if len(b) > 2 else (0.1 * n / fps, 0.9 * n / fps)
    edge = (t < lo) | (t > hi)
    cand = sp.drop_short(sp.close_gaps(loud & ~music_on & ~pulse & edge, int(AUD_JOIN_S * fps)), int(AUD_MIN_S * fps))
    voc = stems.get("vocals")
    db_voc = sp.frame_db(voc)[:n] if voc is not None else np.full(n, -120.0)
    # talk over quiet playing BEFORE the music proper starts (a tune-up, a spoken introduction): the band is
    # sounding, so the frames above are not empty, but quietly, and the voice carries the sound. Only in the
    # lead-in: a voice alone in the middle of a song is a sung line
    full = sp.drop_short(sp.close_gaps(db_ton > float(np.percentile(live, 90)) - LEAD_FULL_DB, int(AUD_JOIN_S * fps)),
                         int(LEAD_FULL_S * fps))
    start_full = int(np.flatnonzero(full)[0]) if full.any() else 0
    lead = np.zeros(n, bool)
    if voc is not None and start_full > fps:
        z = start_full
        lead[:z] = (db_ton[:z] < float(np.percentile(live, 90)) - LEAD_QUIET_DB) & (db_voc[:z] > db_mix[:z] - LEAD_VOICE_DB) & loud[:z]
        lead = sp.drop_short(sp.close_gaps(lead, int(AUD_JOIN_S * fps)), int(AUD_MIN_S * fps))
    if not cand.any() and not lead.any():
        return empty
    drm = stems.get("drums")
    db_drm = sp.frame_db(drm)[:n] if drm is not None else np.full(n, -120.0)
    f0v, _ = sp.track_f0(voc) if voc is not None else (np.zeros(n), None)
    from .pipeline import pitch_evidence   # the router's sung-vs-spoken reading (93 ms frames: vibrato averages out)
    flat_d, _ = sp.spectra(drm) if drm is not None else (np.zeros(n), None)
    f0d, _ = sp.track_f0(drm) if drm is not None else (np.zeros(n), None)
    events = []

    def add(mask, a, kindfn, join_s):
        for u, v in sp.runs(sp.drop_short(sp.close_gaps(mask, int(join_s * fps)), int(0.7 * fps))):
            u, v = u + a, v + a
            kind, why, fl, pitched = kindfn(u, v)
            if kind:
                events.append({"id": "", "start": r(u / fps, 2), "end": r(v / fps, 2), "kind": kind, "why": why,
                               "level_db": r(sp.mean_db(db_mix[u:v]), 1), "flatness": r(fl, 3), "pitched": r(pitched, 2)})

    for a, z in sp.runs(cand):
        # a voice: the vocal stem carries the mix. Talk only when it is not singing (held notes: singing)
        def voice(u, v):
            hs = float(pitch_evidence(voc[u * sp.HOP:v * sp.HOP], sr)["held"])
            pitched = float(np.mean(f0v[u:v] > 0))
            if hs >= AUD_SUNG_HELD:
                return None, "", 0.0, pitched
            return "talk~", (f"a voice alone after the music stopped, not singing ({hs:.0%} of its pitched time is "
                             f"held notes; singing measures {AUD_SUNG_HELD:.0%} or more)"), 0.0, pitched
        floor = float(np.percentile(db_mix, 95)) - AUD_LOUD_DB   # a stem must also be audible, not just "as quiet as the mix"
        add((db_voc[a:z] > db_mix[a:z] - 6.0) & (db_voc[a:z] > floor), a, voice, AUD_JOIN_S)

        # the crowd: the drums stem (claps, stamping, cheering land there) carries the mix
        def crowd(u, v):
            from scipy.signal import find_peaks
            fl, pitched = float(np.median(flat_d[u:v])), float(np.mean(f0d[u:v] > 0))
            L = (v - u) / fps
            pk, _ = find_peaks(np.maximum(db_drm[u:v], -90.0), prominence=6.0, distance=int(0.06 * fps))
            bursts = len(pk) / max(L, 1e-6)
            k, why = sp.crowd_kind(L, fl, pitched)
            if k == "noise" and pitched < 0.25 and bursts >= AUD_BURSTS and L >= 1.0:
                k, why = "applause", f"unpitched bursts at {bursts:.1f}/s for {L:.1f} s (a few people clapping), flatness {fl:.2f}"
            kind = {"applause": "applause~", "crowd voices": "crowd voices~"}.get(k)
            return kind, why, fl, pitched
        add((db_drm[a:z] > db_mix[a:z] - 12.0) & (db_drm[a:z] > floor), a, crowd, 1.0)   # applause is bursty: gaps up to 1 s join
    if lead.any() and any(e["start"] >= hi for e in events):   # the lead-in talk found above, in a live recording
        got = len(events)

        def lead_voice(u, v):
            hs = float(pitch_evidence(voc[u * sp.HOP:v * sp.HOP], sr)["held"])
            pitched = float(np.mean(f0v[u:v] > 0))
            if hs >= AUD_SUNG_HELD:
                return None, "", 0.0, pitched
            return "talk~", (f"a voice over quiet playing before the music proper starts at {start_full / fps:.1f} s (the "
                             f"pitched stems {LEAD_QUIET_DB:.0f} dB or more under their loud level, the voice within "
                             f"{LEAD_VOICE_DB:.0f} dB of the mix; {hs:.0%} of its pitched time is held notes, singing "
                             f"measures {AUD_SUNG_HELD:.0%} or more)"), 0.0, pitched
        add(lead, 0, lead_voice, AUD_JOIN_S)
        for e in events[got:]:
            e["lead_in"] = True
    events.sort(key=lambda e: e["start"])
    rooms = {}
    after = [e for e in events if e["start"] >= hi]
    before = [e for e in events if e["end"] <= lo]
    playing = db_ton > float(np.percentile(live, 90)) - AUD_STOP_DB
    if after:
        f0 = int(after[0]["start"] * fps)
        on = np.flatnonzero(playing[:f0])
        a = max(float(hi), (on[-1] + 1) / fps if len(on) else float(hi))
        rooms["after"] = {"side": "after", "start": r(a, 2), "end": r(n / fps, 2),
                          "level_db": r(sp.mean_db(db_mix[int(a * fps):]), 1)}
    if before:
        f1 = int(before[-1]["end"] * fps)
        on = np.flatnonzero(playing[f1:])
        z = min(float(lo), (f1 + on[0]) / fps if len(on) else float(lo))
        rooms["before"] = {"side": "before", "start": 0.0, "end": r(z, 2), "level_db": r(sp.mean_db(db_mix[:int(z * fps)]), 1)}
    for i, e in enumerate(events, 1):
        e["id"] = f"aud_{i:02d}"
        e["room"] = rooms.get("after") if e in after else rooms.get("before") if e in before else None
    return {"events": events, "n": len(events), "total_s": r(sum(e["end"] - e["start"] for e in events), 1),
            "rooms": list(rooms.values()), "note": empty["note"]}


# ------------------------------------------------------------------------------- electronic character

TIGHT_MS = 2.8          # hits within this (MAD, ms) of a 16th grid fitted to them = quantised / sequenced
STEADY_PCT = 2.0        # ... on a tempo that holds within this (rhythm.tempo_curve range_pct)


def character(rhythm: dict, tight: dict | None, sound: dict | None) -> dict:
    """Is this electronic (dance) production? Decided ONLY from measurements that do not depend on what
    instruments are called, so the drop / breakdown / sidechain vocabulary never lands on a fiddle tune,
    a concert band or throat singing. Evidence (each with its number and pass / fail):
      quantised grid   rhythm.grid_tightness MAD under TIGHT_MS on a steady tempo (range under STEADY_PCT)
      sidechain pump   sound.json's sidechain.pumping (the mix ducks on every beat)
      identical hits   NOT measured: on separated drum stems a drum machine's repeated hits and a drummer's
                       correlate alike (high-passed 30 ms attacks: 0.46-0.79 vs 0.26-0.51 on this corpus)
      synthetic tone   NOT measured: pitch steadiness of held bass / lead notes did not separate synths from
                       instruments here (median jitter 3-7 cents for both)
    electronic~ is True when the grid is quantised or the mix pumps. Returns
      {"electronic~": bool, "confidence~": 0-1, "evidence": [{what, value, threshold, pass, how}], "words"}."""
    ev = []
    tr = (rhythm or {}).get("tempo_trend") or {}
    rng = tr.get("range_pct")
    mad = (tight or {}).get("mad_ms")
    q = mad is not None and mad < TIGHT_MS and rng is not None and rng < STEADY_PCT
    ev.append({"what": "quantised grid", "value": mad, "threshold": TIGHT_MS, "unit": "ms",
               "pass": bool(q) if mad is not None else None,
               "how": f"{(tight or {}).get('how', 'grid tightness')}; tempo range {rng}% (steady under {STEADY_PCT}%)"})
    sc = (sound or {}).get("sidechain") or {}
    pump = sc.get("pumping")
    ev.append({"what": "sidechain pump", "value": sc.get("depth_db"), "threshold": None, "unit": "dB",
               "pass": bool(pump) if pump is not None else None, "how": "sound.json sidechain (the mix ducking on the beat)"})
    ev.append({"what": "sample-identical hits", "value": None, "threshold": None, "unit": None, "pass": None,
               "how": "not measured: separated drum stems do not tell a sample from a drummer"})
    ev.append({"what": "synthetic waveforms", "value": None, "threshold": None, "unit": None, "pass": None,
               "how": "not measured: held-note pitch steadiness did not separate synths from instruments"})
    passed = [e["what"] for e in ev if e["pass"]]
    elec = bool(passed)
    conf = 0.0 if not elec else (0.8 if len(passed) >= 2 else 0.6)
    words = (f"electronic production~ ({', '.join(passed)})" if elec else
             "no evidence of electronic production (grid not quantised, no pump): dance-music words are not used")
    return {"electronic~": elec, "confidence~": conf, "evidence": ev, "words": words}
