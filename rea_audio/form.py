"""Form: sections on the bar grid, which ones repeat (pattern ids A/B/C), the energy curve, what
each stem does per section (arrangement), and how sections hand over (transitions).

Readers: SheetSage2's structure.lab gives labelled boundaries (intro/verse/chorus...). Without it,
boundaries come from a chroma + loudness novelty curve. Boundaries are MEASURED once snapped to a
downbeat; the section's NAME (form~) is always inferred. Pattern ids come from bar-wise chroma
similarity and are a measurement of repetition, independent of the names.

Names that are claims about the material come only from measurements:
  silence       only where the measured level is under SILENCE_DB (SheetSage2's "silence" label is a
                vocabulary word, not a measurement: it named a section of applause at full level)
  audience/talk only where events.audience found applause or talk after the music stopped (or talk over
                quiet playing before it starts); such a section starts where the music stops and has no bars
  instrumental  a sung-section name (verse / chorus / pre-chorus) on a section whose vocal stem is off, and
                never comes near the mix (a couplet sung once a round keeps the sung name)
  first / second half  an instrumental tune played through more than once in two halves (tune_halves)
  drop / breakdown and the transition words drop / breakdown / lift / dip are dance-music words: kept
                only when track["character"] finds electronic production by evidence (plain_words);
                everything else gets rise / fall
When one chord loop covers most of a song (loop_share), harmony letters cannot tell its sections
apart, so letters come from the VOCAL MELODY (vocal_patterns), harmony breaking ties.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .util import r

ENERGY_ORDER = ["intro", "verse", "pre-chorus", "chorus", "bridge", "interlude", "outro"]
NOT_NAMES = {"silence"}          # model labels that claim a measurement: dropped, the measurement decides
SILENCE_DB = -60.0               # a section whose mean level is under this is silence (measured)
SUNG_NAMES = {"verse", "chorus", "pre-chorus"}
UNSUNG_SHARE = 0.15              # a section whose vocal stem is on in fewer of its bars than this is not sung. arrangement's
#                                  "on" (40% of bars) is too strict: old-bessie's sung verses measure 38-39%
SUNG_NEAR_DB = 10.0              # ... unless the voice comes within this of the whole mix (all stems) ...
SUNG_RUN_S = 3.0                 # ... for this long at least once: a sung couplet between instrumental rounds
#                                  (fiddle-jarrell's Cripple Creek: the voice -3 to -8 dB under the mix for ~6 s, once a
#                                  round, so only 14% of the bars hold it)
LOOP_MIN = 0.5                   # one chord loop (3+ chords) over this share of the chord time = "one loop"
VOCAL_SIM_MIN = 0.70             # vocal-melody similarity for the same letter (baseline between unrelated parts ~0.45)
VOCAL_TIE = 0.05                 # candidate letters this close on the melody are decided by harmony
DANCE_TRANSITIONS = {"drop": "rise", "lift": "rise", "breakdown": "fall", "dip": "fall"}


def per_bar_db(y: np.ndarray, sr: int, bars: list[dict]) -> list[float]:
    out = []
    for b in bars:
        seg = y[int(b["t0"] * sr): int(b["t1"] * sr)]
        rms = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
        out.append(r(20 * np.log10(max(rms, 1e-7)), 1))
    return out


def snap(t: float, bars: list[dict]) -> int:
    """Index of the bar whose start is nearest t."""
    starts = np.array([b["t0"] for b in bars])
    return int(np.argmin(np.abs(starts - t)))


def novelty_bounds(feat: np.ndarray, min_bars: int = 4) -> list[int]:
    """Boundaries (bar indices) from a checkerboard novelty on a bar x bar self-similarity matrix."""
    n = feat.shape[0]
    if n < 2 * min_bars:
        return [0]
    f = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-9)
    S = f @ f.T
    k = min_bars
    ker = np.kron(np.array([[1, -1], [-1, 1]]), np.ones((k, k)))
    nov = np.zeros(n)
    for i in range(k, n - k):
        nov[i] = float((S[i - k:i + k, i - k:i + k] * ker).sum())
    nov = np.maximum(nov, 0)
    thr = np.percentile(nov[k:n - k], 70) if n > 2 * k else 0
    peaks = [i for i in range(k, n - k) if nov[i] >= max(0.5, thr) and nov[i] == nov[max(0, i - k):i + k].max()]
    bounds = [0]
    for p in peaks:
        if p - bounds[-1] >= min_bars:
            bounds.append(p)
    return bounds


def sections_from(bars: list[dict], duration: float, structure: list[tuple[float, float, str]] | None,
                  bar_feat: np.ndarray) -> list[dict]:
    if structure:
        idx = []
        for t0, _t1, lab in structure:
            if t0 >= duration - 0.05:       # a boundary in trimmed silence
                continue
            i = snap(t0, bars)
            if idx and i <= idx[-1][0]:
                continue
            idx.append((i, lab))
        if not idx or idx[0][0] != 0:
            idx.insert(0, (0, idx[0][1] if idx else "intro"))
        by = "sheetsage2"
    else:
        idx = [(i, None) for i in novelty_bounds(bar_feat)]
        by = "novelty"
    secs = []
    for k, (i, lab) in enumerate(idx):
        j = idx[k + 1][0] if k + 1 < len(idx) else len(bars)
        if j <= i:
            continue
        sec = {"id": f"sec_{len(secs) + 1:02d}", "bar0": bars[i]["n"], "bar1": bars[j - 1]["n"],
               "start": bars[i]["t0"], "end": bars[j - 1]["t1"] if j < len(bars) else r(duration),
               "label": lab, "label_by": by if lab else None}
        if lab in NOT_NAMES:   # a claim the level must make, not the model (measured_silence decides)
            sec.update(label=None, label_by=None, model_label=lab)
        secs.append(sec)
    if secs:
        secs[0]["start"] = 0.0
        secs[-1]["end"] = r(duration)
    return secs


def pattern_ids(secs: list[dict], bar_feat: np.ndarray, thr: float = 0.92, bar_db: list[float] | None = None,
                max_db: float = 6.0) -> None:
    """Letter per section: same letter = the same music comes back (bar-wise chroma cosine >= thr
    over the overlapping bars). Measured repetition, not a name."""
    f = bar_feat / (np.linalg.norm(bar_feat, axis=1, keepdims=True) + 1e-9)
    reps: list[tuple[str, list[int]]] = []
    for s in secs:
        rows = list(range(s["bar0"] - 1, s["bar1"]))
        best, score = None, 0.0
        for letter, rrows in reps:
            m = min(len(rows), len(rrows))
            if m == 0:
                continue
            c = float(np.mean(np.sum(f[rows[:m]] * f[rrows[:m]], axis=1)))
            if c > score:
                best, score = letter, c
        loud_ok = True
        if best is not None and bar_db is not None:
            mean_db = lambda rr: float(np.mean([bar_db[i] for i in rr if i < len(bar_db)] or [-60]))
            loud_ok = abs(mean_db(rows) - mean_db(dict(reps)[best])) <= max_db  # same notes, different energy = not the same part
        if best is not None and score >= thr and loud_ok and abs(len(rows) - len(dict(reps)[best])) <= max(2, len(rows) // 2):
            s["pattern"], s["pattern_sim"] = best, r(score, 3)
        else:
            letter = chr(ord("A") + len(reps)) if len(reps) < 26 else f"Z{len(reps)}"
            reps.append((letter, rows))
            s["pattern"], s["pattern_sim"] = letter, None


def arrangement(secs: list[dict], stem_db: dict[str, list[float]], bars: list[dict]) -> None:
    """Per section, which stems play and how loud (dB re the stem's own loudest bar). The vocal stem also gets
    `sung_runs`: the stretches of SUNG_RUN_S or more where it comes within SUNG_NEAR_DB of the whole mix (the
    stems' summed power, bar by bar), as [[t0, t1], ...]: a voice that carries the sound, not separation residue."""
    peaks = {k: max(v) if v else -120 for k, v in stem_db.items()}
    nb = min((len(v) for v in stem_db.values()), default=0)
    tot = 10 * np.log10(np.sum([10 ** (np.array(v[:nb]) / 10) for v in stem_db.values()], axis=0) + 1e-12) if nb else []
    voc = stem_db.get("vocals")
    near = [i < nb and voc[i] > tot[i] - SUNG_NEAR_DB for i in range(len(voc))] if voc else []
    for s in secs:
        rows = range(s["bar0"] - 1, s["bar1"])
        act = {}
        for stem, v in stem_db.items():
            vals = [v[i] for i in rows if i < len(v)]
            if not vals:
                continue
            # level = power mean (a few silent bars must not drag a loud section to "off");
            # on = the stem plays in at least 40% of the section's bars
            rel = float(10 * np.log10(np.mean(10 ** (np.array(vals) / 10)))) - peaks[stem]
            share = float(np.mean([v_ - peaks[stem] > -18 for v_ in vals]))
            # Some separators leak a steady DC floor into otherwise empty parts.
            # Compare against the full arrangement as well as the stem's own peak.
            audible = peaks[stem] > max(-50, max(peaks.values()) - 34)
            act[stem] = {"db": r(rel, 1), "on_share": r(share, 2), "on": bool(share >= 0.4 and audible)}
        if "vocals" in act and near:
            runs, cur = [], None
            for i in rows:
                if i < len(near) and near[i]:
                    cur = [bars[i]["t0"], bars[i]["t1"]] if cur is None else [cur[0], bars[i]["t1"]]
                else:
                    if cur and cur[1] - cur[0] >= SUNG_RUN_S:
                        runs.append([r(cur[0], 2), r(cur[1], 2)])
                    cur = None
            if cur and cur[1] - cur[0] >= SUNG_RUN_S:
                runs.append([r(cur[0], 2), r(cur[1], 2)])
            act["vocals"]["sung_runs"] = runs
        s["stems"] = act


def transitions(secs: list[dict], mix_db: list[float], stem_db: dict[str, list[float]], empty_db: float = 40.0) -> None:
    """What happens at each boundary, from per-bar loudness. Words are descriptions of numbers: the kind follows the
    SIGN of the level jump (a "breakdown" / "dip" is never a level rise; a drums dropout with the level flat is a
    "continue" that keeps drums_out), and a stem only comes in or drops out when it is in the recording at all
    (its power over the song within empty_db of the mix: fiddle-jarrell's bass stem, 47 dB under, "came in")."""
    pw = lambda v: float(10 * np.log10(np.mean(10 ** (np.asarray(v, dtype=float) / 10)) + 1e-12))  # noqa: E731
    mix_p = pw(mix_db) if len(mix_db) else -120.0
    present = {k: bool(v) and pw(v) > mix_p - empty_db for k, v in stem_db.items()}
    for k, s in enumerate(secs):
        i = s["bar0"] - 1
        if k == 0:
            s["transition_in"] = {"type": "start"}
            continue
        before = float(np.mean(mix_db[max(0, i - 2):i])) if i > 0 else mix_db[0]
        after = float(np.mean(mix_db[i:i + 2]))
        jump = after - before
        drums = stem_db.get("drums") if present.get("drums") else None
        d_in = d_out = False
        if drums:
            pk = max(drums)
            pre, post = np.mean(drums[max(0, i - 2):i]) - pk, np.mean(drums[i:i + 2]) - pk
            d_in, d_out = bool(pre < -18 <= post), bool(post < -18 <= pre)
        bass = stem_db.get("bass") if present.get("bass") else None
        b_in = False
        if bass:
            pk = max(bass)
            pre, post = np.mean(bass[max(0, i - 2):i]) - pk, np.mean(bass[i:i + 2]) - pk
            b_in = bool(pre < -18 <= post)
        kind = "drop" if jump > 4 and (d_in or b_in or jump > 6) else "lift" if jump > 2 else \
               "breakdown" if jump < -4 or (d_out and jump < -2) else "dip" if jump < -2 else "continue"
        s["transition_in"] = {"type": kind, "jump_db": r(jump, 1), "drums_in": d_in, "drums_out": d_out, "bass_in": b_in}


def energy_rank(secs: list[dict]) -> None:
    vals = [s.get("energy_db", -60) for s in secs]
    lo, hi = min(vals), max(vals)
    for s in secs:
        s["energy"] = r((s.get("energy_db", lo) - lo) / (hi - lo), 2) if hi > lo else 0.5


def form_string(secs: list[dict]) -> str:
    short = {"intro": "In", "verse": "V", "pre-chorus": "Pre", "chorus": "C", "bridge": "Br",
             "interlude": "Int", "outro": "Out", "inst": "Inst", "solo": "Solo", "drop": "Drop",
             "breakdown": "Bd", "section": "S", "instrumental": "Inst", "audience": "Aud", "talk": "Talk", "audience and talk": "Aud+Talk",
             "silence": "Sil", "first half": "1st", "second half": "2nd"}
    out = []
    for s in secs:
        lab = s.get("label") or s.get("pattern")
        if str(s.get("label_by") or "").startswith("free time"):   # unnamed on purpose: show what repeats
            lab = s.get("pattern") or lab
        if str(lab or "").startswith("part "):                     # strains: the part letter
            lab = lab[5:]
        lab = {"before the tune": "lead-in", "after the tune": "end"}.get(lab, lab)
        out.append(short.get(lab, lab or "?"))
    return "-".join(out)


def split_on_energy(secs: list[dict], bars: list[dict], mix_db: list[float], min_bars: int = 8,
                    jump_db: float = 6.0) -> int:
    """Split a long section where the level changes for good inside it (Dragonborn: a 37-bar
    'breakdown' whose last 20 bars are a full-level drop). Returns the number of splits."""
    out, n = [], 0
    for s in secs:
        a, b = s["bar0"] - 1, s["bar1"]           # 0-based bar rows [a, b)
        cut = None
        if b - a >= 2 * min_bars:
            best = 0.0
            for k in range(a + min_bars, b - min_bars + 1):
                d = float(np.mean(mix_db[k:min(b, k + min_bars)]) - np.mean(mix_db[max(a, k - min_bars):k]))
                if abs(d) >= jump_db and abs(d) > abs(best):
                    best, cut = d, k
        if cut is None:
            out.append(s)
            continue
        n += 1
        first = {**s, "bar1": bars[cut - 1]["n"], "end": bars[cut]["t0"]}
        second = {k: v for k, v in s.items() if k not in ("pattern", "pattern_sim")}
        second.update({"bar0": bars[cut]["n"], "start": bars[cut]["t0"], "label": None, "label_by": "energy split"})
        out += [first, second]
    for i, s in enumerate(out):
        s["id"] = f"sec_{i + 1:02d}"
    secs[:] = out
    return n


def split_on_parts(secs, bars, stem_db, mix_db, approximate=False):
    """Recover sustained entrances and exits missed by the structure reader on short clips.

    Require two full bars on each side, a clearly audible part on the louder
    side, and a 12 dB contrast even between the nearest levels of the two pairs.
    Spectral masks leak between bands, so use a 6 dB threshold there.
    A fill, a single missing beat and low-level separation residue cannot qualify.
    """
    if len(bars) < 4 or (not approximate and (len(bars) > 32 or len(secs) > 2)):
        return
    threshold = 6 if approximate else 12
    cuts = {}
    for part, levels in stem_db.items():
        for i in range(2, len(levels) - 1):
            before, after = levels[i-2:i], levels[i:i+2]
            rise = sum(before) < sum(after)
            low, high = (before, after) if rise else (after, before)
            strength = min(high) - max(low)
            if (strength >= threshold and min(high) >= max(mix_db) - 18
                    and max(low) < max(levels) - threshold and strength > cuts.get(i, (0,))[0]):
                cuts[i] = (strength, part, "in" if rise else "out")
    if approximate and cuts and len(bars) <= 24:
        secs[:] = [dict(secs[0], end=secs[-1]["end"], bar1=secs[-1]["bar1"])]
    bounds = {s["bar0"] - 1: s for s in secs}
    for i in sorted(cuts, key=lambda k: -cuts[k][0]):
        if min(abs(i - j) for j in bounds) < 2:
            continue
        _, part, action = cuts[i]
        bounds[i] = dict(bar0=i+1, start=bars[i]["t0"], label=None, label_by=None,
                         boundary_by=f"{part} {action}")
    if len(bounds) == len(secs):
        return
    end = secs[-1]["end"]
    secs[:] = [bounds[i] for i in sorted(bounds)]
    for j, section in enumerate(secs):
        following = secs[j+1] if j+1 < len(secs) else None
        section.update(id=f"sec_{j+1:02d}", bar1=following["bar0"]-1 if following else len(bars),
                       end=following["start"] if following else end)


def roles(secs: list[dict]) -> None:
    """A section that is loud, bass-led and has no vocals, entered by a drop, is a 'drop' in
    electronic music whatever a model called it (SheetSage2's vocabulary has no 'drop'). The model's
    name is kept as model_label; the rule is named in label_by."""
    prev = None
    named: dict[str, dict] = {}
    for s in secs:
        # an unnamed section that is the same music as an earlier named one takes its name
        if not s.get("boundary_by") and s.get("label") in (None, "section") and s.get("pattern") in named:
            src = named[s["pattern"]]
            s["label"], s["label_by"] = src["label"], f"same music as {src['id']} (pattern {s['pattern']})"
        st = s.get("stems") or {}
        tr = (s.get("transition_in") or {}).get("type")
        loud_bass_led = s.get("energy", 0) >= 0.7 and st.get("bass", {}).get("on") and not st.get("vocals", {}).get("on")
        # entered by a drop, by a lift out of a quiet part (the drums never left, the bass returns),
        # or continuing an earlier drop
        entered = tr == "drop" or (tr == "lift" and prev is not None and prev.get("energy", 1) <= 0.6) or \
            (prev is not None and prev.get("label") == "drop" and tr in ("continue", "lift"))
        if loud_bass_led and entered and s.get("label") in (None, "chorus", "interlude", "verse", "intro", "section"):
            s["model_label"] = s.get("label")
            s["label"], s["label_by"] = "drop", "rule: loud, bass-led, no vocals, entered by a drop"
        elif s.get("label") is None:
            last = s is secs[-1]
            if s.get("boundary_by"):
                s["label"] = "breakdown" if s["boundary_by"] == "drums out" and tr in ("dip", "breakdown") else "section"
                s["label_by"] = "rule: " + s["boundary_by"]
                prev = s
                continue
            s["label"], s["label_by"] = (("drop" if tr == "drop" else "outro" if last else
                                          "breakdown" if tr == "breakdown" else "section"),
                                         "rule: energy split" + (" (last section)" if last else ""))
        if s.get("label") not in (None, "section") and s.get("pattern"):
            named.setdefault(s["pattern"], s)
        prev = s


def free_labels(secs: list[dict]) -> None:
    """Free-time music: sections are stretches between measured changes (chroma novelty, level), and
    they keep the neutral name "section". roles() is not used: its verse / chorus / drop rules read
    drums, bass and a beat grid, and would put a dance-music word on an aria or a chant. What
    repeats is still in `pattern` (A, B, A...), which is measured."""
    for s in secs:
        s["label"], s["label_by"] = "section", "free time: boundary from chroma novelty + level, not named"


# ------------------------------------------------------------------------ measured names, vocabulary


def measured_silence(secs: list[dict], floor_db: float = SILENCE_DB) -> int:
    """Name a section "silence" only when its measured mean level (energy_db, dBFS) is under floor_db.
    Returns how many were named."""
    n = 0
    for s in secs:
        if s.get("energy_db") is not None and s["energy_db"] < floor_db:
            s.update(label="silence", label_by=f"measured: mean level {s['energy_db']:.0f} dBFS (under {floor_db:.0f})")
            n += 1
    return n


def audience_labels(secs: list[dict], events: list[dict], min_share: float = 0.5) -> int:
    """A section that audience / talk events (events.audience) cover for min_share of its length is named
    after them ("audience" for applause and crowd voices, "talk" for a speaking voice). Returns the count.
    Such a section is the ROOM, not the music, so it is re-cut and re-measured from the event's `room` stretch:
      boundary  after the music: it starts where the music measurably stops (room.start: the band's last chord
                rings past the last bar line; fiddle-jarrell's section began on the last bar, 1.8 s of music early)
                and the section before ends there, taking the bars that lie before it (counted at that section's
                bar length). When no bar is left (bar0 = bar1 + 1, an empty range) the room has no bar and no tempo,
                as on a grid that follows the playing; a constant grid keeps ruling on through it
      energy    energy_db = the mix level over its own span (room.level_db), and the 0-1 energy ranks are redone
                (fiddle-jarrell's applause and talk read 1.00, the loudest, off the band's last chord; it is -35 dB)
      stems     cleared: the per-bar stem levels were the last chord's
      start     transition_in "music stops", with the level change from the section before
      room~     True: no drone / pedal / chord / stem words belong on it"""
    n = 0
    for k, s in enumerate(secs):
        L = s["end"] - s["start"]
        if L <= 0:
            continue
        cov = {}
        lead_only = True
        for e in events:
            o = min(e["end"], s["end"]) - max(e["start"], s["start"])
            if o > 0:
                kk = "talk" if e["kind"].startswith("talk") else "audience"
                cov[kk] = cov.get(kk, 0.0) + o
                lead_only = lead_only and bool(e.get("lead_in"))
        if sum(cov.values()) / L < min_share:
            continue
        both = [kk for kk in ("audience", "talk") if cov.get(kk, 0) / L >= 0.25]
        lab = "audience and talk" if len(both) == 2 else max(cov, key=cov.get)
        s.update(model_label=s.get("model_label") or s.get("label"), label=lab,
                 label_by=f"measured: {sum(cov.values()) / L:.0%} of it is {' and '.join(sorted(cov))} "
                          + ("before the tune starts" if lead_only else "after the music stops") + " (events.audience)")
        s["room~"] = True
        rooms = [e.get("room") for e in events if e.get("room") and min(e["end"], s["end"]) - max(e["start"], s["start"]) > 0]
        room = rooms[0] if rooms else None
        if room and room["side"] == "after" and k > 0 and s["start"] < room["start"] < s["end"]:
            prev = secs[k - 1]
            has_bars = all(isinstance(x.get(q), int) for x in (prev, s) for q in ("bar0", "bar1"))
            lb = (prev["end"] - prev["start"]) / max(1, prev["bar1"] - prev["bar0"] + 1) if has_bars else 0.0
            m = int(np.clip(round((room["start"] - s["start"]) / lb), 0, s["bar1"] - s["bar0"] + 1)) if lb > 0 else 0
            if m:
                prev["bar1"] = s["bar0"] + m - 1
                s["bar0"] += m
            prev["end"], s["start"] = room["start"], room["start"]
        if room:
            s["energy_db"] = room["level_db"]
            s["energy_by"] = f"the mix level over the room itself ({room['start']:.2f}-{room['end']:.2f} s), not its bars"
            if room["side"] == "after" and k > 0 and secs[k - 1].get("energy_db") is not None:
                s["transition_in"] = {"type": "music stops", "jump_db": r(room["level_db"] - secs[k - 1]["energy_db"], 1),
                                      "drums_in": False, "drums_out": False, "bass_in": False}
        s["stems"] = {}
        n += 1
    if n and all(x.get("energy_db") is not None for x in secs):
        energy_rank(secs)
    return n


def instrumental_labels(secs: list[dict], vocal_share_db: float | None = None, empty_db: float = 40.0) -> int:
    """A sung-section name (verse / chorus / pre-chorus) becomes "instrumental" when nobody sings there: the
    section's vocal stem is on in fewer than UNSUNG_SHARE of its bars, or the whole vocal stem is empty_db
    or more under the mix (vocal_share_db, pipeline presence: separation residue, and the per-section "on",
    measured against the stem's own peak, would call residue a voice: anthem-mongolia -65 dB). Returns the count.
    A section with a sung run (arrangement: the voice within SUNG_NEAR_DB of the mix for SUNG_RUN_S) keeps its
    sung name however few of its bars hold the voice: an old-time song sings one couplet per round between fiddle
    breaks (fiddle-jarrell: 14% of the bars), and "instrumental" there says nobody sings."""
    n = 0
    empty = vocal_share_db is not None and vocal_share_db < -empty_db
    for s in secs:
        v = (s.get("stems") or {}).get("vocals")
        if s.get("label") not in SUNG_NAMES or (v is None and not empty):
            continue
        if empty:
            why = f"rule: the vocal stem is {-vocal_share_db:.0f} dB under the mix (no voice), so not a sung {s['label']}"
        elif v.get("sung_runs"):
            runs = v["sung_runs"]
            s["sung_passes"] = runs
            if (v.get("on_share") or 0) < 0.4:   # sung passes between instrumental ones: say so, keep the name
                s["label_by"] = (f"{s.get('label_by') or 'model'}; sung in {len(runs)} stretch(es) "
                                 f"({sum(b - a for a, b in runs):.0f} s, the voice within {SUNG_NEAR_DB:.0f} dB of the mix) "
                                 f"between instrumental passages ({v.get('on_share', 0):.0%} of its bars)")
            continue
        elif (v.get("on_share") or 0) < UNSUNG_SHARE:
            why = f"rule: the vocal stem is off here ({v.get('on_share', 0):.0%} of its bars), so not a sung {s['label']}"
        else:
            continue
        s.update(model_label=s.get("model_label") or s["label"], label="instrumental", label_by=why)
        n += 1
    tune_halves(secs)
    return n


HALF_LEN_TOL = 0.2               # the two halves of a played-through tune: lengths within this of each other


def tune_halves(secs: list[dict]) -> bool:
    """An instrumental tune played through more than once in two different halves (anthem-mongolia: after a short
    intro the measured letters run B C B C, 32 beats each, and the whole comes back after 64 beats): the halves are
    named "first half" / "second half" instead of "instrumental". Measured only: the letters (bar-chroma repetition)
    alternate X Y X Y (the last one may be cut short by the end of the file), X and Y are different music, every
    such section is unsung (labelled instrumental), and the halves have about the same length. A refrain is a word
    about the tune these measurements cannot make. Returns True when named."""
    body = list(secs)
    while body and (body[0].get("label") in ("intro", None) or body[0].get("room~")) and len(body) > 4:
        body = body[1:]
    while body and body[-1].get("room~"):
        body = body[:-1]
    pats = [x.get("pattern") for x in body]
    if len(body) < 4 or len(body) % 2 or pats[0] == pats[1] or any(x.get("label") != "instrumental" for x in body):
        return False
    if any(pats[i] != pats[i % 2] for i in range(len(pats))):
        return False
    lens = [x["end"] - x["start"] for x in body]
    full = lens[:-1]
    if max(full) > (1 + HALF_LEN_TOL) * min(full) or lens[-1] < 0.6 * min(full):
        return False
    times = len(body) // 2
    for i, x in enumerate(body):
        x["model_label"] = x.get("model_label") or x.get("label")
        x["label"] = "first half" if i % 2 == 0 else "second half"
        x["label_by"] = (f"measured: after the intro the music is two halves (pattern {pats[0]}, then {pats[1]}, about "
                         f"{np.median(full):.0f} s each) played through {times} times: the same letters come back, so the "
                         "tune repeats" + ("; the last half ends with the file" if lens[-1] < 0.9 * min(full) else ""))
    return True


def plain_words(secs: list[dict], electronic: bool) -> int:
    """Dance-music words only for dance music. Unless track["character"] says electronic~, the transition
    types drop / lift become "rise" and breakdown / dip become "fall", and the section labels "drop" and
    "breakdown" that came from roles() rules go back to the model's name (or "section"). Returns changes."""
    if electronic:
        return 0
    n = 0
    for s in secs:
        tr = s.get("transition_in") or {}
        if tr.get("type") in DANCE_TRANSITIONS:
            tr["type"] = DANCE_TRANSITIONS[tr["type"]]
            n += 1
        if s.get("label") in ("drop", "breakdown") and str(s.get("label_by") or "").startswith(("rule", "same music")):
            back = s.get("model_label")
            s["label"] = back if back not in (None, "drop", "breakdown") else "section"
            s["label_by"] = "rule: level change (no dance-music name: the character is not electronic)"
            n += 1
    return n


# ------------------------------------------------------------------------ one loop -> vocal letters


def _chord_root(label: str) -> str | None:
    import re
    m = re.match(r"^([A-G][#b]?)(m(?!aj))?", label or "")
    return (m.group(1) + ("m" if m.group(2) else "")) if m else None


def loop_share(chords: list[dict], min_len: int = 3) -> dict:
    """How much of the chord time one cyclic chord loop covers. Chords are reduced to root + minor (Bm7 = Bm),
    repeats merged; for loops of min_len..4 different chords (any rotation) the share of chord time inside
    runs of the loop. {share, loop, n}. A 2-chord swing (I-V) is left out by default: it is not a loop that
    makes every section sound alike."""
    from collections import Counter
    seq: list[list] = []
    for c in chords:
        rt = _chord_root(c.get("label"))
        if not rt:
            continue
        d = float(c["t1"] - c["t0"])
        if seq and seq[-1][0] == rt:
            seq[-1][1] += d
        else:
            seq.append([rt, d])
    tot = sum(d for _, d in seq)
    best = {"share": 0.0, "loop": None, "n": 0}
    if not tot:
        return best
    for n in range(min_len, 5):
        cnt = Counter()
        for i in range(len(seq) - n + 1):
            u = tuple(x for x, _ in seq[i:i + n])
            if len(set(u)) == n:
                cnt[min(u[j:] + u[:j] for j in range(n))] += 1
        for k, c in cnt.most_common(3):
            if c < 2:          # a loop comes back
                continue
            rots = {k[j:] + k[:j] for j in range(n)}
            cov = [False] * len(seq)
            for i in range(len(seq) - n + 1):
                if tuple(x for x, _ in seq[i:i + n]) in rots:
                    cov[i:i + n] = [True] * n
            sh = sum(d for (_, d), c in zip(seq, cov) if c) / tot
            if sh > best["share"]:
                best = {"share": r(sh, 2), "loop": list(k), "n": n}
    return best


def melody_beats(vocals22: np.ndarray, sr: int, beats: np.ndarray) -> np.ndarray:
    """Per beat, the pitch classes of the vocal stem's strongest note (CQT, E2-D#6, frames within 25 dB of
    the stem's loud level), as a unit vector smoothed over 2 beats; zero where nothing is sung. A melody
    measure (what the voice sings), unlike bar chroma, which the backing chords dominate."""
    import librosa
    beats = np.asarray(beats, dtype=float)
    out = np.zeros((len(beats), 12))
    if len(beats) < 2 or np.abs(vocals22).max() < 1e-6:
        return out
    hop = 256
    Cq = np.abs(librosa.cqt(vocals22, sr=sr, hop_length=hop, fmin=librosa.midi_to_hz(40), n_bins=48, bins_per_octave=12))
    db = 20 * np.log10(Cq.max(axis=0) + 1e-9)
    act = db > np.percentile(db, 95) - 25
    top = (Cq.argmax(axis=0) + 40) % 12
    ft = np.arange(Cq.shape[1]) * hop / sr
    idx = np.searchsorted(beats, ft, side="right") - 1
    ok = act & (idx >= 0) & (idx < len(beats) - 1)
    np.add.at(out, (idx[ok], top[ok]), 1.0)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    sm = out + np.r_[out[1:], np.zeros((1, 12))]
    return sm / np.maximum(np.linalg.norm(sm, axis=1, keepdims=True), 1e-9)


def _beat_rows(s: dict, beats: np.ndarray) -> np.ndarray:
    return np.flatnonzero((beats >= s["start"] - 0.05) & (beats < s["end"] - 0.05))


def melody_sim(mb: np.ndarray, beats: np.ndarray, a: dict, b: dict, shift: int = 2) -> float | None:
    """Mean beat-wise cosine of two sections' sung melody (melody_beats), best over a +-shift beat offset;
    None when either has fewer than 4 sung beats in common."""
    ra, rb0 = _beat_rows(a, beats), _beat_rows(b, beats)
    best = None
    for sh in range(-shift, shift + 1):
        rb = rb0 + sh
        rb = rb[(rb >= 0) & (rb < len(mb))]
        m = min(len(ra), len(rb))
        if m < 4:
            continue
        x, z = mb[ra[:m]], mb[rb[:m]]
        ok = (np.abs(x).sum(axis=1) > 0) & (np.abs(z).sum(axis=1) > 0)
        if ok.sum() < 4:
            continue
        v = float(np.mean(np.sum(x[ok] * z[ok], axis=1)))
        best = v if best is None else max(best, v)
    return best


def vocal_patterns(secs: list[dict], mb: np.ndarray, beats: np.ndarray, bar_feat: np.ndarray,
                   vthr: float = VOCAL_SIM_MIN, hthr: float = 0.92) -> None:
    """Letters for a song that rides one chord loop: sections where the vocal stem is on are compared by
    their sung melody (melody_sim; the best letter at vthr or more wins, and letters within VOCAL_TIE of each
    other on the melody are decided by bar-chroma harmony); sections without vocals are compared by harmony
    among themselves (hthr). Sets pattern, pattern_sim, pattern_by ("vocal melody" / "harmony")."""
    f = bar_feat / (np.linalg.norm(bar_feat, axis=1, keepdims=True) + 1e-9)

    def hsim(a, b):
        ra, rb = list(range(a["bar0"] - 1, a["bar1"])), list(range(b["bar0"] - 1, b["bar1"]))
        m = min(len(ra), len(rb), len(f) - max(ra[0], rb[0]) if ra and rb else 0)
        return float(np.mean(np.sum(f[ra[:m]] * f[rb[:m]], axis=1))) if m > 0 else 0.0

    reps: list[tuple[str, dict, bool]] = []
    for s in secs:
        sung = bool(((s.get("stems") or {}).get("vocals") or {}).get("on"))
        cands = []
        for letter, rep_s, rep_sung in reps:
            if rep_sung != sung:
                continue
            if sung:
                v = melody_sim(mb, beats, s, rep_s)
                if v is not None and v >= vthr:
                    cands.append((v, hsim(s, rep_s), letter))
            else:
                h = hsim(s, rep_s)
                if h >= hthr:
                    cands.append((h, h, letter))
        if cands:
            cands.sort(reverse=True)
            top = [c for c in cands if c[0] >= cands[0][0] - (VOCAL_TIE if sung else 0.0)]
            pick = max(top, key=lambda c: c[1])
            s["pattern"], s["pattern_sim"] = pick[2], r(pick[0], 3)
        else:
            letter = chr(ord("A") + len(reps)) if len(reps) < 26 else f"Z{len(reps)}"
            reps.append((letter, s, sung))
            s["pattern"], s["pattern_sim"] = letter, None
        s["pattern_by"] = "vocal melody" if sung else "harmony"
