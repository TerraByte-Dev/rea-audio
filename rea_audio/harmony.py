"""Key and chords, with two readers and an honest gate.

Readers:
- SheetSage2 chord.lab / key.lab (a model; top-1 only, gives extensions and inversions).
- A chroma template matcher over the instrumental stems (drums and vocals removed), per chord
  segment. Its scores are COSINE CORRELATIONS against chord templates, not probabilities, and are
  labelled that way.
- Keys' infer_key (Krumhansl-Schmuckler, Pearson) ranks all 24 keys from the chroma histogram.

Tonality gate: a section whose chroma looks like no chord (best-template cosine near the 0.5 that
flat noise gives) gets no chords at all. Industrial / noise / foley sections are "rhythm and
texture", not a made-up chord chart.

Drone gate (tuning.drone): when one pitch class and its fifth hold more than 60% of the low
register's held time (the note alone at least 55%), across at least half the sections, the music is
a drone with a melody over it (throat singing, a cross-tuned fiddle, a bagpipe), not a chord
progression. The chord readers still run, but their output moves to `chords_over_drone` (data,
never the chart): no chord loop and no roman numerals are claimed, and the key gets
`functional: False` and `centre`. In a track that moves, a section holding one low note is tagged
`pedal` and keeps its chords.

Chord fit: each chord's own tones (sevenths and slash bass included) are checked against the key's
scale. In a minor key the raised 6th and 7th (melodic / harmonic minor) are counted as `raised`,
not as in-scale, so "100% in the scale" is never printed next to a V7 with a leading tone.

A recording that sits more than 30 cents off A440 (tuning.speed_flag) reads between two keys: the
key gets `between` and its confidence is capped at 0.5.

Histogram tie: when the note histogram's top two keys score within TIE_MARGIN and the chosen key is
one of them, the histogram cannot vote between them, so its agreement is no evidence: `decided_by`
names the tie and the confidence is capped at 0.7 (0.6 when the chords reader does not back it).

Over a drone the major/minor word is decided later, by tuning.attach from the melody's third.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import theory, tuning
from .util import r

HOP = 512
# The template reader votes on TRIADS only. Sevenths, sus and extensions are where chroma readers
# fail (a held melody note turns Am7 into "Gsus2"); the honest audio ceiling is root + maj/min
# (recon: ~84-90% on pop). Extensions come from SheetSage2 and are marked unconfirmed by agreement.
QUALITIES = {"maj": [0, 4, 7], "min": [0, 3, 7], "dim": [0, 3, 6], "aug": [0, 4, 8]}
CHORDNESS_MIN = 0.62  # flat chroma scores 0.50 on a triad; tonal music scores 0.75-0.95 (tests/test_harmony.py)
LETTER = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
DEGREE = {"1": 0, "2": 2, "3": 4, "4": 5, "5": 7, "6": 9, "7": 11, "9": 2, "11": 5, "13": 9}


def _templates():
    T, names = [], []
    for q, ivs in QUALITIES.items():
        for root in range(12):
            v = np.zeros(12)
            for k, iv in enumerate(ivs):
                v[(root + iv) % 12] = 1.0
            T.append(v / np.linalg.norm(v))
            names.append((root, q))
    return np.array(T), names


TPL, TPL_NAMES = _templates()


def chroma(mono22: np.ndarray, sr: int, tuning_cents: float) -> tuple[np.ndarray, float]:
    """12 x frames CQT chroma of the harmonic part, corrected by the measured tuning offset."""
    import librosa
    if np.abs(mono22).max() < 1e-6:
        return np.zeros((12, 1)), HOP / sr
    h = librosa.effects.harmonic(mono22, margin=2.0)
    C = librosa.feature.chroma_cqt(y=h, sr=sr, hop_length=HOP, tuning=tuning_cents / 100.0, norm=None)
    return C, HOP / sr


def segment_chroma(C: np.ndarray, dt: float, t0: float, t1: float) -> np.ndarray:
    a, b = int(t0 / dt), max(int(t0 / dt) + 1, int(t1 / dt))
    v = C[:, a:b].sum(axis=1) if b > a else np.zeros(12)
    return v


def match(v: np.ndarray, bass: np.ndarray | None = None, top: int = 3) -> list[dict]:
    """Top chord templates for a 12-bin chroma vector (+ optional bass chroma that votes for root)."""
    n = np.linalg.norm(v)
    if n < 1e-9:
        return []
    s = TPL @ (v / n)
    if bass is not None and np.linalg.norm(bass) > 1e-9:
        b = bass / np.linalg.norm(bass)
        s = s + 0.15 * np.array([b[root] for root, _ in TPL_NAMES])
    order = np.argsort(-s)[:top]
    return [{"root_pc": TPL_NAMES[i][0], "quality": TPL_NAMES[i][1], "cos": r(min(1.0, s[i]), 3)} for i in order]


def _dedupe(cands: list[dict]) -> list[dict]:
    """Augmented triads are symmetric (Caug = Eaug = G#aug): keep one per pitch-class set."""
    seen, out = set(), []
    for c in cands:
        pcs = frozenset((c["root_pc"] + i) % 12 for i in QUALITIES.get(c["quality"], [0, 4, 7]))
        if pcs in seen:
            continue
        seen.add(pcs)
        out.append(c)
    return out


def parse_harte(label: str) -> dict | None:
    """Harte label (SheetSage2 style, e.g. 'A:min7', 'G:maj/3') -> parts. None for N/X.
    Degree handling follows PianoReel/pianoreel/leadsheet.py _chord()."""
    if label in ("N", "X", ""):
        return None
    root, _, rest = label.partition(":")
    q, _, inv = rest.partition("/")
    q = q or "maj"
    rpc = (LETTER[root[0]] + root.count("#") - root.count("b")) % 12
    bass = rpc
    if inv:
        bass = (rpc + DEGREE.get(inv.lstrip("#b"), 0) + inv.count("#") - inv.count("b")) % 12
    fam = "min" if q.startswith("min") else "dim" if q.startswith(("dim", "hdim")) else \
          "aug" if q.startswith("aug") else "sus" if q.startswith("sus") else "maj"
    return {"root_pc": rpc, "quality": q, "family": fam, "bass_pc": bass, "inv": inv or None}


def family(q: str) -> str:
    return "min" if q.startswith("min") else "dim" if q.startswith(("dim", "hdim")) else \
        "aug" if q.startswith("aug") else "sus" if q.startswith("sus") else "maj"


SUFFIX = {"maj": "", "min": "m", "7": "7", "maj7": "maj7", "min7": "m7", "dim": "dim", "dim7": "dim7",
          "hdim7": "m7b5", "aug": "aug", "sus4": "sus4", "sus2": "sus2", "maj6": "6", "min6": "m6",
          "9": "9", "maj9": "maj9", "min9": "m9", "minmaj7": "m(maj7)"}


def symbol(root_pc: int, quality: str, bass_pc: int | None, spell_key: str, tonic_pc: int | None = None,
           mode: str | None = None) -> str:
    """'B7/D#'. The root is spelled from the key (in minor the raised 7th is a sharp: D#dim, not
    Ebdim) when tonic_pc/mode are given, else from the signature key; a slash bass is spelled as an
    interval above the root, so a chord tone keeps the chord's letter (B7/D#, never B7/Eb)."""
    root = theory.spell_pc(root_pc, tonic_pc, mode or "major") if tonic_pc is not None else theory.pc_name(root_pc, spell_key)
    s = root + SUFFIX.get(quality, quality)
    if bass_pc is not None and bass_pc != root_pc:
        s += "/" + theory.spell_above(root, bass_pc - root_pc, quality)
    return s


# every tone of a chord quality (SheetSage2 vocabulary + the template triads), from its root
TONES = {"maj": [0, 4, 7], "min": [0, 3, 7], "dim": [0, 3, 6], "aug": [0, 4, 8], "7": [0, 4, 7, 10],
         "maj7": [0, 4, 7, 11], "min7": [0, 3, 7, 10], "dim7": [0, 3, 6, 9], "hdim7": [0, 3, 6, 10],
         "sus4": [0, 5, 7], "sus2": [0, 2, 7], "maj6": [0, 4, 7, 9], "min6": [0, 3, 7, 9], "9": [0, 4, 7, 10, 2],
         "maj9": [0, 4, 7, 11, 2], "min9": [0, 3, 7, 10, 2], "minmaj7": [0, 3, 7, 11]}


def chord_tones(c: dict) -> set[int]:
    """Pitch classes a chord claims: its quality's tones plus its slash bass."""
    ivs = TONES.get(c["quality"]) or QUALITIES.get(family(c["quality"])) or [0, 4, 7]
    pcs = {(c["root_pc"] + i) % 12 for i in ivs}
    if c.get("bass_pc") is not None:
        pcs.add(c["bass_pc"] % 12)
    return pcs


def chord_fit(c: dict, tonic_pc: int, mode: str) -> tuple[str, str | None]:
    """('in' | 'raised' | 'borrowed' | 'outside', a plain note or None). 'raised': a minor key's
    raised 6th / 7th (melodic / harmonic minor); 'borrowed': a major key's chord whose every tone is
    in the parallel minor."""
    rel = {(p - tonic_pc) % 12 for p in chord_tones(c)}
    nat = set(theory.MINOR_SCALE if mode == "minor" else theory.MAJOR_SCALE)
    if rel <= nat:
        return "in", None
    if mode == "minor" and rel <= nat | {9, 11}:
        both = {9, 11} <= rel
        which = "raised 6th and 7th (melodic minor)" if both else \
            "raised 7th (harmonic minor)" if 11 in rel else "raised 6th (melodic minor)"
        deg = (c["root_pc"] - tonic_pc) % 12
        if deg == 7 and 11 in rel:
            return "raised", f"V{'7' if c['quality'] == '7' else ''} in a minor key: its 3rd is the {which}"
        return "raised", which
    if mode == "major" and rel <= set(theory.MINOR_SCALE):
        return "borrowed", "borrowed from the parallel minor"
    return "outside", None


def read_lab(path: Path) -> list[tuple[float, float, str]]:
    if not path.exists():
        return []
    out = []
    for l in path.read_text(encoding="utf-8").splitlines():
        p = l.split()
        if len(p) >= 3:
            out.append((float(p[0]), float(p[1]), p[2]))
    return out


def key_relation(a: tuple[int, str], b: tuple[int, str]) -> str:
    (pa, ma), (pb, mb) = a, b
    if pa == pb and ma == mb:
        return "same"
    if ma != mb and ((ma == "major" and (pa - 3) % 12 == pb) or (ma == "minor" and (pa + 3) % 12 == pb)):
        return "relative"
    if pa == pb:
        return "parallel"
    if ma == mb and (pa - pb) % 12 in (5, 7):
        return "fifth"
    return "other"


def between_keys(key: dict, hist_best: dict | None, cents: float) -> list[str]:
    """The two neighbouring keys a recording far off A440 sits between. The note histogram reads
    tuning-corrected chroma, so the sounding tonic lies between its tonic and the next step in the
    direction of the offset; the final key is one of the two whenever it is that tonic or its neighbour."""
    t, mode = key["tonic_pc"], key["mode"]
    step = -1 if cents < 0 else 1
    h = theory.pc_of(hist_best["key"]) if hist_best else None
    pair = sorted({t, h}) if h is not None and (h - t) % 12 in (1, 11) else sorted({t, (t + step) % 12})
    if {0, 11} == set(pair):
        pair = [11, 0]
    name = lambda pc: theory.pc_name(pc, theory.spelling_key(pc, mode)) + " " + mode
    return [name(pc) for pc in pair]


TIE_MARGIN = 0.02   # histogram scores this close are a tie (anthem-mongolia 0.001; the next-closest corpus pair 0.032)


def histogram_tie(keys: list[dict], key: dict) -> list[dict] | None:
    """The note histogram's top two when they tie (within TIE_MARGIN) and the chosen key is one of them:
    then the histogram cannot vote between them, so its 'agreement' with another reader is no evidence.
    Keys a fifth apart share six of seven notes; relative keys share all seven."""
    if len(keys) < 2 or key.get("confidence", 0) <= 0.5:
        return None
    a, b = keys[0], keys[1]
    if a["score"] - b["score"] > TIE_MARGIN:
        return None
    chosen = (key["tonic_pc"], key["mode"])
    if chosen not in ((theory.pc_of(a["key"]), a["mode"]), (theory.pc_of(b["key"]), b["mode"])):
        return None
    name = lambda k: f"{theory.pc_name(theory.pc_of(k['key']), theory.spelling_key(theory.pc_of(k['key']), k['mode']))} {k['mode']}"
    return [{"name": name(a), "score": a["score"]}, {"name": name(b), "score": b["score"]}]


def analyse(inst22: np.ndarray, bass22: np.ndarray | None, sr: int, tuning_c: float, bars: list[dict],
            sections: list[dict], sheetsage_dir: Path | None, *, features=None) -> dict:
    if features is None:
        C, dt = chroma(inst22, sr, tuning_c)
        CB = chroma(bass22, sr, tuning_c)[0] if bass22 is not None else None
    else:
        C, dt, CB = features
    hist = C.sum(axis=1)
    keys = theory.infer_key(hist, top=5)
    best = keys[0] if keys else None
    ss_key = None
    if sheetsage_dir is not None:
        kl = read_lab(sheetsage_dir / "key.lab")
        if kl:
            name, _, mode = kl[0][2].partition(":")
            ss_key = {"name": f"{name} {mode}", "tonic_pc": theory.pc_of(name), "mode": mode}
    rel = None
    if best and ss_key:
        rel = key_relation((theory.pc_of(best["key"]), best["mode"]), (ss_key["tonic_pc"], ss_key["mode"]))
    # final key: when the two readers agree or are relative, prefer SheetSage2's tonic (a model that
    # hears cadences beats a histogram on the relative-key question); otherwise keep the histogram's
    # top two and flag it.
    if ss_key and rel in ("same", "relative", "parallel", "fifth"):
        tonic, mode = ss_key["tonic_pc"], ss_key["mode"]
        by, conf = ("agree" if rel == "same" else f"sheetsage2 ({rel} of histogram)"), (0.85 if rel == "same" else 0.65)
    elif best:
        tonic, mode, by, conf = theory.pc_of(best["key"]), best["mode"], "histogram", 0.5
    else:
        tonic, mode, by, conf = 0, "major", "none", 0.0
    spell = theory.spelling_key(tonic, mode)
    tonic_name = theory.pc_name(tonic, spell)
    key = {"tonic": tonic_name, "tonic_pc": tonic, "mode": mode, "name": f"{tonic_name} {mode}",
           "confidence": conf, "decided_by": by, "spell_as": spell,
           "histogram_top": [{"name": k["name"], "score": k["score"]} for k in keys[:3]],
           "sheetsage2": ss_key["name"] if ss_key else None, "relation": rel}

    # tonality per section
    for s in sections:
        v = segment_chroma(C, dt, s["start"], s["end"])
        per_bar = []
        for b in bars:
            if b["t0"] >= s["start"] - 0.01 and b["t1"] <= s["end"] + 0.01:
                m = match(segment_chroma(C, dt, b["t0"], b["t1"]), top=1)
                if m:
                    per_bar.append(m[0]["cos"])
        chordness = float(np.median(per_bar)) if per_bar else 0.0
        energy = float(v.sum())
        ks = theory.infer_key(v, top=1) if v.sum() > 0 else []
        s["tonality"] = {"chordness": r(chordness, 3), "key_strength": r(ks[0]["score"], 3) if ks else 0.0,
                         "tonal": bool(chordness >= CHORDNESS_MIN and energy > 1e-6)}

    # chord segments: SheetSage2 reader + template reader on the same span
    segs = []
    lab = read_lab(sheetsage_dir / "chord.lab") if sheetsage_dir is not None else []
    model_read = bool(lab)  # taken before `lab` is filled with template placeholders below
    if not lab:  # no model reader: template chords per half bar
        for b in bars:
            mid = (b["t0"] + b["t1"]) / 2
            lab += [(b["t0"], mid, "?"), (mid, b["t1"], "?")]
    raw = []
    for t0, t1, label in lab:
        if t1 - t0 < 0.05:
            continue
        sec = next((s for s in sections if s["start"] - 0.05 <= (t0 + t1) / 2 < s["end"]), None)
        if sec is not None and not sec["tonality"]["tonal"]:
            continue
        if label == "?":
            cands = match(segment_chroma(C, dt, t0, t1), top=1)
            if not cands or cands[0]["cos"] < CHORDNESS_MIN:
                continue
            h = {"root_pc": cands[0]["root_pc"], "quality": cands[0]["quality"],
                 "family": family(cands[0]["quality"]), "bass_pc": cands[0]["root_pc"], "inv": None}
            src = "template"
        else:
            h, src = parse_harte(label), "sheetsage2"
        if h is None:
            continue
        lbl = symbol(h["root_pc"], h["quality"], h["bass_pc"], spell, tonic, mode)
        # merge a held chord the model split at beats; evidence is then read over the whole span
        if raw and raw[-1]["label"] == lbl and abs(raw[-1]["t1"] - t0) < 0.08:
            raw[-1]["t1"] = t1
            continue
        raw.append({"t0": t0, "t1": t1, "label": lbl, "h": h, "src": src, "harte": label})
    merged = []
    starts = np.array([b["t0"] for b in bars]) if bars else np.zeros(0)
    for x in raw:
        t0, t1, h, src = x["t0"], x["t1"], x["h"], x["src"]
        cands = match(segment_chroma(C, dt, t0, t1), segment_chroma(CB, dt, t0, t1) if CB is not None else None, top=3)
        top = cands[0] if cands else None
        full = bool(top and top["root_pc"] == h["root_pc"] and family(top["quality"]) == h["family"])
        root_agree = bool(top and top["root_pc"] == h["root_pc"])
        # bar = the bar the chord is heard in: its start plus 50 ms (a chord placed a hair early
        # belongs to the next bar, not the one it barely overlaps)
        k = int(np.searchsorted(starts, t0 + 0.05, side="right")) - 1
        bar = bars[k]["n"] if 0 <= k < len(bars) and t0 + 0.05 < bars[k]["t1"] + 0.05 else None
        merged.append({
            "t0": r(t0), "t1": r(t1), "bar": bar, "label": x["label"],
            "harte": x["harte"] if src == "sheetsage2" else f"{theory.pc_name(h['root_pc'])}:{h['quality']}",
            "root_pc": h["root_pc"], "quality": h["quality"], "bass_pc": h["bass_pc"],
            "roman": theory.roman(h["root_pc"], h["quality"], tonic, mode),
            "by": src,
            "template_top": _dedupe([{"label": symbol(c["root_pc"], c["quality"], None, spell, tonic, mode), "cos": c["cos"],
                                      "root_pc": c["root_pc"], "quality": c["quality"]} for c in cands]),
            # with one reader there is nothing to agree with: agreement is None, not "full"
            "agree": ("full" if full else "root" if root_agree else "no") if model_read else None,
        })
    # drone gate: a drone with a melody over it is not a chord progression. The readers' chords are kept
    # as data (chords_over_drone) but leave the chart, so no loop and no roman numeral is claimed.
    # the bass register: the bass stem when it carries a real part (within 20 dB of the instrumental
    # sum), else the instrumental sum (a solo fiddle's drone strings are its lowest held notes)
    rms = lambda x: float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x is not None and len(x) else 0.0
    low_src = bass22 if rms(bass22) > 0.1 * rms(inst22) else inst22
    low, ldt = tuning.low_register(low_src, sr, tuning_cents=tuning_c)
    dr = tuning.drone(low, ldt, sections)
    over_drone: list[dict] = []
    if dr.get("is_drone"):
        over_drone, merged = merged, []
        for c in over_drone:
            c["roman"] = None
    # a section of a drone track that holds it: "drone". In a track that moves, a section holding one
    # low note is a "pedal" under chords that keep changing (anime-unravel's last section on Eb): the
    # chords stay, and the note is data
    tag = "drone" if dr.get("is_drone") else "pedal"
    for s in sections:
        if dr.get("pc") is not None and s["id"] in dr.get("sections", []):
            s[tag] = {"pc": dr["pc"], "name": dr["name"], "share": dr["per_section"].get(s["id"])}
    n = len(merged)
    if model_read and n:
        agreement = {"full": r(sum(1 for s in merged if s["agree"] == "full") / n, 3),
                     "root": r(sum(1 for s in merged if s["agree"] in ("full", "root")) / n, 3),
                     "no": sum(1 for s in merged if s["agree"] == "no"), "segments": n}
    else:
        agreement = {"full": None, "root": None, "no": None, "segments": n, "note": "one chord reader only"}
    # third key reader: the chords themselves (duration-weighted chord tones, root counted extra,
    # plus the home-chord tells: first, last and most-held chord). Dragonborn: the model and the note
    # histogram said G, while Bm opened, closed and held 40% of the song.
    if merged:
        ch_hist = np.zeros(12)
        held: dict[str, float] = {}
        for c in merged:
            d = c["t1"] - c["t0"]
            ivs = QUALITIES.get(family(c["quality"]) if family(c["quality"]) in QUALITIES else "maj", [0, 4, 7])
            for iv in ivs:
                ch_hist[(c["root_pc"] + iv) % 12] += d * (1.5 if iv == 0 else 1.0)
            fam = "min" if family(c["quality"]) in ("min", "dim") else "maj"
            held[(c["root_pc"], fam)] = held.get((c["root_pc"], fam), 0.0) + d
        ck = theory.infer_key(ch_hist, top=3)
        home = max(held, key=held.get)
        home_share = held[home] / sum(held.values())
        tells = {"first": (merged[0]["root_pc"], "min" if family(merged[0]["quality"]) in ("min", "dim") else "maj"),
                 "last": (merged[-1]["root_pc"], "min" if family(merged[-1]["quality"]) in ("min", "dim") else "maj"),
                 "most held": home}
        cand = None
        if ck:
            cpc, cmode = theory.pc_of(ck[0]["key"]), ck[0]["mode"]
            # the home chord settles relative-key ties: if it is the relative of the histogram winner, use it
            hpc, hmode = home[0], ("minor" if home[1] == "min" else "major")
            if key_relation((cpc, cmode), (hpc, hmode)) in ("same", "relative"):
                cpc, cmode = hpc, hmode
            cand = (cpc, cmode)
        key["chords_reader"] = {"name": f"{theory.pc_name(cand[0], theory.spelling_key(*cand))} {cand[1]}" if cand else None,
                                "home_chord_share": r(home_share, 2),
                                "tells": {k: f"{theory.pc_name(v[0])}{'m' if v[1] == 'min' else ''}" for k, v in tells.items()}}
        if cand:
            rel_c = key_relation((tonic, mode), cand)
            key["chords_reader"]["relation"] = rel_c
            ss_pc = (ss_key["tonic_pc"], ss_key["mode"]) if ss_key else None
            agree_ss = ss_pc is not None and key_relation(ss_pc, cand) == "same"
            hist_pc = theory.pc_of(best["key"]) if best else None
            # when the note histogram and SheetSage2 already agree on the TONIC, the chords may only
            # settle the mode (Thumper: B agreed, B major held 82% of the time). They may not move
            # the tonic: chords exist only in the tonal sections, and the drops can hammer another
            # note (Dragonborn: drops on G, melodic parts circling Bm).
            tonic_agreed = ss_pc is not None and hist_pc is not None and hist_pc == ss_pc[0]
            strong_tells = home_share >= 0.3 and tells["first"] == home and tells["last"] == home
            if tonic_agreed:
                may_switch = cand[0] == ss_pc[0]
            else:
                may_switch = agree_ss or (hist_pc == cand[0]) or strong_tells
            if rel_c != "same":
                if may_switch:
                    # the chords and their home-chord tells outvote the current pick: switch, and say so
                    key["tool_pick_before_chords"] = key["name"]
                    tonic, mode = cand
                    spell = theory.spelling_key(tonic, mode)
                    tonic_name = theory.pc_name(tonic, spell)
                    key.update({"tonic": tonic_name, "tonic_pc": tonic, "mode": mode, "name": f"{tonic_name} {mode}",
                                "spell_as": spell, "decided_by": "chords (home chord + chord tones)",
                                "confidence": 0.7 if agree_ss else 0.55})
                    for c in merged:
                        c["label"] = symbol(c["root_pc"], c["quality"], c["bass_pc"], spell, tonic, mode)
                        c["roman"] = theory.roman(c["root_pc"], c["quality"], tonic, mode)
                        for t in c["template_top"]:
                            t["label"] = symbol(t["root_pc"], t["quality"], None, spell, tonic, mode)
                else:
                    key["confidence"] = min(key["confidence"], 0.5)
        # how much of the chord time uses only notes of the chosen key's scale: every chord tone counts
        # (the root alone said 100% for folk-tuva while listing C# major, whose E# is not in G# minor)
        fit = {"in": 0.0, "raised": 0.0, "borrowed": 0.0, "outside": 0.0}
        for c in merged:
            kind, why = chord_fit(c, key["tonic_pc"], key["mode"])
            fit[kind] += c["t1"] - c["t0"]
            c["fit"] = kind
            if why:
                c["colour"] = why
        tot = max(1e-9, sum(fit.values()))
        key["chords_in_key_share"] = r(fit["in"] / tot, 2)
        key["chord_fit"] = {k: r(v / tot, 2) for k, v in fit.items()}
    tie = histogram_tie(keys, key)
    if tie:
        # anthem-mongolia: Ab major 0.829 vs Eb major 0.828 was printed as two readers agreeing at 0.85
        key["histogram_tie"] = tie
        cr_same = (key.get("chords_reader") or {}).get("name") == key["name"]
        if key["decided_by"] == "agree":
            key["decided_by"] = "sheetsage2" + (" + chords" if cr_same else "")
        key["decided_by"] += f" (the note histogram ties {tie[0]['name']} {tie[0]['score']:.2f} with {tie[1]['name']} {tie[1]['score']:.2f})"
        key["confidence"] = min(key["confidence"], 0.7 if cr_same else 0.6)
    if dr.get("pc") is not None:   # drone notes spelled from the key (fiddle-stepp in Db: Db, not C#)
        dr["name"] = theory.spell_pc(dr["pc"], key["tonic_pc"], key["mode"])
        dr["fifth"] = theory.spell_pc(dr["pc"] + 7, key["tonic_pc"], key["mode"])
        if dr.get("moves_to"):
            dr["moves_to"] = theory.spell_pc(theory.pc_of(dr["moves_to"]), key["tonic_pc"], key["mode"])
        for s in sections:
            for tag in ("drone", "pedal"):
                if s.get(tag):
                    s[tag]["name"] = dr["name"]
    if dr.get("is_drone"):
        # the major/minor label is a reader's guess on music that does not move between chords
        text = f"drone on {dr['name']}~" + (f" with its fifth {dr['fifth']}" if dr.get("fifth_share", 0) >= 0.15 else "") \
            + (f" (moves to {dr['moves_to']})" if dr.get("moves_to") else "")
        dr["text"] = text
        key.update({"functional": False, "centre": dr["name"], "confidence": min(key["confidence"], 0.5), "drone": text})
    elif not any(s["tonality"]["tonal"] for s in sections):
        key.update({"name": "none (no tonal centre)", "confidence": 0.0, "decided_by": "tonality gate: no tonal sections"})
    sp = tuning.speed_flag(tuning_c)
    if sp and key["confidence"] > 0:
        key["between"] = between_keys(key, best, tuning_c)
        key["confidence"] = min(key["confidence"], 0.5)
    return {"key": key, "chords": merged, "chords_over_drone": over_drone, "drone": dr, "readers": ["sheetsage2", "chroma-template"] if model_read else ["chroma-template"],
            "agreement": agreement,
            "chroma_hist": [r(x / (hist.sum() or 1), 4) for x in hist]}
