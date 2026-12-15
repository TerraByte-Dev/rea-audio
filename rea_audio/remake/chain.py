"""The rebuild chain: put a measured medium on a clean recording.

`medium.analyse()` says what a carrier did to a recording (band, tilt, floor, hum, crackle, wow,
level control). `build()` turns those numbers into an ordered list of steps (chain.json, format
`chain/1`), and `apply()` runs the steps on any clean WAV with numpy/scipy only: "make my clean
recording sound like that 1925 78 / that 1937 radio report".

    out/<slug>/remake/chain.json     the steps, each with its parameters and the descriptor it came from
    <your>.as-<slug>.wav             your recording through the chain
    <your>.as-<slug>.chain.json      what apply() actually did (solved filter corners, gains, counts)

Rules:
- A step exists only when its descriptor was MEASURED on the target. No crackle is invented for a
  recording with none; no wow for one where none was detected. What was left out, and why, is in
  `omitted`.
- Steps that depend on the input are ADAPTIVE: the band-limit, tilt and compression steps carry the
  target's measured value (a -20 dB edge, a passband tilt, a crest factor) and `apply()` solves the
  filter that brings THIS input to it, because a filter corner that is right for one source is wrong
  for a brighter one. The solved values are in the apply report.
- Noise, hum, crackle and tones are added at the target's absolute levels after the programme has
  been set to the target's programme level, so the signal-to-noise ratio is the target's.
- This rebuilds the carrier, not the performance: it does not change notes, timing or timbre beyond
  what the carrier's band, colour and noise do. The room step is off unless asked for (a room belongs to
  the performance).
- A mono carrier folds to mono; the width a remaster added on top is the opt-in `widen` step.
- Two chains: `steps` rebuilds THIS COPY as measured (a restored 78 is a clean band-pass); `as_carrier~`
  rebuilds the carrier the reading names, filling what the restorer removed (surface noise, crackle, a
  turning disc's swish, wow) with typical values for that carrier, every one marked `archetype`: inferred,
  not measured.

Step order is signal order: mono -> room -> band-limit -> resonance -> tilt -> compress -> saturate ->
level -> wow/flutter -> hum -> sprocket -> noise bed -> crackle -> tones -> widen -> limit -> ceiling ->
resample -> bit-crush -> guard.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .. import medium as M
from ..util import SR, log, r, read_json, write_json, write_wav

FORMAT = "chain/1"
VERSION = 1
OPS = ("mono", "room", "bandlimit", "resonance", "tilt", "compress", "saturate", "level", "wow_flutter", "hum",
       "sprocket", "noise_bed", "crackle", "tones", "widen", "limit", "ceiling", "resample", "bitcrush", "guard")
CRACKLE_MIN_RATE = 0.1        # clicks/s: under this a handful of stray transients is not a crackle layer
CARRIER_EDGE_DB_PER_OCT = 18.0  # a top edge this steep, or under 12 kHz, is a carrier's; gentler and higher is the mix's
CARRIER_TOP_HZ = 12000.0
LOUD_MASTER_LUFS = -11.0        # louder than this, and limited: the loudness-war master the `limit` step rebuilds
# typical values for a carrier whose copy was restored (as_carrier~): NOT measured, every step says so.
# snr_db = surface noise under the programme; crackle = clicks/s and their p50 size under the programme level;
# rotation = once-around swish of the surface noise; wow = zero-to-peak % at the rotation rate. Click sizes are
# as the analyser counts them (peak after its 1.5 kHz high-pass): radio-hindenburg's real crackle sits 3 dB under
# its programme RMS (p50), so a 78's is set 3-4 dB under.
ARCHETYPES = {
    "acoustic_78": {"snr_db": 30.0, "noise_top_hz": 9000.0, "crackle_per_s": 3.0, "crackle_under_db": 3.0,
                    "rotation_hz": 1.30, "swish_db": 1.5, "wow_pct": 0.15},
    "electrical_78": {"snr_db": 34.0, "noise_top_hz": 10000.0, "crackle_per_s": 2.0, "crackle_under_db": 4.0,
                      "rotation_hz": 1.30, "swish_db": 1.2, "wow_pct": 0.12},
    "transcription_disc": {"snr_db": 40.0, "noise_top_hz": 10000.0, "crackle_per_s": 0.8, "crackle_under_db": 4.0,
                           "rotation_hz": 1.30, "swish_db": 1.0, "wow_pct": 0.10},
    "am_broadcast": {"snr_db": 40.0, "noise_top_hz": 5000.0},
    "film_tv": {"snr_db": 38.0, "noise_top_hz": 8000.0, "sprocket_fps": 24.0, "sprocket_under_db": 40.0},
    "tape": {"snr_db": 55.0, "noise_top_hz": 16000.0, "wow_pct": 0.06, "wow_hz": 0.8},
    "vinyl": {"snr_db": 60.0, "noise_top_hz": 16000.0, "crackle_per_s": 0.5, "crackle_under_db": 10.0,
              "rotation_hz": 0.5556, "swish_db": 0.5, "wow_pct": 0.08},
}


# -------------------------------------------------------------------------------------- build

def _carrier(medium: dict) -> str | None:
    """The carrier the reading puts first, or None when it found no carrier-specific evidence."""
    rd = medium.get("reading") or {}
    c = rd.get("candidates") or []
    if not c or rd.get("no_carrier~") or "no carrier-specific evidence" in (rd.get("summary~") or ""):
        return None
    return c[0]["key"]


def build(medium: dict, name: str | None = None, room: bool = False, kind: str | None = None) -> dict:
    """Descriptors (a `medium/1` block) -> an ordered chain (`chain/1`) with its `as_carrier~` variant.
    kind (song / speech / sfx) defaults to medium["kind"]: a sound effect's clicks are the sound itself."""
    if "bandwidth" not in medium:
        raise ValueError("medium block has no descriptors (" + str(medium.get("why", "not measurable")) + ")")
    bw, fl, hum, ck, rot = medium["bandwidth"], medium["floor"], medium["hum"], medium["clicks"], medium["rotation"]
    st, wf, dg, dyn, clip, lvl = (medium[k] for k in ("stereo", "wow_flutter", "digital", "dynamics", "clipping", "level"))
    kind = kind or medium.get("kind")
    carrier = _carrier(medium)
    mono_carrier = carrier in M.MONO_CARRIERS
    steps: list[dict] = []
    omitted: list[dict] = []

    def step(op, params, src, note=None, enabled=True, adaptive=False):
        d = {"op": op, "enabled": enabled, "params": params, "from": src}
        if adaptive:
            d["adaptive"] = True
        if note:
            d["note"] = note
        steps.append(d)

    def omit(op, why):
        omitted.append({"op": op, "why": why})

    # mono
    if st["reading"] in ("mono", "near-mono", "one channel only"):
        step("mono", {}, f"stereo.reading = {st['reading']} (side {st['side_mid_db']} dB under mid)")
    elif st["reading"] == "one source on two channels~" and mono_carrier:
        step("mono", {}, f"stereo.reading = {st['reading']}; the carrier read ({carrier}~) is mono",
             note="the carrier was mono; the width on this copy was added after it (the opt-in `widen` step)")
    elif st["reading"] == "one source on two channels~":
        step("mono", {}, f"stereo.reading = {st['reading']}", enabled=False,
             note="the target's channels differ but read as one source: enable to fold to mono like the carrier under the widening")
    else:
        omit("mono", "target is stereo")
    # room
    rm = medium.get("room", {})
    if rm.get("measurable"):
        step("room", {"rt60_s": rm["rt60_s~"], "wet_db": -12.0}, f"room.rt60_s~ = {rm['rt60_s~']} (upper bound)",
             enabled=bool(room), note="off by default: a room belongs to the performance, not the carrier")
    else:
        omit("room", rm.get("why", "not measured"))
    # band-limit
    p = {"low_20db_hz": bw["low_20db_hz"], "low_3db_hz": bw["low_3db_hz"], "high_3db_hz": bw["high_3db_hz"],
         "high_20db_hz": bw["high_20db_hz"],
         "low_order": _order(bw.get("low_slope_db_per_oct")), "high_order": _order(bw.get("high_slope_db_per_oct"))}
    # an edge is the carrier's when it is steep or narrow; a gentle fall high up (a modern mix's tilt) or low
    # down is the source's own spectrum, and copying it would only dull the input
    dropped = []
    if p["high_20db_hz"] and p["high_20db_hz"] >= CARRIER_TOP_HZ and (bw.get("high_slope_db_per_oct") or 0) < CARRIER_EDGE_DB_PER_OCT:
        dropped.append(f"top {p['high_20db_hz']:.0f} Hz at {bw.get('high_slope_db_per_oct')} dB/oct")
        p["high_20db_hz"] = p["high_3db_hz"] = None
    if p["low_20db_hz"] and p["low_20db_hz"] < 50 and (bw.get("low_slope_db_per_oct") or 0) < CARRIER_EDGE_DB_PER_OCT:
        dropped.append(f"bottom {p['low_20db_hz']:.0f} Hz at {bw.get('low_slope_db_per_oct')} dB/oct")
        p["low_20db_hz"] = p["low_3db_hz"] = None
    # the reading names no band-limiting carrier (modern digital, no carrier-specific mark, or the stated date rules every
    # old one out): a gentle edge is the music's own fall, wherever it sits (folk-tuva: 7.6 dB/oct to 6.3 kHz, 2017)
    gentle = lambda sl, dr: (sl or 0) < CARRIER_EDGE_DB_PER_OCT and (dr is None or dr < CARRIER_EDGE_DB_PER_OCT)  # noqa: E731
    if carrier in (None, "modern_digital") and p["high_20db_hz"] and gentle(bw.get("high_slope_db_per_oct"), bw.get("top_octave_drop_db")):
        dropped.append(f"top {p['high_20db_hz']:.0f} Hz at {bw.get('high_slope_db_per_oct')} dB/oct, and no band-limiting carrier is named")
        p["high_20db_hz"] = p["high_3db_hz"] = None
    if carrier in (None, "modern_digital") and p["low_20db_hz"] and gentle(bw.get("low_slope_db_per_oct"), None):
        dropped.append(f"bottom {p['low_20db_hz']:.0f} Hz at {bw.get('low_slope_db_per_oct')} dB/oct, and no band-limiting carrier is named")
        p["low_20db_hz"] = p["low_3db_hz"] = None
    if p["low_20db_hz"] or p["high_20db_hz"]:
        step("bandlimit", p, "bandwidth.*: the target programme's -3 / -20 dB edges and slopes", adaptive=True,
             note="apply() solves Butterworth corners (and picks the order, 6 dB/oct each) so that THIS input "
                  "ends at the target's -20 dB edges with the -3 dB edges as near as an order allows; low_order / "
                  "high_order are the target's measured slopes, kept for reference"
                  + (f". Left alone as the mix's own spectrum, not a carrier edge: {'; '.join(dropped)}" if dropped else ""))
    elif dropped:
        omit("bandlimit", "the band edges are gentle and wide (" + "; ".join(dropped) + f", under {CARRIER_EDGE_DB_PER_OCT:.0f} "
             "dB/oct): the mix's own spectrum, not a carrier's")
    else:
        omit("bandlimit", "the target programme reaches both ends of the file")
    col = medium.get("colour") or {}
    if col.get("measurable") and col.get("curve"):
        on = bool(carrier in M.DISCS or (kind == "speech" and carrier in M.OLD))
        sp_ref = col.get("reference") == "speech_ltass" or str(col.get("method") or "").startswith("speech long-term")
        step("resonance", {"curve": col["curve"], "max_db": 12.0, **({"reference": "speech_ltass"} if sp_ref else {})},
             f"colour: {col.get('method')} (range {col.get('range_db')} dB, from {', '.join(col.get('sources') or [])})",
             enabled=on, note=("the carrier's colour inside its band (" + ("on: the carrier read is "
                               f"{carrier}~" if on else "off: no disc carrier read, so the shape is more likely the mix's "
                               "or the performer's; enable to copy it anyway") + "). " + str(col.get("attributed~") or "")))
    else:
        omit("resonance", col.get("why") or "colour not measured")
    if bw.get("passband_tilt_db_per_oct") is not None and (p["low_20db_hz"] or p["high_20db_hz"]):
        step("tilt", {"passband_tilt_db_per_oct": bw["passband_tilt_db_per_oct"], "max_change_db_per_oct": 4.0},
             "bandwidth.passband_tilt_db_per_oct", adaptive=True, enabled=False,
             note="off by default: tilts the input's passband to the target's (third-octave levels: pink noise = 0). "
                  "A recording's tilt is part carrier and part performer, and this step cannot tell them apart, so "
                  "it would push the target performer's tone onto your source. Enable it to match tone as well.")
    else:
        omit("tilt", "no band-limit on the target, so its tilt is the mix's, not a carrier's")
    # dynamics
    if dyn.get("crest_short_db") is not None:
        step("compress", {"crest_short_db": dyn["crest_short_db"], "ratio": 6.0, "time_ms": 5.0},
             f"dynamics.crest_short_db = {dyn['crest_short_db']}", adaptive=True,
             note="only ever reduces dynamics: an input already at or under the target crest passes untouched")
    if clip["reading"] != "not clipped":
        step("saturate", {"near_peak_share": clip["near_peak_share"]},
             f"clipping: {clip['near_peak_share'] * 100:.2f}% of samples within 1 dB of the peak", adaptive=True)
    else:
        omit("saturate", "target is not clipped" + ("; level-dependent distortion of a voice is the speech layer's reading "
                                                    "(Overload~ in AUDIO.md), not rebuilt here" if kind == "speech" else
                                                    "; harmonic distortion below clipping is not measured"))
    step("level", {"programme_rms_dbfs": lvl["programme_rms_dbfs"]}, "level.programme_rms_dbfs",
         note="sets the programme level so the absolute noise / hum / crackle levels below give the target's ratios")
    # wow / flutter
    wp = {}
    if wf.get("measurable"):
        for k in ("wow", "flutter"):
            if wf[k]["detected"]:
                wp[k] = {"depth_pct": wf[k]["line_depth_pct"], "rate_hz": wf[k]["line_hz"]}
    for t in wf.get("reference_tones", []):
        if t.get("detected") and "wow" not in wp:
            wp["wow"] = {"depth_pct": t["line_depth_pct"], "rate_hz": t["line_hz"], "from": t["source"]}
    if wp:
        step("wow_flutter", wp, "wow_flutter: periodic pitch modulation lines (zero-to-peak %)")
    else:
        omit("wow_flutter", wf.get("why") or "no periodic pitch modulation stood clear of the performer's own pitch movement")
    # hum
    if hum.get("present"):
        step("hum", {"lines": [{"hz": q["hz"], "dbfs": q["dbfs"]} for q in hum["lines"]]},
             f"hum: {hum['mains_hz']} Hz, {hum['harmonics']} harmonic(s), {hum['level_dbfs']} dBFS"
             + (f", at {hum.get('fundamental_hz')} Hz ({hum.get('offset_pct'):+.1f}%)" if hum.get("speed_error_pct~") is not None else ""))
    else:
        omit("hum", hum.get("why", "none"))
    spk = medium.get("sprocket") or {}
    if spk.get("detected"):
        step("sprocket", {"lines": [{"hz": q["hz"], "dbfs": q["dbfs"]} for q in spk.get("lines", []) if q["prominence_db"] >= 6]},
             f"sprocket: {spk.get('frame_rate_hz')} fps, {spk.get('gauge~')}, {spk.get('level_dbfs')} dBFS",
             note="the buzz of the film's perforations passing the sound head, at the measured lines")
    else:
        omit("sprocket", spk.get("why") or "no film perforation series")
    # noise bed
    if fl.get("measurable"):
        table = [[c, v] for c, v in fl["third_octave_dbfs"] if v > -140]
        mod = None
        if rot.get("detected") and rot.get("from") == "noise envelope":
            mod = {"rate_hz": rot["hz"], "depth_db": rot["envelope"]["depth_db"]}
        params = {"third_octave_dbfs": table, "level_dbfs": fl["level_dbfs"], "rotation": mod}
        if fl.get("exposed"):
            step("noise_bed", params, f"floor: {fl['level_dbfs']} dBFS, tilt {fl['tilt_db_per_oct']} dB/oct, shaped per third octave")
        else:
            step("noise_bed", params, f"floor (UPPER BOUND): {fl['level_dbfs']} dBFS", enabled=False,
                 note="the target's programme never exposed its floor, so this spectrum is the quietest programme, "
                      "not noise. Off by default; enable only to hear the upper bound.")
    else:
        omit("noise_bed", fl.get("why", "no measurable floor"))
    # crackle
    rd0 = medium.get("reading") or {}
    if ck["rate_per_s"] >= CRACKLE_MIN_RATE and ck.get("peak_dbfs"):
        pk = ck["peak_dbfs"]
        off_why = ("the clicks are the sound, not the carrier: a sound made of sharp grains (gravel, glass, static) counts "
                   "its own grains as clicks" if kind == "sfx" else
                   "the ticks read as the performance's own transients, not a disc surface (see the reading)"
                   if rd0.get("clicks_carrier~") is False else None)
        step("crackle", {"rate_per_s": ck.get("rate_est_per_s~") or ck["rate_per_s"], "counted_per_s": ck["rate_per_s"],
                         "peak_dbfs_p50": pk["p50"], "peak_dbfs_p90": pk["p90"],
                         "peak_dbfs_max": pk["max"], "width_ms": ck.get("width_ms_p50"),
                         "cutoff_hz": fl.get("noise_ceiling_hz") or dg.get("ceiling_hz") or 16000.0,
                         "rotation_hz": rot["hz"] if rot.get("detected") and rot.get("from") == "click train" else None},
             f"clicks: {ck['rate_per_s']}/s counted; ~{ck.get('rate_est_per_s~')}/s once the share of time a click "
             f"that size could be seen ({ck.get('detectable_share')}) is allowed for",
             enabled=off_why is None, note=off_why)
    else:
        omit("crackle", f"{ck['rate_per_s']} clicks/s on the target: under {CRACKLE_MIN_RATE}/s is stray transients, not a crackle layer")
    # steady tones
    if medium.get("tones"):
        step("tones", {"lines": [{"hz": t["hz"], "dbfs": t["dbfs"]} for t in medium["tones"]]},
             "tones: " + ", ".join(f"{t['hz']:.0f} Hz" + (f" ({t['label~']}~)" if t.get("label~") else "") for t in medium["tones"]))
    if st["reading"] == "one source on two channels~":
        step("widen", {"side_mid_db": st.get("side_mid_db"), "lag_ms": st.get("lag_ms")},
             f"stereo: side {st.get('side_mid_db')} dB under mid, coherence {st.get('coherence')}", enabled=False,
             note="the remaster's width (pseudo-stereo), not the carrier's: enable to copy this copy's decorrelation too")
    if dyn.get("lufs_i") is not None and dyn["lufs_i"] >= LOUD_MASTER_LUFS and clip["reading"] != "not clipped":
        step("limit", {"lufs_i": dyn["lufs_i"], "plr_db": dyn.get("plr_db"), "ceiling_dbfs": -0.1,
                       "true_peak_ceiling_dbtp": None, "lookahead_ms": 1.5, "release_ms": 60.0},
             f"dynamics: {dyn['lufs_i']} LUFS-I, true peak {dyn.get('true_peak_dbtp')} dBTP (PLR {dyn.get('plr_db')} dB): "
             "a loudness-war master", adaptive=True,
             note="lookahead brickwall: raises the input to the target's integrated loudness and holds every peak under "
                  "the ceiling. Set true_peak_ceiling_dbtp (e.g. -1.0) for a streaming-safe copy; the target's own PLR "
                  "is kept for reference")
    else:
        omit("limit", "not a loud limited master" if dyn.get("lufs_i") is None or dyn["lufs_i"] < LOUD_MASTER_LUFS
             else "the target is not limited")
    # transfer ceiling / digital traces
    ce = dg.get("ceiling_hz")
    if ce and dg.get("cliff") and ce < 18000:
        step("ceiling", {"hz": ce, "order": 16}, f"digital.ceiling_hz = {ce} (cliff, {dg.get('cliff_drop_db')} dB)",
             note="everything, noise included, stops here: the transfer's or encoder's own low-pass")
    else:
        omit("ceiling", "no cliff under 18 kHz")
    if dg.get("prior_rate_hz~"):
        step("resample", {"rate_hz": dg["prior_rate_hz~"]}, f"digital.prior_rate_hz~ = {dg['prior_rate_hz~']}")
    bits = dg["bits_used"] if (dg.get("bits_used") or 16) < 16 else dg.get("bits_effective~")
    if bits:
        step("bitcrush", {"bits": int(bits)}, f"digital: {bits} bits in use")
    step("guard", {"peak_dbfs": -0.1}, "safety, not a descriptor",
         note="scales the whole result down only if it would clip; ratios are kept")
    rd = medium.get("reading") or {}
    out = {"format": FORMAT, "version": VERSION,
           "target": {"name": name, "reading~": rd.get("summary~"), "duration_s": medium.get("duration_s"),
                      "medium_format": medium.get("format"), "carrier~": carrier, "kind": kind},
           "steps": steps, "omitted": omitted,
           "note": "Rebuilds the carrier measured on the target, not the performance. Steps marked adaptive are "
                   "solved against the input by apply(). `steps` is this copy as measured; `as_carrier~` is the "
                   "carrier the reading names, with typical values where the copy was restored."}
    out["as_carrier~"] = as_carrier(out, medium, carrier)
    return out


def as_carrier(chain: dict, medium: dict, carrier: str | None) -> dict:
    """The `as_carrier~` variant: the copy's measured steps, plus what a restorer takes out, at typical values for
    the carrier the reading names (ARCHETYPES). Inferred: every filled-in step carries `archetype: true`."""
    import copy
    if carrier not in ARCHETYPES:
        return {"inferred": True, "available": False,
                "why": "no old carrier read" if carrier is None else f"{carrier} has no archetype: the copy is the carrier"}
    a = ARCHETYPES[carrier]
    lvl = float(medium["level"]["programme_rms_dbfs"])
    src = f"archetype~ for {carrier}: typical values, not measured on the target"
    steps = [copy.deepcopy(s) for s in chain["steps"] if s["op"] not in ("widen",)]
    by = {s["op"]: s for s in steps}
    filled = []

    def put(op, params, note, before):
        st_ = {"op": op, "enabled": True, "params": params, "from": src, "archetype": True, "note": note}
        if op in by:
            by[op].update(st_)
            return
        idx = next((i for i, s in enumerate(steps) if s["op"] in before), len(steps) - 1)
        steps.insert(idx, st_)
        by[op] = st_
        filled.append(op)

    for op in ("mono", "resonance"):
        if op in by:
            by[op]["enabled"] = True
    if "mono" not in by and carrier in M.MONO_CARRIERS:
        steps.insert(0, {"op": "mono", "enabled": True, "params": {}, "from": f"the carrier read ({carrier}~) is mono"})
    nb = by.get("noise_bed")
    fl = medium.get("floor") or {}
    if not (nb and nb.get("enabled", True) and fl.get("exposed") and (fl.get("snr_db") or 99) <= a["snr_db"] + 6):
        lvl_n = lvl - a["snr_db"]
        top = a["noise_top_hz"]
        cs = [c for c in M.THIRD_FC if 40 <= c <= 16000]
        dens = [(-24 * math.log2(150 / c) if c < 150 else 0.0) + (-24 * math.log2(c / top) if c > top else 0.0) for c in cs]
        bwid = [c * (2 ** (1 / 6) - 2 ** (-1 / 6)) for c in cs]
        tot = 10 * math.log10(sum(10 ** (d / 10) * b for d, b in zip(dens, bwid)))
        table = [[c, r(lvl_n - tot + d + 10 * math.log10(b), 1)] for c, d, b in zip(cs, dens, bwid)]
        rotm = {"rate_hz": a["rotation_hz"], "depth_db": a["swish_db"]} if a.get("rotation_hz") else None
        put("noise_bed", {"third_octave_dbfs": table, "level_dbfs": r(lvl_n, 1), "rotation": rotm},
            f"surface / line noise {a['snr_db']:.0f} dB under the programme"
            + (f", swishing {a['swish_db']} dB once a turn ({a['rotation_hz']} Hz)" if rotm else ""),
            ("crackle", "tones", "widen", "limit", "ceiling", "resample", "bitcrush", "guard"))
    if a.get("crackle_per_s") and not (by.get("crackle") and by["crackle"].get("enabled", True)):
        p50 = lvl - a["crackle_under_db"]
        put("crackle", {"rate_per_s": a["crackle_per_s"], "counted_per_s": None, "peak_dbfs_p50": r(p50, 1),
                        "peak_dbfs_p90": r(p50 + 8, 1), "peak_dbfs_max": r(min(p50 + 16, -1.0), 1), "width_ms": 0.3,
                        "cutoff_hz": 12000.0, "rotation_hz": a.get("rotation_hz")},
            f"{a['crackle_per_s']} clicks/s around {a['crackle_under_db']:.0f} dB under the programme",
            ("tones", "widen", "limit", "ceiling", "resample", "bitcrush", "guard"))
    if a.get("wow_pct") and "wow_flutter" not in by:
        put("wow_flutter", {"wow": {"depth_pct": a["wow_pct"], "rate_hz": a.get("rotation_hz") or a.get("wow_hz") or 1.0}},
            f"wow {a['wow_pct']}% at {a.get('rotation_hz') or a.get('wow_hz')} Hz",
            ("hum", "sprocket", "noise_bed", "crackle", "tones", "widen", "limit", "ceiling", "resample", "bitcrush", "guard"))
    if a.get("sprocket_fps") and "sprocket" not in by:
        F = a["sprocket_fps"]
        under = a["sprocket_under_db"]
        put("sprocket", {"lines": [{"hz": F * k, "dbfs": r(lvl - under - d, 1)} for k, d in ((1, 15), (2, 12), (3, 12), (4, 0))]},
            f"35 mm perforation buzz at {F:g} fps, {under:.0f} dB under the programme",
            ("noise_bed", "crackle", "tones", "widen", "limit", "ceiling", "resample", "bitcrush", "guard"))
    return {"inferred": True, "available": True, "carrier~": carrier, "label": M.CANDIDATES[carrier][0], "steps": steps,
            "filled": [s["op"] for s in steps if s.get("archetype")],
            "note": "The carrier the reading names, not this copy: the measured steps are kept, and what a restorer "
                    "takes out is put back at typical values for the carrier (steps marked archetype). Inferred."}


def variant(chain: dict, which: str = "copy") -> dict:
    """`copy` -> the chain as measured; `carrier` -> its as_carrier~ variant as a runnable chain/1 dict."""
    if which in ("copy", "as-this-copy", None):
        return chain
    v = chain.get("as_carrier~") or {}
    if not v.get("available"):
        raise ValueError("no as-carrier chain: " + str(v.get("why") or "not built (an older chain.json)"))
    return {"format": chain["format"], "version": chain.get("version"), "target": dict(chain.get("target") or {}, variant="as-carrier~"),
            "steps": v["steps"], "omitted": []}


def _order(slope: float | None) -> int:
    """Butterworth order from a measured edge slope (6 dB/oct per order), 1..8."""
    return int(np.clip(round((slope or 12.0) / 6.0), 1, 8))


# ---------------------------------------------------------------------------- spectrum solver

def _programme_spectrum(mono: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, dict]:
    P = M._stft_power(mono, M.NFFT, M.HOP)
    lv = M._levels(P, mono[:, None])
    freqs = np.fft.rfftfreq(M.NFFT, 1 / sr)
    fc, tl = M.third_octave(freqs, P[lv["prog"]].mean(axis=0))
    return fc, M._dbv(tl), lv


def _bw_db(f: np.ndarray, fc: float | None, n: int, kind: str) -> np.ndarray:
    if not fc:
        return np.zeros_like(f)
    x = (f / fc) if kind == "lp" else (fc / f)
    return -10 * np.log10(1 + x ** (2 * n))


def _tilt_db(f: np.ndarray, slope: float, pivot: float, lim: float = 12.0) -> np.ndarray:
    return np.clip(slope * np.log2(np.maximum(f, 1.0) / pivot), -lim, lim)


def _measure_tilt(fc: np.ndarray, tdb: np.ndarray, lo: float | None, hi: float | None) -> float | None:
    lo, hi = lo or fc[0], hi or fc[-1]
    m = (fc >= lo * 1.26) & (fc <= hi / 1.26) & (tdb > -150)
    return float(np.polyfit(np.log2(fc[m]), tdb[m], 1)[0]) if m.sum() >= 4 else None


def solve_shape(fc: np.ndarray, tdb: np.ndarray, band: dict | None, tilt: dict | None) -> dict:
    """Find the high-pass / low-pass corners and the tilt that bring a third-octave programme spectrum
    to the target's edges, using the analyser's own edge definition (medium.spectrum_edges). Works on
    the 30-odd band levels only, so it costs nothing; apply() then filters the audio once."""
    band = band or {}
    tgt_hi, tgt_lo = band.get("high_20db_hz"), band.get("low_20db_hz")
    n_hi, n_lo = int(band.get("high_order") or 2), int(band.get("low_order") or 2)
    sol = {"lp_hz": None, "hp_hz": None, "lp_order": n_hi, "hp_order": n_lo, "tilt_db_per_oct": 0.0, "pivot_hz": 1000.0}
    pivot = math.sqrt((tgt_lo or 100.0) * (tgt_hi or 8000.0))
    sol["pivot_hz"] = pivot

    def shaped():
        return (tdb + _bw_db(fc, sol["lp_hz"], sol["lp_order"], "lp") + _bw_db(fc, sol["hp_hz"], sol["hp_order"], "hp")
                + _tilt_db(fc, sol["tilt_db_per_oct"], pivot))

    def edge(key):
        return M.spectrum_edges(fc, shaped())[key]

    def bisect(which, target):
        key = "lp_hz" if which == "hi" else "hp_hz"
        ek = "high_20db_hz" if which == "hi" else "low_20db_hz"
        # the measured edge rises with the corner for both filters
        a, b = math.log(target / 8), math.log(target * 4)
        sol[key] = math.exp(b if which == "hi" else a)       # filter as far out of the way as it goes
        e = edge(ek)
        if which == "hi" and e is not None and e <= target * 1.03:
            sol[key] = None                                  # the input already ends at or under the target
            return
        if which == "lo" and e is not None and e >= target / 1.03:
            sol[key] = None
            return
        for _ in range(28):
            mid = (a + b) / 2
            sol[key] = math.exp(mid)
            e = edge(ek)
            if which == "hi":
                e = e if e is not None else 1e9
                a, b = (mid, b) if e < target else (a, mid)
            else:
                e = e if e is not None else 0.0
                a, b = (mid, b) if e < target else (a, mid)
        sol[key] = math.exp((a + b) / 2)

    def best_order(which, target, target3):
        """The order whose solved filter also lands the -3 dB edge nearest the target's."""
        ok, e3 = ("lp_order", "high_3db_hz") if which == "hi" else ("hp_order", "low_3db_hz")
        e20 = "high_20db_hz" if which == "hi" else "low_20db_hz"
        key = "lp_hz" if which == "hi" else "hp_hz"
        if not target3:
            bisect(which, target)
            return
        trials = []
        for n in range(1, 9):
            sol[ok] = n
            bisect(which, target)
            got, got20 = edge(e3), edge(e20)
            miss = sol[key] is not None and (got20 is None or abs(math.log2(got20 / target)) > 0.08)
            trials.append((miss, abs(math.log2(got / target3)) if got else 9.0, n, sol[key]))
        _, _, sol[ok], sol[key] = min(trials)

    for it in range(3):
        if tgt_hi:
            best_order("hi", tgt_hi, band.get("high_3db_hz")) if it == 0 else bisect("hi", tgt_hi)
        if tgt_lo:
            best_order("lo", tgt_lo, band.get("low_3db_hz")) if it == 0 else bisect("lo", tgt_lo)
        if tilt and tilt.get("passband_tilt_db_per_oct") is not None:
            sol["tilt_db_per_oct"] = 0.0
            have = _measure_tilt(fc, shaped(), tgt_lo, tgt_hi)
            if have is not None:
                lim = float(tilt.get("max_change_db_per_oct", 4.0))
                d = float(np.clip(tilt["passband_tilt_db_per_oct"] - have, -lim, lim))
                sol["tilt_db_per_oct"] = d if abs(d) >= 0.3 else 0.0
    e = M.spectrum_edges(fc, shaped())
    sol["predicted"] = {k: (r(v, 0) if v else None) for k, v in e.items() if k != "reference_db"}
    for k in ("lp_hz", "hp_hz", "pivot_hz"):
        sol[k] = r(sol[k], 1) if sol[k] else None
    sol["tilt_db_per_oct"] = r(sol["tilt_db_per_oct"], 2)
    return sol


# ---------------------------------------------------------------------------------- the steps

def _crest_short(mono: np.ndarray, sr: int) -> float | None:
    bn = int(0.4 * sr)
    nb = len(mono) // bn
    if nb < 4:
        return None
    b = mono[: nb * bn].reshape(nb, bn)
    br = np.sqrt(np.mean(b.astype(np.float64) ** 2, axis=1))
    ok = br > 10 ** (-60 / 20)
    if ok.sum() < 4:
        return None
    return float(np.median(20 * np.log10(np.abs(b[ok]).max(axis=1) / br[ok])))


def _compress(x: np.ndarray, sr: int, target: float, ratio: float, time_ms: float) -> tuple[np.ndarray, dict]:
    from scipy.signal import lfilter
    mono = x.mean(axis=1)
    have = _crest_short(mono, sr)
    if have is None or have <= target + 1.0:
        return x, {"applied": False, "input_crest_short_db": r(have, 1) if have is not None else None,
                   "why": "input is already at, under or within 1 dB of the target crest"}
    from scipy.ndimage import maximum_filter1d
    a = math.exp(-1.0 / (time_ms / 1000 * sr))
    # hold the peak for 12 ms before smoothing: a bare 5 ms follower rides the waveform of a voice's low
    # partials, and the gain ripple it makes reads as clicks (speech-fdr: 7 clicks/s added)
    held = maximum_filter1d(np.abs(x).max(axis=1).astype(np.float64), size=int(0.012 * sr))
    env = lfilter([1 - a], [1, -a], held)
    env_db = 20 * np.log10(np.maximum(env, 1e-6))
    # crest against threshold is not monotonic (a threshold under everything is only a gain change),
    # so scan and keep the threshold that lands nearest the target
    best = None
    # never deeper than 30 dB under the loudest peak: a threshold down in the pauses squeezes the noise and
    # pumps (a 5 ms 6:1 compressor 60 dB down turned a clean voice into a field of clicks)
    lo_thr = max(float(np.percentile(env_db, 30)), float(env_db.max()) - 30.0)
    for thr in np.linspace(float(env_db.max()) - 3, lo_thr, 14):
        g = 10 ** (-np.maximum(0.0, env_db - thr) * (1 - 1 / ratio) / 20)
        c = _crest_short((x * g[:, None]).mean(axis=1), sr)
        if c is not None and (best is None or abs(c - target) < abs(best[1] - target)):
            best = (float(thr), c)
    if best is None or abs(best[1] - target) >= abs(have - target):
        return x, {"applied": False, "input_crest_short_db": r(have, 1), "why": "no threshold brought the crest closer to the target"}
    thr, c = best
    g = 10 ** (-np.maximum(0.0, env_db - thr) * (1 - 1 / ratio) / 20)
    y = (x * g[:, None]).astype(np.float32)
    y, eq = _keep_colour(x, y, sr)
    return y, {"applied": True, "input_crest_short_db": r(have, 1), "threshold_db": r(thr, 1),
               "output_crest_short_db": r(c, 1), "colour_restored_db": eq}


def _keep_colour(before: np.ndarray, after: np.ndarray, sr: int, max_db: float = 40.0) -> tuple[np.ndarray, float | None]:
    """Give `after` the long-term third-octave colour `before` had (mean removed, +-max_db, in bands within 50 dB of
    the loudest: it only undoes what the step itself did, measured on the same signal), so a dynamics step
    changes only the dynamics. A fast compressor turns the loud vowels down against the quiet bright consonants,
    and the programme spectrum brightens by up to 19 dB per band: it refilled the band edges the band-limit had
    just cut (radio-hindenburg's voice rebuild: shape error 2.1 -> 3.9 dB; with this, 2.0)."""
    fc, t0, _ = _programme_spectrum(before.mean(axis=1), sr)
    _, t1, _ = _programme_spectrum(after.mean(axis=1), sr)
    ok = (t0 > t0.max() - 50) & (t1 > -150)
    if ok.sum() < 4:
        return after, None
    d = (t0 - t1)[ok]
    d = d - float(d.mean())
    if float(np.max(np.abs(d))) < 0.5:
        return after, 0.0
    y = _fft_gain(after, sr, _curve_gain([[float(c), float(v)] for c, v in zip(fc[ok], d)], max_db))
    return y.astype(np.float32), r(float(d.max() - d.min()), 1)


def _saturate(x: np.ndarray, share: float) -> tuple[np.ndarray, dict]:
    pk = float(np.max(np.abs(x))) or 1.0
    xn = x / pk
    a = np.abs(xn).ravel()
    thr = 10 ** (-1 / 20)
    if float(np.mean(a >= thr)) >= share:
        return x, {"applied": False, "why": "input already has that share of samples near its peak"}
    # gain g, hard clip at 1: share of samples >= thr after clipping = share of |x| >= thr / g
    q = float(np.quantile(a, 1 - share))
    g = thr / max(q, 1e-6)
    return (np.clip(xn * g, -1, 1) * pk).astype(np.float32), {"applied": True, "drive_db": r(20 * math.log10(g), 1)}


def _fft_gain(x: np.ndarray, sr: int, gain_db_of_f) -> np.ndarray:
    from scipy import fft as sfft
    out = np.empty_like(x)
    f = np.fft.rfftfreq(len(x), 1 / sr)
    g = (10 ** (gain_db_of_f(f) / 20)).astype(np.float32)
    for c in range(x.shape[1]):
        out[:, c] = sfft.irfft(sfft.rfft(x[:, c], workers=4) * g, n=len(x), workers=4)
    return out


def _wow(x: np.ndarray, sr: int, comps: dict, rng) -> np.ndarray:
    from scipy.ndimage import map_coordinates
    n = len(x)
    t = np.arange(n, dtype=np.float64)
    pos = t.copy()
    for k in ("wow", "flutter"):
        c = comps.get(k)
        if not c or not c.get("rate_hz") or not c.get("depth_pct"):
            continue
        f, a = float(c["rate_hz"]), float(c["depth_pct"]) / 100.0
        ph = rng.uniform(0, 2 * np.pi)
        # speed = 1 + a sin(wt + ph)  ->  read position = t - a/w cos(wt + ph)
        w = 2 * np.pi * f / sr
        pos += -(a / w) * (np.cos(w * t + ph) - math.cos(ph))
    out = np.empty_like(x)
    for c in range(x.shape[1]):
        out[:, c] = map_coordinates(x[:, c], [pos], order=3, mode="nearest")
    return out


def _shaped_noise(n: int, sr: int, table: list, rng) -> np.ndarray:
    """Gaussian noise whose third-octave band levels follow `table` ([[centre_hz, dbfs], ...])."""
    from scipy import fft as sfft
    fc = np.array([t[0] for t in table], dtype=np.float64)
    db = np.array([t[1] for t in table], dtype=np.float64)
    dens = db - 10 * np.log10(fc * (2 ** (1 / 6) - 2 ** (-1 / 6)))          # dB per Hz
    f = np.fft.rfftfreq(n, 1 / sr)
    lf = np.log2(np.maximum(f, 1e-3))
    d = np.interp(lf, np.log2(fc), dens)
    d = np.where(f < fc[0], dens[0] - 24 * np.log2(fc[0] / np.maximum(f, 1e-3)), d)
    d = np.where(f > fc[-1], dens[-1] - 60 * np.log2(np.maximum(f, 1e-3) / fc[-1]), d)
    X = sfft.rfft(rng.standard_normal(n).astype(np.float32), workers=4) * (10 ** (d / 20)).astype(np.float32)
    y = sfft.irfft(X, n=n, workers=4)
    lo, hi = fc[0] * 2 ** (-1 / 6), fc[-1] * 2 ** (1 / 6)
    want = float(np.sum(10 ** (db / 10)))
    Y = sfft.rfft(y, workers=4)
    band = (f >= lo) & (f <= hi)
    have = float(2 * np.sum(np.abs(Y[band]) ** 2) / n ** 2)
    return (y * math.sqrt(want / max(have, 1e-30))).astype(np.float32)


def _crackle(n: int, sr: int, p: dict, rng) -> tuple[np.ndarray, int]:
    from scipy.signal import butter, sosfilt
    count = int(rng.poisson(p["rate_per_s"] * n / sr))
    y = np.zeros(n, np.float32)
    if count == 0:
        return y, 0
    cut = float(np.clip(p.get("cutoff_hz") or 16000.0, 2500.0, sr / 2 * 0.9))
    klen = int(0.004 * sr)
    imp = np.zeros(klen)
    imp[8] = 1.0
    kern = sosfilt(butter(4, cut, "lp", fs=sr, output="sos"), imp)
    # the analyser sizes a click by its peak after its own 1.5 kHz high-pass: calibrate the kernel to that
    cal = float(np.max(np.abs(sosfilt(butter(4, 1500, "hp", fs=sr, output="sos"), np.r_[np.zeros(64), kern, np.zeros(256)]))))
    kern = kern / max(cal, 1e-9)
    sigma = max(0.5, (p["peak_dbfs_p90"] - p["peak_dbfs_p50"]) / 1.2816)
    db = np.minimum(rng.normal(p["peak_dbfs_p50"], sigma, count), p.get("peak_dbfs_max", 0.0))
    if p.get("rotation_hz"):
        # half of the clicks sit on scratches that come round once a revolution
        per = sr / float(p["rotation_hz"])
        base = rng.uniform(0, per, max(1, count // 20))
        pos = np.r_[rng.integers(0, n - klen, count - count // 2),
                    (rng.choice(base, count // 2) + per * rng.integers(0, int(n / per), count // 2)).astype(np.int64)]
        pos = np.clip(pos, 0, n - klen - 1)
    else:
        pos = rng.integers(0, max(1, n - klen), count)
    amp = 10 ** (db / 20) * rng.choice([-1.0, 1.0], count)
    for i, a in zip(pos, amp):
        y[i: i + klen] += (a * kern).astype(np.float32)
    return y, count


def _curve_gain(curve: list, max_db: float):
    """dB-of-frequency for a [[hz, db], ...] colour curve: interpolated in log frequency, clipped to +-max_db,
    faded to 0 dB over half an octave past either end (the band-limit owns what lies outside)."""
    hz = np.array([c[0] for c in curve], dtype=np.float64)
    db = np.clip(np.array([c[1] for c in curve], dtype=np.float64), -max_db, max_db)
    lh = np.log2(hz)

    def g(f):
        lf = np.log2(np.maximum(f, 1.0))
        v = np.interp(lf, lh, db)
        fade = np.clip(1 - np.maximum(lh[0] - lf, lf - lh[-1]) / 0.5, 0.0, 1.0)
        return v * fade
    return g


def _lufs_i(x: np.ndarray, sr: int) -> float | None:
    """BS.1770 integrated loudness (the analyser's own K-weighting and gating)."""
    from scipy.signal import sosfilt
    kw = sosfilt(M._kweight_sos(sr), x, axis=0)
    e = (kw.astype(np.float64) ** 2).sum(axis=1)
    cs = np.concatenate([[0.0], np.cumsum(e)])
    wn, hn = int(0.4 * sr), int(0.1 * sr)
    st = np.arange(0, max(1, len(e) - wn + 1), hn)
    mom = -0.691 + M._dbv((cs[np.minimum(st + wn, len(e))] - cs[st]) / wn)
    g = mom[mom > -70]
    if not len(g):
        return None
    g2 = g[g > M._db(np.mean(10 ** (g / 10))) - 10]
    return M._db(np.mean(10 ** (g2 / 10))) if len(g2) else None


def _true_peak(x: np.ndarray) -> float:
    from scipy.signal import resample_poly
    tp = 0.0
    for s0 in range(0, len(x), 441000):
        seg = x[max(0, s0 - 64): s0 + 441000 + 64]
        if len(seg) > 8:
            tp = max(tp, float(np.max(np.abs(resample_poly(seg, 4, 1, axis=0)))))
    return tp


def _limit(x: np.ndarray, sr: int, p: dict) -> tuple[np.ndarray, dict]:
    """Lookahead brickwall to a target LUFS-I. The gain curve is a moving minimum of ceiling / |x| over the
    lookahead, then box-smoothed over the same span (attack) and over the release: each stage stays at or
    under the instantaneous need, so no sample passes the ceiling. Repeated until LUFS-I is within 0.3 dB."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    target = float(p["lufs_i"])
    ceil = 10 ** (float(p.get("ceiling_dbfs", -0.1)) / 20)
    tpc = p.get("true_peak_ceiling_dbtp")
    if tpc is not None:
        ceil = min(ceil, 10 ** (float(tpc) / 20))
    la = max(1, int(float(p.get("lookahead_ms", 1.5)) / 1000 * sr))
    rl = max(la, int(float(p.get("release_ms", 60.0)) / 1000 * sr))
    have = _lufs_i(x, sr)
    if have is None:
        return x, {"applied": False, "why": "silent input"}

    def run(gain_db, c):
        y = x * np.float32(10 ** (gain_db / 20))
        need = np.minimum(1.0, c / np.maximum(np.abs(y).max(axis=1), 1e-9))
        gcur = uniform_filter1d(minimum_filter1d(need, size=2 * la + 1), size=la)
        gcur = uniform_filter1d(minimum_filter1d(gcur, size=rl), size=rl)
        return np.clip(y * gcur[:, None].astype(np.float32), -c, c)

    gain, y, got = target - have, x, have
    for _ in range(6):
        y = run(gain, ceil)
        got = _lufs_i(y, sr)
        if got is None or abs(target - got) <= 0.3:
            break
        gain += target - got
    if tpc is not None:
        tp = _true_peak(y)
        if tp > ceil:
            y = run(gain, ceil * ceil / tp)
            got = _lufs_i(y, sr)
    return y.astype(np.float32), {"applied": True, "gain_db": r(gain, 1), "input_lufs_i": r(have, 1),
                                  "output_lufs_i": r(got, 1) if got is not None else None,
                                  "output_peak_dbfs": r(20 * math.log10(max(float(np.max(np.abs(y))), 1e-9)), 2)}


def _widen(x: np.ndarray, sr: int, side_mid_db: float, lag_ms: float | None) -> np.ndarray:
    """Pseudo-stereo: mid +- a delayed, high-passed copy, scaled to the target's side-to-mid ratio."""
    from scipy.signal import butter, sosfilt
    m = x.mean(axis=1).astype(np.float64)
    d = int(max(abs(lag_ms or 0.0), 8.0) / 1000 * sr)
    s = sosfilt(butter(2, 300, "hp", fs=sr, output="sos"), np.r_[np.zeros(d), m[:-d]])
    g = 10 ** (float(side_mid_db) / 20) * math.sqrt(float(np.mean(m ** 2)) / max(float(np.mean(s ** 2)), 1e-20))
    return np.stack([m + g * s, m - g * s], axis=1).astype(np.float32)


def _room(x: np.ndarray, sr: int, rt60: float, wet_db: float, rng) -> np.ndarray:
    from scipy.signal import fftconvolve
    n = int(min(rt60 * 1.5, 4.0) * sr)
    t = np.arange(n) / sr
    ir = rng.standard_normal(n) * 10 ** (-3 * t / rt60)
    ir[: int(0.005 * sr)] = 0.0
    ir /= math.sqrt(float(np.sum(ir ** 2)))
    g = 10 ** (wet_db / 20)
    out = np.empty_like(x)
    for c in range(x.shape[1]):
        out[:, c] = x[:, c] + g * fftconvolve(x[:, c], ir)[: len(x)]
    return out


def process(chain: dict, x: np.ndarray, sr: int = SR, seed: int = 0, skip: tuple = (), enable: tuple = ()) -> tuple[np.ndarray, dict]:
    """Run a chain on an (n, 2) float array. Returns (output, report). `skip` / `enable` override the
    `enabled` flag of steps by op name."""
    from scipy.signal import butter, resample_poly, sosfilt
    if chain.get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} chain: {chain.get('format')!r}")
    rng = np.random.default_rng(seed)
    x = np.array(x, dtype=np.float32, copy=True)
    if x.ndim == 1:
        x = np.repeat(x[:, None], 2, axis=1)
    n = len(x)
    done: list[dict] = []
    by_op = {s["op"]: s for s in chain["steps"]}
    mono_out = False
    solved = None
    for s in chain["steps"]:
        op, p = s["op"], s.get("params") or {}
        on = (s.get("enabled", True) or op in enable) and op not in skip
        if not on:
            done.append({"op": op, "applied": False, "why": "skipped" if op in skip else "disabled in the chain"})
            continue
        rep: dict = {"op": op, "applied": True}
        if op == "mono":
            x = np.repeat(x.mean(axis=1, keepdims=True), 2, axis=1)
            mono_out = True
        elif op == "room":
            x = _room(x, sr, float(p["rt60_s"]), float(p.get("wet_db", -12.0)), rng)
        elif op in ("bandlimit", "tilt"):
            if solved is None:                               # both are solved together, once, on the input
                fc, tdb, _ = _programme_spectrum(x.mean(axis=1), sr)
                bl = by_op.get("bandlimit")
                tl = by_op.get("tilt")
                bl_on = bl and (bl.get("enabled", True) or "bandlimit" in enable) and "bandlimit" not in skip
                tl_on = tl and (tl.get("enabled", True) or "tilt" in enable) and "tilt" not in skip
                solved = solve_shape(fc, tdb, bl["params"] if bl_on else None, tl["params"] if tl_on else None)
            if op == "bandlimit":
                if solved["hp_hz"]:
                    x = sosfilt(butter(solved["hp_order"], solved["hp_hz"], "hp", fs=sr, output="sos"), x, axis=0).astype(np.float32)
                if solved["lp_hz"] and solved["lp_hz"] < sr / 2 * 0.98:
                    x = sosfilt(butter(solved["lp_order"], solved["lp_hz"], "lp", fs=sr, output="sos"), x, axis=0).astype(np.float32)
                rep.update({"hp_hz": solved["hp_hz"], "hp_order": solved["hp_order"], "lp_hz": solved["lp_hz"],
                            "lp_order": solved["lp_order"], "predicted_edges": solved["predicted"]})
                if not solved["hp_hz"] and not solved["lp_hz"]:
                    rep.update({"applied": False, "why": "the input already ends inside the target's band"})
            else:
                sl, pv = solved["tilt_db_per_oct"], solved["pivot_hz"]
                if sl:
                    x = _fft_gain(x, sr, lambda f: _tilt_db(f, sl, pv))
                    rep.update({"tilt_db_per_oct": sl, "pivot_hz": pv})
                else:
                    rep.update({"applied": False, "why": "input passband tilt is within 0.3 dB/oct of the target"})
        elif op == "resonance":
            curve = p["curve"]
            if p.get("reference") == "speech_ltass":
                # the target's curve is ITS voice's departure from the standard speech spectrum; a voice put through
                # the chain departs too (a bright TTS voice sits +4..7 dB at 4-5 kHz), so the step applies the
                # difference: target minus this input, read after the band-limit so the edges are not counted twice
                have = M.speech_departure(x.mean(axis=1), sr, [c for c, _ in curve])
                if have is not None:
                    curve = [[c, float(v) - float(h)] for (c, v), h in zip(curve, have)]
                    rep["adaptive"] = "target minus the input voice's own departure from the standard speech spectrum"
            x = _fft_gain(x, sr, _curve_gain(curve, float(p.get("max_db", 12.0))))
            rep["bands"] = len(curve)
            rep["range_db"] = r(max(v for _, v in curve) - min(v for _, v in curve), 1)
        elif op == "compress":
            x, info = _compress(x, sr, float(p["crest_short_db"]), float(p.get("ratio", 6.0)), float(p.get("time_ms", 20.0)))
            rep.update(info)
        elif op == "saturate":
            x, info = _saturate(x, float(p["near_peak_share"]))
            rep.update(info)
        elif op == "level":
            _, _, lv = _programme_spectrum(x.mean(axis=1), sr)
            g = 10 ** ((float(p["programme_rms_dbfs"]) - lv["programme_rms_dbfs"]) / 20)
            x = x * np.float32(g)
            rep["gain_db"] = r(20 * math.log10(g), 1)
        elif op == "wow_flutter":
            x = _wow(x, sr, p, rng)
        elif op == "hum":
            t = np.arange(n) / sr
            h = np.zeros(n)
            for q in p["lines"]:
                h += math.sqrt(2) * 10 ** (q["dbfs"] / 20) * np.sin(2 * np.pi * q["hz"] * t + rng.uniform(0, 2 * np.pi))
            x = x + h[:, None].astype(np.float32)
        elif op == "sprocket":
            t = np.arange(n) / sr
            h = np.zeros(n)
            for q in p["lines"]:
                h += math.sqrt(2) * 10 ** (q["dbfs"] / 20) * np.sin(2 * np.pi * q["hz"] * t + rng.uniform(0, 2 * np.pi))
            x = x + h[:, None].astype(np.float32)
        elif op == "widen":
            x = _widen(x, sr, float(p.get("side_mid_db") or -10.0), p.get("lag_ms"))
            mono_out = False
        elif op == "limit":
            x, info = _limit(x, sr, p)
            rep.update(info)
        elif op == "tones":
            t = np.arange(n) / sr
            h = np.zeros(n)
            for q in p["lines"]:
                if q["hz"] < sr / 2 * 0.98:
                    h += math.sqrt(2) * 10 ** (q["dbfs"] / 20) * np.sin(2 * np.pi * q["hz"] * t + rng.uniform(0, 2 * np.pi))
            x = x + h[:, None].astype(np.float32)
        elif op == "noise_bed":
            chans = 1 if mono_out else 2
            nz = np.stack([_shaped_noise(n, sr, p["third_octave_dbfs"], rng) for _ in range(chans)], axis=1)
            if chans == 2:
                nz = nz * np.float32(math.sqrt(2))           # the table is the mono (L+R)/2 floor: two independent channels sum 3 dB down
            if p.get("rotation"):
                t = np.arange(n) / sr
                m = 10 ** (p["rotation"]["depth_db"] * np.sin(2 * np.pi * p["rotation"]["rate_hz"] * t) / 20)
                nz = nz * m[:, None].astype(np.float32)
            x = x + (nz if chans == 2 else np.repeat(nz, 2, axis=1))
            rep["channels"] = chans
        elif op == "crackle":
            ck, count = _crackle(n, sr, p, rng)
            x = x + ck[:, None]
            rep["clicks"] = count
        elif op == "ceiling":
            if p["hz"] < sr / 2 * 0.98:
                x = sosfilt(butter(int(p.get("order", 16)), float(p["hz"]) * 1.02, "lp", fs=sr, output="sos"), x, axis=0).astype(np.float32)
        elif op == "resample":
            fs = int(p["rate_hz"])
            g = math.gcd(fs, sr)
            y = resample_poly(resample_poly(x, fs // g, sr // g, axis=0), sr // g, fs // g, axis=0)
            x = np.zeros_like(x)
            m = min(n, len(y))
            x[:m] = y[:m]
        elif op == "bitcrush":
            q = 2.0 ** (int(p["bits"]) - 1)
            x = (np.round(x * q) / q).astype(np.float32)
        elif op == "guard":
            pk = float(np.max(np.abs(x))) if n else 0.0
            lim = 10 ** (float(p.get("peak_dbfs", -0.1)) / 20)
            if pk > max(lim, 1e-9):
                x = x * np.float32(lim / pk)
                rep["gain_db"] = r(20 * math.log10(lim / pk), 1)
            else:
                rep.update({"applied": False, "why": "no clipping"})
        else:
            rep.update({"applied": False, "why": "unknown op (ignored)"})
        done.append(rep)
    return x.astype(np.float32), {"format": "chain-report/1", "seed": seed, "sr": sr, "duration_s": r(n / sr, 2), "steps": done}


def apply(chain: dict | Path | str, input_wav: Path | str, output_wav: Path | str, sr: int = SR, seed: int = 0,
          skip: tuple = (), enable: tuple = ()) -> dict:
    """Run `chain` (a dict or a chain.json path) on `input_wav` and write `output_wav` (16-bit PCM,
    atomic) plus `<output>.chain.json` with what was actually done. Returns that report."""
    if not isinstance(chain, dict):
        chain = read_json(Path(chain))
        if chain is None:
            raise FileNotFoundError("chain.json not found")
    x, _ = M._load(input_wav, sr)
    y, rep = process(chain, x, sr, seed=seed, skip=tuple(skip), enable=tuple(enable))
    out = Path(output_wav)
    write_wav(out, y, sr)
    rep.update({"input": str(input_wav), "output": str(out), "target": chain.get("target")})
    write_json(out.with_suffix(".chain.json"), rep)
    return rep


# ------------------------------------------------------------------------------------- verify

def compare(target: dict, rebuilt: dict, report: dict | None = None) -> dict:
    """Target-vs-rebuilt descriptor errors (both are `medium/1` blocks). Edges in octaves, levels in dB.
    With the apply report, an edge the chain did not have to filter is marked `source_limited`: the
    input already ended inside the target's band, so the difference is the input's, not the chain's."""
    def octs(a, b):
        return r(math.log2(b / a), 2) if a and b else None

    def diff(a, b, nd=1):
        return r(b - a, nd) if a is not None and b is not None else None

    tb, rb = target["bandwidth"], rebuilt["bandwidth"]
    tf, rf = target["floor"], rebuilt["floor"]
    out: dict = {"bandwidth_oct": {k: {"target": tb[k], "rebuilt": rb[k], "error_oct": octs(tb[k], rb[k])}
                                   for k in ("low_20db_hz", "low_3db_hz", "high_3db_hz", "high_20db_hz")}}
    bl = next((s for s in (report or {}).get("steps", []) if s["op"] == "bandlimit"), None)
    if bl is not None:
        for k, key in (("low_20db_hz", "hp_hz"), ("low_3db_hz", "hp_hz"), ("high_3db_hz", "lp_hz"), ("high_20db_hz", "lp_hz")):
            out["bandwidth_oct"][k]["source_limited"] = bool(tb[k]) and not bl.get(key)
    else:
        for k in out["bandwidth_oct"]:
            out["bandwidth_oct"][k]["source_limited"] = True       # no band-limit step ran: these are the input's own edges
    t_ok = bool(tf.get("measurable") and tf.get("exposed"))
    r_ok = bool(rf.get("measurable") and rf.get("exposed"))
    out["floor"] = {"target_dbfs": tf.get("level_dbfs") if t_ok else None, "rebuilt_dbfs": rf.get("level_dbfs") if r_ok else None,
                    "error_db": diff(tf.get("level_dbfs"), rf.get("level_dbfs")) if t_ok and r_ok else None,
                    "snr_error_db": diff(tf.get("snr_db"), rf.get("snr_db")) if t_ok and r_ok else None,
                    "tilt_error_db_per_oct": diff(tf.get("tilt_db_per_oct"), rf.get("tilt_db_per_oct"), 2) if t_ok and r_ok else None}
    if t_ok and not r_ok:
        out["floor"]["note"] = ("the rebuilt floor was not exposed: the input never pauses, so its own quiet moments sit "
                                f"above the added noise (rebuilt upper bound {rf.get('level_dbfs')} dBFS)")
    if not t_ok:
        out["floor"]["note"] = "the target's floor was never exposed, so no noise bed was added"
        out["floor"]["invented"] = bool(r_ok)
    ran = {s["op"]: bool(s.get("applied")) for s in (report or {}).get("steps", [])}
    tc, rc = target["clicks"]["rate_per_s"], rebuilt["clicks"]["rate_per_s"]
    # a step the chain disabled on purpose (crackle read as the performance's own transients) is not a miss
    out["clicks"] = {"target_per_s": tc, "rebuilt_per_s": rc, "error_per_s": r(rc - tc, 3),
                     "in_chain": bool(ran.get("crackle")) if report else tc >= CRACKLE_MIN_RATE}
    th, rh = target["hum"], rebuilt["hum"]
    out["hum"] = {"target": th.get("level_dbfs") if th["present"] else None, "rebuilt": rh.get("level_dbfs") if rh["present"] else None,
                  "error_db": diff(th.get("level_dbfs"), rh.get("level_dbfs")) if th["present"] and rh["present"] else None,
                  "present_match": th["present"] == rh["present"], "added": bool(ran.get("hum"))}
    tw, rw = target["wow_flutter"], rebuilt["wow_flutter"]
    td = bool(tw.get("measurable") and tw["wow"]["detected"])
    rd = bool(rw.get("measurable") and rw["wow"]["detected"])
    out["wow"] = {"target_detected": td, "rebuilt_detected": rd,
                  "target_pct": tw["wow"]["line_depth_pct"] if td else None, "rebuilt_pct": rw["wow"]["line_depth_pct"] if rd else None,
                  "match": td == rd}
    tm = target["stereo"]["reading"] in ("mono", "near-mono")
    rm = rebuilt["stereo"]["reading"] in ("mono", "near-mono")
    out["mono"] = {"target": tm, "rebuilt": rm, "match": tm == rm or target["stereo"]["reading"] == "one source on two channels~"}
    out["programme_rms_error_db"] = diff(target["level"]["programme_rms_dbfs"], rebuilt["level"]["programme_rms_dbfs"])
    out["crest_short_db"] = {"target": target["dynamics"].get("crest_short_db"), "rebuilt": rebuilt["dynamics"].get("crest_short_db")}
    tr, rr = (target.get("reading") or {}), (rebuilt.get("reading") or {})
    out["reading"] = {"target~": [c["key"] for c in tr.get("candidates", [])], "rebuilt~": [c["key"] for c in rr.get("candidates", [])]}
    out["shape_error_db"] = shape_error(tb.get("third_octave_db"), rb.get("third_octave_db"))
    out["colour_steps_ran"] = bool(any(ran.get(k) for k in ("bandlimit", "resonance", "tilt"))) if report else True
    return out


def shape_error(a: list | None, b: list | None, lo: float = 250.0, hi: float = 4000.0) -> float | None:
    """RMS difference, mean removed, of two third-octave programme spectra ([[hz, db], ...]) over lo-hi: how
    far the rebuilt tone colour is from the target's inside the band, whatever the level."""
    if not a or not b:
        return None
    da, db_ = {round(c): v for c, v in a}, {round(c): v for c, v in b}
    ks = [k for k in da if k in db_ and lo <= k <= hi and da[k] > -140 and db_[k] > -140]
    if len(ks) < 4:
        return None
    d = np.array([da[k] - db_[k] for k in ks])
    return r(float(np.sqrt(np.mean((d - d.mean()) ** 2))), 1)


def missed(cmp_: dict) -> list[str]:
    """Plain lines for every target-vs-rebuilt error outside the tolerances docs/MEDIUM.md states."""
    out = []
    for k, v in cmp_["bandwidth_oct"].items():
        if v.get("error_oct") is not None and abs(v["error_oct"]) > (0.35 if "20db" in k else 0.5) and not v.get("source_limited"):
            out.append(f"MISSED: {k} {v['target']} -> {v['rebuilt']} Hz ({v['error_oct']:+} oct)")
    fl = cmp_["floor"]
    if fl.get("error_db") is not None and abs(fl["error_db"]) > 3:
        out.append(f"MISSED: hiss {fl['target_dbfs']} -> {fl['rebuilt_dbfs']} dBFS ({fl['error_db']:+} dB)")
    ck = cmp_["clicks"]
    if ck.get("in_chain") and ck["target_per_s"]:
        ratio = (ck["rebuilt_per_s"] or 0) / ck["target_per_s"]
        if not 0.4 <= ratio <= 2.5:
            out.append(f"MISSED: clicks {ck['target_per_s']} -> {ck['rebuilt_per_s']} /s ({ratio:.2f}x; a dense input masks them)")
    hm = cmp_["hum"]
    if not hm.get("present_match"):
        if hm.get("added") and hm["target"] is not None and hm["rebuilt"] is None:
            out.append(f"NOTE: hum added at the target's level ({hm['target']} dBFS), but the meter cannot see it under this "
                       "input: added below what the meter can see")
        else:
            out.append(f"MISSED: hum present on the target {hm['target'] is not None}, on the result {hm['rebuilt'] is not None}")
    if cmp_.get("shape_error_db") is not None and cmp_["shape_error_db"] > 4:
        if cmp_.get("colour_steps_ran", True):
            out.append(f"MISSED: tone colour 250 Hz-4 kHz differs by {cmp_['shape_error_db']} dB rms")
        else:
            out.append(f"NOTE: tone colour 250 Hz-4 kHz differs by {cmp_['shape_error_db']} dB rms, but no band, colour or "
                       "tilt step ran (the chain copies no carrier colour here): that difference is your recording's own tone")
    return out


# ---------------------------------------------------------------------------------------- CLI

def load_medium(breakdown: Path | str) -> dict:
    """The `medium` block of a breakdown: track.json's, else work/medium.json, else measured now from
    work/master.wav (nothing is written)."""
    d = Path(breakdown)
    tj = read_json(d / "track.json") or {}
    if isinstance(tj.get("medium"), dict) and "bandwidth" in tj["medium"]:
        return tj["medium"]
    mj = read_json(d / "work" / "medium.json")
    if isinstance(mj, dict) and "bandwidth" in mj:
        return mj
    log("-> medium (measuring the target's carrier)")
    return M.analyse_breakdown(d)


def add_parser(sub) -> None:
    """Register `rea-audio chain ...` on an argparse subparsers object (the integrator calls this)."""
    p = sub.add_parser("chain", help="rebuild a breakdown's medium (band, noise, crackle, hum, wow) on your own recording")
    cs = p.add_subparsers(dest="chain_cmd", required=True)
    a = cs.add_parser("apply", help="make <wav> sound like it was recorded on the carrier of <dir>")
    a.add_argument("dir", help="a breakdown folder (out/<slug>) or a chain.json")
    a.add_argument("wav", help="your clean recording")
    a.add_argument("-o", "--out", help="output WAV (default: <wav>.as-<slug>.wav next to the input)")
    a.add_argument("--room", action="store_true", help="also add the target's room (off by default)")
    a.add_argument("--skip", action="append", default=[], metavar="OP", help="leave a step out (repeatable): " + ", ".join(OPS))
    a.add_argument("--enable", action="append", default=[], metavar="OP", help="turn on a step the chain has disabled")
    a.add_argument("--seed", type=int, default=0, help="random seed for noise and crackle")
    a.add_argument("--verify", action="store_true", help="re-measure the result and print target-vs-rebuilt errors")
    a.add_argument("--as", dest="variant", choices=("copy", "carrier"), default="copy",
                   help="copy (default): this copy as measured; carrier: the carrier the reading names, with typical "
                        "surface noise / crackle / wow where the copy was restored (inferred)")
    a.set_defaults(fn=chain_cli)
    b = cs.add_parser("show", help="print the chain of a breakdown (writes <dir>/remake/chain.json)")
    b.add_argument("dir")
    b.set_defaults(fn=chain_cli)


def describe(chain: dict) -> str:
    lines = [f"chain for {chain['target'].get('name') or '?'}"
             + (" (as-carrier~: typical values where the copy was restored)" if chain["target"].get("variant") else "")
             + f": {chain['target'].get('reading~') or 'no reading'}"]
    for s in chain["steps"]:
        flag = "  " if s.get("enabled", True) else "off"
        ps = ", ".join(f"{k}={v}" for k, v in (s.get("params") or {}).items() if not isinstance(v, (list, dict)))
        lines.append(f" {flag} {s['op']:<12} {ps}   <- {s['from']}")
    for o in chain.get("omitted", []):
        lines.append(f"  -- {o['op']:<12} left out: {o['why']}")
    return "\n".join(lines)


def chain_cli(args) -> int:
    """`rea-audio chain apply <breakdown|chain.json> <your.wav>` and `rea-audio chain show <breakdown>`."""
    src = Path(args.dir)
    cmd = getattr(args, "chain_cmd", "apply")
    med = None
    if src.is_file():
        chain = read_json(src)
        name = (chain.get("target") or {}).get("name") or src.stem
    else:
        if not src.is_dir():
            print(f"not a breakdown folder or chain.json: {src}")
            return 2
        med = load_medium(src)
        name = src.name
        chain = build(med, name=name, room=bool(getattr(args, "room", False)))
        write_json(src / "remake" / "chain.json", chain)
    if cmd == "show":
        print(describe(chain))
        return 0
    wav = Path(args.wav)
    if not wav.exists():
        print(f"no such file: {wav}")
        return 2
    which = getattr(args, "variant", "copy") or "copy"
    try:
        run_chain = variant(chain, which)
    except ValueError as e:
        print(str(e))
        return 2
    suffix = "" if which == "copy" else "-carrier"
    out = Path(args.out) if args.out else wav.with_name(f"{wav.stem}.as-{name}{suffix}.wav")
    enable = tuple(args.enable) + (("room",) if args.room else ())
    rep = apply(run_chain, wav, out, seed=args.seed, skip=tuple(args.skip), enable=enable)
    print(describe(run_chain))
    print(f"\nwrote {out.resolve()}")
    for s in rep["steps"]:
        extra = ", ".join(f"{k}={v}" for k, v in s.items() if k not in ("op", "applied", "predicted_edges"))
        print(f"  {'done' if s['applied'] else 'skip'} {s['op']:<12} {extra}")
    if args.verify:
        if med is None:
            print("--verify needs a breakdown folder (a bare chain.json has no target descriptors)")
            return 0
        cmp_ = compare(med, M.analyse(out), rep)
        write_json(out.with_suffix(".verify.json"), cmp_)
        b = cmp_["bandwidth_oct"]
        print("\ntarget vs rebuilt:")
        for k, v in b.items():
            print(f"  {k:<14} {v['target']} -> {v['rebuilt']} Hz ({v['error_oct']} oct)")
        print(f"  floor          {cmp_['floor']['target_dbfs']} -> {cmp_['floor']['rebuilt_dbfs']} dBFS ({cmp_['floor'].get('note') or cmp_['floor']['error_db']})")
        print(f"  clicks         {cmp_['clicks']['target_per_s']} -> {cmp_['clicks']['rebuilt_per_s']} /s")
        print(f"  mono           {cmp_['mono']['target']} -> {cmp_['mono']['rebuilt']}")
        print(f"  tone colour    {cmp_.get('shape_error_db')} dB rms, 250 Hz-4 kHz")
        for line in missed(cmp_):
            print(line)
    return 0
