"""diff --stems: compare two versions part by part when their backgrounds are not the same music.

A whole-mix comparison needs B to hold A's background in some form (another render, clock, mix, room or
take). When B's background is a different arrangement or another song, nothing in B can cover A, and the
whole-mix method returns most of A. Splitting both files into the same stems first turns one hard question
into six easy ones. Each of A's stems is one of:

  only in A   B's matching stem is silent (an added vocal over a new backing: the vocal stem)
  shared      B's stem holds the same part; the robust comparison keeps what only A's version has
  replaced    both have the stem, but B's is a different part (new drums, another song's bass)
  silent      A's stem is empty

Difference.wav sums the 'only in A' stems and the leftovers of the shared ones. Replaced stems are written
on their own, not mixed in, because they are a swap rather than an addition. Separation leaks: a quiet
part can bleed between stems, so read the per-stem levels in diff.json.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from . import config, robust_diff
from .util import SR, publish_folder, run_model, write_json, write_text

STEMS = ("vocals", "drums", "bass", "guitar", "piano", "other")
SILENT_DB = -38.0      # a stem this far under its own file's mix is treated as absent
REPLACED_DB = -6.0     # 'only in A' holding more than this share of A's stem: B's stem is another part
MAX_DRIFT_PPM = 3000.0
SAME_PART_CONFIDENCE = 0.35   # below this the stems' onsets do not line up: two bass lines in one register


def same_part(tm: dict, frames: int) -> bool:
    """Two stems hold the same part when their onsets agree in most windows on a plausible clock. Two songs
    can share a tempo, so a bass line under another bass line still covers much of it spectrally; what gives
    them away is a weak or patchy onset match, or a 'drift' no two machines have (over 0.3%)."""
    expected = max(1, int((frames / SR - robust_diff.WINDOW_S) / robust_diff.STEP_S) + 1)
    return (tm["median_confidence"] >= SAME_PART_CONFIDENCE and tm["windows"] >= 0.5 * expected
            and abs(tm["drift_ppm"]) <= MAX_DRIFT_PPM)


def _db(x: np.ndarray, ref: float) -> float:
    e = float(np.sum(x.astype(np.float64) ** 2))
    return round(10 * math.log10(e / ref), 1) if e > 0 and ref > 0 else -math.inf


def load_dir(d: Path) -> dict[str, np.ndarray]:
    """Stems named vocals, drums, bass, guitar, piano, other (WAV or FLAC), stereo at the package rate."""
    out = {}
    for name in STEMS:
        f = next((p for p in (d / f"{name}.wav", d / f"{name}.flac") if p.exists()), None)
        if f is None:
            continue
        y, sr = sf.read(f, dtype="float32", always_2d=True)
        if sr != SR:
            y = signal.resample_poly(y, SR, sr, axis=0).astype(np.float32)
        out[name] = y[:, :2] if y.shape[1] > 1 else np.repeat(y, 2, 1)
    if not out:
        raise ValueError(f"No stems found in {d} (expected vocals/drums/bass/guitar/piano/other .wav or .flac).")
    n = max(len(v) for v in out.values())
    return {k: np.pad(v, ((0, n - len(v)), (0, 0))) for k, v in out.items()}


def separate(src: Path, work: Path) -> dict[str, np.ndarray]:
    """Six stems with htdemucs_6s in the model environment (rea-audio setup / doctor)."""
    work.mkdir(parents=True, exist_ok=True)
    run_model(config.TORCH_PY, ["-m", "demucs", "-n", "htdemucs_6s", "--segment", "7", "-o", work / "sep",
                                "--filename", "{stem}.{ext}", src], work, f"separating {src.name} into 6 stems")
    return load_dir(work / "sep" / "htdemucs_6s")


def compare(sa: dict[str, np.ndarray], sb: dict[str, np.ndarray], *, mix_a=None, mix_b=None,
            strength: float = 1.0) -> tuple[dict[str, dict], dict]:
    """Per stem: verdict, levels and the audio that belongs in the difference."""
    mix_a = mix_a if mix_a is not None else sum(sa.values())
    mix_b = mix_b if mix_b is not None else sum(sb.values())
    ea = float(np.sum(mix_a.astype(np.float64) ** 2)) or 1.0
    eb = float(np.sum(mix_b.astype(np.float64) ** 2)) or 1.0
    # one clock for every stem, read from the mixes: a sparse stem (a vocal with long rests) maps poorly alone
    shared_tm = None
    try:
        shared_tm = robust_diff.time_map(mix_a, mix_b)
    except ValueError:
        pass
    rows, parts = {}, {}
    n = len(mix_a)
    for name, xa in sa.items():
        xa = np.pad(xa, ((0, max(0, n - len(xa))), (0, 0)))[:n]
        la = _db(xa, ea)
        xb = sb.get(name)
        lb = _db(xb, eb) if xb is not None else -math.inf
        row = {"level_in_a_db": la, "level_in_b_db": lb}
        if la < SILENT_DB:
            row["verdict"] = "silent"
        elif lb < SILENT_DB:
            row["verdict"] = "only in A"
            parts[name] = xa
        else:
            tms = []
            if shared_tm is not None and shared_tm["median_confidence"] >= 0.4:
                tms.append(shared_tm)
            tms.append(None)          # the stem's own clock (another song shares no clock with A)
            best = None
            for tm in tms:
                try:
                    (_, _, oa, _), info = robust_diff.compare(xa, xb, strength=strength, tm=tm)
                except ValueError:
                    continue
                e = float(np.sum(oa.astype(np.float64) ** 2))
                if best is None or e < best[0]:
                    best = (e, oa, info)
            if best is None:
                row["verdict"] = "replaced"
                parts[f"replaced:{name}"] = xa
            else:
                e, oa, info = best
                share = _db(oa, float(np.sum(xa.astype(np.float64) ** 2)))
                row.update(only_in_a_share_of_stem_db=share, time_map=info["time_map"],
                           linear_fit=info.get("linear_fit"))
                if share > REPLACED_DB or not same_part(info["time_map"], len(xa)):
                    row["verdict"] = "replaced"
                    parts[f"replaced:{name}"] = xa
                else:
                    row["verdict"] = "shared"
                    parts[name] = oa
        rows[name] = row
    diff = sum((v for k, v in parts.items() if not k.startswith("replaced:")), np.zeros_like(mix_a))
    summary = {"only_in_a": [k for k, r in rows.items() if r["verdict"] == "only in A"],
               "replaced": [k for k, r in rows.items() if r["verdict"] == "replaced"],
               "shared": [k for k, r in rows.items() if r["verdict"] == "shared"],
               "difference_relative_db": _db(diff, ea),
               "shared_time_map": ({k: v for k, v in shared_tm.items() if k != "lag"} if shared_tm else None)}
    return {"rows": rows, "parts": parts, "difference": diff}, summary


def write(a: Path, b: Path, out: Path, *, stems_a: Path | None = None, stems_b: Path | None = None,
          strength: float = 1.0, at=None):
    from . import difference
    x, y = difference.decode(a.resolve()), difference.decode(b.resolve())
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        sa = load_dir(stems_a) if stems_a else separate(a.resolve(), Path(tmp) / "sep-a")
        sb = load_dir(stems_b) if stems_b else separate(b.resolve(), Path(tmp) / "sep-b")
        res, summary = compare(sa, sb, mix_a=x if len(x) == len(next(iter(sa.values()))) else None,
                               mix_b=y if len(y) == len(next(iter(sb.values()))) else None, strength=strength)
        diff = res["difference"]
        info = {"format": "audio-diff/stems-1", "rate_hz": SR, "a": a.name, "b": b.name,
                "separator": "given stem folders" if stems_a and stems_b else "htdemucs_6s",
                **summary, "stems": res["rows"], "changes": robust_diff.events(diff),
                "equation": "per stem: silent in B -> all of A's stem; same part -> robust only-in-A; "
                            "another part -> listed as replaced, not added"}
        info["time_map"] = summary["shared_time_map"] or {"global_offset_samples": 0}
        info["warnings"] = [] if summary["only_in_a"] or summary["shared"] else [
            ("Every stem of A is either silent or a different part in B: nothing was added on top of a shared "
             "background. Listen to the Replaced stems.")]
        stage = Path(tmp) / "result"
        stage.mkdir()
        sf.write(stage / "Difference.wav", diff, SR, subtype="FLOAT")
        for k, v in res["parts"].items():
            name = k.replace("replaced:", "Replaced-") if k.startswith("replaced:") else f"OnlyInA-{k}"
            sf.write(stage / f"{name}.wav", v, SR, subtype="FLOAT")
        xa = sum(sa.values())
        write_text(stage / "Listen.html", difference._robust_preview((xa, sum(sb.values()), diff), info, at))
        write_json(stage / "diff.json", info)
        publish_folder(stage, out)
    return dict(folder=str(out), **info)
