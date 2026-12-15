"""Mix and master numbers. Everything here is MEASURED (bare keys in AUDIO.md), and every number is
taken from ONE float32 decode of the original file (pcm_f32le, its own sample rate), never from the
int16 work/master.wav: an int16 copy clips whatever a lossy decoder rebuilds above full scale and
turns it into flat tops that are not in the stream (anime-gurenge: 34,228 "clipped samples" and
+1.1 dBTP on master.wav; the stream itself has no flat tops and +2.5 dBTP).

- loudness by ITU-R BS.1770 / EBU R128 from ONE ffmpeg ebur128 pass over that float array:
  LUFS-I, LRA, true peak (4x oversampled), and the per-100 ms frame log, from which come LUFS-S
  (3 s, K-weighted, stereo, the same meter as LUFS-I), LUFS-M and the per-frame true peak;
- PLR (true peak minus LUFS-I) and PSR (true peak of each 3 s window minus its LUFS-S);
- peaks: sample peak, samples above full scale (codec overshoot when the file is lossy), and
  clipping read from flat tops on the float decode;
- crest factor, stereo width per band, spectral balance, the audible span (digital silence at the
  ends), and the tuning offset that chroma and MIDI are corrected by.

`check(mix)` lists what is self-inconsistent in a mix block (empty = consistent)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np

from . import config
from .util import r, read_json

BANDS = [("sub", 20, 60), ("bass", 60, 250), ("low-mid", 250, 1000), ("mid", 1000, 4000),
         ("presence", 4000, 8000), ("air", 8000, 20000)]
LOSSY = ("mp3", "aac", "opus", "vorbis", "wmav2", "ac3", "eac3", "mp2", "amr_nb", "amr_wb")
AUDIO_EXT = (".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".mp4", ".mkv", ".wma", ".aif", ".aiff")
GATE_LUFS = -70.0          # BS.1770 absolute gate: windows quieter than this are silence, not programme
SILENCE_DBFS = -60.0       # the audible span: first/last 50 ms block whose peak reaches this
FLAT_TOL = 1e-4            # a flat top: >= 3 samples in a row within 0.001 dB of the channel peak
FLAT_RUNS_CLIPPED = 20     # same count medium.py uses for "clipped"
_FRAME = re.compile(r"t:\s*([\d.]+)\s+TARGET:\S+ LUFS\s+M:\s*(\S+)\s+S:\s*(\S+)\s+I:\s*(\S+) LUFS\s+"
                    r"LRA:\s*(\S+) LU\s+FTPK:\s*((?:\S+\s+)+?)dBFS")


def _num(s: str) -> float:
    try:
        v = float(s)
    except ValueError:
        return -float("inf")
    return v if np.isfinite(v) else -float("inf")


def ebur128(x: np.ndarray, sr: int) -> dict:
    """One ffmpeg ebur128 pass over a float32 (n, 2) array fed through stdin, so the meter sees exactly
    the samples every other number here is taken from. Returns the summary (LUFS-I, LRA, true peak) and
    the 10 Hz frame log: t, M, S (LUFS) and the true peak of each 100 ms frame (dBTP, max over channels)."""
    x = np.ascontiguousarray(x, dtype="<f4")
    p = subprocess.run([config.ffmpeg(), "-hide_banner", "-nostats", "-v", "info", "-f", "f32le", "-ar", str(sr),
                        "-ac", str(x.shape[1]), "-i", "-", "-af", "ebur128=peak=true:framelog=info", "-f", "null", "-"],
                       input=x.tobytes(), capture_output=True)
    err = p.stderr.decode("utf-8", "replace")
    s = err[err.rfind("Summary:"):]
    grab = lambda pat: (lambda m: float(m.group(1)) if m else None)(re.search(pat, s))
    frames = []
    for m in _FRAME.finditer(err[: err.rfind("Summary:")]):
        ftpk = max(_num(v) for v in m.group(6).split())
        frames.append((float(m.group(1)), _num(m.group(2)), _num(m.group(3)), ftpk))
    f = np.array(frames, dtype=float).reshape(-1, 4)
    return {"lufs": grab(r"I:\s+(-?[\d.]+) LUFS"), "lra": grab(r"LRA:\s+(-?[\d.]+) LU"),
            "true_peak_dbtp": grab(r"Peak:\s+(-?[\d.]+|-inf) dBFS"),
            "t": f[:, 0], "m": f[:, 1], "s": f[:, 2], "ftpk": f[:, 3]}


def source_of(path: Path) -> Path | None:
    """The original file a work/master.wav was decoded from: work/state.json source.path, else the
    work/download.* yt-dlp left. Any other path is its own source. None when nothing is on disk."""
    path = Path(path)
    if path.name != "master.wav":
        return path if path.exists() else None
    work = path.parent
    src = ((read_json(work / "state.json", {}) or {}).get("source") or {}).get("path")
    if src and Path(src).exists() and Path(src).resolve() != path.resolve():
        return Path(src)
    return next((p for p in sorted(work.glob("download.*")) if p.suffix.lower() in AUDIO_EXT), None)


def decode_float(src: Path) -> tuple[np.ndarray, int, dict]:
    """The file as float32 stereo at its own sample rate (no resampling, no int16 step), plus what
    ffprobe says about its audio stream (codec, rate, sample format)."""
    from .probe import ffprobe_info
    info = ffprobe_info(src)
    a = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), {})
    sr = int(a.get("sample_rate") or 44100)
    raw = subprocess.run([config.ffmpeg(), "-v", "error", "-i", str(src), "-vn", "-f", "f32le", "-acodec", "pcm_f32le",
                          "-ac", "2", "-ar", str(sr), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2), sr, a


def _band(x: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt
    hi = min(hi, sr / 2 * 0.98)
    sos = butter(4, [lo, hi], btype="band", fs=sr, output="sos")
    return sosfiltfilt(sos, x, axis=0)


def db(x: float) -> float:
    return float(20 * np.log10(max(x, 1e-12)))


def flat_tops(st: np.ndarray) -> dict:
    """Clipping as it shows in the samples: runs of >= 3 samples in a row pinned within 0.001 dB of the
    channel's peak (a clipper or an int16 conversion makes them; a lossy codec rounds them off)."""
    runs = samples = 0
    for c in range(st.shape[1]):
        a = np.abs(st[:, c])
        pk = float(a.max()) if a.size else 0.0
        if pk <= 0:
            continue
        top = a >= pk * (1 - FLAT_TOL)
        e = np.diff(np.r_[0, top.astype(np.int8), 0])
        ln = np.where(e == -1)[0] - np.where(e == 1)[0]
        runs += int(np.sum(ln >= 3))
        samples += int(ln[ln >= 3].sum())
    return {"flat_runs": runs, "samples": samples}


def span(st: np.ndarray, sr: int) -> dict:
    """Where the sound is: first and last 50 ms block whose peak reaches -60 dBFS. Digital silence at the
    ends is part of the file, not of the music (fiddle-stepp: 30.7 s of zeros after the tune)."""
    blk = max(1, int(sr * 0.05))
    n = len(st) // blk
    if n == 0:
        return {"start_s": 0.0, "end_s": r(len(st) / sr, 2), "lead_silence_s": 0.0, "trail_silence_s": 0.0}
    pk = np.abs(st[: n * blk]).reshape(n, blk, -1).max(axis=(1, 2))
    on = np.where(pk >= 10 ** (SILENCE_DBFS / 20))[0]
    dur = len(st) / sr
    if not len(on):
        return {"start_s": None, "end_s": None, "lead_silence_s": r(dur, 2), "trail_silence_s": 0.0, "silent": True}
    a, b = on[0] * blk / sr, min(dur, (on[-1] + 1) * blk / sr)
    return {"start_s": r(a, 2), "end_s": r(b, 2), "lead_silence_s": r(a, 2), "trail_silence_s": r(dur - b, 2)}


def _loudness_frames(e: dict, lufs_i: float | None) -> dict:
    """LUFS-S percentiles over the 3 s windows above the -70 LUFS gate (from t = 3 s, when the first
    window is full), and PSR per window = true peak of the last 3 s minus that window's LUFS-S."""
    t, s, m, fp = e["t"], e["s"], e["m"], e["ftpk"]
    full = (t >= 3.0 - 1e-3) & (s > GATE_LUFS)
    # the meter re-derived from its own frame log: M frames are the 400 ms / 75 % overlap gating blocks, so
    # the BS.1770 gates (-70 LUFS, then -10 LU under the ungated mean) over them must give back LUFS-I
    # gate_pass: share of all full 400 ms blocks that pass both gates (silence and quiet gaps fail)
    blk = t >= 0.4 - 1e-3
    ok = blk & (m > GATE_LUFS)
    meter = {"m_max": r(float(m[ok].max()), 1) if ok.any() else None, "i_from_m": None, "gate_pass": None}
    if ok.any():
        pw = 10 ** (m[ok] / 10)
        g = m[ok] > 10 * np.log10(pw.mean()) - 10
        meter.update(i_from_m=r(10 * np.log10(pw[g].mean()), 2), gate_pass=r(float(g.sum() / blk.sum()), 2))
    out = {"meter": meter}
    if not full.any():
        return {**out, "lufs_s": None, "psr_db": None}
    sv = s[full]
    out["lufs_s"] = {"p10": r(np.percentile(sv, 10), 1), "p50": r(np.percentile(sv, 50), 1),
                     "p90": r(np.percentile(sv, 90), 1), "max": r(sv.max(), 1), "windows": int(full.sum())}
    # window true peak: the 30 frame peaks (100 ms each) that make up the 3 s window ending at t
    k = 30
    pad = np.r_[np.full(k - 1, -np.inf), fp]
    win_tp = np.lib.stride_tricks.sliding_window_view(pad, k).max(axis=1)
    with np.errstate(invalid="ignore"):
        gap = win_tp - s
    psr = gap[full & np.isfinite(win_tp)]
    # PSR over programme windows only (EBU relative gate, -20 LU under LUFS-I, as LRA uses): a fade or a
    # pause has a large peak-to-loudness gap that says nothing about how hard the master is limited
    if lufs_i is not None:
        prog = (full & np.isfinite(win_tp) & (s > lufs_i - 20))
        psr = gap[prog] if prog.any() else psr
    out["psr_db"] = {"min": r(psr.min(), 1), "p10": r(np.percentile(psr, 10), 1),
                     "median": r(np.median(psr), 1)} if len(psr) else None
    return out


def measure(path: Path, y: np.ndarray, sr: int, source: Path | None = None) -> dict:
    """The mix block. Measured on a float32 decode of `source` (default: the original file behind
    `path`, see source_of); when no original is on disk, on `y` ((n, 2) float32 at `sr`), which the
    pipeline decodes from the source as float on a first run."""
    src = Path(source) if source else source_of(path)
    codec = None
    if src is not None:
        st, sr, a = decode_float(src)
        codec = a.get("codec_name")
        on = {"file": src.name, "decode": "float32", "sr": sr, "codec": codec}
    else:
        st = (y if y.ndim == 2 else np.stack([y, y], axis=1)).astype(np.float32, copy=False)
        on = {"file": Path(path).name, "decode": "float32 (caller's array)", "sr": sr, "codec": None}
    lossy = codec in LOSSY if codec else None
    mono = st.mean(axis=1)
    e = ebur128(st, sr)
    lf = _loudness_frames(e, e["lufs"])
    peak = float(np.abs(st).max()) if st.size else 0.0
    rms = float(np.sqrt(np.mean(mono ** 2))) if st.size else 0.0
    L, R = st[:, 0], st[:, 1]
    corr = float(np.corrcoef(L, R)[0, 1]) if L.std() > 0 and R.std() > 0 else 1.0
    mid, side = (L + R) / 2, (L - R) / 2
    width = float(np.sqrt(np.mean(side ** 2)) / max(np.sqrt(np.mean(mid ** 2)), 1e-9))
    # decimate for the band work: 4 bands x stereo filtfilt on a 4-minute song is the slow part
    step = 2
    sub = st[::step]
    bands, total = [], float(np.mean(mono ** 2)) + 1e-20
    for name, lo, hi in BANDS:
        if lo >= sr / step / 2:
            continue
        b = _band(sub, sr // step, lo, hi)
        bl, br = b[:, 0], b[:, 1]
        bm, bs = (bl + br) / 2, (bl - br) / 2
        e_b = float(np.mean(bm ** 2))
        bands.append({
            "band": name, "hz": [lo, hi],
            "level_db": r(10 * np.log10(e_b / total + 1e-20), 1),
            "width": r(np.sqrt(np.mean(bs ** 2)) / max(np.sqrt(e_b), 1e-9), 2),
            "corr": r(np.corrcoef(bl, br)[0, 1] if bl.std() > 0 and br.std() > 0 else 1.0, 2),
        })
    tp, lu = e["true_peak_dbtp"], e["lufs"]
    over = int(np.sum(np.abs(st) > 1.0))
    ft = flat_tops(st)
    clip_reading = ("clipped (flat tops)" if ft["flat_runs"] >= FLAT_RUNS_CLIPPED else
                    "no flat tops; a lossy codec rounds them off, so clipping in the original master is not "
                    "measurable from this copy" if lossy else "not clipped")
    out = {
        "measured_on": on,
        "lufs": lu, "lra": e["lra"], "true_peak_dbtp": tp,
        "lufs_s": lf["lufs_s"],
        "plr_db": r(tp - lu, 1) if tp is not None and lu is not None and np.isfinite(tp) else None,
        "psr_db": lf["psr_db"],
        "sample_peak_dbfs": r(db(peak), 2),
        "rms_dbfs": r(db(rms), 2),
        "crest_db": r(db(peak) - db(rms), 1),
        "clipped_samples": ft["samples"],
        "clipping": {"flat_runs": ft["flat_runs"], "reading": clip_reading},
        "overshoot": {"samples": over, "peak_dbfs": r(db(peak), 2), "true_peak_dbtp": tp,
                      "where": None if not over else
                      "lossy decode: the codec rebuilds peaks above full scale, an int16 copy clips them" if lossy
                      else "in the file (a float source above full scale)"},
        "stereo": {"corr": r(corr, 2), "width": r(width, 2), "mono": bool(width < 0.02)},
        "bands": bands,
        "span": span(st, sr),
        "meter": lf["meter"],
    }
    out["checks"] = check(out)
    return out


def check(m: dict) -> list[str]:
    """What is self-inconsistent in a mix block; empty = consistent.
    - LUFS-I must come back from the meter's own frame log (BS.1770 gates over the M frames), within
      0.3 LU, and can never exceed the loudest M frame: otherwise I and LUFS-S are not one meter.
    - LUFS-I above p90 of LUFS-S: the symptom of two meters (the old unweighted mono 'short_term_db' read
      ~4 dB low on gurenge). It is legitimate only when the relative gate threw away a quarter or more
      of the blocks (isolated hits in silence, e.g. gravel-footsteps: 56 % pass, I -25.6 over p90 -28.7),
      because then I measures the hits and LUFS-S averages hits and gaps (gate_pass counts silent blocks as failing).
    - the true peak cannot sit below the sample peak."""
    errs = []
    lu, s, mt = m.get("lufs"), m.get("lufs_s") or {}, m.get("meter") or {}
    if lu is None:
        return errs
    if mt.get("i_from_m") is not None and abs(lu - mt["i_from_m"]) > 0.3:
        errs.append(f"LUFS-I {lu} does not match the gated frame log ({mt['i_from_m']}): not one meter")
    if mt.get("m_max") is not None and lu > mt["m_max"] + 0.2:
        errs.append(f"LUFS-I {lu} is above the loudest momentary loudness {mt['m_max']} LUFS-M")
    if s.get("p90") is not None and lu > s["p90"] + 0.2 and (mt.get("gate_pass") or 1.0) >= 0.75:
        errs.append(f"LUFS-I {lu} is above p90 of LUFS-S {s['p90']}: integrated and short-term come from different meters")
    tp = m.get("true_peak_dbtp")
    if tp is not None and m.get("sample_peak_dbfs") is not None and tp < m["sample_peak_dbfs"] - 0.2:
        errs.append(f"true peak {tp} dBTP is below the sample peak {m['sample_peak_dbfs']} dBFS")
    return errs


def tuning_cents(mono22: np.ndarray, sr: int) -> float:
    """How far the song's A sits from 440 Hz, in cents (-50, 50], at 1-cent resolution. Applied
    before chroma and MIDI rounding, so a detuned record does not flip chords and keys. The reading
    itself lives in rea_audio.tuning.reference: a circular histogram, so a record a quarter tone off
    is not cut at librosa's -50 limit (old-bessie: -50.0 before, -48 now)."""
    from . import tuning
    return float(tuning.reference(mono22, sr)["cents"])
