"""What the file itself says (measured): container, codec, bitrate, tags, the lowpass cutoff that
lossy encoders leave behind, and where it came from (a platform transcode or an original)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np

from . import config
from .util import r

PLATFORMS = {"youtube": "YouTube", "youtu.be": "YouTube", "tiktok": "TikTok", "soundcloud": "SoundCloud",
             "bandcamp": "Bandcamp", "instagram": "Instagram", "twitter": "X", "x.com": "X"}
AI_TAG_HINTS = ("suno", "udio", "aiva", "boomy", "soundraw", "mubert", "riffusion", "lyria", "musicgen",
                "stable audio", "ace-step", "minimax")


def platform_of(url: str | None) -> str | None:
    if not url:
        return None
    low = url.lower()
    return next((v for k, v in PLATFORMS.items() if k in low), "web")


def ffprobe_info(path: Path) -> dict:
    out = subprocess.run([config.ffprobe(), "-v", "error", "-print_format", "json", "-show_format",
                          "-show_streams", str(path)], capture_output=True, text=True, encoding="utf-8",
                         errors="replace", check=True).stdout
    return json.loads(out)


def lowpass_cutoff(y: np.ndarray, sr: int) -> dict:
    """Highest frequency with real energy, from the long-term average spectrum. Lossy encoders cut
    near 16, 19 or 20 kHz; a cliff well below Nyquist is a lossy tell, not proof (a lossless
    re-upload of a lossy master keeps the cliff)."""
    from scipy.signal import welch
    mono = y.mean(axis=1) if y.ndim == 2 else y
    f, p = welch(mono, fs=sr, nperseg=8192, noverlap=4096)
    db = 10 * np.log10(p + 1e-20)
    ref = np.percentile(db[(f > 1000) & (f < 6000)], 75)
    # edge-pad, not zero-pad: zeros in the dB domain pull the top bins toward 0 dB, which put "real
    # energy" at Nyquist on every file and hid every cliff (tests/test_core.py)
    k = np.convolve(np.pad(db, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    above = np.where((k > ref - 55) & (f > 2000))[0]
    cut = float(f[above[-1]]) if len(above) else float(sr / 2)
    cliff = cut < sr / 2 - 1200
    # steepness of the cliff: level drop in the 600 Hz just above the cutoff
    hi = (f > cut) & (f < cut + 600)
    drop = float(k[above[-1]] - k[hi].min()) if cliff and hi.any() and len(above) else 0.0
    return {"hz": r(cut, 0), "cliff": bool(cliff and drop > 15), "drop_db": r(drop, 1)}


def probe(path: Path, y: np.ndarray, sr: int, url: str | None = None) -> dict:
    info = ffprobe_info(path)
    fmt = info.get("format", {})
    a = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), {})
    tags = {k.lower(): v for k, v in (fmt.get("tags") or {}).items()}
    tags.update({k.lower(): v for k, v in (a.get("tags") or {}).items()})
    lp = lowpass_cutoff(y, sr)
    codec = a.get("codec_name", "?")
    lossy = codec in ("mp3", "aac", "opus", "vorbis", "wmav2", "ac3", "eac3")
    evidence = []
    if lossy:
        evidence.append({"kind": "codec", "detail": f"lossy codec {codec}", "weight": "strong"})
    if lp["cliff"]:
        evidence.append({"kind": "lowpass", "detail": f"spectrum cliff at {lp['hz']/1000:.1f} kHz "
                         f"({lp['drop_db']} dB drop): encoded lossy at some point", "weight": "medium"})
    blob = " ".join(f"{k}={v}" for k, v in tags.items()).lower()
    ai_hits = sorted({h for h in AI_TAG_HINTS if re.search(rf"\b{re.escape(h)}\b", blob)})
    if ai_hits:
        evidence.append({"kind": "ai-metadata", "detail": f"metadata mentions {', '.join(ai_hits)}", "weight": "strong"})
    plat = platform_of(url)
    if plat:
        evidence.append({"kind": "platform", "detail": f"downloaded from {plat}: highs and loudness reflect "
                         "the platform's encode, not the original master", "weight": "strong"})
    return {
        "container": fmt.get("format_name"),
        "codec": codec,
        "lossy": lossy,
        "bitrate_kbps": round(int(fmt.get("bit_rate") or a.get("bit_rate") or 0) / 1000) or None,
        "orig_sample_rate": int(a.get("sample_rate") or 0) or None,
        "orig_channels": a.get("channels"),
        "bits": a.get("bits_per_raw_sample") or a.get("bits_per_sample") or None,
        "encoder": tags.get("encoder") or tags.get("encoded_by"),
        "tags": {k: v for k, v in tags.items() if k in ("title", "artist", "album", "date", "genre", "comment",
                                                     "encoder", "software", "description", "copyright")},
        "lowpass": lp,
        "platform": plat,
        "url": url,
        "transcoded": bool(plat) or lp["cliff"] or lossy,
        "ai_metadata": ai_hits,
        "evidence": evidence,
    }
