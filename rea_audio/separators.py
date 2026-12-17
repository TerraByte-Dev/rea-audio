"""rea-audio stems: split a song into instrument stems with the separator you choose, and prove the split.

    rea-audio stems song.wav -o split                        # htdemucs_6s: 6 stems, MIT
    rea-audio stems song.wav --model deformer -o split       # DeFormer: 12 stems, CC-BY-NC 4.0 (non-commercial)

Separators:

  htdemucs_6s  vocals drums bass guitar piano other. Demucs (Meta), MIT. Installed by `rea-audio setup`.
  deformer     drums bass vocals piano ac_guitar e_guitar wind pitched_perc keys sitar sfx strings.
               DeFormer (Meta, Tal & Adi 2026, arXiv 2612.27220). Code and weights are CC-BY-NC 4.0: personal,
               research and other non-commercial use only. rea-audio ships neither; see runners/deformer_sep.py.

What a split is checked for (stems.json, STEMS.md), with no clean original to compare against:

  level_db        each stem against the mix (energy share). A stem under -38 dB is reported silent.
  active_s        seconds where the stem is within 30 dB of its own loudest moment and above the silence line
  sum_back_db     the mix minus the sum of the stems, against the mix. Separators are not bound to add up
                  (real 6-stem splits of four songs: -16 to -24 dB); above -10 dB sound was lost or invented,
                  and the report says so.
  bleed           for each pair of stems, how alike their spectra move over time (correlation of their
                  band envelopes); a pair above 0.7 likely shares a part and is listed.
"""

from __future__ import annotations

import itertools
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from . import config
from .util import SR, publish_folder, read_json, run_model, write_json, write_text

MODELS = {
    "htdemucs_6s": {"stems": ("vocals", "drums", "bass", "guitar", "piano", "other"),
                    "licence": "Demucs (Meta): code MIT, weights released with it"},
    "deformer": {"stems": ("drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar", "wind", "pitched_perc",
                           "keys", "sitar", "sfx", "strings"),
                 "licence": "DeFormer (Meta): code and weights CC-BY-NC 4.0: non-commercial use only"},
}
ALL_STEMS = tuple(dict.fromkeys(s for m in MODELS.values() for s in m["stems"]))
SILENT_DB = -38.0
BLEED_CORR = 0.7
SUM_BACK_DB = -10.0
CKPTS = ("deformer_m.pt", "deformer_s.pt", "deformer_paper_adv.pt", "deformer_paper.pt")


def deformer_checkpoint(ckpt: Path | None = None) -> Path:
    """--ckpt, else REA_AUDIO_DEFORMER_CKPT, else the strongest release found in <REA_AUDIO_MODELS>/deformer/."""
    if ckpt:
        return Path(ckpt)
    env = os.environ.get("REA_AUDIO_DEFORMER_CKPT")
    if env:
        return Path(env)
    d = config.MODELS / "deformer"
    for name in CKPTS:
        if (d / name).is_file():
            return d / name
    raise FileNotFoundError(
        "No DeFormer checkpoint. Download one from https://huggingface.co/facebook/DeFormer (deformer_m.pt or "
        f"deformer_s.pt) into {d}, or pass --ckpt. Licence: CC-BY-NC 4.0, non-commercial use only.")


def load_dir(d: Path, names=ALL_STEMS) -> dict[str, np.ndarray]:
    """Stems named after any separator's slots (WAV or FLAC), stereo at the package rate, padded to one length."""
    out = {}
    for name in names:
        f = next((p for p in (d / f"{name}.wav", d / f"{name}.flac") if p.exists()), None)
        if f is None:
            continue
        y, sr = sf.read(f, dtype="float32", always_2d=True)
        if sr != SR:
            y = signal.resample_poly(y, SR, sr, axis=0).astype(np.float32)
        out[name] = y[:, :2] if y.shape[1] > 1 else np.repeat(y, 2, 1)
    if not out:
        raise ValueError(f"No stems found in {d} (expected files named {', '.join(names)}).")
    n = max(len(v) for v in out.values())
    return {k: np.pad(v, ((0, n - len(v)), (0, 0))) for k, v in out.items()}


def separate(src: Path, work: Path, model: str = "htdemucs_6s", ckpt: Path | None = None
             ) -> tuple[dict[str, np.ndarray], dict]:
    """Run one separator in the model environment. Returns (stems, facts)."""
    if model not in MODELS:
        raise ValueError(f"Unknown separator {model!r}. Choose: {', '.join(MODELS)}.")
    work.mkdir(parents=True, exist_ok=True)
    if model == "htdemucs_6s":
        run_model(config.TORCH_PY, ["-m", "demucs", "-n", "htdemucs_6s", "--segment", "7", "-o", work / "sep",
                                    "--filename", "{stem}.{ext}", src], work, f"separating {src.name} into 6 stems")
        return load_dir(work / "sep" / "htdemucs_6s"), {"model": model, "licence": MODELS[model]["licence"]}
    ck = deformer_checkpoint(ckpt)
    dst = work / "deformer"
    try:
        run_model(config.TORCH_PY, [config.RUNNERS / "deformer_sep.py", src, dst, "--ckpt", ck,
                                    "--lock", config.SCRATCH / "rea-gpu.lock"], work,
                  f"separating {src.name} into 12 stems (DeFormer)")
    except RuntimeError:
        facts = read_json(dst / "separator.json") or {}
        if facts.get("error") and not facts.get("setup"):
            raise RuntimeError(f"DeFormer: {facts['error']}") from None
        if facts.get("setup"):
            raise RuntimeError(f"DeFormer: {facts.get('error')}. Setup: {facts['setup']}") from None
        raise
    facts = read_json(dst / "separator.json") or {}
    if not facts.get("ok"):
        raise RuntimeError(f"DeFormer did not finish: {facts.get('error', 'see runs.jsonl')}")
    return load_dir(dst, MODELS["deformer"]["stems"]), facts


# ---------------------------------------------------------------- the proof of a split

def _energy(x: np.ndarray) -> float:
    return float(np.sum(x.astype(np.float64) ** 2))


def _db(e: float, ref: float) -> float:
    return round(10 * math.log10(e / ref), 1) if e > 0 and ref > 0 else -math.inf


def _envelopes(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Log energy in 8 octave bands over 50 ms frames: how a stem moves, independent of its level."""
    mono = x.mean(1) if x.ndim == 2 else x
    f, _t, z = signal.stft(mono.astype(np.float64), sr, nperseg=2048, noverlap=2048 - int(0.05 * sr))
    p = np.abs(z) ** 2
    edges = 62.5 * 2 ** np.arange(9)
    return np.stack([np.log10(p[(f >= lo) & (f < hi)].sum(0) + 1e-12) for lo, hi in itertools.pairwise(edges)])


def check(mix: np.ndarray, stems: dict[str, np.ndarray], sr: int = SR) -> dict:
    n = len(mix)
    stems = {k: np.pad(v, ((0, max(0, n - len(v))), (0, 0)))[:n] for k, v in stems.items()}
    em = _energy(mix) or 1.0
    rows = {}
    frame = int(0.1 * sr)
    for k, v in stems.items():
        lv = _db(_energy(v), em)
        e = np.add.reduceat(v.astype(np.float64).mean(1) ** 2, np.arange(0, n, frame))
        top = float(e.max()) if len(e) else 0.0
        mix_e = np.add.reduceat(mix.astype(np.float64).mean(1) ** 2, np.arange(0, n, frame))
        active = (e > top * 1e-3) & (e > np.median(mix_e) * 10 ** (SILENT_DB / 10)) if top > 0 else np.zeros(len(e), bool)
        rows[k] = {"level_db": lv, "silent": lv < SILENT_DB, "active_s": round(float(active.sum()) * frame / sr, 1)}
    total = sum(stems.values(), np.zeros_like(mix))
    residual = mix - total
    sum_back = _db(_energy(residual), em)
    loud = [k for k, r in rows.items() if not r["silent"]]
    env = {k: _envelopes(stems[k], sr) for k in loud}
    bleed = []
    for i, a in enumerate(loud):
        for b in loud[i + 1:]:
            ea, eb = env[a], env[b]
            m = min(ea.shape[1], eb.shape[1])
            c = np.mean([np.corrcoef(ea[j, :m], eb[j, :m])[0, 1] for j in range(ea.shape[0])
                         if np.std(ea[j, :m]) > 0 and np.std(eb[j, :m]) > 0] or [0.0])
            if c > BLEED_CORR:
                bleed.append({"stems": [a, b], "envelope_corr": round(float(c), 2)})
    warnings = []
    # measured: htdemucs_6s and BS-RoFormer splits of four real songs sum back to -16 to -24 dB
    if sum_back > SUM_BACK_DB:
        warnings.append(f"The stems sum back to the mix only within {sum_back} dB: sound was lost or invented. "
                        "Listen to Residual.wav.")
    bleed.sort(key=lambda p: -p["envelope_corr"])
    if bleed:
        more = f" and {len(bleed) - 5} more pairs" if len(bleed) > 5 else ""
        warnings.append("Stems that move together (likely one part split in two, or bleed): "
                        + ", ".join(f"{p['stems'][0]}+{p['stems'][1]} ({p['envelope_corr']})" for p in bleed[:5])
                        + more + ".")
    return {"stems": rows, "sum_back_db": sum_back, "bleed": bleed, "warnings": warnings,
            "silent": [k for k, r in rows.items() if r["silent"]], "residual": residual}


def write(src: Path, out: Path, *, model: str = "htdemucs_6s", ckpt: Path | None = None) -> dict:
    from .util import decode
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output folder: {out}")
    if not src.is_file():
        raise ValueError(f"Provide a local audio file: {src}")
    if model not in MODELS:
        raise ValueError(f"Unknown separator {model!r}. Choose: {', '.join(MODELS)}.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        wav = Path(tmp) / "mix.wav"
        mix = decode(src.resolve(), sr=SR)
        sf.write(wav, mix, SR, subtype="FLOAT")
        stems, facts = separate(wav, Path(tmp) / "work", model, ckpt)
        rep = check(mix, stems)
        stage = Path(tmp) / "result"
        stage.mkdir()
        for k, v in stems.items():
            sf.write(stage / f"{k}.wav", v[: len(mix)], SR, subtype="FLOAT")
        sf.write(stage / "Residual.wav", rep.pop("residual"), SR, subtype="FLOAT")
        info = {"format": "audio-stems/1", "rate_hz": SR, "source": src.name, "separator": model,
                "licence": MODELS[model]["licence"],
                "separator_facts": {k: v for k, v in facts.items() if k in ("checkpoint", "device", "seconds")},
                **rep}
        write_json(stage / "stems.json", info)
        write_text(stage / "STEMS.md", _markdown(info))
        publish_folder(stage, out)
    return {"folder": str(out), **info}


def _markdown(info: dict) -> str:
    lines = [f"# Stems: {info['source']}", "", f"Separator: {info['separator']} ({info['licence']})", "",
             "| Stem | Level vs mix (dB) | Active (s) | |", "|---|---|---|---|"]
    for k, r in sorted(info["stems"].items(), key=lambda kv: -kv[1]["level_db"]):
        lines.append(f"| {k} | {r['level_db']} | {r['active_s']} | {'silent' if r['silent'] else ''} |")
    lines += ["", f"Mix minus the sum of the stems: {info['sum_back_db']} dB (Residual.wav).", ""]
    lines += [f"- {w}" for w in info["warnings"]] or ["No warnings."]
    return "\n".join(lines) + "\n"
