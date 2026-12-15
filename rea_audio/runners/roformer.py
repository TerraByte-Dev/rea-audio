"""Stronger stem separation than htdemucs_6s, on the GPU. Run by file path in rea-audio's own torch
env (never imported by the package: the main env has no torch):

    python -X utf8 roformer.py IN.wav OUT_DIR --model sw|htdemucs_ft|drumsep
                   [--models-dir DIR] [--device auto|cuda|cpu] [--lock FILE] [--overlap N]

  sw           BS-RoFormer "SW" (6 stems: bass drums other vocals guitar piano), BS-Roformer-SW.ckpt +
               BS-Roformer-SW.yaml in --models-dir
  htdemucs_ft  Demucs' fine-tuned bag of four (4 stems: drums bass other vocals; weights come through
               torch hub, i.e. the env's own TORCH_HOME)
  drumsep      MDX23C DrumSep (kick snare toms hh ride crash). IN.wav is then a DRUMS stem, not a mix.
               MDX23C-DrumSep-aufr33-jarredou.ckpt + config_drumsep_mdx23c.yaml in --models-dir

Writes OUT_DIR/<stem>.wav (44.1 kHz stereo, 32-bit float: a stem may pass full scale) and
OUT_DIR/separator.json ({ok, model, device, seconds, audio_seconds, stems, pid, ...}).

The network classes are the ones vendored in the `audio-separator` package (MIT; they are ZFTurbo's
Music-Source-Separation-Training copies of lucidrains' BS-RoFormer and of TFC-TDF v3). Only those
files are imported: audio_separator's own __init__ pulls in onnxruntime / librosa / pydub, which
this env does not have and does not need, so the two parent packages are registered as empty shells
first. Setup (once, see rea_audio.clean docstring):

    uv pip install --python <TORCH_PY> --no-deps audio-separator==0.49.1 beartype ml-collections absl-py
    uv pip install --python <TORCH_PY> --no-deps --target <REA_AUDIO_HOME>/envs/roformer-libs rotary-embedding-torch==0.6.5

`--no-deps` on purpose: with dependencies it downgrades rotary-embedding-torch in the env (Beat This!
needs the newer one) and adds numba / scikit-learn / torchvision. The RoFormer weights NEED the 0.6
rotary code (measured: with 0.9.2 the network loads without a complaint and returns noise: bass
-74 dB on a bass-heavy drop, stems summing 2.5 dB under the mix instead of 30), so 0.6.5 lives in a
side folder that only this runner puts on its path (--libs, default <env>/../roformer-libs), and
the runner refuses to run a RoFormer on any other version.

GPU: one job at a time. With --lock FILE the runner creates FILE exclusively (its PID inside),
waits while somebody else holds it, and deletes it when done. CPU: 2 threads.
Exit 3 = a package or a weight file is missing (the JSON says which and how to get it).
"""

import json
import os
import sys
import time
from pathlib import Path

SR = 44100
THREADS = 2
MODELS = {
    "sw": {"ckpt": "BS-Roformer-SW.ckpt", "yaml": "BS-Roformer-SW.yaml", "arch": "bs_roformer"},
    "drumsep": {"ckpt": "MDX23C-DrumSep-aufr33-jarredou.ckpt", "yaml": "config_drumsep_mdx23c.yaml", "arch": "mdx23c"},
    "htdemucs_ft": {"arch": "demucs"},
}
URL = "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/"


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


class GpuLock:
    """Exclusive lock file with our PID in it; waits while another job holds it."""

    def __init__(self, path, wait_s: float = 3600.0):
        self.path, self.wait_s, self.held = (Path(path) if path else None), wait_s, False

    def __enter__(self):
        if self.path is None:
            return self
        t0 = time.monotonic()
        while True:
            try:
                fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                self.held = True
                return self
            except FileExistsError:
                if time.monotonic() - t0 > self.wait_s:
                    raise TimeoutError(f"GPU lock {self.path} still held after {self.wait_s:.0f} s")
                time.sleep(2.0)

    def __exit__(self, *exc):
        if self.held:
            try:
                os.remove(self.path)
            except OSError:
                pass
        return False


def _vendored():
    """Make `audio_separator.separator.uvr_lib_v5.*` importable without running audio_separator's
    own __init__ files (they import the whole separator app)."""
    import importlib.util
    import types
    spec = importlib.util.find_spec("audio_separator")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("audio-separator is not installed")
    root = Path(list(spec.submodule_search_locations)[0])
    for name, p in (("audio_separator", root), ("audio_separator.separator", root / "separator")):
        if name not in sys.modules or not getattr(sys.modules[name], "_rea_shell", False):
            m = types.ModuleType(name)
            m.__path__ = [str(p)]
            m._rea_shell = True
            sys.modules[name] = m


def _load_yaml(path: Path) -> dict:
    import yaml

    class L(yaml.SafeLoader):
        pass

    L.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node)))
    return yaml.load(path.read_text(encoding="utf-8"), Loader=L)


def _state(path: Path):
    import torch
    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    for k in ("state_dict", "state", "model"):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
            sd = sd[k]
    return sd


def build(model: str, models_dir: Path):
    """(net, cfg dict, stem names). Raises FileNotFoundError naming the missing file."""
    spec = MODELS[model]
    ck, ya = models_dir / spec["ckpt"], models_dir / spec["yaml"]
    for p in (ck, ya):
        if not p.exists():
            raise FileNotFoundError(f"{p} is missing: download {URL}{p.name}")
    cfg = _load_yaml(ya)
    _vendored()
    if spec["arch"] == "bs_roformer":
        from importlib.metadata import version
        import rotary_embedding_torch
        where = Path(rotary_embedding_torch.__file__).parent.parent
        dist = [d for d in where.glob("rotary_embedding_torch-*.dist-info")]
        ver = dist[0].name.split("-")[1].removesuffix(".dist-info") if dist else version("rotary-embedding-torch")
        if not ver.startswith("0.6."):
            raise ImportError(f"rotary-embedding-torch {ver} at {where}: the RoFormer weights need 0.6.x "
                              f"(uv pip install --no-deps --target <libs> rotary-embedding-torch==0.6.5, then --libs <libs>)")
        from audio_separator.separator.uvr_lib_v5.roformer.bs_roformer import BSRoformer
        import inspect
        ok = set(inspect.signature(BSRoformer.__init__).parameters)
        net = BSRoformer(**{k: v for k, v in cfg["model"].items() if k in ok})
    else:
        from ml_collections import ConfigDict
        from audio_separator.separator.uvr_lib_v5.tfc_tdf_v3 import TFC_TDF_net
        net = TFC_TDF_net(ConfigDict(cfg), "cpu")
    missing, unexpected = net.load_state_dict(_state(ck), strict=False)
    if missing or unexpected:
        raise RuntimeError(f"{ck.name}: weights do not fit the network ({len(missing)} missing, "
                           f"{len(unexpected)} unexpected keys, e.g. {(list(missing) + list(unexpected))[:3]})")
    return net.eval(), cfg, list(cfg["training"]["instruments"])


def demix(net, mix, chunk: int, overlap: int, n_stems: int, device, amp: bool, progress=None):
    """Windowed overlap-add over the whole track. mix: (2, n) float tensor on the CPU. -> (stems, 2, n)."""
    import torch
    n = mix.shape[-1]
    step = max(1, chunk // max(1, overlap))
    border = chunk - step
    padded = n > 2 * border and border > 0
    if padded:
        mix = torch.nn.functional.pad(mix[None], (border, border), mode="reflect")[0]
    fade = chunk // 10
    win = torch.ones(chunk)
    win[:fade] = torch.linspace(0, 1, fade)
    win[-fade:] = torch.linspace(1, 0, fade)
    total = mix.shape[-1]
    out = torch.zeros((n_stems, 2, total), dtype=torch.float32)
    cnt = torch.zeros(total, dtype=torch.float32)
    i = 0
    while i < total:
        part = mix[:, i:i + chunk]
        ln = part.shape[-1]
        if ln < chunk:
            mode = "reflect" if ln > chunk // 2 + 1 else "constant"
            part = torch.nn.functional.pad(part[None], (0, chunk - ln), mode=mode)[0]
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=amp):
            y = net(part[None].to(device))
        y = y.float().cpu()[0]
        if y.dim() == 2:           # one stem: (2, t)
            y = y[None]
        w = win.clone()
        if i == 0:
            w[:fade] = 1
        if i + chunk >= total:
            w[-fade:] = 1
        out[..., i:i + ln] += y[..., :ln] * w[:ln]
        cnt[i:i + ln] += w[:ln]
        i += step
        if progress:
            progress(min(1.0, i / total))
    out /= cnt.clamp_min(1e-6)
    if padded:
        out = out[..., border:-border]
    return out


def run_demucs(mix, device):
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    bag = get_model("htdemucs_ft")
    ref = mix.mean(0)
    mu, sd = ref.mean(), ref.std() + 1e-8
    with torch.inference_mode():
        y = apply_model(bag, ((mix - mu) / sd)[None], shifts=1, split=True, overlap=0.25, device=device,
                        num_workers=0, progress=False)[0]
    return (y * sd + mu).float().cpu(), list(bag.sources)


def main() -> int:
    args = list(sys.argv[1:])

    def opt(name, default=None):
        if name in args:
            i = args.index(name)
            v = args[i + 1]
            del args[i:i + 2]
            return v
        return default

    model = opt("--model", "sw")
    models_dir = Path(opt("--models-dir", "") or Path(os.environ.get("TORCH_HOME", ".")).parent / "roformer")
    device_arg = opt("--device", "auto")
    lock = opt("--lock")
    libs = Path(opt("--libs", "") or Path(sys.prefix).parent / "roformer-libs")
    if libs.is_dir():
        sys.path.insert(0, str(libs))
    overlap = opt("--overlap")
    src, out = Path(args[0]), Path(args[1])
    facts = {"ok": False, "model": model, "pid": os.getpid(), "source": str(src)}
    os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
    try:
        import numpy as np
        import soundfile as sf
        import torch
    except ImportError as e:
        facts["error"] = f"missing package in {sys.executable}: {e}"
        _write_json(out / "separator.json", facts)
        print(json.dumps(facts))
        return 3
    torch.set_num_threads(THREADS)
    if model not in MODELS:
        print(f"unknown model {model}: one of {sorted(MODELS)}")
        return 2
    y, sr = sf.read(str(src), dtype="float32", always_2d=True)
    if sr != SR:
        print(f"{src} is {sr} Hz: this runner takes {SR} Hz (rea-audio's master.wav / stems)")
        return 2
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    mix = torch.from_numpy(np.ascontiguousarray(y[:, :2].T))
    device = torch.device("cuda" if (device_arg in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
    facts.update(device=device.type, audio_seconds=round(mix.shape[-1] / SR, 2))
    t0 = time.monotonic()
    try:
        with GpuLock(lock if device.type == "cuda" else None):
            facts["lock_wait_s"] = round(time.monotonic() - t0, 1)
            t1 = time.monotonic()
            if MODELS[model]["arch"] == "demucs":
                stems, names = run_demucs(mix, device)
            else:
                net, cfg, names = build(model, models_dir)
                net = net.to(device)
                chunk = int(cfg["audio"]["chunk_size"])
                ov = int(overlap or cfg.get("inference", {}).get("num_overlap", 2))
                stems = demix(net, mix, chunk, ov, len(names), device, amp=device.type == "cuda")
                facts.update(chunk=chunk, overlap=ov)
                del net
            if device.type == "cuda":
                facts["vram_peak_mb"] = int(torch.cuda.max_memory_allocated() / 2 ** 20)
                torch.cuda.empty_cache()
            facts["seconds"] = round(time.monotonic() - t1, 1)
    except (ImportError, FileNotFoundError) as e:
        facts["error"] = str(e)
        _write_json(out / "separator.json", facts)
        print(json.dumps(facts))
        return 3
    out.mkdir(parents=True, exist_ok=True)
    arr = stems.numpy()
    facts["stems"] = {}
    for k, name in enumerate(names):
        p = out / f"{name}.wav"
        tmp = out / f"{name}.tmp.wav"
        sf.write(str(tmp), arr[k].T, SR, subtype="FLOAT")
        os.replace(tmp, p)
        facts["stems"][name] = {"file": p.name, "rms_db": round(float(10 * np.log10(np.mean(arr[k] ** 2) + 1e-12)), 1)}
    resid = mix.numpy() - arr.sum(axis=0)
    facts["sum_residual_db"] = round(float(10 * np.log10((np.mean(resid ** 2) + 1e-12) / (np.mean(mix.numpy() ** 2) + 1e-12))), 1)
    if model != "drumsep" and facts["sum_residual_db"] > -10:
        facts["suspect"] = "the stems do not add up to the mix (a broken model load looks like this)"
    facts["ok"] = True
    _write_json(out / "separator.json", facts)
    print(json.dumps(facts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
