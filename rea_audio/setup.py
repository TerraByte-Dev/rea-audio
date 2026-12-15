"""`rea-audio setup`: build everything a breakdown needs on a machine that has only uv, ffmpeg and
this package, and `rea-audio doctor`: say what is missing and the exact command that fixes it.

What setup builds, all under one home (REA_AUDIO_HOME, default = the platform cache dir; choose
another once with `rea-audio setup --home <dir>`, which is remembered in ~/.rea-audio/config.json):

    <home>/envs/torch        torch + torchaudio (CUDA wheels when nvidia-smi answers, else CPU),
                             demucs, beat_this, yt-dlp
    <home>/envs/sheetsage    torch 2.8.0 + the transformers pins SheetSage2 needs
    <home>/models/hf         Hugging Face cache of those two envs only (htdemucs_6s, htdemucs,
                             SheetSage2 + MERT-v2-FullSong at pinned revisions)
    <home>/models/torch      torch hub cache of the torch env (beat_this final0)
    <home>/models/essentia   Discogs-EffNet + genre head (sizes and sha256 from rea_audio/style.py)
    <home>/soundfonts        GeneralUser GS, only when no soundfont is configured
    <home>/setup.json        what was done, how big, how long

Rules:
- Each step first checks whether it is already done, so a second run does nothing and an
  interrupted run resumes (uv and the Hugging Face hub resume their own downloads; plain files
  resume from a .part file).
- Sizes are printed before anything is downloaded; --dry-run prints them and stops.
- HF_HOME / TORCH_HOME are never set for the user or for this process. Each own env gets a
  `rea_audio_home.pth` so only that interpreter looks in <home>/models.
- Nothing is ever installed into an interpreter rea-audio did not create (REA_AUDIO_TORCH_PY,
  PianoReel's venvs): setup only writes under <home>/envs.
- Every child process is logged with its PID in <home>/setup-runs.jsonl before it is waited on.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import config

PYTHON_VERSION = "3.11"
UV_INSTALL = ('powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"'
              if sys.platform.startswith("win") else "curl -LsSf https://astral.sh/uv/install.sh | sh")

# --- pins -----------------------------------------------------------------------------------
BASIC_PITCH = "basic-pitch==0.4.0"       # installed --no-deps: its deps pull TensorFlow; it runs on onnxruntime
TORCH_ENV_PKGS = ["torch", "torchaudio", "demucs==4.1.0", "beat-this==1.1.0", "soundfile", "yt-dlp"]
SHEETSAGE_TORCH = ["torch==2.8.0", "torchaudio==2.8.0"]
SHEETSAGE_CUDA = "cu126"                 # the build SheetSage2 was proven on (PianoReel)
# From PianoReel/requirements-sheetsage.txt (2026-12-11), the set SheetSage2's remote code runs with.
SHEETSAGE_PKGS = ["transformers==4.45.2", "huggingface-hub==0.36.0", "safetensors==0.5.3", "numpy==1.24.3",
                  "scipy==1.13.1", "mir_eval==0.8.2", "pretty_midi==0.2.10", "mido==1.3.3", "setuptools==78.1.1",
                  "soundfile"]
SHEETSAGE_REPO, SHEETSAGE_REV = "m-a-p/SheetSage2", "b83c3d79a6d98bcffaf8f9ed112c90aa887887bc"  # = runners/sheetsage.py
MERT_REPO = "m-a-p/MERT-v2-FullSong"     # pulled in by SheetSage2 itself, at the revision it pins
DEMUCS_MODELS = {"htdemucs_6s": "adefossez/HTDemucs-6s", "htdemucs": "adefossez/HTDemucs"}
BEATS_FILE = "beat_this-final0.ckpt"
BEATS_SIZE, BEATS_SHA = 81058141, "8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331"
ESSENTIA_URLS = {
    "discogs-effnet-bsdynamic-1.onnx":
        "https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs-effnet-bsdynamic-1.onnx",
    "genre_discogs400-discogs-effnet-1.pb":
        "https://essentia.upf.edu/models/classification-heads/genre_discogs400/genre_discogs400-discogs-effnet-1.pb",
    "genre_discogs400-discogs-effnet-1.json":
        "https://essentia.upf.edu/models/classification-heads/genre_discogs400/genre_discogs400-discogs-effnet-1.json",
}
SF2_URL = "https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/main/GeneralUser-GS.sf2"
SF2_SIZE, SF2_SHA = 32319396, "9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe"
BANDIT_NAME = "bandit-v2-multi.onnx"
BANDIT_URL = "https://github.com/xuankhanh/MediaDownloader/releases/download/separator-models-v1/bandit-v2-multi.onnx"
BANDIT_SIZE, BANDIT_SHA = 149188142, "319b6293f007e27b43026953ef80d88bb000cf52bbc5ffc382683c97445171e4"  # = lifted/bandit.py


class SetupError(RuntimeError):
    """A step failed in a way the user can act on; the message carries the fix."""


def say(msg: str = "") -> None:
    print(msg, flush=True)


# --- context --------------------------------------------------------------------------------

@dataclass
class Ctx:
    """Resolved paths + options for one setup / doctor call. Built from config.resolve(), so a
    --home written a moment ago is honoured without re-importing config."""
    paths: dict
    cpu: bool = False
    backend: str | None = None       # explicit uv --torch-backend (e.g. cu128); overrides detection
    force: bool = False
    gpu: str | None = None           # GPU name from nvidia-smi, None = no usable NVIDIA GPU
    notes: list = field(default_factory=list)

    @property
    def home(self) -> Path: return self.paths["APP_HOME"]
    @property
    def envs(self) -> Path: return self.paths["ENVS"]
    @property
    def models(self) -> Path: return self.paths["MODELS"]
    @property
    def hf(self) -> Path: return self.models / "hf"
    @property
    def torch_home(self) -> Path: return self.models / "torch"
    @property
    def cuda(self) -> bool: return bool(self.gpu) and not self.cpu

    def env_dir(self, name: str) -> Path: return self.envs / name
    def py(self, name: str) -> Path: return config.env_python(self.env_dir(name))
    def env_ok(self, name: str) -> bool:
        return self.py(name).exists() and (self.env_dir(name) / config.OK_MARKER).exists()

    def torch_backend(self, env: str) -> str:
        if self.backend:
            return self.backend
        if not self.cuda:
            return "cpu"
        return SHEETSAGE_CUDA if env == "sheetsage" else "auto"

    def model_env(self) -> dict:
        """Environment for a setup child that touches weights: the runner env + this home's caches.
        Same values the env's .pth sets, given explicitly so a fetch never lands in ~/.cache."""
        env = config.runner_env()
        env.update(HF_HOME=str(self.hf), TORCH_HOME=str(self.torch_home), HF_HUB_DISABLE_PROGRESS_BARS="1",
                   HF_HUB_DISABLE_SYMLINKS_WARNING="1")
        for k in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "HF_HUB_OFFLINE"):
            env.pop(k, None)
        return env


def detect_gpu() -> str | None:
    """Name of the first NVIDIA GPU when nvidia-smi works, else None (CPU wheels)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    line = (r.stdout or "").strip().splitlines()
    return line[0].strip() if r.returncode == 0 and line else None


def make_ctx(cpu: bool = False, backend: str | None = None, force: bool = False, gpu: str | None | bool = True) -> Ctx:
    return Ctx(paths=config.resolve(), cpu=cpu, backend=backend, force=force,
               gpu=detect_gpu() if gpu is True else (gpu or None))


# --- small tools ----------------------------------------------------------------------------

def uv_exe() -> str:
    exe = shutil.which("uv")
    if not exe:
        raise SetupError(f"uv is not on PATH. Install it, open a new terminal, run setup again:\n    {UV_INSTALL}")
    return exe


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_bytes(path: Path) -> int:
    """Bytes on disk under a folder, counting a hard-linked file once and never following links
    (a Hugging Face snapshot links to its blobs)."""
    total, seen = 0, set()
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                st = os.lstat(os.path.join(root, name))
            except OSError:
                continue
            key = (st.st_dev, st.st_ino) if st.st_ino else None
            if key and key in seen:
                continue
            if key:
                seen.add(key)
            total += st.st_size
    return total


def human(n: float | None) -> str:
    if n is None:
        return "-"
    n = float(n)
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB" if n >= 1e6 else f"{max(n, 0) / 1e3:.0f} kB"


def _write_json(path: Path, obj) -> None:
    from .util import write_json
    write_json(path, obj)


def _read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def run_logged(ctx: Ctx, cmd: list, label: str, env: dict | None = None, quiet: bool = False,
               timeout: int = 7200) -> str:
    """Run a child, record its PID first, return its output. quiet=False lets the child print its
    own progress (uv); quiet=True captures it and shows the tail only on failure."""
    ctx.home.mkdir(parents=True, exist_ok=True)
    runs = ctx.home / "setup-runs.jsonl"
    cmd = [str(c) for c in cmd]
    t0 = time.monotonic()
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT if quiet else None,
                         text=True, encoding="utf-8", errors="replace")
    with open(runs, "a", encoding="utf-8") as f:
        f.write(json.dumps({"label": label, "pid": p.pid, "cmd": cmd, "start": time.time()}) + "\n")
    try:
        out, _ = p.communicate(timeout=timeout)
    except BaseException:
        p.kill()
        p.wait()
        raise
    with open(runs, "a", encoding="utf-8") as f:
        f.write(json.dumps({"label": label, "pid": p.pid, "exit": p.returncode,
                            "seconds": round(time.monotonic() - t0, 1)}) + "\n")
    if p.returncode != 0:
        tail = "\n".join((out or "").strip().splitlines()[-25:])
        raise SetupError(f"{label} failed (exit {p.returncode})" + (f":\n{tail}" if tail else ""))
    return out or ""


def run_py(ctx: Ctx, env_name: str, code: str, label: str, offline: bool = False, timeout: int = 7200) -> str:
    env = ctx.model_env()
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
    return run_logged(ctx, [ctx.py(env_name), "-X", "utf8", "-c", code], label, env=env, quiet=True, timeout=timeout)


def last_json(text: str) -> dict:
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    return {}


def fetch(url: str, dest: Path, size: int | None, digest: str | None, opener=urllib.request.urlopen) -> int:
    """Download url to dest: resumes from dest.part, checks size and sha256, renames into place.
    A file that fails the check is removed, so a retry starts clean. Returns bytes downloaded."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    got = 0
    if size is None or have < size:
        headers = {"User-Agent": "rea-audio-setup"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with opener(urllib.request.Request(url, headers=headers), timeout=60) as r:
                resumed = have and getattr(r, "status", 200) == 206
                with open(part, "ab" if resumed else "wb") as f:
                    for chunk in iter(lambda: r.read(1 << 20), b""):
                        f.write(chunk)
                        got += len(chunk)
        except (urllib.error.URLError, OSError) as e:
            raise SetupError(f"download failed ({e}): {url}\n    run the same command again to resume") from e
    n = part.stat().st_size
    if (size is not None and n != size) or (digest and sha256(part) != digest):
        part.unlink()
        raise SetupError(f"{dest.name}: downloaded file does not match the recorded size/sha256 "
                         f"({n} bytes; expected {size}). The publisher may have changed it: {url}")
    os.replace(part, dest)
    return got


def file_ok(path: Path, size: int, digest: str | None = None) -> bool:
    return path.is_file() and path.stat().st_size == size and (digest is None or sha256(path) == digest)


def hf_repo_dir(ctx: Ctx, repo: str) -> Path:
    return ctx.hf / "hub" / ("models--" + repo.replace("/", "--"))


def hf_has(ctx: Ctx, repo: str, suffix: str, revision: str | None = None) -> bool:
    """A snapshot of repo (a given revision, or any) holds a non-empty file ending in suffix."""
    snaps = hf_repo_dir(ctx, repo) / "snapshots"
    for snap in ([snaps / revision] if revision else (sorted(snaps.iterdir()) if snaps.is_dir() else [])):
        if snap.is_dir() and any(f.name.endswith(suffix) and f.stat().st_size > 0 for f in snap.iterdir() if f.is_file()):
            return True
    return False


def hf_verify(ctx: Ctx, repo: str) -> tuple[bool, int, str]:
    """Re-hash a cached repo: the hub names every large-file blob by its sha256, so the name is the
    expected hash. Returns (ok, bytes, note). Newer hub versions keep the bytes in a shared store
    and link to them from the repo's blobs folder, so sizes and hashes are read through the link.
    Without blobs (no symlink rights) there is no name to check against and only the size is reported."""
    d = hf_repo_dir(ctx, repo)
    blobs = [b for b in (d / "blobs").iterdir() if b.is_file()] if (d / "blobs").is_dir() else []
    big = [b for b in blobs if len(b.name) == 64]
    bad = [b.name[:12] for b in big if sha256(b) != b.name]
    n = sum(b.stat().st_size for b in blobs) or dir_bytes(d)
    if bad:
        return False, n, f"corrupt blobs: {', '.join(bad)} (delete {d} and run setup again)"
    return True, n, f"{len(big)} weight file(s) sha256-verified" if big else "no hashed blobs to verify"


# --- steps ----------------------------------------------------------------------------------

@dataclass
class Step:
    key: str
    what: str
    gpu_mb: tuple          # (download MB, MB on disk) with CUDA wheels; disk measured 2026-12-11 on Windows
    cpu_mb: tuple          # same with CPU wheels (estimates for the two env steps, not measured)
    done: Callable[[Ctx], bool]
    run: Callable[[Ctx], dict]
    needs: tuple = ()
    optional: bool = False  # only with --with-<key> or --only <key>

    def mb(self, ctx: Ctx) -> tuple:
        return self.gpu_mb if ctx.cuda else self.cpu_mb


def _main_done(ctx: Ctx) -> bool:
    return importlib.util.find_spec("basic_pitch") is not None


def _main_run(ctx: Ctx) -> dict:
    exe = shutil.which("uv")
    cmd = [exe, "pip", "install", "--python", sys.executable, "--no-deps", BASIC_PITCH] if exe else \
        [sys.executable, "-m", "pip", "install", "--no-deps", BASIC_PITCH]
    run_logged(ctx, cmd, "install basic-pitch (no deps)")
    importlib.invalidate_caches()
    return {"detail": BASIC_PITCH}


def pth_text(ctx: Ctx) -> str:
    """One line executed by `site` when an own env's interpreter starts: its weights live in this
    home, whatever the user's shell says. ascii() keeps the file readable under any locale."""
    return ("import os; os.environ['HF_HOME'] = %s; os.environ['TORCH_HOME'] = %s; "
            "os.environ.pop('HF_HUB_CACHE', None); os.environ.pop('HUGGINGFACE_HUB_CACHE', None); "
            "os.environ.pop('TRANSFORMERS_CACHE', None)\n" % (ascii(str(ctx.hf)), ascii(str(ctx.torch_home))))


def write_pth(ctx: Ctx, name: str) -> Path:
    from .util import write_text
    purelib = run_logged(ctx, [ctx.py(name), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                         f"{name} env: site-packages path", quiet=True).strip().splitlines()[-1]
    return write_text(Path(purelib) / config.PTH_NAME, pth_text(ctx))


_PROBE = {
    "torch": ("import json, torch, torchaudio, demucs, beat_this, yt_dlp.version, soundfile, importlib.metadata as m\n"
              "print(json.dumps({'torch': torch.__version__, 'torchaudio': torchaudio.__version__, "
              "'cuda': bool(torch.cuda.is_available()), "
              "'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', "
              "'demucs': m.version('demucs'), 'beat_this': m.version('beat-this'), "
              "'yt_dlp': yt_dlp.version.__version__}))"),
    "sheetsage": ("import json, torch, transformers, huggingface_hub, soundfile, mir_eval, pretty_midi\n"
                  "print(json.dumps({'torch': torch.__version__, 'transformers': transformers.__version__, "
                  "'huggingface_hub': huggingface_hub.__version__, 'cuda': bool(torch.cuda.is_available()), "
                  "'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}))"),
}


def build_env(ctx: Ctx, name: str, packages: list) -> dict:
    """Create (or finish) <home>/envs/<name>, install, import-check, write the .pth and the marker."""
    uv = uv_exe()
    d = ctx.env_dir(name)
    marker = d / config.OK_MARKER
    if marker.exists():
        marker.unlink()                     # being rebuilt: not usable until it passes again
    d.parent.mkdir(parents=True, exist_ok=True)
    backend = ctx.torch_backend(name)
    run_logged(ctx, [uv, "venv", "--python", PYTHON_VERSION, "--allow-existing", d], f"{name} env: create")
    run_logged(ctx, [uv, "pip", "install", "--python", ctx.py(name), "--torch-backend", backend, *packages],
               f"{name} env: install ({backend})")
    info = last_json(run_py(ctx, name, _PROBE[name], f"{name} env: import check", timeout=900))
    if not info:
        raise SetupError(f"{name} env: the import check printed nothing usable")
    if backend != "cpu" and not info.get("cuda"):
        ctx.notes.append(f"{name} env: CUDA wheels installed but torch sees no GPU (driver too old for {backend}?). "
                         f"It will run on CPU. To switch: rea-audio setup --only {name} --force --torch-backend cu126  (or --cpu)")
    write_pth(ctx, name)
    lock = run_logged(ctx, [uv, "pip", "freeze", "--python", ctx.py(name)], f"{name} env: freeze", quiet=True)
    from .util import write_text
    write_text(d / "requirements.lock", lock)
    info.update(backend=backend, built=time.strftime("%Y-%m-%d %H:%M"))
    _write_json(marker, info)
    return {"detail": f"torch {info.get('torch')} on {info.get('device')}", "bytes": dir_bytes(d), "info": info}


def _demucs_done(ctx: Ctx) -> bool:
    legacy = ctx.torch_home / "hub" / "checkpoints"
    def has(repo: str, sig: str) -> bool:
        return hf_has(ctx, repo, ".safetensors") or (legacy.is_dir() and any(legacy.glob(f"{sig}-*.th")))
    return has(DEMUCS_MODELS["htdemucs_6s"], "5c90dfd2") and has(DEMUCS_MODELS["htdemucs"], "955717e8")


def _demucs_run(ctx: Ctx) -> dict:
    code = ("import json\nfrom demucs.pretrained import get_model\n"
            "out = {}\n"
            "for n in %r:\n    m = get_model(n)\n    out[n] = list(m.sources)\n"
            "print(json.dumps(out))" % (list(DEMUCS_MODELS),))
    got = last_json(run_py(ctx, "torch", code, "weights: htdemucs_6s + htdemucs"))
    if len(got.get("htdemucs_6s", [])) != 6:
        raise SetupError(f"htdemucs_6s did not load as a 6-stem model: {got}")
    total, notes = 0, []
    for repo in DEMUCS_MODELS.values():
        if hf_repo_dir(ctx, repo).is_dir():
            ok, n, note = hf_verify(ctx, repo)
            if not ok:
                raise SetupError(f"{repo}: {note}")
            total += n
            notes.append(note)
    legacy = ctx.torch_home / "hub" / "checkpoints"
    total += sum(f.stat().st_size for f in legacy.glob("*.th")) if legacy.is_dir() else 0
    return {"detail": "6 stems: " + " ".join(got["htdemucs_6s"]), "bytes": total}


def _beats_path(ctx: Ctx) -> Path:
    return ctx.torch_home / "hub" / "checkpoints" / BEATS_FILE


def _beats_done(ctx: Ctx) -> bool:
    return file_ok(_beats_path(ctx), BEATS_SIZE)


def _beats_run(ctx: Ctx) -> dict:
    p = _beats_path(ctx)
    if p.exists() and not file_ok(p, BEATS_SIZE):
        p.unlink()                           # a truncated download: torch hub would try to load it
    run_py(ctx, "torch", "from beat_this.inference import load_checkpoint\nload_checkpoint('final0')\nprint('ok')",
           "weights: beat_this final0")
    if not file_ok(p, BEATS_SIZE, BEATS_SHA):
        raise SetupError(f"{p} does not match the recorded size/sha256 of beat_this final0 "
                         "(the authors may have replaced it; delete the file and run setup again)")
    return {"detail": "sha256 ok", "bytes": BEATS_SIZE}


def _sheetsage_w_done(ctx: Ctx) -> bool:
    return hf_has(ctx, SHEETSAGE_REPO, "model.safetensors", SHEETSAGE_REV) and hf_has(ctx, MERT_REPO, "model.safetensors")


_SS_LOAD = ("import json, time\nfrom transformers import AutoModel\nt = time.time()\n"
            "m = AutoModel.from_pretrained(%r, revision=%r, trust_remote_code=True).eval()\n"
            "print(json.dumps({'params_m': round(sum(p.numel() for p in m.parameters()) / 1e6, 1), "
            "'load_s': round(time.time() - t, 1)}))" % (SHEETSAGE_REPO, SHEETSAGE_REV))


def _sheetsage_w_run(ctx: Ctx) -> dict:
    run_py(ctx, "sheetsage", _SS_LOAD, "weights: SheetSage2 + MERT-v2-FullSong (download)")
    # the pipeline always runs SheetSage2 with HF_HUB_OFFLINE=1: prove that load works from this cache
    info = last_json(run_py(ctx, "sheetsage", _SS_LOAD, "weights: SheetSage2 offline load check", offline=True))
    if not info:
        raise SetupError("SheetSage2 downloaded but did not load offline")
    total = 0
    for repo in (SHEETSAGE_REPO, MERT_REPO):
        ok, n, note = hf_verify(ctx, repo)
        if not ok:
            raise SetupError(f"{repo}: {note}")
        total += n
    return {"detail": f"loads offline, {info.get('params_m')} M parameters, sha256 ok", "bytes": total}


def _style_files() -> dict:
    from . import style
    return style.FILES


def _style_done(ctx: Ctx) -> bool:
    d = ctx.models / "essentia"
    return all(file_ok(d / n, size) for n, (size, _) in _style_files().items())


def _style_run(ctx: Ctx) -> dict:
    d, got = ctx.models / "essentia", 0
    for n, (size, digest) in _style_files().items():
        if not file_ok(d / n, size, digest):
            got += fetch(ESSENTIA_URLS[n], d / n, size, digest)
    return {"detail": "sha256 ok", "bytes": sum(s for s, _ in _style_files().values()), "downloaded": got}


def _soundfont_done(ctx: Ctx) -> bool:
    return Path(ctx.paths["SOUNDFONT"]).is_file()


def _soundfont_run(ctx: Ctx) -> dict:
    dest = Path(ctx.paths["OWN_SOUNDFONT"])
    if Path(ctx.paths["SOUNDFONT"]) != dest:
        raise SetupError(f"REA_AUDIO_SF2 points at {ctx.paths['SOUNDFONT']}, which does not exist. "
                         "Unset it (setup then installs GeneralUser GS) or put a .sf2 there.")
    fetch(SF2_URL, dest, SF2_SIZE, SF2_SHA)
    return {"detail": "GeneralUser GS, sha256 ok", "bytes": SF2_SIZE}


def bandit_path(ctx: Ctx) -> Path | None:
    for d in (ctx.models, Path(os.environ.get("REA_VIDEO_MODELS") or Path.home() / ".cache" / "rea-video" / "models")):
        if (Path(d) / BANDIT_NAME).is_file():
            return Path(d) / BANDIT_NAME
    return None


def _bandit_done(ctx: Ctx) -> bool:
    return bandit_path(ctx) is not None


def _bandit_run(ctx: Ctx) -> dict:
    fetch(BANDIT_URL, ctx.models / BANDIT_NAME, BANDIT_SIZE, BANDIT_SHA)
    return {"detail": "sha256 ok", "bytes": BANDIT_SIZE}


# BandIt on the GPU: its own small env, because the GPU builds of onnxruntime install the same
# module folder as the plain one and whichever lands last wins (see lifted/bandit.py).
BANDIT_GPU_ENV = "bandit"                # = lifted/bandit.py GPU_ENV
BANDIT_GPU_PROBE = ("import json, onnxruntime as o, numpy, soundfile\n"
                    "print(json.dumps({'onnxruntime': o.__version__, 'providers': o.get_available_providers()}))")


def bandit_gpu_package(platform: str | None = None) -> str | None:
    """The onnxruntime build with a GPU provider for this OS: DirectML on Windows (any DX12 GPU, no
    CUDA libraries needed), CUDA on Linux. None on macOS (no GPU build to install: BandIt runs on the CPU)."""
    platform = platform or sys.platform
    return "onnxruntime-directml" if platform.startswith("win") else None if platform == "darwin" else "onnxruntime-gpu"


def _bandit_gpu_done(ctx: Ctx) -> bool:
    return ctx.env_ok(BANDIT_GPU_ENV)


def _bandit_gpu_run(ctx: Ctx) -> dict:
    pkg = bandit_gpu_package()
    if pkg is None:
        raise SetupError("bandit-gpu: no GPU build of onnxruntime for this OS; BandIt runs on the CPU (nothing to do)")
    uv = uv_exe()
    d = ctx.env_dir(BANDIT_GPU_ENV)
    marker = d / config.OK_MARKER
    if marker.exists():
        marker.unlink()
    d.parent.mkdir(parents=True, exist_ok=True)
    run_logged(ctx, [uv, "venv", "--python", PYTHON_VERSION, "--allow-existing", d], "bandit env: create")
    run_logged(ctx, [uv, "pip", "install", "--python", ctx.py(BANDIT_GPU_ENV), pkg, "numpy", "soundfile"],
               f"bandit env: install {pkg}")
    info = last_json(run_py(ctx, BANDIT_GPU_ENV, BANDIT_GPU_PROBE, "bandit env: import check", timeout=300))
    gpu = [p for p in info.get("providers", []) if p in ("CUDAExecutionProvider", "DmlExecutionProvider")]
    if not gpu:
        raise SetupError(f"bandit-gpu: {pkg} installed but offers no GPU provider ({info.get('providers')}); "
                         "BandIt keeps running on the CPU")
    info.update(package=pkg, built=time.strftime("%Y-%m-%d %H:%M"))
    _write_json(marker, info)
    return {"detail": f"{pkg} {info.get('onnxruntime')} ({gpu[0]})", "bytes": dir_bytes(d), "info": info}


# Words for speech: faster-whisper (MIT) into rea-audio's own torch env, weights under <models>/whisper.
WHISPER_PKG = "faster-whisper==1.2.1"    # = speech.WHISPER_PKG
WHISPER_MODEL = "small"
WHISPER_FETCH = ("import json, sys, faster_whisper\n"
                 "from faster_whisper import WhisperModel\n"
                 "WhisperModel(sys.argv[1], device='cpu', compute_type='int8', download_root=sys.argv[2])\n"
                 "print(json.dumps({'faster_whisper': faster_whisper.__version__}))")


def whisper_dir(ctx: Ctx) -> Path:
    return ctx.models / "whisper"


def _whisper_done(ctx: Ctx) -> bool:
    env = ctx.env_dir("torch")
    pkg = (env / "Lib" / "site-packages" / "faster_whisper").is_dir() or any(env.glob("lib/python*/site-packages/faster_whisper"))
    return pkg and any(whisper_dir(ctx).glob(f"models--*faster-whisper-{WHISPER_MODEL}/snapshots/*/model.bin"))


# faster-whisper runs on CUDA through ctranslate2, which needs cuBLAS 12 at run time; the CUDA torch wheels on
# Windows do not ship it as a loadable package (runners/transcribe.py adds site-packages/nvidia/*/bin to the DLL path)
WHISPER_CUDA_PKGS = ["nvidia-cublas-cu12==12.9.2.10"]
SPEAKER_PKG = "speechbrain==1.1.2"       # = speech.SPEAKER_PKG (1.0.3 breaks on torchaudio 2.11)


def _whisper_run(ctx: Ctx) -> dict:
    pkgs = [WHISPER_PKG] + (WHISPER_CUDA_PKGS if ctx.cuda else [])
    run_logged(ctx, [uv_exe(), "pip", "install", "--python", ctx.py("torch"), *pkgs], f"torch env: install {' '.join(pkgs)}")
    d = whisper_dir(ctx)
    d.mkdir(parents=True, exist_ok=True)
    code = WHISPER_FETCH.replace("sys.argv[1]", repr(WHISPER_MODEL)).replace("sys.argv[2]", repr(str(d)))
    info = last_json(run_py(ctx, "torch", code, f"whisper: fetch the '{WHISPER_MODEL}' weights", timeout=1800))
    return {"detail": f"faster-whisper {info.get('faster_whisper')}, model {WHISPER_MODEL}"
                      + (" (+ cuBLAS 12: transcribes on the GPU)" if ctx.cuda else " (CPU)"), "bytes": dir_bytes(d), "info": info}


def _has_pkg(ctx: Ctx, env: str, pkg: str) -> bool:
    root = ctx.env_dir(env)
    return (root / "Lib" / "site-packages" / pkg).is_dir() or any(root.glob(f"lib/python*/site-packages/{pkg}"))


def _speakers_done(ctx: Ctx) -> bool:
    return _has_pkg(ctx, "torch", "speechbrain")


def _speakers_run(ctx: Ctx) -> dict:
    run_logged(ctx, [uv_exe(), "pip", "install", "--python", ctx.py("torch"), SPEAKER_PKG], f"torch env: install {SPEAKER_PKG}")
    return {"detail": f"{SPEAKER_PKG} (the ECAPA weights, ~80 MB, download on the first speech breakdown)",
            "bytes": None}


VOICE_FILES = (
    ("wavlm_large.pth", "https://download.pytorch.org/torchaudio/models/wavlm_large.pth", 1261964375,
     "8c1e5637ae88657f1c54b60ec6b0e0277482b3a071d4be57cdc5715b7921d36e"),
    ("prematch_g_02500000.pt", "https://github.com/bshall/knn-vc/releases/download/v0.1/prematch_g_02500000.pt",
     66214643, "f924c7632c6eaf99004386d62293e124419e33582573552a6ae976eb88ed2dd5"),
)


def _voice_done(ctx: Ctx) -> bool:
    return all(file_ok(ctx.models / "voice" / name, size, digest) for name, _, size, digest in VOICE_FILES)


def _voice_run(ctx: Ctx) -> dict:
    total = 0
    for name, url, size, digest in VOICE_FILES:
        dest = ctx.models / "voice" / name
        if not file_ok(dest, size, digest):
            total += fetch(url, dest, size, digest)
    return {"detail": "WavLM Large and prematched kNN-VC generator, SHA-256 checked", "bytes": total}


STEPS = [
    Step("main", "basic-pitch 0.4.0 (ONNX, no TensorFlow) into this environment", (1, 30), (1, 30), _main_done, _main_run),
    Step("torch", "envs/torch: torch + torchaudio, demucs 4.1.0, beat_this 1.1.0, yt-dlp", (2100, 3200), (250, 1100),
         lambda c: c.env_ok("torch"), lambda c: build_env(c, "torch", TORCH_ENV_PKGS)),
    Step("sheetsage", "envs/sheetsage: torch 2.8.0 + transformers 4.45.2 (SheetSage2's pins)", (3000, 6900), (330, 1300),
         lambda c: c.env_ok("sheetsage"), lambda c: build_env(c, "sheetsage", SHEETSAGE_TORCH + SHEETSAGE_PKGS)),
    Step("demucs", "weights: htdemucs_6s (6 stems) + htdemucs (4 stems, used by refine)", (139, 139), (139, 139),
         _demucs_done, _demucs_run, needs=("torch",)),
    Step("beats", "weights: beat_this final0 (beats + downbeats)", (81, 81), (81, 81), _beats_done, _beats_run, needs=("torch",)),
    Step("sheetsage-weights", "weights: SheetSage2 @ b83c3d79 + MERT-v2-FullSong (melody, chords, key, sections)",
         (2760, 2760), (2760, 2760), _sheetsage_w_done, _sheetsage_w_run, needs=("sheetsage",)),
    Step("style", "weights: Discogs-EffNet + genre_discogs400 head (style names)", (20, 20), (20, 20), _style_done, _style_run),
    Step("soundfont", "GeneralUser GS soundfont (LMMS remake + hear-alone players)", (32, 32), (32, 32),
         _soundfont_done, _soundfont_run),
    Step("bandit", "optional: BandIt v2 (speech / music / effects split for foley and film audio)", (149, 149), (149, 149),
         _bandit_done, _bandit_run, optional=True),
    Step("bandit-gpu", "optional: envs/bandit, a GPU build of onnxruntime so BandIt runs about 10x faster "
         "(speech, broadcasts, free-time music, foley)", (25, 150), (25, 150), _bandit_gpu_done, _bandit_gpu_run, optional=True),
    Step("whisper", "optional: faster-whisper 'small' into envs/torch (the words of a speech or broadcast, with timings; "
         "on the GPU when there is one, never a voice clone)", (610, 1100), (610, 1100), _whisper_done, _whisper_run,
         needs=("torch",), optional=True),
    Step("speakers", "optional: speechbrain into envs/torch (an ECAPA speaker model that tells a second voice in a "
         "speech apart; never names anyone)", (90, 90), (120, 120), _speakers_done, _speakers_run, needs=("torch",),
         optional=True),
    Step("voice", "optional: WavLM Large and kNN-VC for local voice conversion", (1328, 1328), (1328, 1328),
         _voice_done, _voice_run, needs=("torch",), optional=True),
]
STEP_KEYS = [s.key for s in STEPS]


def select(only: list | None, skip: list | None, with_optional: list | None, gpu: bool = False) -> list:
    """The steps to run. With a GPU, asking for BandIt also builds its GPU env (bandit-gpu): about 10x faster on every
    speech, broadcast, free-time song and foley clip, and `--skip bandit-gpu` still leaves it out."""
    only, skip, with_optional = list(only or []), skip or [], list(with_optional or [])
    for k in (*only, *skip, *with_optional):
        if k not in STEP_KEYS:
            raise SetupError(f"unknown step '{k}'. Steps: {', '.join(STEP_KEYS)}")
    if gpu and bandit_gpu_package() is not None:
        for lst in (with_optional, only):
            if "bandit" in lst and "bandit-gpu" not in lst:
                lst.append("bandit-gpu")
    return [s for s in STEPS if (s.key in only if only else (not s.optional or s.key in with_optional)) and s.key not in skip]


def plan(ctx: Ctx, steps: list) -> list:
    """[(step, state)] with state todo | done | redo."""
    out = []
    for s in steps:
        done = s.done(ctx)
        out.append((s, "redo" if done and ctx.force else "done" if done else "todo"))
    return out


def print_plan(ctx: Ctx, rows: list) -> tuple:
    free = shutil.disk_usage(_existing(ctx.home)).free
    wheels = f"CUDA wheels for {ctx.gpu}" if ctx.cuda else "CPU wheels" + (" (--cpu)" if ctx.cpu and ctx.gpu else " (nvidia-smi found no GPU)" if not ctx.gpu else "")
    say(f"rea-audio setup -> {ctx.home}   ({human(free)} free)   {wheels}")
    say(f"  {'step':18s} {'state':5s} {'download':>9s} {'on disk':>9s}  what")
    dl = disk = 0
    for s, state in rows:
        d, k = s.mb(ctx)
        todo = state != "done"
        dl += d * todo
        disk += k * todo
        say(f"  {s.key:18s} {state:5s} {('~' + human(d * 1e6)) if todo else '-':>9s} {('~' + human(k * 1e6)) if todo else '-':>9s}  {s.what}")
    say(f"  to download: ~{human(dl * 1e6)}, new on disk: ~{human(disk * 1e6)}"
        + ("  (uv keeps a wheel cache too: set UV_CACHE_DIR to choose its drive)" if dl > 1000 else ""))
    return dl, disk, free


def _existing(p: Path) -> Path:
    p = Path(p).absolute()
    while not p.exists() and p.parent != p:
        p = p.parent
    return p


def set_user_config(**values) -> Path:
    """Remember settings in the user config file (atomic). A None value removes the key."""
    from .util import write_text
    path = config.config_file()
    cur = config.load_user_config()
    for k, v in values.items():
        if v is None:
            cur.pop(k, None)
        else:
            cur[k] = Path(v).expanduser().absolute().as_posix()
    return write_text(path, json.dumps(cur, indent=1) + "\n")


def link_skill(dest_root: Path | None = None) -> str:
    """Make the skill visible to Claude Code: ~/.claude/skills/rea-audio -> <repo>/skills/rea-audio
    (a junction on Windows, which needs no admin rights; a symlink elsewhere)."""
    src = config.ROOT / "skills" / "rea-audio"
    if not src.is_dir():
        src = Path(__file__).with_name("guide")
    if not (src / "SKILL.md").is_file():
        raise SetupError(f"no skill folder at {src}: --link-skill needs a clone of the repo (pip install -e)")
    dest = Path(dest_root or Path.home() / ".claude" / "skills") / "rea-audio"
    if dest.exists() or dest.is_symlink():
        return f"skill already present: {dest}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform.startswith("win"):
        r = subprocess.run(["cmd", "/c", "mklink", "/J", str(dest), str(src)], capture_output=True, text=True)
        if r.returncode != 0:
            raise SetupError(f"could not link the skill: {(r.stderr or r.stdout).strip()}")
    else:
        os.symlink(src, dest, target_is_directory=True)
    return f"skill linked: {dest} -> {src}"


def run(only=None, skip=None, with_optional=None, cpu=False, backend=None, force=False, dry_run=False,
        home=None, tmp=None, do_link_skill=False, gpu=True) -> int:
    """The `rea-audio setup` command. Returns a process exit code."""
    if (home or tmp) and not dry_run:
        path = set_user_config(**{k: v for k, v in (("REA_AUDIO_HOME", home), ("REA_AUDIO_TMP", tmp)) if v})
        say(f"remembered in {path}")
        for var, val in (("REA_AUDIO_HOME", home), ("REA_AUDIO_TMP", tmp)):
            if val and os.environ.get(var) and Path(os.environ[var]) != Path(val).expanduser().absolute():
                say(f"note: the environment variable {var}={os.environ[var]} is set and wins over the config file")
    ctx = make_ctx(cpu=cpu, backend=backend, force=force, gpu=gpu)
    if home and dry_run:
        ctx.paths = config.resolve({**os.environ, "REA_AUDIO_HOME": str(Path(home).expanduser().absolute())})
    steps = select(only, skip, with_optional, gpu=ctx.cuda)
    rows = plan(ctx, steps)
    dl, disk, free = print_plan(ctx, rows)
    todo = [(s, st) for s, st in rows if st != "done"]
    if dry_run:
        say("dry run: nothing was downloaded or changed.")
        return 0
    if not todo:
        say("nothing to do: everything selected is already set up.")
    if todo and disk * 1e6 * 1.15 > free and not force:
        raise SetupError(f"not enough free space in {ctx.home}: need ~{human(disk * 1e6)}, {human(free)} free. "
                         "Choose another drive: rea-audio setup --home <dir>   (or --force to try anyway)")
    record = _read_json(ctx.home / "setup.json", {}) or {}
    record.setdefault("steps", {})
    failed = []
    selected = {s.key for s in steps}
    t_all = time.monotonic()
    for s, state in todo:
        missing = [n for n in s.needs if not ctx.env_ok(n)]
        if missing:
            failed.append(s.key)
            say(f"BAD  {s.key}: needs the {missing[0]} env first"
                + ("" if missing[0] in selected else f"  ->  rea-audio setup --only {missing[0]},{s.key}"))
            continue
        say(f"\n== {s.key}: {s.what}")
        t0 = time.monotonic()
        try:
            res = s.run(ctx)
        except SetupError as e:
            failed.append(s.key)
            say(f"BAD  {s.key}: {e}")
            record["steps"][s.key] = {"ok": False, "error": str(e)[:500], "when": time.strftime("%Y-%m-%d %H:%M")}
            _write_json(ctx.home / "setup.json", record)
            continue
        secs = round(time.monotonic() - t0, 1)
        res = {k: v for k, v in res.items() if v is not None}
        record["steps"][s.key] = {"ok": True, "seconds": secs, "when": time.strftime("%Y-%m-%d %H:%M"), **res}
        record.update(home=str(ctx.home), gpu=ctx.gpu, cpu_only=not ctx.cuda)
        _write_json(ctx.home / "setup.json", record)
        say(f"OK   {s.key}: {res.get('detail', '')}  ({human(res.get('bytes'))} on disk, {secs:.0f} s)")
    if do_link_skill:
        say(link_skill())
    for n in ctx.notes:
        say(f"note: {n}")
    if todo:
        say(f"\nsetup finished in {(time.monotonic() - t_all) / 60:.1f} min"
            + (f"; FAILED: {', '.join(failed)} (run the same command again to resume)" if failed else "")
            + ". Check: rea-audio doctor")
    return 1 if failed else 0


# --- doctor ---------------------------------------------------------------------------------

def _row(name: str, ok: bool, detail: str, fix: str = "", optional: bool = False) -> dict:
    return {"name": name, "status": "OK" if ok else "WARN" if optional else "BAD", "detail": str(detail),
            "fix": "" if ok else fix}


_SRC = {"own": "rea-audio's own env", "env": "from the environment variable", "pianoreel": "PianoReel's venv (fallback)",
        "missing": "not built"}


def doctor(ctx: Ctx | None = None) -> list:
    """One row per thing rea-audio uses: {name, status OK|BAD|WARN, detail, fix}. BAD stops a
    breakdown; WARN costs one feature (named in detail). fix is the exact command to run."""
    ctx = ctx or make_ctx(gpu=True)   # nvidia-smi: the GPU rows below say what it would speed up
    P = ctx.paths
    rows = [_row("GPU (nvidia-smi)", True, ctx.gpu or "none found: every model runs on the CPU")]
    for exe in ("ffmpeg", "ffprobe"):
        path = shutil.which(exe)
        rows.append(_row(exe, bool(path), path or "not on PATH", config.ffmpeg_hint()))
    uv = shutil.which("uv")
    envs_ready = P["TORCH_SRC"] != "missing" and P["SHEETSAGE_SRC"] != "missing"
    rows.append(_row("uv (needed by setup)", bool(uv), uv or "not on PATH", UV_INSTALL, optional=envs_ready))
    rows.append(_row("home (envs + weights)", True, f"{ctx.home}  ({human(shutil.disk_usage(_existing(ctx.home)).free)} free)"))

    torch_py, src = Path(P["TORCH_PY"]), P["TORCH_SRC"]
    info = _read_json(config.env_root(torch_py) / config.OK_MARKER, {}) if src == "own" else {}
    extra = f", torch {info.get('torch')} on {info.get('device')}" if info else ""
    rows.append(_row("torch env (demucs, beat_this, yt-dlp)", torch_py.exists(), f"{torch_py}  [{_SRC[src]}{extra}]",
                     "rea-audio setup --only torch" if src in ("own", "missing") else
                     "REA_AUDIO_TORCH_PY points at a missing interpreter: unset it, then: rea-audio setup --only torch"))
    ss_py, ssrc = Path(P["SHEETSAGE_PY"]), P["SHEETSAGE_SRC"]
    ss_ok = ss_py.exists() and Path(P["SHEETSAGE_OK"]).exists()
    info = _read_json(P["SHEETSAGE_OK"], {}) if ssrc == "own" else {}
    extra = f", torch {info.get('torch')} on {info.get('device')}" if info else ""
    rows.append(_row("sheetsage env (melody, chords, key)", ss_ok,
                     f"{ss_py}  [{_SRC[ssrc]}{extra}]" + ("" if ss_ok or not ss_py.exists() else "  (no .setup-ok marker)"),
                     "rea-audio setup --only sheetsage" if ssrc in ("own", "missing") else
                     "that interpreter has no .setup-ok marker beside its venv: unset REA_AUDIO_SHEETSAGE_PY, then: rea-audio setup --only sheetsage"))

    borrowed = "in that interpreter's own cache (not checked here)"
    if src == "own":
        rows.append(_row("weights: htdemucs_6s + htdemucs", _demucs_done(ctx), str(ctx.hf / "hub"), "rea-audio setup --only demucs"))
        rows.append(_row("weights: beat_this final0", _beats_done(ctx), str(_beats_path(ctx)), "rea-audio setup --only beats"))
    elif src != "missing":
        rows.append(_row("weights: demucs + beat_this", True, borrowed))
    else:
        rows.append(_row("weights: demucs + beat_this", False, "needs the torch env", "rea-audio setup"))
    if ssrc == "own":
        rows.append(_row("weights: SheetSage2 + MERT", _sheetsage_w_done(ctx), str(hf_repo_dir(ctx, SHEETSAGE_REPO)),
                         "rea-audio setup --only sheetsage-weights"))
    elif ssrc != "missing":
        rows.append(_row("weights: SheetSage2 + MERT", True, borrowed))
    else:
        rows.append(_row("weights: SheetSage2 + MERT", False, "needs the sheetsage env", "rea-audio setup"))
    rows.append(_row("weights: style (Discogs-EffNet)", _style_done(ctx), str(ctx.models / "essentia"),
                     "rea-audio setup --only style"))
    rows.append(_row("basic-pitch (bass notes, onnx)", _main_done(ctx), "installed" if _main_done(ctx) else "not installed",
                     "rea-audio setup --only main"))

    sf2 = Path(P["SOUNDFONT"])
    rows.append(_row("soundfont (LMMS remake, players)", sf2.is_file(), str(sf2), "rea-audio setup --only soundfont", optional=True))
    fl = Path(P["FLUIDSYNTH"])
    fl_fix = ("download the Windows zip from https://github.com/FluidSynth/fluidsynth/releases, unzip, then set "
              "REA_AUDIO_FLUIDSYNTH to its bin/fluidsynth.exe" if sys.platform.startswith("win") else
              "brew install fluid-synth" if sys.platform == "darwin" else "sudo apt install fluidsynth")
    rows.append(_row("fluidsynth (hear-alone players)", fl.is_file(), f"{fl}" + ("" if fl.is_file() else "  (missing: no listen/ clips of single parts)"),
                     fl_fix, optional=True))
    keys = Path(P["KEYS_MUSIC"])
    rows.append(_row("Keys music.py (note spelling)", keys.is_file(),
                     str(keys) if keys.is_file() else "not found: the built-in fallback is used (plainer note names)",
                     "nothing to install; optional: set REA_AUDIO_KEYS_MUSIC to Keys' backend/music.py", optional=True))
    bp = bandit_path(ctx)
    rows.append(_row("BandIt v2 (speech / music / effects split)", bp is not None,
                     str(bp) if bp else "not installed: without it speech, free-time music and foley cannot be told apart "
                     "(anything without a steady beat is treated as a sound)",
                     "rea-audio setup --only bandit", optional=True))
    if bandit_gpu_package() is not None:
        binfo = _read_json(ctx.env_dir(BANDIT_GPU_ENV) / config.OK_MARKER, {}) if _bandit_gpu_done(ctx) else {}
        seen = f"; this machine has a GPU ({ctx.gpu}): build it" if ctx.gpu and not binfo else ""
        rows.append(_row("BandIt on the GPU", bool(binfo),
                         f"{ctx.py(BANDIT_GPU_ENV)}  [onnxruntime {binfo.get('onnxruntime')}, {(binfo.get('providers') or ['?'])[0]}]"
                         if binfo else "not built: BandIt runs on the CPU (about 3 minutes per minute of audio instead of about "
                         "15 s)" + seen, "rea-audio setup --only bandit-gpu", optional=True))
    rows.append(_row("faster-whisper (the words of a speech)", _whisper_done(ctx),
                     str(whisper_dir(ctx)) if _whisper_done(ctx) else "not installed: a speech breakdown still measures the delivery "
                     "(pauses, rate, pitch, crowd) but has no transcript",
                     "rea-audio setup --only whisper", optional=True))
    if ctx.gpu and _whisper_done(ctx):
        cub = _has_pkg(ctx, "torch", "nvidia/cublas")
        rows.append(_row("faster-whisper on the GPU (cuBLAS 12)", cub,
                         "installed" if cub else f"not installed: the words run on the CPU (~110 s for 5 min of speech "
                         f"instead of ~15 s) although this machine has a GPU ({ctx.gpu})",
                         "rea-audio setup --only whisper --force", optional=True))
    rows.append(_row("speaker model (speechbrain ECAPA)", _speakers_done(ctx),
                     "installed" if _speakers_done(ctx) else "not installed: a second voice in a speech is told apart by "
                     "timbre only", "rea-audio setup --only speakers", optional=True))
    rows.append(_row("optional voice conversion", all(file_ok(ctx.models / "voice" / name, size)
                     for name, _, size, _ in VOICE_FILES), str(ctx.models / "voice"),
                     "rea-audio setup --only torch,voice", optional=True))
    out = config.OUT
    rows.append(_row("out/ (default output folder)", out.exists() or not (config.ROOT / "BLIP.md").exists(), str(out),
                     "dtwin check   (out/ is a D: twin on this machine; D: may be unplugged)" if shutil.which("dtwin") else
                     f'mkdir "{out}"   (or pass -o <folder> to rea-audio run)'))
    return rows


def print_doctor(rows: list) -> int:
    bad = sum(r["status"] == "BAD" for r in rows)
    warn = sum(r["status"] == "WARN" for r in rows)
    for r in rows:
        say(f"  {r['status']:4s} {r['name']:38s} {r['detail']}")
        if r["fix"]:
            say(f"       fix: {r['fix']}")
    say(f"{len(rows) - bad - warn} OK, {bad} BAD, {warn} WARN (optional)"
        + ("" if not bad else ".  Fix everything at once: rea-audio setup"))
    return 1 if bad else 0


def licences() -> list:
    """(id, task, code licence, weights licence, commercial) for every model in capabilities/models.yaml."""
    import yaml
    doc = yaml.safe_load((Path(__file__).parent / "capabilities" / "models.yaml").read_text(encoding="utf-8"))
    return [(m["id"], m.get("task", ""), m.get("code_license", "-"), m.get("weights_license", "-"), m.get("commercial", "-"))
            for group in ("analysis", "planned") for m in doc.get(group, [])]
