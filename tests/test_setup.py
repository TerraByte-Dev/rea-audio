"""Setup / doctor / config resolution. No network, no uv, no model: everything runs on fake homes
under the scratch folder. The real install is proven by running `rea-audio setup` (see setup.md)."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

import pytest

from rea_audio import cli, config, setup


@pytest.fixture
def lone(monkeypatch, scratch):
    """A machine with nothing on it: no PianoReel, no Keys, its own config file and home."""
    monkeypatch.setattr(config, "_PIANOREEL", scratch / "no-pianoreel")
    monkeypatch.setattr(config, "_KEYS", scratch / "no-keys")
    cfg = scratch / "user" / "config.json"
    env = {"REA_AUDIO_CONFIG": str(cfg), "REA_AUDIO_HOME": str(scratch / "home")}
    for k in list(os.environ):
        if k.startswith("REA_AUDIO_"):
            monkeypatch.delenv(k)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return scratch


def fake_env(home: Path, name: str, ok: bool = True) -> Path:
    py = config.env_python(home / "envs" / name)
    py.parent.mkdir(parents=True)
    py.write_bytes(b"")
    if ok:
        (home / "envs" / name / config.OK_MARKER).write_text('{"torch": "9.9", "device": "cpu"}', encoding="utf-8")
    return py


# ---------------------------------------------------------------- config

def test_default_home_per_platform():
    assert config.default_home({"LOCALAPPDATA": "X:/la"}, "win32") == Path("X:/la/rea-audio")
    assert config.default_home({"XDG_CACHE_HOME": "/x/cache"}, "linux") == Path("/x/cache/rea-audio")
    assert config.default_home({}, "linux") == Path.home() / ".cache" / "rea-audio"
    assert config.default_home({}, "darwin") == Path.home() / "Library" / "Caches" / "rea-audio"


def test_environment_beats_user_config_beats_default(lone):
    r = config.resolve({"REA_AUDIO_HOME": "E:/env"}, {"REA_AUDIO_HOME": "E:/file", "REA_AUDIO_TMP": "E:/t"})
    assert r["APP_HOME"] == Path("E:/env") and r["SCRATCH"] == Path("E:/t")
    assert r["MODELS"] == Path("E:/env/models") and r["ENVS"] == Path("E:/env/envs")
    r = config.resolve({}, {"REA_AUDIO_HOME": "E:/file"})
    assert r["APP_HOME"] == Path("E:/file") and r["SCRATCH"] == Path("E:/file/tmp")
    assert config.resolve({}, {})["APP_HOME"] == config.default_home({})


def test_interpreter_order_own_then_env_then_pianoreel(lone, monkeypatch):
    home = lone / "home"
    env = {"REA_AUDIO_HOME": str(home)}
    r = config.resolve(env, {})
    assert r["TORCH_SRC"] == r["SHEETSAGE_SRC"] == "missing"
    assert r["TORCH_PY"] == config.env_python(home / "envs" / "torch")          # where setup will build it

    elsewhere = lone / "other" / "python.exe"
    r = config.resolve({**env, "REA_AUDIO_TORCH_PY": str(elsewhere)}, {})
    assert (r["TORCH_PY"], r["TORCH_SRC"]) == (elsewhere, "env")

    borrowed = config.env_python(lone / "pianoreel" / ".venv")
    borrowed.parent.mkdir(parents=True)
    borrowed.write_bytes(b"")
    monkeypatch.setattr(config, "_PIANOREEL", lone / "pianoreel")
    assert config.resolve(env, {})["TORCH_SRC"] == "pianoreel"
    assert config.resolve({**env, "REA_AUDIO_TORCH_PY": str(elsewhere)}, {})["TORCH_SRC"] == "env"

    fake_env(home, "torch", ok=False)                                            # half-built: not used yet
    assert config.resolve(env, {})["TORCH_SRC"] == "pianoreel"
    (home / "envs" / "torch" / config.OK_MARKER).write_text("{}", encoding="utf-8")
    r = config.resolve({**env, "REA_AUDIO_TORCH_PY": str(elsewhere)}, {})
    assert (r["TORCH_PY"], r["TORCH_SRC"]) == (config.env_python(home / "envs" / "torch"), "own")

    own_ss = fake_env(home, "sheetsage")
    r = config.resolve(env, {})
    assert r["SHEETSAGE_PY"] == own_ss and r["SHEETSAGE_OK"] == home / "envs" / "sheetsage" / config.OK_MARKER


def test_unreadable_drive_counts_as_missing(lone, monkeypatch):
    # Windows raises OSError (WinError 1005) from exists() on an empty card reader or unformatted
    # volume. resolve() must treat that home as "not built yet", not crash.
    real = Path.exists

    def exists(self, *a, **k):
        if str(self).upper().startswith("Q:"):
            raise OSError(22, "The volume does not contain a recognized file system")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "exists", exists)
    r = config.resolve({"REA_AUDIO_HOME": "Q:/h"}, {})
    assert r["APP_HOME"] == Path("Q:/h") and r["TORCH_SRC"] == r["SHEETSAGE_SRC"] == "missing"


def test_runner_env_never_moves_the_model_caches():
    env = config.runner_env()
    for k in ("HF_HOME", "TORCH_HOME", "HF_HUB_CACHE"):
        assert env.get(k) == os.environ.get(k)
    assert env["TEMP"] == str(config.SCRATCH) and int(env["OMP_NUM_THREADS"]) <= 8


def test_user_config_roundtrip(lone):
    path = setup.set_user_config(REA_AUDIO_HOME=str(lone / "big drive"))
    assert path == lone / "user" / "config.json"
    setup.set_user_config(REA_AUDIO_TMP=str(lone / "t"))
    got = config.load_user_config()
    assert Path(got["REA_AUDIO_HOME"]) == lone / "big drive" and Path(got["REA_AUDIO_TMP"]) == lone / "t"
    setup.set_user_config(REA_AUDIO_TMP=None)
    assert "REA_AUDIO_TMP" not in config.load_user_config()
    path.write_text("not json", encoding="utf-8")
    assert config.load_user_config() == {}


# ---------------------------------------------------------------- setup plumbing

def test_pth_line_points_one_interpreter_at_the_home(lone, monkeypatch):
    ctx = setup.Ctx(paths=config.resolve({"REA_AUDIO_HOME": str(lone / "hömé")}, {}))
    line = setup.pth_text(ctx)
    assert line.isascii() and line.startswith("import ") and line.count("\n") == 1   # what `site` executes
    monkeypatch.setenv("HF_HUB_CACHE", "elsewhere")
    monkeypatch.setenv("HF_HOME", "elsewhere")
    monkeypatch.setenv("TORCH_HOME", "elsewhere")
    exec(line)
    assert Path(os.environ["HF_HOME"]) == ctx.hf == lone / "hömé" / "models" / "hf"
    assert Path(os.environ["TORCH_HOME"]) == ctx.torch_home and "HF_HUB_CACHE" not in os.environ


def test_torch_backend_choice():
    paths = config.resolve({"REA_AUDIO_HOME": "E:/h"}, {})
    gpu = setup.Ctx(paths=paths, gpu="Some GPU")
    assert gpu.torch_backend("torch") == "auto" and gpu.torch_backend("sheetsage") == setup.SHEETSAGE_CUDA
    assert setup.Ctx(paths=paths, gpu="Some GPU", cpu=True).torch_backend("torch") == "cpu"
    assert setup.Ctx(paths=paths, gpu=None).torch_backend("sheetsage") == "cpu"
    assert setup.Ctx(paths=paths, gpu=None, backend="cu128").torch_backend("sheetsage") == "cu128"


def test_select_steps():
    keys = lambda **kw: [s.key for s in setup.select(kw.get("only"), kw.get("skip"), kw.get("opt"))]
    assert "bandit" not in keys() and keys()[0] == "main" and "sheetsage-weights" in keys()
    assert keys(opt=["bandit"])[-1] == "bandit"
    assert keys(only=["bandit", "style"]) == ["style", "bandit"]
    assert "torch" not in keys(skip=["torch"])
    with pytest.raises(setup.SetupError, match="unknown step"):
        keys(only=["torchh"])
    for env_step, weights in (("torch", ("demucs", "beats")), ("sheetsage", ("sheetsage-weights",))):
        for w in weights:
            assert next(s for s in setup.STEPS if s.key == w).needs == (env_step,)


class FakeResponse(io.BytesIO):
    def __init__(self, data: bytes, status: int = 200):
        super().__init__(data)
        self.status = status


def test_fetch_checks_resumes_and_cleans_up(scratch):
    data = bytes(range(256)) * 40
    digest = hashlib.sha256(data).hexdigest()
    seen = []

    def opener(req, timeout=0):
        rng = req.get_header("Range")
        seen.append(rng)
        if rng:
            return FakeResponse(data[int(rng.split("=")[1].rstrip("-")):], 206)
        return FakeResponse(data)

    dest = scratch / "m" / "w.bin"
    assert setup.fetch("http://x/w.bin", dest, len(data), digest, opener=opener) == len(data)
    assert dest.read_bytes() == data and not dest.with_name("w.bin.part").exists()

    dest.unlink()
    dest.with_name("w.bin.part").write_bytes(data[:1000])                       # an interrupted download
    assert setup.fetch("http://x/w.bin", dest, len(data), digest, opener=opener) == len(data) - 1000
    assert seen[-1] == "bytes=1000-" and dest.read_bytes() == data

    bad = scratch / "m" / "bad.bin"
    with pytest.raises(setup.SetupError, match="does not match"):
        setup.fetch("http://x/w.bin", bad, len(data), "0" * 64, opener=opener)
    assert not bad.exists() and not bad.with_name("bad.bin.part").exists()       # a retry starts clean
    assert setup.file_ok(dest, len(data), digest) and not setup.file_ok(dest, len(data) + 1)


def test_hf_cache_verify_and_lookup(lone):
    ctx = setup.Ctx(paths=config.resolve())
    repo = setup.hf_repo_dir(ctx, "who/Model")
    blob = b"weights" * 100
    name = hashlib.sha256(blob).hexdigest()
    (repo / "blobs").mkdir(parents=True)
    (repo / "blobs" / name).write_bytes(blob)
    snap = repo / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").write_bytes(blob)
    assert setup.hf_has(ctx, "who/Model", "model.safetensors") and setup.hf_has(ctx, "who/Model", ".safetensors", "abc123")
    assert not setup.hf_has(ctx, "who/Model", ".safetensors", "other") and not setup.hf_has(ctx, "who/Missing", ".safetensors")
    ok, n, note = setup.hf_verify(ctx, "who/Model")
    assert ok and n == len(blob) and "verified" in note
    (repo / "blobs" / name).write_bytes(blob[:-1])
    ok, _, note = setup.hf_verify(ctx, "who/Model")
    assert not ok and name[:12] in note


def test_dir_bytes_counts_a_hard_link_once(scratch):
    (scratch / "a.bin").write_bytes(b"x" * 5000)
    try:
        os.link(scratch / "a.bin", scratch / "b.bin")
    except OSError:
        pytest.skip("no hard links on this filesystem")
    assert setup.dir_bytes(scratch) == 5000
    assert setup.human(5000) == "5 kB" and setup.human(2.5e9) == "2.5 GB" and setup.human(None) == "-"


def test_dry_run_changes_nothing(lone, capsys):
    rc = setup.run(dry_run=True, gpu=None, home=str(lone / "elsewhere"))
    out = capsys.readouterr().out
    assert rc == 0 and "dry run" in out and "CPU wheels" in out and str(lone / "elsewhere") in out
    for key in ("torch", "sheetsage", "sheetsage-weights", "to download"):
        assert key in out
    assert not (lone / "elsewhere").exists() and not (lone / "home").exists() and not (lone / "user").exists()


def test_weights_step_waits_for_its_env(lone, capsys):
    rc = setup.run(only=["beats"], gpu=None)
    out = capsys.readouterr().out
    assert rc == 1 and "needs the torch env" in out and "rea-audio setup --only torch,beats" in out


def test_setup_never_targets_a_borrowed_interpreter(lone):
    ctx = setup.Ctx(paths=config.resolve({**os.environ, "REA_AUDIO_TORCH_PY": str(lone / "theirs" / "python.exe")}, {}))
    assert ctx.paths["TORCH_SRC"] == "env"
    assert ctx.py("torch") == config.env_python(lone / "home" / "envs" / "torch")   # build target is always under home


# ---------------------------------------------------------------- doctor

def test_doctor_on_an_empty_machine_names_every_fix(lone):
    rows = setup.doctor(setup.make_ctx(gpu=None))
    by = {r["name"].split(" ")[0] + (" " + r["name"].split(" ")[1] if r["name"].startswith("weights") else ""): r for r in rows}
    assert all(r["status"] in ("OK", "BAD", "WARN") for r in rows)
    assert all(r["fix"] for r in rows if r["status"] != "OK") and not any(r["fix"] for r in rows if r["status"] == "OK")
    assert by["torch"]["status"] == "BAD" and by["torch"]["fix"] == "rea-audio setup --only torch"
    assert by["sheetsage"]["status"] == "BAD" and by["sheetsage"]["fix"] == "rea-audio setup --only sheetsage"
    assert by["weights: style"]["fix"] == "rea-audio setup --only style"
    assert by["soundfont"]["status"] == "WARN" and by["Keys"]["status"] == "WARN" and by["fluidsynth"]["status"] in ("OK", "WARN")
    assert [r for r in rows if r["status"] == "BAD"]
    # the old tuple shape still answers, and an optional gap is not a failure there
    old = dict((n, ok) for n, ok, _ in config.doctor())
    assert len(old) == len(rows)


def test_doctor_sees_own_envs_and_their_weights(lone):
    home = lone / "home"
    fake_env(home, "torch")
    fake_env(home, "sheetsage")
    ctx = setup.make_ctx(gpu=None)
    rows = {r["name"]: r for r in setup.doctor(ctx)}
    t = rows["torch env (demucs, beat_this, yt-dlp)"]
    assert t["status"] == "OK" and "own env" in t["detail"] and "torch 9.9" in t["detail"]
    assert rows["weights: beat_this final0"]["fix"] == "rea-audio setup --only beats"
    assert rows["weights: SheetSage2 + MERT"]["fix"] == "rea-audio setup --only sheetsage-weights"
    ck = setup._beats_path(ctx)
    ck.parent.mkdir(parents=True)
    with open(ck, "wb") as f:
        f.truncate(setup.BEATS_SIZE)
    assert {r["name"]: r for r in setup.doctor(ctx)}["weights: beat_this final0"]["status"] == "OK"


def test_cli_doctor_json_and_exit_code(lone, capsys):
    rc = cli.main(["doctor", "--json"])
    rows = json.loads(capsys.readouterr().out)
    assert rc == 1 and {"name", "status", "detail", "fix"} <= set(rows[0])
    rc = cli.main(["doctor"])
    out = capsys.readouterr().out
    assert rc == 1 and "fix: rea-audio setup --only torch" in out and "BAD" in out


def test_cli_setup_reports_a_bad_step_name(lone, capsys):
    assert cli.main(["setup", "--only", "nope", "--dry-run"]) == 1
    assert "unknown step" in capsys.readouterr().out


def test_link_skill_leaves_an_existing_skill_alone(scratch):
    (scratch / "rea-audio").mkdir()
    assert "already present" in setup.link_skill(scratch)


# ---------------------------------------------------------------- pins that must agree across files

def test_pins_match_the_modules_that_use_them():
    from rea_audio import style
    from rea_audio.lifted import bandit
    assert set(setup.ESSENTIA_URLS) == set(style.FILES)
    assert (setup.BANDIT_NAME, setup.BANDIT_SHA) == (bandit.MODEL_NAME, bandit.MODEL_SHA256)
    runner = (config.RUNNERS / "sheetsage.py").read_text(encoding="utf-8")
    assert setup.SHEETSAGE_REPO in runner and setup.SHEETSAGE_REV in runner


def test_every_model_has_a_licence_row_and_setup_md_lists_it():
    rows = setup.licences()
    ids = [r[0] for r in rows]
    assert {"htdemucs_6s", "beat_this_final0", "sheetsage2", "basic_pitch_0.4.0",
            "essentia_discogs_effnet_genre400", "bandit_v2"} <= set(ids)
    doc = (config.ROOT / "skills" / "rea-audio" / "references" / "setup.md").read_text(encoding="utf-8")
    missing = [i for i in ids if f"`{i}`" not in doc]
    assert not missing, f"setup.md licence table lacks: {missing}"
