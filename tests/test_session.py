"""session: the hour before mixing. Every planted fact about the tracks has to come back out of the project files."""

import json
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from rea_audio import cli, session
from tests.test_session_rate import _bext

SR = 44100


def _late(y, samples):
    n = len(y)
    f = np.fft.rfftfreq(2 * n)
    return np.fft.irfft(np.fft.rfft(y, 2 * n) * np.exp(-2j * np.pi * f * samples), 2 * n)[:n]


def _drum(times, f0, seconds, seed, noise=0.0):
    rng = np.random.default_rng(seed)
    y = np.zeros(int(seconds * SR))
    t = np.arange(int(0.3 * SR)) / SR
    for at in times:
        i = int(at * SR)
        hit = np.sin(2 * np.pi * (f0 * t + 2.5 * (1 - np.exp(-30 * t)))) * np.exp(-14 * t) * (1 - noise)
        hit += noise * rng.standard_normal(len(t)) * np.exp(-25 * t)
        hit *= np.minimum(1, t / 0.001) * rng.uniform(0.7, 1)
        k = min(len(hit), len(y) - i)
        y[i:i + k] += hit[:k]
    return y


@pytest.fixture(scope="module")
def parts():
    sec, beat = 24.0, 0.5                                                 # 120 BPM
    n, rng = int(sec * SR), np.random.default_rng(3)
    t = np.arange(n) / SR
    kick = _drum(np.arange(0, sec - 0.5, 2 * beat), 52, sec, 0, 0.03)
    snare = _drum(np.arange(beat, sec - 0.5, 2 * beat), 190, sec, 1, 0.7)
    bass = signal.sawtooth(2 * np.pi * np.cumsum(np.repeat(rng.choice([41.2, 55, 61.7, 73.4], 48), n // 48 + 1)[:n]) / SR)
    bass = signal.sosfiltfilt(signal.butter(2, 900, fs=SR, output="sos"), bass) * np.exp(-3 * (t % beat))
    chord = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) for f in (220, 277.2, 329.6, 440)) * (0.6 + 0.4 * np.sin(t))
    voice = signal.sosfilt(signal.butter(2, [300, 3000], "band", fs=SR, output="sos"), rng.standard_normal(n))
    voice *= np.clip(np.sin(2 * np.pi * 0.31 * t), 0, 1)
    fade = np.minimum(1, (sec - t) / 0.3)
    return {k: 0.3 * v / np.abs(v).max() * fade for k, v in
            {"kick": kick, "snare": snare, "bass": bass, "chord": chord, "voice": voice}.items()}


def _folder(d, parts):
    d.mkdir()
    rng = np.random.default_rng(9)
    hiss = lambda y, g=3e-5: y + g * rng.standard_normal(y.shape)
    p = parts
    raw = {"01_Kick": p["kick"], "02 Snare Top": p["snare"], "03 Snare Btm": -0.7 * _late(p["snare"], 9.0),
           "OH_L": 0.4 * _late(p["kick"], 170) + 0.5 * _late(p["snare"], 140),
           "OH_R": 0.4 * _late(p["kick"], 176) + 0.5 * _late(p["snare"], 150),
           "Bass DI": p["bass"], "Bass Amp": 0.25 * np.tanh(9 * _late(p["bass"], 60)),
           "Keys": np.stack([p["chord"], 0.6 * np.roll(p["chord"], 300)], 1), "LeadVox": p["voice"]}
    raw = {k: hiss(v) for k, v in raw.items()}
    for k, v in raw.items():
        sf.write(d / f"{k}.wav", v, SR, subtype="PCM_24")
    return raw


GAIN = {"01_Kick": -2, "02 Snare Top": -5, "03 Snare Btm": -11, "OH_L": -4, "OH_R": -4, "Bass DI": -3, "Bass Amp": -8,
        "Keys": -9, "LeadVox": 0}
PAN = {"OH_L": -1.0, "OH_R": 1.0, "Keys": 0.4}


def _rough(raw):
    out = 0
    for k, v in raw.items():
        s = v if v.ndim == 2 else np.stack([v, v], 1)
        q = PAN.get(k, 0.0)
        flip = -1 if k == "03 Snare Btm" else 1
        out = out + flip * s * 10 ** (GAIN[k] / 20) * [min(1, 1 - q), min(1, 1 + q)]
    return out


def _tracks(rpp):
    """Name, volume, pan, mute, phase, folder and media of each track, in order, as REAPER will read them."""
    out = []
    for block in rpp.split("  <TRACK ")[1:]:
        def one(key, block=block):
            return re.search(rf"^    {key} (.+)$", block, re.MULTILINE)[1]
        vol, pan = one("VOLPAN").split()[:2]
        f = re.search(r'FILE "(.+)"', block)
        pos = re.search(r"POSITION (\S+)", block)
        out.append({"name": one("NAME").strip('"'), "vol": float(vol), "pan": float(pan),
                    "mute": one("MUTESOLO")[0] == "1", "flip": one("IPHASE") == "1", "bus": one("ISBUS"),
                    "file": f and f[1], "at": pos and float(pos[1])})
    return out


def _balanced(rpp):
    depth, opens = 0, 0
    for ln in rpp.splitlines():
        s = ln.strip()
        opens += s.startswith("<")
        depth += s.startswith("<") - (s == ">")
        assert depth >= 0
    return depth == 0 and opens > 2


def test_a_rough_mix_is_read_back_into_the_faders(tmp_path, parts):
    raw = _folder(tmp_path / "raw", parts)
    m = _rough(raw)
    sf.write(tmp_path / "raw/Rough Mix.wav", np.r_[np.zeros((SR, 2)), 0.8 * m / np.abs(m).max()], SR, subtype="PCM_16")
    sf.write(tmp_path / "raw/Tom 1.wav", np.zeros(len(m)), SR, subtype="PCM_24")
    sf.write(tmp_path / "raw/Keys copy.wav", raw["Keys"], SR, subtype="PCM_24")
    out = tmp_path / "out"
    assert cli.main(["session", str(tmp_path / "raw"), "-o", str(out)]) in (0, None)
    info = json.loads((out / "session.json").read_text())
    assert info["balance"] == "matched" and info["rough_mix"]["explained_pct"] > 99
    assert info["tempo_bpm"] == pytest.approx(120, abs=0.1)
    rpp = (out / "Session.RPP").read_text()
    assert _balanced(rpp)
    by = {t["name"]: t for t in _tracks(rpp)}
    top = max(GAIN.values())
    for k, g in GAIN.items():
        assert 20 * np.log10(by[k]["vol"]) == pytest.approx(g - top, abs=0.4), k
        assert by[k]["pan"] == pytest.approx(PAN.get(k, 0.0), abs=0.05), k
        assert by[k]["flip"] == (k == "03 Snare Btm"), k
    assert by["Keys copy"]["mute"] and not by["Keys"]["mute"] and by["Tom 1"]["mute"] and by["Rough Mix"]["mute"]
    assert by["Rough Mix"]["at"] == 0 and "SOFFS 1 0" in rpp                    # its extra second is trimmed off
    names = [t["name"] for t in _tracks(rpp)]
    assert names[:4] == ["Drums", "01_Kick", "02 Snare Top", "03 Snare Btm"]
    assert names.index("Bass DI") < names.index("Keys") < names.index("LeadVox") < names.index("Rough Mix")
    depth = 0
    for t in _tracks(rpp):
        depth += int(t["bus"].split()[1])
        assert depth in (0, 1)
    assert depth == 0
    y, sr = sf.read(out / "Rough.wav")
    assert sr == SR and 20 * np.log10(np.abs(y).max()) == pytest.approx(-6, abs=0.1)
    k = min(len(y), len(m))
    assert abs(np.corrcoef(y[:k].ravel(), m[:k].ravel())[0, 1]) > 0.999


def test_mics_that_cancel_are_turned_and_aligned(tmp_path, parts):
    raw = _folder(tmp_path / "raw", parts)
    out = tmp_path / "out"
    info = session.write(tmp_path / "raw", out, align=True)
    assert info["balance"] == "kept" and info["rough_mix"] is None
    pairs = {frozenset((m["a"], m["b"])): m for m in info["mics"]}
    amp = pairs[frozenset(("Bass DI", "Bass Amp"))]
    late = amp["b_later_ms"] if amp["b"] == "Bass Amp" else -amp["b_later_ms"]
    assert late == pytest.approx(60 / SR * 1000, abs=0.05)
    assert frozenset(("Keys", "LeadVox")) not in pairs and frozenset(("Bass DI", "01_Kick")) not in pairs
    t = {t["name"]: t for t in info["tracks"]}
    assert t["Bass DI"]["at_s"] == pytest.approx(60 / SR, abs=5e-5) and t["Bass Amp"]["at_s"] == 0
    assert t["03 Snare Btm"]["flipped"] != t["02 Snare Top"]["flipped"]
    assert t["OH_L"]["pan"] == -1 and t["OH_R"]["pan"] == 1
    assert raw


def test_timecode_places_the_files_and_a_wrong_header_is_caught(tmp_path, parts):
    d = tmp_path / "Take 98 bpm"
    d.mkdir()
    for name, start in (("Boom", 0), ("Lav", 2.5)):
        p = d / f"{name}.wav"
        y = parts["voice"] if name == "Boom" else np.tanh(4 * np.diff(parts["voice"], prepend=0))      # another mic
        sf.write(p, y[int(start * SR):], SR, subtype="PCM_24")
        raw = p.read_bytes()
        b = _bext(int((3600 + start) * SR))
        at = 20 + int.from_bytes(raw[16:20], "little")
        extra = b"bext" + len(b).to_bytes(4, "little") + b
        p.write_bytes(raw[:4] + (len(raw) - 8 + len(extra)).to_bytes(4, "little") + raw[8:at] + extra + raw[at:])
    info = session.write(d, tmp_path / "out", copy=True)
    at = {t["name"]: t["at_s"] for t in info["tracks"]}
    assert info["timecode"] and at["Boom"] == 0 and at["Lav"] == pytest.approx(2.5, abs=1e-3)
    assert info["tempo_bpm"] == 98 and info["tempo_from"] == "the file names"
    assert info["mics"] and abs(info["mics"][0]["b_later_ms"]) < 0.15               # after the timecode, in step
    e = tmp_path / "speeds"
    e.mkdir()
    for k in ("kick", "snare", "bass"):
        sf.write(e / f"{k}.wav", parts[k], SR, subtype="PCM_24")
    sf.write(e / "gtr.wav", parts["chord"], 48000, subtype="PCM_24")
    info = session.write(e, tmp_path / "out2")
    gtr = next(t for t in info["tracks"] if t["name"] == "gtr")
    assert any("wrong speed" in q["what"] and "asetrate=44100" in q["fix"] for q in gtr["todo"])


def test_dawproject_holds_the_same_session(tmp_path, parts):
    _folder(tmp_path / "raw", parts)
    out = tmp_path / "out"
    info = session.write(tmp_path / "raw", out, copy=True, balance=True)
    assert info["balance"] == "by role"
    with zipfile.ZipFile(out / "Session.dawproject") as z:
        root = ET.fromstring(z.read("project.xml"))
        names = set(z.namelist())
        assert ET.fromstring(z.read("metadata.xml")).find("Title").text == "raw"
    ids = [e.get("id") for e in root.iter() if e.get("id")]
    assert len(ids) == len(set(ids))
    for e in root.iter():
        for ref in (e.get("track"), e.get("destination")):
            assert ref is None or ref in ids
    files = [e.get("path") for e in root.iter("File")]
    assert len(files) == 9 and all(f in names for f in files)
    media = [t["file"] for t in _tracks((out / "Session.RPP").read_text()) if t["file"]]
    assert all((out / m).is_file() for m in media)
    faders = {t["name"]: t["fader"] for t in info["tracks"]}
    assert max(faders.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("name,role", [
    ("01_KickIn", "kick"), ("BD 22", "kick"), ("bass drum", "kick"), ("SN btm", "snare"), ("HiHat", "hat"), ("HH", "hat"),
    ("Floor Tom", "tom"), ("OH L", "overhead"), ("Room Far", "room"), ("Bass DI", "bass"), ("808", "bass"),
    ("E GTR L", "guitar"), ("AcGtr_2", "guitar"), ("Lead Gtr", "guitar"), ("LeadVox_02", "lead vocal"),
    ("Vox Dbl", "backing vocal"), ("BGV 3", "backing vocal"), ("Harmony Hi", "backing vocal"), ("Rhodes", "keys"),
    ("Synth Pad", "synth"), ("Vln 1", "strings"), ("Tpt", "brass"), ("Riser", "fx"), ("Rough Mix v3", "mix"),
    ("Click", "click"), ("Audio 17", None), ("tube-003", None), ("Track 5", None), ("Tambourine", "percussion"),
    ("DrumLoop", "drums"), ("Snare Room", "snare")])
def test_names_engineers_use(name, role):
    assert session.role_from_name(name) == role


def test_sides():
    assert session.side_from_name("06 OH_L") == ("oh", "L") and session.side_from_name("07 OH_R") == ("oh", "R")
    assert session.side_from_name("Gtr Left") == ("gtr", "L")
    assert session.side_from_name("Vocal") is None


def test_errors_say_what_to_do(tmp_path):
    with pytest.raises(ValueError, match="folder that holds the tracks"):
        session.write(tmp_path / "nope", tmp_path / "o")
    (tmp_path / "e").mkdir()
    with pytest.raises(ValueError, match="No audio files"):
        session.write(tmp_path / "e", tmp_path / "o")
    sf.write(tmp_path / "e/a.wav", np.zeros(SR), SR)
    with pytest.raises(ValueError, match="silent"):
        session.write(tmp_path / "e", tmp_path / "o")
    assert not (tmp_path / "o").exists()


def test_a_voice_with_hard_consonants_is_not_called_drums():
    sr = 22050
    rng = np.random.default_rng(4)
    t = np.arange(int(0.22 * sr)) / sr
    hits = [np.exp(-t / 0.02) * rng.standard_normal(len(t)) for _ in range(40)]
    drums = np.concatenate([np.r_[h, np.zeros(int(0.15 * sr))] for h in hits])
    vowels = [np.hanning(len(t)) * sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 12))
              for f in rng.uniform(100, 180, 40)]
    voice = np.concatenate([np.r_[h[: sr // 20], 0.08 * v, np.zeros(int(0.15 * sr))] for h, v in zip(hits, vowels, strict=True)])
    assert session.role_from_sound(drums / 5) == "drums"
    assert session.role_from_sound(voice / 5) != "drums"
