"""rea-audio inpaint: known intruders and gaps on a known signal, repaired and measured against the clean signal."""

import json

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from rea_audio import inpaint
from rea_audio.util import SR

D = 8


def snr(a, b):
    return 10 * np.log10(np.sum(b ** 2) / np.sum((a - b) ** 2))


@pytest.fixture(scope="module")
def clean():
    rng = np.random.default_rng(0)
    t = np.arange(D * SR) / SR
    m = sum(0.08 * np.sin(2 * np.pi * f * t + i) * (1 + 0.3 * np.sin(2 * np.pi * 0.3 * t + i))
            for i, f in enumerate((220.0, 277.18, 329.63, 440.0)))
    m = m + 0.004 * rng.standard_normal(len(t))
    return np.stack([m, 0.9 * m], 1)


@pytest.fixture(scope="module")
def cough(clean):
    rng = np.random.default_rng(1)
    t = np.arange(len(clean)) / SR
    c = np.zeros(len(t))
    m = (t >= 3.0) & (t < 3.3)
    c[m] = rng.standard_normal(m.sum()) * np.hanning(m.sum())
    c = signal.sosfilt(signal.butter(4, [500, 4000], "bandpass", fs=SR, output="sos"), c) * 0.4
    return clean + c[:, None]


def test_attenuate_takes_the_cough_and_leaves_the_rest_bit_identical(clean, cough):
    sl = slice(int(2.95 * SR), int(3.35 * SR))
    y = inpaint.attenuate(cough, inpaint.parse_box("2.98-3.32@400-4500"))
    assert snr(cough[sl], clean[sl]) < 5
    assert snr(y[sl], clean[sl]) > snr(cough[sl], clean[sl]) + 4
    assert np.array_equal(y[: 2 * SR], cough[: 2 * SR]) and np.array_equal(y[4 * SR:], cough[4 * SR:])
    m = np.stack([cough[:, 0], 0.9 * cough[:, 0]], 1)                  # linked gains keep the stereo image
    ym = inpaint.attenuate(m, inpaint.parse_box("2.98-3.32@400-4500"))
    assert np.allclose(ym[:, 1], 0.9 * ym[:, 0], atol=1e-9)


def test_replace_rebuilds_a_dropout_from_its_surroundings(clean):
    g = clean.copy()
    a, b = int(6 * SR), int(6.2 * SR)
    g[a:b] = 0
    y = inpaint.replace(g, inpaint.parse_box("6.0-6.2"))
    assert snr(y[a:b], clean[a:b]) > 10                             # from silence (0 dB) to a continued chord


def test_ar_fills_a_short_gap_and_auto_picks_it(clean):
    g = clean.copy()
    a, b = int(5 * SR), int(5.01 * SR)
    g[a:b] = 0
    y, used = inpaint.repair(g, inpaint.parse_box("5.0-5.01"))
    assert used == "ar"
    assert snr(y[a:b], clean[a:b]) > 12
    assert inpaint.repair(g, inpaint.parse_box("5.0-5.3@100-2000"))[1] == "attenuate"
    with pytest.raises(ValueError):
        inpaint.repair(g, inpaint.parse_box("5.0-5.5"), "ar")


def test_find_points_at_the_cough_and_not_at_the_file_edges(cough):
    found = inpaint.find(cough)
    assert len(found) >= 1
    hit = [f for f in found if f["from_s"] < 3.3 and f["to_s"] > 3.0]
    assert hit and hit[0]["lo_hz"] < 1000 and hit[0]["hi_hz"] > 3000
    assert all(0.06 <= f["from_s"] and f["to_s"] <= D - 0.06 for f in found)


def test_boxes_parse_and_refuse_nonsense():
    assert inpaint.parse_box("1.5-2@300-4000") == {"from_s": 1.5, "to_s": 2.0, "lo_hz": 300.0, "hi_hz": 4000.0}
    assert inpaint.parse_box("1-1.2")["hi_hz"] == float("inf")       # no upper edge: up to the file's own Nyquist
    for bad in ("2-1", "a-b", "1-2@500-100"):
        with pytest.raises(ValueError):
            inpaint.parse_box(bad)


def test_cli_repairs_finds_and_reports(cough, tmp_path):
    from rea_audio.cli import main
    sf.write(tmp_path / "take.wav", cough.astype(np.float32), SR)
    assert main(["inpaint", str(tmp_path / "take.wav"), "--box", "2.98-3.32@400-4500", "--box", "6.0-6.01",
                 "-o", str(tmp_path / "fixed")]) == 0
    info = json.loads((tmp_path / "fixed" / "inpaint.json").read_text())
    assert [b["method"] for b in info["boxes"]] == ["attenuate", "ar"]
    assert info["boxes"][0]["removed_db"] > -12                     # energy taken out, relative to the box
    removed, _ = sf.read(tmp_path / "fixed" / "Removed.wav")
    assert np.abs(removed[: 2 * SR]).max() == 0
    assert "Removed.wav" in (tmp_path / "fixed" / "INPAINT.md").read_text()
    assert main(["inpaint", str(tmp_path / "take.wav"), "--find", "-o", str(tmp_path / "cands")]) == 0
    assert json.loads((tmp_path / "cands" / "inpaint.json").read_text())["candidates"]
    assert not (tmp_path / "cands" / "Repaired.wav").exists()
    with pytest.raises(ValueError):
        inpaint.write(tmp_path / "take.wav", tmp_path / "late", boxes=["9-9.5"])
