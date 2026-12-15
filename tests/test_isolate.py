from pathlib import Path
import json

import numpy as np
import pytest
import soundfile as sf

from rea_audio import isolate as iso
from rea_audio.runners import faint


def recording():
    rng=np.random.default_rng(137)
    period=31087
    bed=rng.normal(0,.14,period).astype("f")
    x=np.tile(bed,5)
    insert=np.zeros_like(x)
    insert[period+12:period+9012]=rng.normal(0,.004,9000)
    return x+insert,insert,period


def test_unknown_loop_without_a_reference():
    x,y,n=recording()
    found,info=iso.repeated(x)
    assert info["period_samples"]==n
    np.testing.assert_allclose(y,found,atol=4e-8)
    assert info["passes"]==5
    assert iso.repeated(x[:n*2]) is None


def test_no_invented_repeat_on_random_audio_or_silence():
    for y in [np.random.default_rng(6).normal(size=144000),np.zeros(100000),
              np.tile(np.arange(30000,dtype="f"),5)]:
        assert iso.repeated(y) is None


def test_one_file_api_and_lossless_sum(tmp_path):
    from rea_audio.cli import main
    x,edit,period=recording()
    a=tmp_path/"only.wav"
    sf.write(a,x,iso.SR,subtype="FLOAT")
    out=tmp_path/"out"
    assert main(["isolate",str(a),"--method","repeat","-o",str(out)])==0
    report=json.loads((out/"isolate.json").read_text())
    assert report["source"]=="only.wav" and report["model"] is None
    assert report["status"]=="unclassified foreground"
    assert report["repeating_bed"]["period_samples"]==period
    fg,r=sf.read(out/"Foreground.wav")
    bg,_=sf.read(out/"Remainder.wav")
    assert r==iso.SR
    np.testing.assert_allclose(fg+bg,x,atol=1e-7)
    np.testing.assert_allclose(fg,edit,atol=1e-7)
    html=(out/"Listen.html").read_text(encoding="utf8")
    assert "__PLAYER__" not in html and str(tmp_path) not in html
    with pytest.raises(FileExistsError):
        iso.write(a,out)
    assert sorted(p.name for p in tmp_path.iterdir())==["only.wav","out"]


def test_auto_scales_then_restores_and_preserves_uncertainty(tmp_path,monkeypatch):
    x,edit,_=recording()
    monkeypatch.setattr(iso,"_dialogue",lambda y,*args:(y.copy(),"test"))
    speech,info=iso.separate(x,tmp_path)
    assert info["method"]=="repeat+dialogue"
    np.testing.assert_allclose(speech,edit,atol=1e-7)
    monkeypatch.setattr(iso,"_dialogue",lambda y,*args:(np.zeros_like(y),"test"))
    _,info=iso.separate(x,tmp_path,method="dialogue")
    assert info["status"]=="weak estimate" and info["repeating_bed"] is None


def test_faint_search_cannot_create_signal_from_silence(monkeypatch):
    calls=[]
    def model(y,*unused):
        calls.append(len(y))
        return [np.ones_like(y)]
    monkeypatch.setattr(faint.bd,"_separate",model)
    z=faint.focus(np.zeros(24000,"f"),None)
    assert len(calls)==17
    assert np.isfinite(z).all() and not z.any()


def test_atomic_failures_and_limits(tmp_path):
    x,_,n=recording()
    a=tmp_path/"short.wav"
    sf.write(a,x[:n],iso.SR)
    with pytest.raises(ValueError,match="three passes"):
        iso.write(a,tmp_path/"fail",method="repeat")
    assert not (tmp_path/"fail").exists()
    with pytest.raises(ValueError,match="12 seconds"):
        iso.separate(np.ones(13*iso.SR),tmp_path,method="faint")
    with pytest.raises(ValueError,match="positive duration"):
        iso.write(a,tmp_path/"short",start=float("nan"))
    with pytest.raises(ValueError,match="half a second"):
        iso.write(a,tmp_path/"short",start=10)


def test_float_grid_is_not_a_speech_detector(tmp_path):
    rng=np.random.default_rng(123)
    path=tmp_path/"recording.wav"
    x=rng.integers(-220000,220000,size=(2*44100,2)).astype("f")*np.float32(.763/8388608)
    sf.write(path,x,44100,subtype="FLOAT")
    assert iso.grid_changes(path,0,2) is None
    x[22050:44100]+=rng.normal(0,.001,(22050,1)).astype("f")
    sf.write(path,x,44100,subtype="FLOAT")
    result=iso.grid_changes(path,0,2)
    assert result["regions"]==[{"start":.5,"end":1.0}]
    assert "unknown" in result["interpretation"]
    sf.write(path,x,44100,subtype="PCM_16")
    assert iso.grid_changes(path,0,2) is None
