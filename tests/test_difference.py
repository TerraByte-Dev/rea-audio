import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from rea_audio import difference as diff
from rea_audio.util import SR


def sample():
    x = np.random.default_rng(42).normal(0,.08,2*SR).astype('f')
    return np.stack((x,-x), axis=1)


@pytest.mark.parametrize("offset", (0,117,16100,-367,-12912))
def test_signed_offsets_stereo_and_trim(offset):
    a=sample()
    b=np.pad(a[max(0,-offset):],((max(0,offset),0),(0,0)))
    (_,_,delta), info=diff.compare(a,b)
    assert info["offset_samples"]==offset
    assert info["exact_null"] and not delta.any()
    assert info["relative_db"] is None and info['changes']==[]
    assert info['start_a']==max(0,-offset)
    assert info['start_b']==max(0,offset)


def test_recover_the_edit_and_both_clocks():
    a=sample()
    b=np.pad(a*-0.5,((1363,0),(0,0)))
    b[1363+SR,1]+=.125
    (_,_,delta), info=diff.compare(a,b,match=True)
    assert info["gain_b"]==-2
    assert info["offset_samples"]==1363
    assert info["changes"][0]["b_sample"]==1363+SR
    assert info["changes"][0]["seconds_a"]==1
    assert np.count_nonzero(delta)==1
    assert delta[SR,1]==pytest.approx(.25)
    assert info["warnings"]
    assert diff.compare(a,b)[1]["gain_b"]==1


def test_manual_overlap_and_refusal():
    a=sample()
    b=np.zeros_like(a)
    with pytest.raises(ValueError,match="signal"):
        diff.compare(a,b)
    assert np.array_equal(diff.compare(a,b,offset=0)[0][-1],a)
    with pytest.raises(ValueError,match="common"):
        diff.compare(a,b,offset=len(a))
    with pytest.raises(ValueError,match="Weak"):
        diff.compare(a,np.random.default_rng(1).normal(size=a.shape))
    with pytest.raises(ValueError,match="matching"):
        diff.compare(a,b,match=True,offset=0)


def test_cli_writes_float_unscaled_and_never_overwrites(tmp_path,capsys):
    from rea_audio.cli import main
    a=sample()
    a[SR]=.8
    source=tmp_path/'a.wav'
    other=tmp_path/'b.wav'
    output=tmp_path/'test'
    sf.write(source,a,SR,subtype='FLOAT')
    sf.write(other,-a,SR,subtype='FLOAT')
    args=['diff',str(source),str(other),'-o',str(output)]
    assert main(args)==0
    assert json.loads(capsys.readouterr().out)['peak']>1
    data=json.loads((output/'diff.json').read_text())
    assert data['player']['gain']<1
    assert data['player']['frames']==len(a)
    assert str(tmp_path) not in (output/'Listen.html').read_text(encoding='utf8')
    assert np.array_equal(sf.read(output/'Difference.wav')[0],2*a)
    with pytest.raises(SystemExit,match="new output"):
        main(args)
    with pytest.raises(SystemExit,match="overlap"):
        main(args[:-1]+[str(tmp_path/'invalid'),'--at','99'])
    assert not (tmp_path/'invalid').exists()
