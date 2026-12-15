"""Make a controlled two-bounce experiment from any music bed and a shorter recording."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from rea_audio import difference
from rea_audio.util import SR, decode, write_json


def build(bed, voice, out, start, length):
    music = decode(bed.resolve())
    music = music[round(start*SR):round(start*SR)+round(length*SR)]
    line = decode(voice.resolve())
    if len(music)<len(line) or len(music)<SR or max(abs(line).ravel())==0:
        raise ValueError("Supply a shorter, audible insert and a longer music excerpt.")
    music = music * (.45/max(1e-9,abs(music).max()))
    pad = (len(music)-len(line))//2
    edit = np.zeros_like(music)
    edit[pad:pad+len(line)] = line * (.026/max(abs(line).max(),1e-9))
    # Both bounces have start/end fades. Only the first contains the hidden edit.
    edge = np.linspace(0,1,500,dtype='f')[:,None]
    music[:500] *= edge
    music[-500:] *= edge[::-1]
    out.mkdir(parents=True,exist_ok=False)
    a,b=out/'A.wav',out/'B.wav'
    sf.write(a,music+edit,SR,subtype="FLOAT")
    sf.write(b,np.pad(music*.5,((1363,0),(0,0))),SR,subtype="FLOAT")
    result = difference.write(a,b,out/'Test',match=True)
    # Test the exported file independently against the known edit.
    recovered,rate=sf.read(out/'Test'/'Difference.wav',always_2d=True)
    error=float(np.max(np.abs(recovered-edit)))
    assert rate==SR and error < 1e-6
    assert result["offset_samples"]==1363 and abs(result["gain_b"]-2)<1e-5
    proof=dict(inserted_in="A",peak_error=error,offset_samples=result["offset_samples"],
               gain_b=result["gain_b"],insert_rms_relative_db=float(10*np.log10(np.sum(edit**2)/np.sum(music**2))))
    write_json(out/'proof.json',proof)
    print(json.dumps(proof))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("bed",type=Path)
    p.add_argument("insert",type=Path)
    p.add_argument("--start",type=float,default=0)
    p.add_argument("--length",type=float,default=6)
    p.add_argument("-o","--out",type=Path,required=True)
    a=p.parse_args()
    build(a.bed,a.insert,a.out,a.start,a.length)
