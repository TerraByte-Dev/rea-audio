"""Iterative, mixture-constrained dialogue search. Uses the existing BandIt environment."""
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rea_audio.lifted import bandit as bd


def focus(x, session):
    """Probe multiple rates and positions, then reweight only the original spectrum."""
    def infer(y, i, rate=1.):
        pad = [55000, 32000, 77500, 42000, 63000][i%5]
        clock = np.arange(len(y))
        steps = np.arange(0,len(y),rate)
        stretched = np.interp(steps,clock,y)
        padded = np.pad(stretched,(pad,9000)).astype("f")
        z = bd._separate(padded,session,1)[0][pad:pad+len(steps)]
        return np.interp(clock,steps,z)

    spec = bd._stft(x)
    mag = np.maximum(abs(spec),1e-8)
    seed = np.mean([infer(x,j,u) for j,u in enumerate((.8,.9,.95,1.,1.09,1.15,1.25))],axis=0)
    votes = []
    for floor, gain, exponent in ((.28,1.2,.44),(.12,1.7,.23)):
        estimate = seed
        for k in range(5):
            mask = np.clip(abs(bd._stft(estimate))/mag,0.,1.)
            query = bd._istft(spec*(floor+gain*mask**exponent),len(x))
            rate = (.93,1.,1.12)[k%3] if floor>.2 else 1.
            out = infer(query,k,rate)
            # Transfer a bounded mask back to the original mixture on every pass.
            z = bd._stft(query)
            mask = bd._stft(out)*z.conj()/(np.abs(z)**2+1e-18)
            mask /= np.maximum(abs(mask),1.)
            estimate = bd._istft(spec*mask,len(x))
            if k>=2:
                votes.append(estimate)
    return np.mean(votes,axis=0).astype("f")


def run(x, device):
    path=bd.model_path()
    if not path or not bd.verify(path):
        raise RuntimeError("Missing or unverified BandIt model. Check rea-audio doctor.")
    session=bd._session(path,bd.pick_providers(device))
    provider=session.get_providers()[0]
    return focus(x,session),provider


if __name__=="__main__":
    src,out,device=sys.argv[1:]
    x,sr=sf.read(src,dtype="float32")
    if sr!=bd.SR or x.ndim!=1:
        raise ValueError("Expected a 48 kHz mono search window.")
    y,provider=run(x,device)
    sf.write(out,y,sr,subtype="FLOAT")
    Path(out).with_suffix(".json").write_text(json.dumps({"provider":provider}),encoding="utf8")
