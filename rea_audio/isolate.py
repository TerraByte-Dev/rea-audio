"""Extract dialogue from one recording. No reference search or generative replacement."""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf
from scipy import fft, optimize, signal

from . import config
from .lifted import bandit
from .util import publish_folder, run_model, write_json, write_text

SR = 48000


def grid_changes(src, start, seconds):
    """Look for a scaled PCM grid shared by both channels of a float recording.

    If a centered layer is added *after* scaling, it cancels in L-R. A stable
    lattice in L-R can then disagree with the individual channels in bursts.
    It does not identify the type of sound, nor recover any missing samples.
    """
    if src.suffix.lower() not in (".wav",".wave"):
        return None
    with sf.SoundFile(src) as wav:
        if wav.channels!=2 or wav.subtype!="FLOAT":
            return None
        rate=wav.samplerate
        wav.seek(round(start*rate))
        x=wav.read(round(min(12,seconds or 12)*rate))
    if not np.isfinite(x).all() or len(x)<rate:
        return None
    d=np.abs(x[:,0]-x[:,1])
    small=d[(d>0)&(d<.024)]
    if len(small)<8000:
        return None
    # Search frequencies in cycles per unit of full-scale amplitude. These
    # are quantization levels, independent of the sample rate in hertz.
    scale,n=50_000_000,2**22
    hist=np.bincount(np.rint(small*scale).astype(int)).astype("f")
    spectrum=abs(fft.rfft(hist,n))
    peak=2500+int(np.argmax(spectrum[2500:]))
    if spectrum[peak]<.52*len(small):
        return None
    freq=peak*scale/n
    for radius,lim in ((11,.024),(3,.09),(1.,1.)):
        v=d[(d>0)&(d<lim)]
        best=optimize.minimize_scalar(
            lambda u: -np.mean(np.cos((2*np.pi*(freq+u))*v)),
            bounds=(-radius,radius),method="bounded")
        freq+=best.x
    coherence=float(np.mean(np.cos(2*np.pi*freq*d)))
    if coherence<.78:
        return None
    block=round(rate*.01)
    m=(len(x)//block)*block
    local=np.cos(2*np.pi*freq*x[:m]).reshape(-1,block*2).mean(axis=1)
    if (local>.65).mean()<.1:
        return None
    suspect=signal.medfilt((local<.32).astype("f"),5)>0
    edges=np.flatnonzero(np.diff(np.r_[0,suspect,0]))
    regions=[dict(start=round(start+a*block/rate,4),end=round(start+b*block/rate,4))
             for a,b in edges.reshape(-1,2) if b-a>=8]
    if not regions:
        return None
    return dict(interpretation="Possible centered layer or processing change. Content unknown.",
                grid_step=1/freq,side_coherence=coherence,regions=regions)


def _read(src, start, seconds):
    if not src.is_file():
        raise ValueError("Supply one local audio file.")
    if not math.isfinite(start) or start < 0 or (seconds is not None and
            (not math.isfinite(seconds) or seconds <= 0)):
        raise ValueError("Use a nonnegative start and a positive duration.")
    options = ["-t", str(seconds)] if seconds is not None else []
    cmd = [config.ffmpeg(), "-nostdin", "-loglevel", "error", "-ss", str(start),
           "-i", str(src.resolve()), *options, "-vn", "-ac", "1", "-ar", str(SR),
           "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    y = np.frombuffer(raw, dtype="<f4")
    if len(y) < SR // 2 or not np.isfinite(y).all() or not np.any(y):
        raise ValueError("Select at least half a second of finite, non-silent audio.")
    return y


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def relative(y, x):
    return round(20*math.log10(max(1e-10, rms(y)/max(1e-12, rms(x)))), 3)


def _period(x):
    # Normalize by actual overlap. Reject almost-periodic beats and one-note hum
    # by requiring sample agreement both before and after pre-emphasis.
    z = x[:SR * 45].astype("d")
    lo, hi = SR // 2, len(z) // 3
    if hi <= lo:
        return None
    z -= z.mean()
    c = signal.correlate(z,z,method="fft")[len(z)-1:len(z)+hi]
    en = np.r_[0.,np.cumsum(z*z)]
    lags = np.arange(lo,hi+1)
    den = np.sqrt(en[len(z)-lags]*(en[-1]-en[lags]))
    corr = c[lags] / np.maximum(1e-12, den)
    loc = int(np.argmax(corr))
    if corr[loc] < .974:
        return None
    lag = int(lags[loc])
    diff = np.diff(z)
    if rms(diff)<rms(z)*.003 or relative(diff[lag:]-diff[:-lag],diff) > -6:
        return None
    return lag


def repeated(x):
    """Use the median of at least three passes. Keep non-repeating events intact."""
    period = _period(x)
    if period is None:
        return None
    n = len(x)//period
    passes = x[:n*period].reshape(n,period)
    # Limit temporary memory on long recordings.
    ref = np.median(passes[::max(1,n//23)][:24],axis=0)
    rem = x.copy()
    rem[:n*period].reshape(n,period)[:] -= ref
    rem[n*period:] -= ref[:len(rem)-n*period]
    drop = relative(rem,x)
    if drop > -15 or drop < -85:
        return None
    return rem, dict(period_samples=period, passes=n, foreground_db=drop)


def _dialogue(x, folder, device):
    path_model = bandit.model_path()
    if not path_model or not bandit.verify(path_model):
        raise RuntimeError("Missing or unverified BandIt weights. Run rea-audio doctor.")
    path = folder/"input.wav"
    sf.write(path,x,SR,subtype="FLOAT")
    facts = bandit.run(path,folder/"split",device)
    if not facts.get("ok"):
        raise RuntimeError("BandIt speech model unavailable. Run rea-audio doctor and see the setup guide. "
                           +str(facts.get("reason","")))
    y, rate = sf.read(folder/"split"/"speech.wav",dtype="float32")
    if rate!=SR or y.shape!=x.shape or not np.isfinite(y).all():
        raise ValueError("Dialogue separator returned an invalid stem.")
    return y, facts["provider"]


def _faint(x, folder, device):
    if len(x)>SR*12:
        raise ValueError("Search up to 12 seconds at once with --start and --seconds.")
    from .runners import faint
    py = bandit.gpu_python()
    if device!="cpu" and py is not None:
        path=folder/"input.wav"
        sf.write(path,x,SR,subtype="FLOAT")
        out=folder/"faint.wav"
        try:
            run_model(py,[config.RUNNERS/"faint.py",path,out,"gpu"],folder,"searching for faint dialogue")
            y,rate=sf.read(out,dtype="float32")
            if rate!=SR or y.shape!=x.shape or not np.isfinite(y).all():
                raise ValueError("Invalid faint search result.")
            return y,json.loads(out.with_suffix(".json").read_text())["provider"]
        except (OSError,RuntimeError):
            if device=="gpu":
                raise
    return faint.run(x,"gpu" if device=="gpu" else "cpu")


def separate(x, folder, method="auto", device="auto"):
    if method=="faint":
        y,provider=_faint(x,folder,device)
        return y,dict(method="faint",repeating_bed=None,provider=provider,
                      model=bandit.MODEL_NAME, model_license="CC BY-SA 4.0",
                      estimate_relative_to_mix_db=relative(y,x),
                      estimate_relative_to_model_input_db=relative(y,x),
                      status="experimental fragments",passes=17)
    loop = repeated(x) if method!="dialogue" else None
    if method=="repeat" and loop is None:
        raise ValueError("No stable, non-silent difference across three passes. Use auto or dialogue.")
    target = loop[0] if loop else x
    if method=="repeat":
        y, provider = target, None
    else:
        # A quiet recovered foreground needs a useful level at model input.
        scale = min(.75/float(np.max(np.abs(target))), .09/max(1e-10,rms(target)))
        y,provider = _dialogue(target*scale,folder,device)
        y = y / scale
    level = relative(y,target)
    info = dict(method=("repeat" if method=="repeat" else "repeat+dialogue" if loop else "dialogue"),
                repeating_bed=loop[1] if loop else None, provider=provider,
                model=bandit.MODEL_NAME if provider else None,
                model_license="CC BY-SA 4.0" if provider else None,
                estimate_relative_to_mix_db=relative(y,x),
                estimate_relative_to_model_input_db=level if provider else None,
                status="unclassified foreground" if not provider else
                       "weak estimate" if level < -38 else "dialogue estimate")
    return y,info


def player(x, y, info):
    n = min(len(x), SR*12)
    block=SR//10
    power=np.add.reduceat(y.astype("d")**2,np.arange(0,len(y),block))
    width=max(1,n//block)
    cum=np.r_[0.,np.cumsum(power)]
    first=min(len(x)-n, int(np.argmax(cum[width:]-cum[:-width]))*block)
    def encode(w):
        clip=w[first:first+n]
        gain=min(.78/max(1e-9,float(np.max(abs(clip)))),.085/max(1e-9,rms(clip)),100.)
        if rms(clip)==0:
            gain=1.
        b=io.BytesIO()
        sf.write(b,clip*gain,SR,format="WAV",subtype="PCM_16")
        return dict(wav=base64.b64encode(b.getvalue()).decode(),db=round(20*math.log10(gain),1))
    clips=[encode(w) for w in (x,y,x-y)]
    info["preview"]=dict(start_sample=first,frames=n,monitor_db=[c['db'] for c in clips])
    data=dict(clips=clips,start=info['start_seconds']+first/SR,
              status=info['status'],method=info['method'],relative=info['estimate_relative_to_mix_db'],
              grid=info.get('grid_changes'))
    return Path(__file__).with_name('isolate.html').read_text(encoding='utf8').replace(
        '__PLAYER__',json.dumps(data,allow_nan=False))


def write(src, out, *, start=0., seconds=None, method="auto", device="auto"):
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output folder: {out}")
    x=_read(src,start,seconds)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root=Path(tmp)
        y,info=separate(x,root,method,device)
        info.update(format="audio-isolate/1",source=src.name,rate=SR,channels=1,
                    frames=len(x),start_seconds=start)
        if method=="faint":
            try:
                info["grid_changes"]=grid_changes(src,start,seconds)
            except (RuntimeError,OSError):
                info["grid_changes"]=None
        stage=root/"publish"
        stage.mkdir()
        voice="Foreground.wav" if method=="repeat" else "Dialogue.wav"
        info["estimate"]=voice
        sf.write(stage/voice,y,SR,subtype="FLOAT")
        sf.write(stage/"Remainder.wav",x-y,SR,subtype="FLOAT")
        write_text(stage/"Listen.html",player(x,y,info))
        write_json(stage/"isolate.json",info)
        publish_folder(stage,out)
    return dict(folder=str(out),**info)
