"""Compose to Studio markers or a hand-spotted cue sheet. All timings are picture seconds."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess as sp
import tempfile

import mido
import numpy as np
import pyloudnorm as pyln
from scipy import signal, ndimage
from scipy.io import wavfile
import soundfile as sf

from . import config, theory
from .score import SR, level
from .util import publish_folder, write_json

PROGRAMS = {"felt": 0, "tine": 4, "wood": 45, "bass": 32, "glass": 11,
            "motor": 38, "reed": 71, "wire": 25, "hush": 89}
NAMES = "C C# D D# E F F# G G# A A# B".split()


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def number(x, lo, hi, what):
    if type(x) not in (float, int) or not lo <= x <= hi:
        raise ValueError(f"Expected {what} in {lo}–{hi}.")
    return x


def arrange(doc):
    """Use the frame list directly. Section starts and real actions shape the phrase."""
    fps = number(doc["fps"], 1, 240, "frame rate")
    total = number(doc["frames"], 1, fps*180, "frames")
    seconds = total/fps
    bed = doc.get("bed") or {}
    bpm = number(bed.get("bpm",doc.get("bpm",108)),30,300,"tempo")
    beat = 60/bpm
    cues = sorted(doc.get("cues",[]), key=lambda c:c["f"])
    sections = doc.get("sections") or [dict(kind="busy", **{"from":0,"dur":total})]
    # Typography, absolute paths and the voice file cannot change the band.
    shape = [(c["kind"], c["f"]) for c in cues]
    # Sliding a hit across another cue should move the notes, not re-key the film.
    identity = [sorted(k for k,_ in shape), [s["kind"] for s in sections], bed.get("seed",7)]
    key_data = json.dumps(identity).encode()
    seed = int(hashlib.sha256(key_data).hexdigest()[:8],16)
    key = bed.get("key") or ("F","D","G","A","C","E")[seed%6]
    key = {"Bb":"A#","Db":"C#","Eb":"D#","Ab":"G#","Gb":"F#"}.get(key,key)
    tonic = NAMES.index(key)
    scale = theory.KM.scale_pitch_classes(key,"natural_minor") if theory.KM else [
        (tonic+s)%12 for s in (0,2,3,5,7,8,10)]
    def note(d,octave=0):
        return 60+tonic+(scale[d%7]-tonic)%12+12*(d//7+octave)
    kinds = [k for k,_ in shape]
    keyed = sum(k in ("key","blip","tick") for k in kinds)
    lead = "wood" if keyed >= 3 else "wire" if "impact" in kinds else "felt"
    roots = ((0,5,2,6),(0,3,5,4),(5,6,0,2))[(seed//6)%3]
    motif = ((4,7,6,2),(2,4,6,7),(7,4,2,0))[(seed//18)%3]
    events, rests, markers = [],[],[]
    def hit(t,v,n,d,db,pan=0):
        if 0 <= t < seconds-.02 and d >= .01:
            events.append([round(float(t),6),v,int(n),round(float(d),5),db,pan])
    mechanism = kinds.count("tick") >= 3 and "key" in kinds
    for i,section in enumerate(sections):
        a = max(0,section["from"]/fps)
        b = min(seconds,(section["from"]+section["dur"])/fps)
        if a>=b: continue
        kind = section["kind"]
        markers.append([a,kind])
        if kind=="silent":
            rests.append([a,b])
            continue
        sparse = kind in ("intro","outro","sparse")
        inside = [(f/fps,k) for k,f in shape if a <= f/fps < b]
        # One harmonic change per phrase. No always-on drum loop.
        for j,t in enumerate(np.arange(a,b,4*beat)):
            if b-t < .15: continue
            r = 0 if kind=="outro" else roots[(i+j)%4]
            length = min(3.6*beat,b-t)
            if mechanism:
                # The audible mechanism supplies our pulse. Pull up before it
                # lands, then return on the strike instead of the bar line.
                if j==0:
                    land=next((at for at,k in inside if k=="impact" and at-t<2*beat),None)
                    if land is not None:
                        t=land
                        length=min(3.6*beat,b-t)
                if length < .01: continue
                hit(t,"bass",note(r,-2),length,-16 if sparse else -13)
                for m,d in enumerate((2,4,8)):
                    hit(t+.019*m,"tine",note(r+d,-1),length,-21-m,.22*(m-1))
                if length>beat*2.94 and kind!="outro":
                    hit(t+beat*1.54,"bass",note(r+4,-2),beat*.68,-21,-.19)
                    hit(t+beat*2.5,"felt",note(r+6,-1),beat*.44,-25,.25)
                continue
            hit(t,"bass",note(r,-2),length,-13 if sparse else -10)
            for m,d in enumerate([2,6,8] if not sparse else [4,8]):
                hit(t+.014*m,"felt",note(r+d,-1),length,-20 if sparse else -16,(m-1)*.32)
            if not inside and b-t>beat:
                hit(t+beat*.74,lead,note(r+motif[j%4]),beat*1.5,-18,.21)
        last=-10
        for t,k in inside:
            # Leave rapid typewriter cues to the on-screen effects track.
            if k not in ("impact","end","sub") and t-last < beat*(.94 if sparse else .48):
                continue
            last=t
            r=0 if kind=="outro" else roots[(i+int((t-a)/(beat*4)))%4]
            if mechanism:
                step=0 if k=="end" else motif[(i+len(events))%4]
                p=note(r+step)
                while p>74:p-=12
                hit(t,"wood",p,.225,-24 if k=="tick" else -21,.2*(-1)**i)
                if k in ("impact","end"):
                    hit(t,"wire",note(r+4,-1),beat,-20,.23)
                elif k=="tick" and t+beat*.55<b:
                    hit(t+beat*.55,"wood",p-7,.127,-31,-.32)
                continue
            if k in ("impact","end","sub"):
                hit(t,"bass",note(r,-2),beat,-11)
            elif k=="whoosh" and t-a<.02:
                continue
            deg = 0 if k=="end" else motif[(i+len(events))%4]
            p=note(r+deg)
            while p>76:p-=12
            hit(t,lead,p,beat*(1.6 if sparse else .82),-20 if k=="tick" else -18,.17*(-1)**i)
    return dict(seconds=seconds, bpm=bpm, seed=seed, events=events, rests=rests,
                markers=markers, key=key, source="motion.cues.v1", theory=theory.SOURCE)


def voice(name, pitch, dur, rng):
    """Short original struck, blown and bowed models. No samples or SoundFont."""
    t = np.arange(round(SR*dur))/SR
    f = 440*2**((pitch-69)/12)
    u = t/dur
    phase = math.tau*f*t
    attack = .004
    if name=="motor":
        # Pitched exhaust, narrow gear whine and a low pass of air across the tyres.
        # A short deceleration before the next ratio makes the turn audible.
        speed=np.interp(u,[0,.19,.58,.65,.86,1],[.66,.92,1.45,1.04,1.27,1.09])
        rev=math.tau*np.cumsum(f*speed*(1+.004*np.sin(42*t)+.002*np.sin(99*t)))/SR
        gas=1-.57*np.exp(-((u-.63)/.042)**2)
        cyl=np.sin(rev)+.5*np.sin(2*rev+.5)+.27*np.sin(3*rev+.88)
        cyl+=.35*np.sin(rev*1.5+.2)+.19*np.sin(rev*3.5)
        x=(.53*np.tanh(1.65*cyl)+.36*np.sin(4*rev+.15*np.sin(rev)))
        x+=.14*np.sin(6*rev)+.072*np.sin(8*rev)+.025*np.sin(13.5*rev)
        air=rng.normal(size=len(t))
        for center,width,amp in [(133,90,.32),(385,167,.078),(1180,510,.046),(4900,1400,.017)]:
            noise=signal.sosfilt(signal.butter(2,[center-width,center+width],fs=SR,btype="bandpass",output="sos"),air)
            x+=noise*(amp/max(1e-8,noise.std()))*(1+.18*np.sin(rev*4))
        x*=np.sin(np.pi*u)**1.55*gas
    elif name=="hush":
        attack = .14
        # Slow pitch pull, with uneven firing harmonics rather than a noise sweep.
        p = phase + .035*f*np.sin(math.tau*(u-.23))
        x = sum(np.sin(p*r+i) for i,r in enumerate([.997,1,1.002,2.004]))*.31
        x *= np.sin(np.pi*u)**.82
    elif name=="reed":
        attack=.028
        p=phase+.06*np.sin(32*t)*np.minimum(1,t*3)
        x=(np.sin(p)+.38*np.sin(p*3)+.17*np.sin(p*5)+.06*np.sin(p*7))
        x*=np.exp(-2*u)*(.95+.05*np.sin(23*t))
    else:
        # Partial ratio, amplitude and 1/e decay in seconds.
        spec={
            "felt": [(1,.73,.64),(1.002,.27,.81),(2.002,.5,.29),(3.009,.26,.19),(4.02,.12,.11),(6.065,.09,.06)],
            "wood": [(1,.88,.115),(2,.61,.06),(3,.35,.041),(4.13,.19,.055),(5,.27,.028)],
            "wire": [(1,.7,.38),(1.003,.27,.46),(2.001,.35,.28),(3,.56,.19),(4.007,.26,.12),(6,.17,.1),(7.03,.12,.05)],
            "glass":[(1,.88,.8),(1.003,.35,1),(2.71,.23,.4),(4.14,.079,.13)],
            "tine":[(1,.78,.87),(2,.28,.29),(3.002,.17,.11),(4.003,.06,.071)],
            "bass":[(1,.95,.71),(2,.59,.53),(3,.29,.15),(4,.16,.109),(6,.07,.029)]}[name]
        p=phase-.17*np.exp(-70*t)
        if name=="tine":p=p+.96*np.exp(-16*t)*np.sin(2.001*phase)
        x=sum(amp*np.sin(p*r+.11*i)*np.exp(-t/decay) for i,(r,amp,decay) in enumerate(spec) if f*r<19000)
        strike=signal.sosfilt(signal.butter(2,[340,4200],fs=SR,btype="bandpass",output="sos"),rng.normal(size=len(t)))
        x += (.29 if name in ("wood","wire") else .055)*strike*np.exp(-97*t)
    x*=np.minimum(1,t/attack)*np.minimum(1,(dur-t)/min(dur*.35,.09))**2
    return x/max(1e-6,np.max(abs(x)))

def render(plan):
    secs = number(plan["seconds"],.05,180,"seconds")
    bpm = number(plan.get("bpm",120),30,300,"tempo")
    ppq = 960
    midi = mido.MidiFile(ticks_per_beat=ppq)
    tempo = mido.bpm2tempo(bpm)
    def tick(s):
        return round(mido.second2tick(s,ppq,tempo))
    def write(tr,events):
        prev=0
        for at,_,m in sorted(events,key=lambda e:e[:2]):
            tr.append(m.copy(time=at-prev))
            prev=at
        tr.append(mido.MetaMessage("end_of_track",time=max(0,tick(secs)-prev)))
    markers = midi.add_track("Picture")
    markers.append(mido.MetaMessage("set_tempo",tempo=tempo))
    write(markers,[(tick(number(a,0,secs,"marker")),0,mido.MetaMessage("marker",text=str(k)))
                   for a,k in plan.get("markers",[])])
    rng=np.random.default_rng(plan.get("seed",7))
    n=round(SR*secs)
    mix=np.zeros((n,2))
    tracks={}
    if len(plan["events"])>2048:raise ValueError("Too many events in one short.")
    for at,instrument,pitch,dur,db,pan in plan["events"]:
        number(at,0,secs-1/SR,"note time")
        number(pitch,12,112,"MIDI note")
        number(dur,.01,12,"note duration")
        number(db,-90,0,"level")
        number(pan,-1,1,"pan")
        if instrument not in PROGRAMS or type(pitch)!=int:raise ValueError("Unknown patch or invalid note")
        i=round(at*SR)
        src=voice(instrument,pitch,dur,rng)
        if instrument=="motor":
            pos=pan*np.cos(np.pi*np.arange(len(src))/len(src))
            stereo=src[:,None]*10**(db/20)*np.sqrt(np.stack([1-pos,1+pos],axis=1))
        else:
            stereo=src[:,None]*10**(db/20)*np.sqrt([1-pan,1+pan])
        for delay,gain,order in ((0,1,1),(.036,.135,-1),(.075,.083,1),(.119,.049,-1),(.216,.034,1)):
            j=i+round(delay*SR)
            m=min(n-j,len(stereo))
            if m>0:mix[j:j+m]+=stereo[:m,::order]*gain
            if plan.get("loop") and j+len(src)>n:
                if len(src)>n:raise ValueError("Loop notes must fit one cycle")
                m=max(0,n-j)
                j=(j+m)%n
                mix[j:j+len(src)-m]+=stereo[m:,::order]*gain
        tracks.setdefault(instrument,[]).append((at,pitch,dur,db))
    rests=[]
    for a,b in plan.get("rests",[]):
        number(a,0,secs,"rest start")
        number(b,a,secs,"rest end")
        i,j=round(a*SR),round(b*SR)
        mix[i:j]=0
        pre,post=min(i,960),min(n-j,960)
        if pre:mix[i-pre:i]*=np.linspace(1,0,pre)[:,None]
        if post:mix[j:j+post]*=np.linspace(0,1,post)[:,None]
        rests.append((a,b))
    for ch,(instrument,notes) in enumerate(tracks.items()):
        tr=midi.add_track(instrument)
        tr.append(mido.Message("program_change",program=PROGRAMS[instrument],channel=ch))
        msgs=[];ends={}
        for at,pitch,dur,db in sorted(notes,reverse=True):
            if any(a<=at<b for a,b in rests):continue
            end=min([secs,at+dur]+[a for a,_ in rests if a>at])
            off=min(ends.get(pitch,tick(secs)),tick(end))
            if off<=tick(at):continue
            ends[pitch]=tick(at)
            for t,vel in [(tick(at),max(1,min(127,round(118+db*2.6)))),(off,0)]:
                msg=mido.Message("note_on" if vel else "note_off",channel=ch,note=pitch,velocity=vel)
                msgs.append((t,bool(vel),msg))
        write(tr,msgs)
    if plan.get("sf2_mix",0):
        # Print the editable orchestration when a local instrument library is selected.
        amount=number(plan["sf2_mix"],0,1,"orchestral share")
        if not config.SOUNDFONT.is_file() or not config.FLUIDSYNTH.is_file():
            raise ValueError("Set REA_AUDIO_SF2 and REA_AUDIO_FLUIDSYNTH for an orchestral print.")
        if plan.get("loop"):raise ValueError("The external instrument renderer cannot wrap notes.")
        with tempfile.TemporaryDirectory() as tmp:
            score = Path(tmp)/"score.mid"
            sound = Path(tmp)/"players.wav"
            midi.save(score)
            sp.run([config.FLUIDSYNTH,"-ni","-q","-F",sound,"-T","wav","-O","float","-r",str(SR),
                    config.SOUNDFONT,score],check=True,stdout=sp.DEVNULL)
            players,sr = sf.read(sound,always_2d=True,frames=n)
            if sr!=SR or len(players)!=n:raise ValueError("Instrument render did not cover the cut.")
        if np.any(mix):mix=level(mix,-20)*(1-amount)+level(players,-20)*amount
        for a,b in rests:
            i,j=round(a*SR),round(b*SR)
            mix[i:j]=0
            pre,post=min(i,960),min(n-j,960)
            if pre:mix[i-pre:i]*=np.linspace(1,0,pre)[:,None]
            if post:mix[j:j+post]*=np.linspace(0,1,post)[:,None]
    if not plan.get("loop"):
        fade=min(n//2,round(SR*.045))
        mix[-fade:]*=np.linspace(1,0,fade)[:,None]
    return mix,midi


def probe(video):
    if not video.is_file():raise ValueError("Select a local picture")
    streams=json.loads(sp.check_output(["ffprobe","-v","error","-show_streams","-of","json",video]))["streams"]
    v=[s for s in streams if s["codec_type"]=="video"]
    a=[s for s in streams if s["codec_type"]=="audio"]
    if len(v)!=1 or len(a)>1 or v[0]["codec_name"]!="h264":
        raise ValueError("Use one H.264 picture and at most one audio track.")
    if abs(float(v[0].get("start_time",0)))>.01 or (a and abs(float(a[0].get("start_time",0)))>.01):
        raise ValueError("Align audio and picture to zero.")
    return float(v[0]["duration"]),bool(a)


def stream_hash(path):
    return sp.check_output(["ffmpeg","-v","error","-nostdin","-i",path,"-map","0:v:0","-c","copy",
                            "-f","hash","-hash","sha256","-"]).decode().strip().split("=")[1]


def read_audio(path,length):
    raw=sp.check_output(["ffmpeg","-v","error","-nostdin","-i",path,"-map","0:a:0","-t",str(length/SR),
                         "-ar",str(SR),"-ac","2","-f","f32le","-"])
    x=np.frombuffer(raw,"<f4").reshape(-1,2).astype(float)
    if len(x)<length-1920 or not np.isfinite(x).all():raise ValueError("Check action track length and samples.")
    return np.pad(x[:length],((0,max(0,length-len(x))),(0,0)))


def measure(x):
    loud=pyln.Meter(SR).integrated_loudness(x)
    if not np.isfinite(loud):raise ValueError("No audible programme.")
    # Bound the memory cost of fourfold oversampling on longer cuts.
    peak=max(np.abs(signal.resample_poly(x[max(0,j-64):j+SR+64],4,1,axis=0)).max()
             for j in range(0,len(x),SR))
    return {"lufs":round(float(loud),2),"dbtp":round(20*math.log10(peak),2)}


def write(sheet,folder,video=None,action=None,replace=False):
    if folder.exists() or folder.is_symlink():raise ValueError("Select a fresh output folder.")
    source=json.loads(sheet.read_text(encoding="utf-8-sig"))
    if not isinstance(source,dict):
        raise ValueError("Use a JSON object with scored events or motion cues.")
    try:
        plan=arrange(source) if source.get("schema")=="motion.cues.v1" else source
        if not isinstance(plan["events"],list): raise ValueError("Expected an event array")
        number(plan["seconds"],.05,180,"seconds")
    except (TypeError,KeyError,AttributeError) as exc:
        raise ValueError("Expected timed events or a Studio motion.cues.v1 document.") from exc
    if (video or action) and plan["seconds"]<.4:
        raise ValueError("For a measured comparison, use a video of at least 400 ms.")
    if video:
        seconds,has_audio=probe(video)
        if abs(seconds-plan["seconds"])>.01:raise ValueError("The score does not fit this picture.")
        if has_audio and not replace:
            if action and action.resolve()!=video.resolve():
                raise ValueError("Use --replace to change an existing soundtrack in the new copy.")
            action=video
    if replace and not video:raise ValueError("--replace requires --video")
    music,midi=render(plan)
    n=len(music)
    report=dict(engine="rea-audio picture",plan_sha256=digest(sheet),source=plan.get("source","spotted"),
                theory=plan.get("theory","written"),seconds=plan["seconds"],events=len(plan["events"]),
                loop=bool(plan.get("loop")), markers=plan.get("markers",[]),rests=plan.get("rests",[]))
    if plan.get("sf2_mix"):report["instrument_sha256"]=digest(config.SOUNDFONT)
    if np.any(music):
        target=number(plan.get("music_lufs",-21 if action else -16),-40,-12,"music LUFS")
        padded=np.pad(music,((0,max(0,SR//2-n)),(0,0)))
        music=level(padded,target)[:n]
    x=music.copy()
    if action:
        dry=read_audio(action,n)
        points=plan.get("action_db",[[0,0]])
        times=[number(a,0,n/SR,"gain time") for a,_ in points]
        gains=[number(d,-80,12,"action trim") for _,d in points]
        if not times or any(a>=b for a,b in zip(times,times[1:])):raise ValueError("Order the action points by time")
        dry*=10**(np.interp(np.arange(n)/SR,times,gains)[:,None]/20)
        report["action_sha256"]=digest(action)
        x+=dry
    folder.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        root=Path(tmp)/"score"
        root.mkdir()
        if video or action:
            target=number(plan.get("lufs",-16),-25,-14,"programme LUFS")
            x=level(x,target)
            peak=ndimage.maximum_filter1d(abs(x).max(axis=1),1921)
            gain=ndimage.uniform_filter1d(.745/np.maximum(peak,.745),901)
            x*=gain[:,None]
            report["peak_reduction_db"]=round(float(-20*np.log10(gain.min())),2)
            sf.write(root/"Mix.wav",x,SR,subtype="PCM_24")
            if action:sf.write(root/"Action.wav",dry,SR,subtype="FLOAT")
        midi.save(root/"Score.mid")
        wavfile.write(root/"Music.wav",SR,music.astype("<f4"))
        write_json(root/"Cues.json",plan)
        if video:
            out=root/"Picture.mp4"
            sp.run(["ffmpeg","-nostdin","-n","-v","error","-i",video,"-i",root/"Mix.wav",
                    "-map","0:v:0","-map","1:a:0","-map_metadata","-1","-map_chapters","-1",
                    "-c:v","copy","-c:a","aac","-b:a","288k","-movflags","+faststart",out],check=True)
            report["picture_sha256"]=stream_hash(video)
            if report["picture_sha256"]!=stream_hash(out) or probe(out)!=(seconds,True):
                raise ValueError("Compressed picture changed.")
            report["input_sha256"]=digest(video)
            report["output_sha256"]=digest(out)
            report["encoded"]=m=measure(read_audio(out,n))
            if m["dbtp"]>-1 or abs(m["lufs"]-target)>1:
                raise ValueError(f"Review delivered audio {m}")
        report["music_sha256"]=digest(root/"Music.wav")
        report["midi_sha256"]=digest(root/"Score.mid")
        write_json(root/"score.json",report)
        publish_folder(root,folder)
    return report
