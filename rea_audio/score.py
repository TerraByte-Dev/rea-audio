"""Compose editable short cues for a cut. No remote requests or bundled recordings."""
from __future__ import annotations

from pathlib import Path
import hashlib
import math
import subprocess
import tempfile

import mido
import numpy as np
import pyloudnorm as pyln
from scipy import ndimage, signal
import soundfile as sf

from . import config, theory
from .util import publish_folder, write_json

SR = 48000
PPQ = 480
STYLES = ("pocket", "orbit", "garage")
# General MIDI program numbers are zero based.
PARTS = {
    "pocket": [(0, 4, "Tines"), (1, 33, "Finger bass"), (2, 27, "Clean guitar"),
               (3, 11, "Vibes"), (9, 0, "Dry kit")],
    "orbit": [(0, 0, "Piano"), (1, 42, "Cello"), (2, 48, "Strings"),
              (3, 46, "Harp"), (9, 48, "Orchestral kit")],
    "garage": [(0, 5, "Keys"), (1, 38, "Sub"), (2, 7, "Clav"),
               (3, 12, "Marimba"), (9, 25, "Electronic kit")],
}


def compose(style, take=0, seconds=16, rises=()):
    if style not in STYLES or not math.isfinite(seconds) or not 6 <= seconds <= 60:
        raise ValueError("Choose pocket, orbit or garage and 6–60 seconds.")
    rng = np.random.default_rng(take % 2**32)
    # Four phrases with downbeats at the shot changes. Vary the number of
    # beats per shot to stay close to each arrangement's preferred pulse.
    count = max(3, round(dict(pocket=6, orbit=4, garage=9)[style]*seconds/16))
    bpm = count*240/seconds
    midi = mido.MidiFile(ticks_per_beat=PPQ)
    conductor = midi.add_track("Picture")
    conductor.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
    for i, name in enumerate(("Open", "Build", "Turn", "Land")):
        conductor.append(mido.MetaMessage("marker", text=name, time=count*PPQ if i else 0))
    conductor.append(mido.MetaMessage("end_of_track", time=count*PPQ))
    key = ("D", "A", "F", "C", "E", "G")[take % 6]
    tonic = {"D":2, "A":9, "F":5, "C":0, "E":4, "G":7}[key]
    scale = (theory.KM.scale_pitch_classes(key, "natural_minor") if theory.KM
             else [(tonic+s)%12 for s in [0,2,3,5,7,8,10]])
    def pitch(deg, octave=0):
        return 60 + tonic + (scale[deg%7]-tonic)%12 + 12*(octave+deg//7)
    progressions = [(0, 5, 3, 4), (5, 2, 6, 0), (3, 6, 2, 0), (0, 2, 5, 3)]
    progression = progressions[(take//6) % len(progressions)]
    voices = {i:[] for i, _, _ in PARTS[style]}
    chord_names = []
    hook = ((4,6,7,9,7,4), (9,7,4,5,4,2), (7,4,2,4,6,7))[(take//24)%3]
    for scene, root in enumerate(progression):
        start = scene*count
        last = scene == 3
        def note(ch, beat, length, n, vel, loose=0):
            if beat >= count: return
            on = max(0, round((start+beat)*PPQ)+int(rng.uniform(-loose,loose)))
            off = min(round((start+count)*PPQ)-2,on+round(PPQ*length))
            if off<=on: return
            velocity = int(np.clip(vel+rng.integers(-4,5),1,126))
            voices[ch].append((on,off,n,velocity))
        chord = [pitch(root+d) for d in (0,2,4,6,8)]
        # Close voice-leading with the ninth on top and the bass left clear.
        chord = sorted(55+(n-55)%12 for n in chord[:4])+[68+(chord[4]-68)%12]
        chord_names.append(theory.KM.note_name(pitch(root)) if theory.KM else str(pitch(root)))
        bass = 33+(pitch(root)-33)%12
        if style == "orbit":
            note(1,0,count*.91,bass+12,50+scene*4)
            for j,n in enumerate(chord[:4]):
                note(2,.05+j*.035,count*.88,n,26+scene*4,6)
            for j,n in enumerate(chord[1:]):
                note(0,.013*j,count*.84,n+12,70-j*4+scene*2)
            for j in range((1,3,6,2)[scene]):
                pos=(.75+j*.44) if not last else j*.21
                note(3,pos,.92,pitch(root+(4,6,7,8,9,11)[j]),60+j*3,8)
            if scene in (0,3): note(9,0,.6,36,58 if last else 45)
            if scene==2:
                for j in range(6):note(9,count-1.5+.17*j,.1,48-j%3,28+j*7,4)
            continue
        pocket = style == "pocket"
        length = count - (1.18 if scene==2 else 1.36 if last else 0)
        for j in range(count):
            if j >= length: break
            if not (scene==2 and j<1) and (j==0 or j%4==2):
                note(9,j,.18,36,109 if j==0 else 96)
                note(1,j,.67 if pocket else .38,bass,88 if pocket else 104)
            if j%2:
                note(9,j+.023,.17,38 if pocket else 39,89 if pocket else 104,6)
                if j%4==3: note(9,j-.217,.12,38,32,9)
            if j%3==1 and j+.72<length:
                note(9,j+.72,.12,36,82)
                note(1,j+.72,.24,bass+(7 if pocket else 12),72)
            if not (last and j>count-3):
                note(9,j+.54,.12,46 if j%4==3 else 42,57+(j%2)*14,11)
                if not pocket or j%3==1:note(9,j+.27,.1,42,38,8)
            if (pocket and j in (0,3)) or (not pocket and j%2==0):
                q = .045 if pocket else .52
                for h,n in enumerate(chord):
                    note(0,j+q+h*.014,1.48 if pocket else .235,n,64 if pocket else 74,6)
            if j%3==2:
                for n in chord[1:4]:note(2,j+.33,.14,n+12,43 if pocket else 56,8)
        shape = (0,.78,1.55,2.30,3.52,4.22) if pocket else (.02,.75,1.25,2.53,3.75,4.5)
        for j,at in enumerate(shape[:(3,5,4,2)[scene]]):
            if at >= length: continue
            degree = hook[(j+(2 if scene==1 else 0))%6] if not last else (2,0)[j]
            n = pitch(degree)
            note(3,at,.57 if pocket else .37,n,64 if pocket else 78,9)
            if not pocket and j in (1, 3) and at+.75 < length:
                note(3,at+.75,.15,n-12,38,6)
        if last:
            for n in chord[:4]:note(0,count-1.22,.72,n,63)
            note(1,count-1.23,.55,bass,77)
            note(9,count-1.23,.14,36,95)
    # The film can cue short rising flourishes independently of the chord clock.
    parts = list(PARTS[style])
    if rises:
        parts.append((4, 45 if style!="garage" else 10, "Picture accents"))
        voices[4]=[]
    for a,b,hits in rises:
        if not (0 <= a < b <= seconds and 1 <= hits <= 10000 and int(hits)==hits):
            raise ValueError("Use rising cues with start < end inside the cut and a positive hit count.")
        count_hits = min(12, int(hits), max(1, round((b-a)*8)))
        for i in range(count_hits+1):
            frac = i/count_hits
            at = a+(b-a)*frac
            root = progression[min(3,int(at*4/seconds))]
            # Accent the landing with a lower octave, let fast actions imply the rest.
            deg = (0,2,4,6,7,9,11,13,14,16,18,20)[i] if i<count_hits else -7
            n = pitch(root+deg)
            on=round(at*bpm*PPQ/60)
            off=min(count*4*PPQ,on+round((.23 if i==count_hits else .115)*bpm*PPQ/60))
            if off>on:voices[4].append((on,off,n,92 if i==count_hits else 69+round(16*frac)))
    for channel, program, name in parts:
        tr=midi.add_track(name)
        tr.append(mido.Message("program_change",channel=channel,program=program))
        for control,value in ((10,[57,64,83,48][channel] if channel<4 else 64),
                              (91,42 if style=="orbit" else 9)):
            tr.append(mido.Message("control_change",channel=channel,control=control,value=value))
        messages=[]
        # A later attack releases an earlier note with the same pitch.
        ends={}
        for a,b,n,v in sorted(voices[channel],reverse=True):
            b=min(b,ends.get(n,b))
            if b>a:
                messages.extend([(a,n,v),(b,n,0)])
                ends[n]=a
        pos=0
        for tick,n,v in sorted(messages):
            tr.append(mido.Message("note_on" if v else "note_off",note=n,velocity=v,
                                   time=tick-pos,channel=channel))
            pos=tick
    return midi,dict(style=style,take=take,key=key+" natural minor",roots=chord_names,bpm=bpm,
                     clock=[seconds*i/4 for i in range(4)],theory=theory.SOURCE,
                     instruments=[item[2] for item in parts],rises=list(rises))


def level(x, target):
    loud = pyln.Meter(SR).integrated_loudness(x)
    if not np.isfinite(loud): raise ValueError("No audible content in the render.")
    return x*10**((target-loud)/20)


def duck(voice):
    power = np.mean(voice.reshape(-1,480,2)**2, axis=(1,2))
    env = np.sqrt(ndimage.maximum_filter1d(power,size=19,mode="nearest"))
    # Smooth the gain at 100 Hz with a little lookahead. Keep transients intact.
    wet = ndimage.gaussian_filter1d(np.clip((env-.005)/.038,0,1),4)
    # Hold through short gaps between syllables and release over a phrase.
    for i in range(1,len(wet)):
        wet[i] = max(wet[i],wet[i-1]*.95 if wet[i-1]>.015 else 0.)
    return 10**(-12*np.interp(np.arange(len(voice))/480,np.arange(len(wet)),wet)/20)


def custom_lead(midi, source, root, frames):
    """Map a short, isolated sound onto the written melody. Return a stereo stem."""
    if not 0 <= root <= 127:
        raise ValueError("The recorded pitch must be a MIDI note number (0–127).")
    level_curve = np.max(abs(source), axis=1)
    onset = np.flatnonzero(level_curve > .035 * level_curve.max())
    if not len(onset):
        raise ValueError("Use an audible hook.")
    source = source[max(0, onset[0]-96):].copy()
    source[:min(72,len(source))] *= np.linspace(0,1,min(72,len(source)))[:,None]
    lead = np.zeros((frames,2))
    bank, active = {}, {}
    t = 0
    for event in midi:  # merged, in seconds
        t += event.time
        if getattr(event, "channel", None) != 3 or event.type not in ("note_on","note_off"):
            continue
        idx = round(t*SR)
        if event.type == "note_on" and event.velocity:
            active[event.note] = idx,event.velocity
            continue
        start,velocity = active.pop(event.note)
        if event.note not in bank:
            shift = event.note-root
            if abs(shift)>36:
                raise ValueError("Choose a sound within three octaves of the melody.")
            bank[event.note] = signal.resample_poly(source, 512, round(512*2**(shift/12)), axis=0)
        length = min(frames-start, idx-start+3600, len(bank[event.note]))
        if length<=0: continue
        hit = bank[event.note][:length]*(velocity/90)
        fade = min(3600, length//3)
        if fade: hit[-fade:] *= np.linspace(1,0,fade)[:,None]**2
        lead[start:start+length] += hit
    return level(lead, -22)


def write(folder, style="pocket", take=0, seconds=16, dialogue=None, hook=None, root_note=72, rises=()):
    if folder.exists() or folder.is_symlink():
        raise ValueError("Choose a new output directory.")
    score,doc=compose(style,take,seconds,rises)
    if not config.SOUNDFONT.is_file() or not config.FLUIDSYNTH.is_file():
        raise ValueError("Set REA_AUDIO_SF2 and REA_AUDIO_FLUIDSYNTH to local instrument and executable paths.")
    folder.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as d:
        root=Path(d)/"score"
        root.mkdir()
        score.save(root/"Score.mid")
        spath=Path(d)/"render.wav"
        backing = root/"Score.mid"
        n=round(SR*seconds)
        if hook:
            from .kit import decode
            source=decode(hook,0,1.5)
            lead=custom_lead(score,source,root_note,n)
            doc["hook"] = dict(root_note=root_note, midi_channel=4,
                               pcm_sha256=hashlib.sha256(source.tobytes()).hexdigest())
            doc["instruments"][3]="Custom hook"
            score.tracks=[tr for tr in score.tracks if not any(getattr(e,"channel",None)==3 for e in tr)]
            backing = Path(d)/"backing.mid"
            score.save(backing)
        subprocess.run([config.FLUIDSYNTH,"-ni","-q","-F",spath,"-T","wav","-O","float","-r",str(SR),
                        config.SOUNDFONT,backing],check=True,stdout=subprocess.DEVNULL)
        x,sr=sf.read(spath,always_2d=True)
        if sr!=SR or len(x)<n:raise ValueError("Unexpected instrument render length")
        x=x[:n].copy()
        if hook:
            x = level(x,-17)+lead
            sf.write(root/"Hook.wav",lead,SR,subtype="FLOAT")
        x[-12000:]*=np.linspace(1,0,12000)[:,None]
        x[:96]*=np.linspace(0,1,96)[:,None]
        x=level(x,-16)
        if dialogue:
            from .kit import decode
            voice=decode(dialogue,0,seconds)
            voice=level(np.pad(voice[:n],((0,n-len(voice[:n])),(0,0))),-16)
            env=duck(np.pad(voice,((0,-n%480),(0,0))))[:n]
            x=x*(.55*env[:,None]+.10)+voice
        x=level(x,-16)
        # Local peak control instead of re-normalizing the full mix for one hit.
        peak=ndimage.maximum_filter1d(abs(x).max(axis=1),1921)
        x*=ndimage.uniform_filter1d(.76/np.maximum(peak,.76),901)[:,None]
        sf.write(root/"Score.wav",x,SR,subtype="PCM_24")
        doc.update(seconds=seconds,dialogue=bool(dialogue),
                   loudness_lufs=round(pyln.Meter(SR).integrated_loudness(x),2),
                   true_peak_dbtp=round(20*math.log10(np.max(abs(signal.resample_poly(x,4,1,axis=0)))),2),
                   midi_sha256=hashlib.sha256((root/"Score.mid").read_bytes()).hexdigest())
        write_json(root/"score.json",doc)
        publish_folder(root,folder)
    return doc
