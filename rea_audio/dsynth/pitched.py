"""Rebuild a pitched instrument (lead, sub bass, bass, pumping bass, pad, pluck) as a synth patch by
analysis-by-synthesis: a DIFFERENTIABLE synth in torch, fitted JOINTLY to many note instances cut
from the separated stem.

Why many notes at once: one sample cut from a stem carries that moment's bleed, reverb tail and
separation artefacts, and a fit to it copies them. Here every hit of the instrument is a training
example with its own nuisance values (onset, pitch, length, level) and ONE shared set of knobs; what
is the same in every note is the instrument, what differs is bleed, and bleed cannot be explained by
shared knobs, so it averages out instead of being copied. The loss (dsp.MRSTFT) is a multi-resolution
STFT distance in dB after each note is moved to its best level, counted only on the note's own band
(above 0.45 x its pitch), on the frames before the next event on that stem, and mostly on the cells
next to its harmonics.

The synth is what a producer would build, so every number maps to a real synth:

    oscillator   "classic": saw + pulse (width) + triangle + sine mixed into one wave, or
                 "wavetable": one measured single cycle (harmonic levels, started from the stem)
    unison       1 / 2 / 3 / 5 / 7 voices, detune (cents, outermost voice), blend (level of the
                 detuned voices), stereo spread (measured from the stem's side level, not fitted)
    sub          a sine one octave down;   noise: white, into the filter
    drive        waveshaper before the filter and another after the amp (tanh / hard clip /
                 foldback), each with drive (dB) and mix
    filter       low-pass 12 / 24 dB, band-pass, high-pass; cutoff (Hz at the reference note),
                 resonance (Q), envelope (octaves, ms), key tracking (0-1)
    amp          attack / decay / sustain / release
    pitch        a scoop or drop at the note start (semitones, ms)
    space        a plain decaying-noise reverb (seconds, wet dB)
    movement     the pump: level over one beat, MEASURED from the stem (not fitted), for parts the
                 lab found pumping; their notes are then long held notes and the curve does the rest

Fit = random search over the whole space (structure included: oscillator kind, voices, filter type,
shaper; a few plain one-wave patches and seeded unison / driven starts are always among the
candidates) -> the best few (the best of each oscillator kind, the best unison and the best driven
start always among them) are refined by gradient descent (Adam) in two stages: first everything but
the unison and the reverb (what fills the space between the harmonics) on the cleanest instances
only, then everything on all of them -> each instance's onset is re-placed by the synth itself (the
shift, +-20 ms, at which the patch explains that note best) -> the best is polished. Start points sit
at least 2% inside each knob's range, so no knob starts where the sigmoid has no slope.

Cleanest target first. Instances come from three sources, in this order of trust: the MASTER where the
part plays alone (job["solo"]: the cleaning step's alone spans, each kept only when the part's stem
holds the master's level there), the cleaning step's stacked per-pitch targets (job["stacks"]: many
hits of one pitch averaged, so bleed averages out), then the stem's own hits. The search and the
first stage listen only to the first two when there are at least 12 of them; the stem's hits join the
last stage at weight 0.35.

Octave layers (leads, not basses). A lead doubled an octave down has its notes named by either layer
in the lab's hit list; one wave fitted to both namings is pulled two ways. Every clear note is named
by ONE convention when asked (cfg octave_name): "loudest" names every note by its LOUDEST layer and,
when the layer under it is on most notes (median >= -24 dB), makes the wavetable repeat every two
periods (params["grid"] = 2: levels at multiples of half the note) so the lower layer is in the wave;
"period" names every note by its lowest layer; "auto" picks "loudest" when a third or more of the notes
would move; "none" (the default) keeps the lab's names and only measures the layers (fit meta
octave_layers). Measured 2026-12-12 against the master (McLeod f0 of render vs master, log-mel):
the-sun-will-rise's lead (53% would move) - "loudest" took f0 agreement in the solo from 35% to 58%
and log-mel from 12.5 to 9.5 dB, "period" 38%; thumper-triangle's lead (18%) - "loudest" and "period"
both put 77-79% of the solo notes an octave off, the lab's names 8%; crazy-rainbow's lead (47%) - the
lab's names beat "loudest" by ear (58 against 48) on equal log-mel. So it is per part, not a default.

What is measured rather than fitted, and why:
- each hit's pitch: a harmonic comb on its sustain (the lab's per-hit pitch is the prior for notes
  under ten cycles long); a hit with little harmonic energy takes its neighbour's pitch.
- each hit's onset: where the note's OWN harmonics start to rise (a legato melody has no level gap).
- the pump curve; the stereo width (the fit listens in mono: the unison spread, or a left / right
  detune of a single voice, is set so one rendered note has the stem's side level); how much brighter
  louder notes are (the soft velocity layer is darker only if the song's quiet notes were).
- the loss never looks at the frames before a note's onset (they hold the previous note's tail) nor
  after the next event on the stem, so the release is only seen on notes followed by a gap; a mild
  pull keeps what cannot be seen short / off (release, reverb, noise, sub).

LMMS: `lmms_track()` maps a patch onto TripleOscillator (user wave = cycle.wav, the drive before the
filter baked into it) + LMMS's own filter / envelopes + Waveshaper (drive after the amp) + ReverbSC +
Amplifier, and the pump onto a volume automation track; `lmms_check()` has LMMS render it and scores
LMMS's audio against ours. TripleOscillator reads a user wave with no band limiting, so cycle.wav keeps
exactly the partials that stay under 22.05 kHz at the highest note the part plays (detune included),
and cycles/cycle-keys-LLL-HHH.wav hold one cycle per octave of keys (one octave either side of the
part's range too), each cut for its own top key: `lmms_tracks()` gives the song's wiring one track
per octave on those, so low notes keep their top end. Width: the outer oscillators are panned so
LMMS's render has the part's measured side level (`lmms_width()`; one correction from LMMS's own
render is kept in params["lmms_width"]); only a part wider than three panned oscillators can be keeps
the old left / right detune. `zyn_element()` writes the patch as a ZynAddSubFX instrument too (it has
the pitch envelope, key tracking and 7-voice unison TripleOscillator lacks), but in LMMS 1.2.2's
ZynAddSubFX the written oscillator, octave, unison and volume took effect and the global filter
values did not (three controlled renders), so it is NOT a match yet and is off by default.

Two environments:
- the heavy part (fit, render, multisample) needs torch and runs in rea-audio's torch env through
  rea_audio/runners/dsynth_fit.py; this module's `Synth`, `fit_job`, `render` are what it calls.
- everything else works in the main env with numpy only: `fit_instrument()` (writes the job, runs
  the runner, then maps to LMMS and scores), `render_file()`, `sfz_text()`, `lmms_track()`,
  `lmms_project()`, `judge()`.

    python -m rea_audio.dsynth.pitched fit out/the-sun-will-rise 08-lead [--dest DIR] [--quick]
    python -m rea_audio.dsynth.pitched products DIR        # after editing DIR/params.json by hand: all products again
    python -m rea_audio.dsynth.pitched render DIR/params.json notes.json out.wav
    python -m rea_audio.dsynth.pitched lmms DIR            # write + render the LMMS check project
    python -m rea_audio.dsynth.pitched judge DIR           # eval_recreation metrics (+ ear when there)

Output folder (DIR = <dest>/<slug>/<inst>/): params.json (real units), cycle.wav (the oscillator's
single cycle, drive baked in, band-limited for the top note: TripleOscillator's user wave), cycles/
(one per octave of keys), note.wav, demo_song.wav (the song's own notes), multisample/ +
multisample.sfz, lmms/ (check projects + LMMS's own renders), report.json.
"""

from __future__ import annotations

import base64
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

VERSION = 1
SR_OUT = 48000
LN100 = math.log(100.0)
KMAX = 512                    # harmonics in an oscillator table
WT_K = 96                     # harmonic levels a "wavetable" oscillator stores
PUMP_BINS = 32
DISCRETE = {
    "osc": ("classic", "wavetable"),
    "voices": (1, 2, 3, 5, 7),
    "filter": ("lp12", "lp24", "bp12", "hp12"),
    "dist": ("tanh", "hard clip", "foldback"),
}
# name: (low, high, log scale?, unit, default, plain words)
SPACE = {
    "pulse_width":    (0.05, 0.5, False, "share of the cycle", 0.5, "pulse wave width (0.5 = square)"),
    "detune_cents":   (0.5, 60.0, True, "cents", 8.0, "unison detune of the outermost voice"),
    "unison_blend":   (0.0, 1.0, False, "0-1", 0.7, "level of the detuned voices against the centre one"),
    "sub_db":         (-70.0, 0.0, False, "dB", -70.0, "sine one octave down"),
    "noise_db":       (-80.0, -6.0, False, "dB", -80.0, "white noise into the filter"),
    "pre_drive_db":   (0.0, 40.0, False, "dB", 0.0, "drive into the shaper before the filter"),
    "pre_mix":        (0.0, 1.0, False, "0-1", 0.0, "shaper-before-filter wet share"),
    "cutoff_hz":      (30.0, 20000.0, True, "Hz", 12000.0, "filter cutoff at the reference note"),
    "resonance":      (0.5, 12.0, True, "Q", 0.707, "filter resonance"),
    "filter_env_oct": (-5.0, 6.0, False, "octaves", 0.0, "where the cutoff starts, against its rest"),
    "filter_env_ms":  (5.0, 3000.0, True, "ms", 100.0, "time the cutoff takes to come to rest (99%)"),
    "keytrack":       (0.0, 1.0, False, "0-1", 0.5, "how far the cutoff follows the note"),
    "attack_ms":      (0.5, 400.0, True, "ms", 3.0, "amp attack (straight line)"),
    "decay_ms":       (5.0, 5000.0, True, "ms", 300.0, "amp decay (99% of the way to sustain)"),
    "sustain":        (0.0, 1.0, False, "0-1 amplitude", 0.8, "amp sustain level"),
    "release_ms":     (5.0, 2000.0, True, "ms", 60.0, "amp release (40 dB down)"),
    "pitch_env_st":   (-24.0, 24.0, False, "semitones", 0.0, "pitch offset at the note start"),
    "pitch_env_ms":   (2.0, 400.0, True, "ms", 30.0, "time the pitch takes to settle (99%)"),
    "post_drive_db":  (0.0, 40.0, False, "dB", 0.0, "drive into the shaper after the amp"),
    "post_mix":       (0.0, 1.0, False, "0-1", 0.0, "shaper-after-amp wet share"),
    "reverb_s":       (0.1, 3.0, True, "s", 0.5, "reverb decay time (60 dB)"),
    "reverb_db":      (-70.0, -3.0, False, "dB", -70.0, "reverb level against the dry sound"),
}
MIX = ("saw", "pulse", "triangle", "sine")
BASS_ROLES = ("sub bass", "bass", "reverse bass", "pitched kick tail")
PITCHED_ROLES = BASS_ROLES + ("lead", "screech", "pad", "pluck", "stab", "piano/keys", "guitar")


def default_params() -> dict:
    p = {k: v[4] for k, v in SPACE.items()}
    p.update(osc="classic", voices=1, filter="lp12", dist="tanh",
             osc_mix={"saw": 1.0, "pulse": 0.0, "triangle": 0.0, "sine": 0.0}, harmonics_db=None,
             ref_hz=261.63, stereo_spread=0.0, stereo_detune_cents=0.0, vel_bright_oct_per_db=0.0, level_db=0.0, pump=None, grid=1)
    return p


def osc_grid(P: dict) -> int:
    """2 when the oscillator's wave repeats every TWO periods of the note (a "wavetable" whose levels are
    measured at multiples of HALF the note's pitch: an octave-below layer under the note, as in an
    octave-stacked lead), else 1. Only a wavetable can carry it; the classic shapes use the sub sine."""
    return 2 if (P.get("osc") == "wavetable" and int(P.get("grid") or 1) == 2) else 1


def hz_to_midi(hz: float) -> float:
    return 69.0 + 12.0 * math.log2(max(hz, 1e-6) / 440.0)


def midi_to_hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69.0) / 12.0)


NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_name(m: float) -> str:
    k = int(round(m))
    return f"{NOTE_NAMES[k % 12]}{k // 12 - 1}"


# =========================================================================================== torch side

def _dsp():
    from . import dsp
    return dsp


class Synth:
    """The differentiable synth. `P` is a dict of real-unit values (floats or 0-d tensors; the
    discrete choices as plain strings / ints); see SPACE. Deterministic for given note seeds."""

    def __init__(self, sr: int, device=None):
        import torch
        self.torch = torch
        self.dsp = _dsp()
        self.sr = int(sr)
        self.dev = device if device is not None else torch.device("cpu")
        self._ir: dict = {}

    # -- pieces ---------------------------------------------------------------------------------
    def _t(self, v):
        torch = self.torch
        return v.to(self.dev) if torch.is_tensor(v) else torch.as_tensor(float(v), dtype=torch.float32, device=self.dev)

    def cycle_spectrum(self, P: dict):
        """(K,) complex harmonic coefficients of the oscillator's wave, before band-limiting."""
        torch, dsp = self.torch, self.dsp
        k = torch.arange(1, KMAX + 1, device=self.dev)
        if P["osc"] == "wavetable":
            h = P["harmonics_db"]
            h = h.to(self.dev) if torch.is_tensor(h) else torch.as_tensor(h, dtype=torch.float32, device=self.dev)
            amp = torch.zeros(KMAX, device=self.dev)
            amp = torch.cat([10 ** (h[:KMAX] / 20), amp[len(h):]])
            return torch.complex(amp, torch.zeros_like(amp))
        sh = dsp.shape_spectrum(k, self._t(P["pulse_width"]))
        mix = P["osc_mix"]
        w = mix.to(self.dev) if torch.is_tensor(mix) else torch.as_tensor([float(mix[m]) for m in MIX], device=self.dev)
        return (w.to(sh.dtype).view(-1, 1) * sh).sum(dim=0)

    def tables(self, P: dict, f_top):
        """(B, TABLE) one cycle per note, band-limited for a top frequency f_top (B,), peak 1."""
        torch, dsp = self.torch, self.dsp
        spec = self.cycle_spectrum(P)
        k = torch.arange(1, KMAX + 1, device=self.dev)
        keep = (k.view(1, -1) * (f_top.view(-1, 1) / osc_grid(P)) < 0.47 * self.sr).to(spec.dtype)
        tab = dsp.harmonic_table(spec.view(1, -1) * keep)
        return tab / tab.abs().amax(dim=1, keepdim=True).clamp_min(1e-6)

    def voice_layout(self, P: dict, stereo: bool = False):
        """(pitch ratios (V,), levels (V,), pans (V,) in -1..1 at full spread)."""
        torch = self.torch
        V = int(P["voices"])
        sd = float(P.get("stereo_detune_cents") or 0.0)
        if V == 1 and stereo and sd > 0 and float(P.get("stereo_spread") or 0.0) > 0:
            # one voice made wide: two copies a few cents apart, panned apart by the spread
            one = torch.ones(2, device=self.dev)
            return 2 ** (torch.tensor([-sd, sd], device=self.dev) / 1200), 0.5 * one, torch.tensor([-1.0, 1.0], device=self.dev)
        u = torch.linspace(-1, 1, V, device=self.dev) if V > 1 else torch.zeros(1, device=self.dev)
        ratio = 2 ** (self._t(P["detune_cents"]) * u / 1200) if V > 1 else torch.ones(1, device=self.dev)
        w = 1 - (1 - self._t(P["unison_blend"])) * u.abs() if V > 1 else torch.ones(1, device=self.dev)
        w = w / w.sum()
        sign = torch.as_tensor([1.0 if i % 2 == 0 else -1.0 for i in range(V)], device=self.dev)
        return ratio, w, u.abs() * sign

    def _shape(self, x, P, drive, mix):
        return (1 - mix) * x + mix * self.dsp.waveshape(x, P["dist"], drive)

    def filt_fft(self, ref_hz: float) -> int:
        n = max(4.0 * self.sr / max(ref_hz, 20.0), 0.02 * self.sr)
        return int(min(8192, 1 << int(math.ceil(math.log2(n)))))

    # -- the synth ------------------------------------------------------------------------------
    def notes(self, P: dict, f0, t0, gate, n: int, seeds, beat_phase=None, vel_db=None, stereo: bool = False):
        """Render B notes, each into its own window of n samples: (B, n), or (B, 2, n) in stereo.
        f0 (B,) Hz; t0 (B,) the note's own time at sample 0 (negative = the note starts later in the
        window, positive = it has been held that long already); gate (B,) seconds held, from note-on;
        seeds (B,) ints (unison start phases, noise); beat_phase (B, n) 0..1 position in the beat for
        the pump, or None; vel_db (B,) level against the reference velocity (brightness only)."""
        torch, dsp = self.torch, self.dsp
        sr = self.sr
        f0 = f0.to(self.dev).float()
        B = f0.shape[0]
        t = t0.to(self.dev).float().view(B, 1) + torch.arange(n, device=self.dev).view(1, n) / sr
        tp = t.clamp_min(0.0)
        gate = gate.to(self.dev).float().view(B, 1)
        pe, pms = self._t(P["pitch_env_st"]), self._t(P["pitch_env_ms"]) / 1000
        f = f0.view(B, 1) * 2 ** (pe * torch.exp(-LN100 * tp / pms) / 12)
        phase = torch.cumsum(f / sr, dim=1)
        ratio, w, pan = self.voice_layout(P, stereo)
        V = ratio.shape[0]
        g = torch.Generator(device="cpu")
        ph0 = torch.stack([torch.rand(V + 1, generator=g.manual_seed(int(s) * 7919 + 11)) for s in seeds]).to(self.dev)
        f_top = f0 * ratio.max() * 2 ** (pe.clamp_min(0.0) / 12)
        tab = self.tables(P, f_top)
        vp = phase.view(B, 1, n) * (ratio.view(1, V, 1) / osc_grid(P)) + ph0[:, :V].view(B, V, 1)
        osc = dsp.table_read(tab, vp)                                        # (B, V, n)
        sub = 10 ** (self._t(P["sub_db"]) / 20) * torch.sin(2 * math.pi * (0.5 * phase + ph0[:, V:].view(B, 1)))
        if stereo:
            sp = float(P.get("stereo_spread") or 0.0)
            ang = (pan * sp + 1) * (math.pi / 4)
            gl, gr = torch.cos(ang) * math.sqrt(2), torch.sin(ang) * math.sqrt(2)
            x = torch.stack([(osc * (w * gl).view(1, V, 1)).sum(1) + sub, (osc * (w * gr).view(1, V, 1)).sum(1) + sub], dim=1)
            x = x.reshape(B * 2, n)
            rep = lambda a: a.repeat_interleave(2, dim=0)
        else:
            x = (osc * w.view(1, V, 1)).sum(1) + sub
            rep = lambda a: a
        C = x.shape[0]
        x = self._shape(x, P, self._t(P["pre_drive_db"]), self._t(P["pre_mix"]))
        nz = torch.stack([dsp.noise((n,), int(s) * 31 + 5, "cpu") for s in seeds]).to(self.dev)
        x = x + 10 ** (self._t(P["noise_db"]) / 20) * rep(nz)
        # filter
        ref = float(P.get("ref_hz") or 261.63)
        cut, q = self._t(P["cutoff_hz"]), self._t(P["resonance"])
        eo, ems, kt = self._t(P["filter_env_oct"]), self._t(P["filter_env_ms"]) / 1000, self._t(P["keytrack"])
        vb = float(P.get("vel_bright_oct_per_db") or 0.0)
        voct = (vel_db.to(self.dev).float().view(B, 1) * vb) if (vel_db is not None and vb) else 0.0
        t0d, f0d = t0.to(self.dev).float().view(B, 1), f0.view(B, 1)

        def H(fr, ft):
            tf = (t0d + ft.view(1, -1)).clamp_min(0.0)
            fc = cut * 2 ** (eo * torch.exp(-LN100 * tf / ems) + kt * torch.log2(f0d / ref) + voct)
            fc = fc.clamp(20.0, 0.49 * sr)
            return rep(dsp.filter_response(fr.view(1, -1, 1), fc.view(B, 1, -1), q, P["filter"]))

        nf = self.filt_fft(ref)
        x = dsp.stft_filter(x, H, sr, nf, nf // 4)
        env = dsp.adsr(t, gate, self._t(P["attack_ms"]) / 1000, self._t(P["decay_ms"]) / 1000, self._t(P["sustain"]),
                       self._t(P["release_ms"]) / 1000)
        pump = P.get("pump")
        if pump and beat_phase is not None:
            curve = torch.as_tensor(pump["curve_db"], dtype=torch.float32, device=self.dev)
            nb = curve.shape[0]
            pos = beat_phase.to(self.dev).float() * nb
            i0 = pos.long() % nb
            fr = pos - torch.floor(pos)
            env = env * 10 ** ((curve[i0] * (1 - fr) + curve[(i0 + 1) % nb] * fr) / 20)
        x = x * rep(env)
        x = self._shape(x, P, self._t(P["post_drive_db"]), self._t(P["post_mix"]))
        wet = 10 ** (self._t(P["reverb_db"]) / 20)
        if float(wet.detach()) > 10 ** (-65 / 20):
            secs = min(1.2, n / sr)
            if stereo:
                irl = dsp.reverb_ir(self._t(P["reverb_s"]), sr, secs, 101, self.dev)
                irr = dsp.reverb_ir(self._t(P["reverb_s"]), sr, secs, 202, self.dev)
                xr = x.view(B, 2, n)
                x = torch.stack([xr[:, 0] + wet * dsp.convolve(xr[:, 0], irl), xr[:, 1] + wet * dsp.convolve(xr[:, 1], irr)], 1).reshape(C, n)
            else:
                x = x + wet * dsp.convolve(x, dsp.reverb_ir(self._t(P["reverb_s"]), sr, secs, 101, self.dev))
        return x.view(B, 2, n) if stereo else x


def render(params: dict, notes: list[dict], sr: int = SR_OUT, stereo: bool = True, seconds: float | None = None,
           beats: list[float] | None = None, device=None, batch_samples: int = 6_000_000) -> np.ndarray:
    """Deterministic render of a note list: float32 (n, 2) (or (n,) mono) at `sr`.
    notes: [{"t": seconds, "dur": seconds held, "hz" or "midi": pitch, "db": level against the
    patch's own level (default 0), "held": seconds the note has already sounded at t (default 0)}].
    beats: the song's beat times, needed only when the patch has a pump. Needs torch."""
    import torch
    syn = Synth(sr, device)
    dev = syn.dev
    P = dict(params)
    rel = float(P["release_ms"]) / 1000
    tail = min(3.0, rel * 1.2 + (float(P["reverb_s"]) if float(P["reverb_db"]) > -65 else 0.0) + 0.02)
    end = max([n["t"] + n["dur"] for n in notes] + [0.0]) + tail
    total = int((seconds if seconds is not None else end) * sr)
    out = torch.zeros((2 if stereo else 1, total + 8), device=dev)
    level = 10 ** (float(P.get("level_db") or 0.0) / 20)
    bt = np.asarray(beats, dtype=np.float64) if beats is not None and len(beats) > 1 else None
    nf = syn.filt_fft(float(P.get("ref_hz") or 261.63))
    pre = nf / sr                                    # lead-in so the STFT filter has settled at the note start
    order = sorted(range(len(notes)), key=lambda i: notes[i]["dur"])
    i = 0
    with torch.no_grad():
        while i < len(order):
            n_len = int((pre + notes[order[i]]["dur"] + tail) * sr)
            n_len = int(math.ceil(n_len / nf) * nf)
            j = i
            grp = []
            while j < len(order) and len(grp) < max(1, batch_samples // (n_len * max(1, int(P["voices"])))) \
                    and int((pre + notes[order[j]]["dur"] + tail) * sr) <= n_len * 1.5 + nf:
                grp.append(order[j])
                j += 1
            n_len = int(math.ceil(int((pre + notes[grp[-1]]["dur"] + tail) * sr) / nf) * nf)
            f0 = torch.tensor([float(notes[k].get("hz") or midi_to_hz(notes[k]["midi"])) for k in grp])
            held = torch.tensor([float(notes[k].get("held", 0.0)) for k in grp])
            gate = torch.tensor([float(notes[k]["dur"]) for k in grp]) + held
            db = torch.tensor([float(notes[k].get("db", 0.0)) for k in grp])
            bp = None
            if P.get("pump") and bt is not None:
                tt = np.stack([notes[k]["t"] - pre + np.arange(n_len) / sr for k in grp])
                bp = torch.from_numpy(beat_phase(tt, bt).astype(np.float32))
            y = syn.notes(P, f0, held - pre, gate, n_len, [k + 1 for k in grp], bp, db, stereo)
            y = y * (level * 10 ** (db / 20)).to(dev).view(-1, *([1] * (y.dim() - 1)))
            if not stereo:
                y = y.unsqueeze(1)
            for b, k in enumerate(grp):
                a = int(round((notes[k]["t"] - pre) * sr))
                s0 = max(0, -a)
                e = min(n_len, total - a)
                if e > s0:
                    out[:, a + s0:a + e] += y[b, :, s0:e]
            i = j
    o = out[:, :total].T.contiguous().cpu().numpy().astype(np.float32)
    return o if stereo else o[:, 0]


def beat_phase(t: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """Position inside the beat (0..1) at times t, from the song's beat times (extended both ways)."""
    per = float(np.median(np.diff(beats)))
    idx = np.interp(t, beats, np.arange(len(beats)), left=np.nan, right=np.nan)
    lo = (t - beats[0]) / per
    hi = len(beats) - 1 + (t - beats[-1]) / per
    idx = np.where(t < beats[0], lo, np.where(t > beats[-1], hi, idx))
    return idx - np.floor(idx)


# ------------------------------------------------------------------------------------------ preparation

def _read_audio(path, sr: int, torch):
    import soundfile as sf
    y, sr0 = sf.read(str(path), dtype="float32", always_2d=True)
    x = torch.from_numpy(y.T.copy())
    return _dsp().resample(x, sr0, sr)                # (C, N)


def refine_pitch(seg, sr: int, lo_hz: float, hi_hz: float, torch, n_fft: int = 1 << 16):
    """Harmonic-comb pitch of each segment (B, n): the frequency in [lo, hi] whose first harmonics
    hold the most (compressed) spectrum. Returns (f0 (B,), harmonic share (B,) of the energy above
    0.45 f0 that lies within 3% of a harmonic)."""
    B, n = seg.shape
    win = torch.hann_window(n, device=seg.device)
    S = torch.fft.rfft(seg * win, n_fft).abs()
    fbin = sr / n_fft
    cand = lo_hz * 2 ** (torch.arange(0, math.log2(hi_hz / lo_hz) * 12 / 0.05 + 1, device=seg.device) * 0.05 / 12)
    k = torch.arange(1, 13, device=seg.device, dtype=torch.float32)
    hz = cand.view(-1, 1) * k.view(1, -1)                                   # (C, 12)
    idx = (hz / fbin).round().long().clamp(0, S.shape[1] - 1)
    ok = (hz < 0.45 * sr).float() / torch.sqrt(k).view(1, -1)
    Sc = torch.sqrt(S)
    # a 3-bin max so a harmonic between two bins is not missed
    Sm = torch.maximum(Sc, torch.maximum(torch.roll(Sc, 1, 1), torch.roll(Sc, -1, 1)))
    sal = (Sm[:, idx] * ok.unsqueeze(0)).sum(-1)                              # (B, C)
    best = sal.argmax(dim=1)
    f0 = cand[best]
    # fine: parabolic on the strongest of the first 4 harmonics
    out_f, share = [], []
    f = torch.arange(S.shape[1], device=seg.device) * fbin
    for b in range(B):
        fb = float(f0[b])
        est, wts = [], []
        for h in range(1, 5):
            c = int(round(h * fb / fbin))
            r = max(2, int(0.03 * h * fb / fbin))
            a, e = max(1, c - r), min(S.shape[1] - 2, c + r)
            if e <= a:
                continue
            j = a + int(S[b, a:e + 1].argmax())
            y0, y1, y2 = [float(torch.log(S[b, q] + 1e-12)) for q in (j - 1, j, j + 1)]
            d = y0 - 2 * y1 + y2
            pk = (j + (max(-1.0, min(1.0, 0.5 * (y0 - y2) / d)) if d else 0.0)) * fbin
            est.append(pk / h)
            wts.append(float(S[b, j]))
        fb = float(np.average(est, weights=wts)) if est and sum(wts) > 0 else fb
        if not (math.isfinite(fb) and fb > 1.0):
            fb = float(f0[b])
        out_f.append(fb)
        P = S[b] ** 2
        band = f >= 0.45 * fb
        ratio = f / fb
        near = (ratio - ratio.round()).abs() * fb <= torch.clamp(0.03 * f, min=2 * fbin)
        near = near & (ratio.round() >= 1)
        share.append(float((P * band * near).sum() / (P * band).sum().clamp_min(1e-20)))
    return torch.tensor(out_f), torch.tensor(share)


def measure_pump(mono: np.ndarray, sr: int, beats: np.ndarray, spans: list, bins: int = PUMP_BINS) -> dict | None:
    """Level over one beat (dB, 0 = the loudest point), the median over every beat inside `spans`."""
    hop = int(0.004 * sr)
    n = len(mono) // hop
    p = np.mean(np.asarray(mono[: n * hop], dtype=np.float64).reshape(n, hop) ** 2, axis=1)
    p = np.convolve(p, np.ones(7) / 7, mode="same")     # 28 ms: longer than a cycle of the lowest bass note
    e = 10 * np.log10(p + 1e-10)
    et = (np.arange(n) + 0.5) * hop / sr
    rows = []
    for a, b in zip(beats[:-1], beats[1:]):
        if not any(s0 - 0.05 <= a and b <= s1 + 0.05 for s0, s1 in spans):
            continue
        x = a + (np.arange(bins) + 0.5) / bins * (b - a)
        rows.append(np.interp(x, et, e))
    if len(rows) < 8:
        return None
    R = np.array(rows)
    R = R[R.max(axis=1) > np.median(R.max(axis=1)) - 12]            # beats where the part is actually playing
    c = np.median(R, axis=0)
    c = c - c.max()
    return {"bins": bins, "curve_db": [round(float(v), 2) for v in c], "depth_db": round(float(-c.min()), 1),
            "dip_at": round(float((np.argmin(c) + 0.5) / bins), 3), "peak_at": round(float((np.argmax(c) + 0.5) / bins), 3),
            "beats_measured": int(len(R)), "measured": "median level over each beat of the stem where this part plays"}


def prepare(job: dict, torch, dev) -> dict:
    """Cut the note instances out of the stem and measure what is measured rather than fitted."""
    dsp = _dsp()
    cfg = job["cfg"]
    sr = int(cfg["fit_sr"])
    st = _read_audio(job["stem"], sr, torch)
    clean = job.get("clean_stem")
    if clean and Path(clean).exists():
        st = _read_audio(clean, sr, torch)
    mono = st.mean(dim=0)
    side = (st[0] - st[1]) / 2 if st.shape[0] > 1 else torch.zeros_like(mono)
    # the cleanest target there is: the MASTER where this part plays alone (no separator touched it)
    solo = job.get("solo") or {}
    spans = [(float(a), float(b)) for a, b in (solo.get("spans") or [])]
    smono = sside = None
    if spans and solo.get("audio") and Path(solo["audio"]).exists():
        ms = _read_audio(solo["audio"], sr, torch)
        smono = ms.mean(dim=0)
        sside = (ms[0] - ms[1]) / 2 if ms.shape[0] > 1 else torch.zeros_like(smono)
    hits = [h for h in job["hits"] if h["end"] - h["t"] >= 0.03]
    for h in hits:
        h["solo"] = smono is not None and any(a <= h["t"] - 0.005 and min(h["end"], h["t"] + 0.4) <= b for a, b in spans)
    others = np.array(sorted(job.get("stem_onsets") or [h["t"] for h in hits]))
    beats = np.asarray(job.get("beats") or [], dtype=np.float64)
    inst_hz = float(job.get("pitch_hz") or 0) or float(np.median([h["f0"] for h in hits if h.get("f0")]))
    pump = None
    legato = False
    if job.get("pump_hint") and len(beats) > 8:
        pump = measure_pump(mono.numpy(), sr, beats, job.get("spans") or [[hits[0]["t"], hits[-1]["end"]]])
        if pump and pump["depth_db"] >= 6.0:
            legato = True
        else:
            pump = None
    # pitch of every hit
    f_hits = np.array([h["f0"] if h.get("f0") else inst_hz for h in hits])
    plaus = f_hits[(f_hits > inst_hz / 3.2) & (f_hits < inst_hz * 3.2)]
    lo = min(inst_hz, np.percentile(plaus, 5) if len(plaus) else inst_hz) * 2 ** (-7 / 12)
    hi = max(inst_hz, np.percentile(plaus, 95) if len(plaus) else inst_hz) * 2 ** (7 / 12)
    lo = max(lo, 22.0)
    seg_n = int(cfg.get("pitch_win", 0.12) * sr)
    if inst_hz < 120:
        seg_n = int(0.2 * sr)
    segs, keep = [], []
    for i, h in enumerate(hits):
        dur = h["end"] - h["t"]
        a = int((h["t"] + min(0.3 * dur, 0.05)) * sr)
        e = min(a + seg_n, int((h["end"] + 0.01) * sr))
        if e - a < int(0.035 * sr) or e > len(mono):
            continue
        s = torch.zeros(seg_n)
        src = smono if h.get("solo") else mono
        s[: e - a] = src[a:e] * torch.hann_window(e - a)
        segs.append(s)
        keep.append(i)
    if not segs:
        raise RuntimeError("no usable hits")
    f0s, shares = [], []
    for c in range(0, len(segs), 256):
        f, s = refine_pitch(torch.stack(segs[c:c + 256]).to(dev), sr, lo, hi, torch)
        f0s.append(f)
        shares.append(s)
    f0 = torch.cat(f0s).numpy()
    share = torch.cat(shares).numpy()
    # the lab's own per-hit pitch (a longer look at the stem) is the prior wherever it is plausible: a comb
    # over several octaves on one short window jumps to sub-harmonics and to the bleed's pitch (a 90 ms
    # sub-bass hit holds under five cycles). Where the two disagree the comb only refines the lab's (+-1.5 st)
    short: dict = {}
    lab_ok = set()
    for j, i in enumerate(keep):
        h = hits[i]
        lab = h.get("f0") or 0.0
        if lab and inst_hz / 3.2 < lab < inst_hz * 3.2:
            lab_ok.add(i)
            if min(h["end"] - h["t"], seg_n / sr) * lab < 10.0:
                f0[j] = lab                # under ten cycles (a swept sub hit): no comb can improve on the lab's note
            elif abs(12 * math.log2(max(float(f0[j]), 1.0) / lab)) > 1.5:
                short.setdefault(int(round(hz_to_midi(lab))), []).append(j)
    for m, js in short.items():
        c = midi_to_hz(m)
        f, sh_ = refine_pitch(torch.stack([segs[j] for j in js]).to(dev), sr, c * 2 ** (-1.5 / 12), c * 2 ** (1.5 / 12), torch)
        for j, fv, sv in zip(js, f.numpy(), sh_.numpy()):
            f0[j], share[j] = fv, sv
    hits = [dict(hits[i], f0r=float(f0[j]), share=float(share[j]), lab_ok=(i in lab_ok)) for j, i in enumerate(keep)]
    # a hit whose pitch cannot be trusted (little of it is harmonic) takes the pitch of the nearest hit that can
    thr = min(0.35, float(np.median([h["share"] for h in hits])) * 0.6)
    good = [h for h in hits if h["share"] >= thr]
    if good:
        gt = np.array([h["t"] for h in good])
        for h in hits:
            if h["share"] < thr and not h["lab_ok"]:
                j = int(np.searchsorted(gt, h["t"])) - 1
                j = j if j >= 0 and (j + 1 >= len(good) or h["t"] - gt[j] <= gt[min(j + 1, len(good) - 1)] - h["t"] + 0.5) else min(j + 1, len(good) - 1)
                h["f0r"], h["pitch_from"] = good[j]["f0r"], "the nearest clear hit"
    # ... and so does one more than 14 semitones from the part's own middle (a sub-harmonic or a bleed's pitch)
    if good:
        mid = float(np.median([hz_to_midi(h["f0r"]) for h in good]))
        last = None
        for h in hits:
            if abs(hz_to_midi(h["f0r"]) - mid) > 14.0 and not h["lab_ok"]:
                nb = last if last is not None else next((g_["f0r"] for g_ in good if abs(hz_to_midi(g_["f0r"]) - mid) <= 14.0), h["f0r"])
                h["f0r"], h["pitch_from"], h["share"] = nb, "the hit before it (its own reading was octaves off)", min(h["share"], thr * 0.99)
            else:
                last = h["f0r"]
    # octave-stacked parts (a lead doubled an octave down): the lab's per-hit pitch names either layer, so
    # one static wave fitted to all of them is pulled two ways. Every note is named by its LOUDEST layer
    # (one octave move at most, only where the other layer is 3 dB louder); the layer an octave under it
    # is then measured, and when it is there on most notes the wavetable's wave repeats every two periods
    # (grid 2) so that layer is part of the patch instead of being called bleed.
    layers = None
    share_thr = thr
    if cfg.get("octave_layers", job.get("role") not in BASS_ROLES):
        layers = octave_layers(hits, segs, sr, torch, dev, thr, lo, hi, str(cfg.get("octave_name", "none")))
    grid = 2 if (layers and layers.get("grid") == 2) else 1
    # merged (held) notes: for a pumping part the per-beat hits are one long note under a moving level
    for h in hits:
        h["note_t"], h["note_end"] = h["t"], h["end"]
    if legato:
        run = [hits[0]]
        runs = []
        for h in hits[1:]:
            if h["t"] - run[-1]["end"] < 0.06 and abs(12 * math.log2(h["f0r"] / run[-1]["f0r"])) < 0.6:
                run.append(h)
            else:
                runs.append(run)
                run = [h]
        runs.append(run)
        for run in runs:
            f = float(np.median([h["f0r"] for h in run]))
            for h in run:
                h["note_t"], h["note_end"], h["f0r"] = run[0]["t"], run[-1]["end"], f
    # choose the instances: clean (harmonic share), long enough, loud enough, spread over the pitches
    med_db = float(np.median([h.get("db", 0.0) for h in hits]))
    durs = np.array([h["end"] - h["t"] for h in hits])
    pre = float(cfg.get("pre", 0.03))
    win_s = pre + float(min(cfg.get("max_win", 0.6), max(0.16, np.percentile(durs, 80) + 0.10)))
    hop = 256
    n = int(math.ceil(win_s * sr / hop) * hop)
    cand = [h for h in hits if h.get("db", 0.0) > med_db - 15 and h["end"] - h["t"] >= min(0.06, float(np.median(durs)))]
    cand.sort(key=lambda h: (0 if h.get("solo") else 1, -(h["share"] * min(1.0, (h["end"] - h["t"]) / 0.12))))
    N = int(cfg.get("instances", 48))
    per_pitch: dict = {}
    cap = max(4, N // 3)
    chosen = []
    for h in cand:
        k = int(round(hz_to_midi(h["f0r"])))
        if per_pitch.get(k, 0) >= cap:
            continue
        a = int((h["t"] - pre) * sr)
        if a < 0 or a + n > len(mono):
            continue
        per_pitch[k] = per_pitch.get(k, 0) + 1
        chosen.append(h)
        if len(chosen) >= N:
            break
    if len(chosen) < 4:
        raise RuntimeError(f"only {len(chosen)} clean note instances")
    # onset alignment: the band's level first reaches 10% of its peak at `pre` (not for held notes)
    tgt, t0, gate, tmask_end, sides = [], [], [], [], []
    mono_np = mono.numpy()
    k4 = max(1, int(0.004 * sr))
    harm_on = {} if legato else harmonic_onsets(mono, sr, hits, torch, dev)
    for i_h, h in enumerate(hits):
        t_on = h["t"]
        if i_h in harm_on:
            t_on = harm_on[i_h]
        elif not legato:
            a = max(0, int((t_on - 0.04) * sr))
            seg = mono_np[a: a + int(0.12 * sr)]
            if len(seg) > 4 * k4:
                e = np.sqrt(np.convolve(seg ** 2, np.ones(k4) / k4, mode="same"))
                thr = 0.1 * e.max()
                first = int(np.argmax(e > thr))
                # only trust it when the window starts quiet (else a previous note is still sounding)
                if e[: max(1, int(0.01 * sr))].max() < thr:
                    t_on = a / sr + first / sr
        h["t_fit"] = t_on
    for h in chosen:
        t_on = h["t_fit"]
        a = int(round((t_on - pre) * sr))
        a = max(0, min(a, len(mono) - n))
        if h.get("solo"):
            tgt.append(smono[a:a + n])
            sides.append(sside[a:a + n])
            h["src"] = "solo"
        else:
            tgt.append(mono[a:a + n])
            sides.append(side[a:a + n])
            h["src"] = "stem"
        held = h["t"] - h["note_t"] if legato else 0.0
        t0.append(held - pre)
        gate.append((h["note_end"] - h["note_t"]) if legato else (h["end"] - h["t"]))
        nxt = others[others > h["t"] + 0.03]
        nxt = float(nxt[0]) if len(nxt) else 1e9
        if legato:
            tmask_end.append(win_s)
        else:
            tmask_end.append(min(pre + (nxt - t_on) - 0.012, pre + (h["end"] - t_on) + 0.25))
    # the note before each instance (same part, still sounding when this one starts): rendered with it, so
    # its tail under the new note's start is explained by the same patch instead of bending the attack
    prev = None
    if not legato:
        by_t = {id(h): i for i, h in enumerate(hits)}
        pf0, pt0, pgate, prel = [], [], [], []
        for h in chosen:
            i = by_t[id(h)]
            q = hits[i - 1] if i > 0 else None
            if q is not None and q["end"] >= h["t"] - 0.03 and h["t_fit"] - q["t_fit"] < 4.0:
                pf0.append(q["f0r"])
                pt0.append((h["t_fit"] - pre) - q["t_fit"])
                pgate.append(max(0.02, min(q["end"], h["t_fit"]) - q["t_fit"]))
                prel.append(float(np.clip(q.get("db", 0.0) - h.get("db", 0.0), -12.0, 12.0)))
            else:
                pf0.append(h["f0r"])
                pt0.append(0.0)
                pgate.append(0.05)
                prel.append(-200.0)
        if any(v > -100 for v in prel):
            prev = {"f0": torch.tensor(pf0), "t0": torch.tensor(pt0), "gate": torch.tensor(pgate),
                    "gain": 10 ** (torch.tensor(prel) / 20), "n": int(sum(v > -100 for v in prel))}
    # the stacked per-pitch targets (many hits of one pitch aligned and averaged: what they share is the
    # instrument, the bleed averages out): instances too, mono, no previous note
    stacks = [] if legato else stacked_targets(job.get("stacks") or [], sr, n, pre, torch, dev, bool(layers) and layers.get("mode") not in (None, "none"),
                                                  share_thr, str((layers or {}).get("mode") or "none"))
    for s_ in stacks:
        tgt.append(s_["audio"])
        sides.append(torch.zeros(n))
        t0.append(-pre)
        gate.append(s_["gate"])
        tmask_end.append(s_["tmask_end"])
        chosen.append(s_["h"])
        if prev is not None:
            prev["f0"] = torch.cat([prev["f0"], torch.tensor([s_["h"]["f0r"]])])
            prev["t0"] = torch.cat([prev["t0"], torch.zeros(1)])
            prev["gate"] = torch.cat([prev["gate"], torch.tensor([0.05])])
            prev["gain"] = torch.cat([prev["gain"], torch.zeros(1)])
    tgt = torch.stack(tgt)
    f0c = torch.tensor([h["f0r"] for h in chosen])
    tier = torch.tensor([{"solo": 0, "stack": 1}.get(h.get("src"), 2) for h in chosen])
    bp = None
    if legato:
        tt = np.stack([h["t_fit"] - pre + np.arange(n) / sr for h in chosen])
        bp = torch.from_numpy(beat_phase(tt, beats).astype(np.float32))
    # measured: harmonic levels (wavetable start; on the octave grid), stereo side level (from the solo
    # hits when there are enough: the master's own width)
    clean = tier <= 1
    use = clean if int(clean.sum()) >= 6 else torch.ones_like(clean)
    harm = measure_harmonics(tgt[use], f0c[use] / grid, sr, pre, torch, WT_K * grid)
    sd = torch.stack(sides)
    wide = (tier == 0) if int((tier == 0).sum()) >= 6 else (tier != 1)
    if not bool(wide.any()):
        wide = torch.ones_like(clean)
    e_mid = float((tgt[wide] ** 2).mean())
    e_side = float((sd[wide] ** 2).mean())
    return {"sr": sr, "n": n, "pre": pre, "target": tgt, "f0": f0c, "t0": torch.tensor(t0), "gate": torch.tensor(gate),
            "tmask_end": torch.tensor(tmask_end), "beat_phase": bp, "prev": prev, "pump": pump, "legato": legato, "hits": hits,
            "chosen": chosen, "harmonics_db": harm, "side_db": 10 * math.log10((e_side + 1e-12) / (e_mid + 1e-12)),
            "ref_hz": float(np.median(f0c.numpy())), "mono": mono, "beats": beats, "win_s": win_s, "tier": tier, "grid": grid,
            "layers": layers, "solo_spans": spans}


def harmonic_onsets(mono, sr: int, hits: list[dict], torch, dev) -> dict:
    """{hit index: onset time} for notes at 150 Hz and up: the moment the level at the note's OWN
    harmonics (first eight) rises 30% of the way from its low point to its peak, looked for 45 ms
    either side of the lab's hit time. A melody played legato has no gap in its level, but each new
    note's harmonics do start. Hits whose harmonics do not rise (the same note held) are left out."""
    n_fft, hop = (512, 48) if sr >= 40000 else (512, 24)
    before, after = 0.045, 0.11
    L = int((before + after) * sr)
    idx = [i for i, h in enumerate(hits) if h["f0r"] >= 150.0 and int((h["t"] - before) * sr) >= 0 and int((h["t"] - before) * sr) + L <= len(mono)]
    out: dict = {}
    for c in range(0, len(idx), 256):
        part = idx[c:c + 256]
        seg = torch.stack([mono[int((hits[i]["t"] - before) * sr): int((hits[i]["t"] - before) * sr) + L] for i in part]).to(dev)
        X = torch.stft(seg, n_fft, hop, window=torch.hann_window(n_fft, device=dev), center=True, pad_mode="constant", return_complex=True).abs()
        f0 = torch.tensor([hits[i]["f0r"] for i in part], device=dev)
        k = torch.arange(1, 9, device=dev).view(1, -1)
        b = (f0.view(-1, 1) * k * n_fft / sr).round().long().clamp(1, X.shape[1] - 2)
        ok = (f0.view(-1, 1) * k < 0.45 * sr).float()
        e = torch.zeros(X.shape[0], X.shape[2], device=dev)
        for d in (-1, 0, 1):
            e = e + (torch.gather(X, 1, (b + d).unsqueeze(2).expand(-1, -1, X.shape[2])) * ok.unsqueeze(2)).sum(1)
        e = e.cpu().numpy()
        ft = np.arange(e.shape[1]) * hop / sr
        for row, i in zip(e, part):
            w = np.convolve(row, np.ones(3) / 3, mode="same")
            a = int(np.searchsorted(ft, 0.005))
            m_end = int(np.searchsorted(ft, before + 0.03))
            j_min = a + int(np.argmin(w[a:m_end]))
            hi = w[j_min: int(np.searchsorted(ft, before + 0.09))]
            if not len(hi) or hi.max() < 2.0 * max(w[j_min], 1e-9):
                continue
            thr = w[j_min] + 0.3 * (hi.max() - w[j_min])
            j = j_min + int(np.argmax(w[j_min:] >= thr))
            out[i] = float(hits[i]["t"] - before + ft[j] - 0.004)      # the 30% point of a 10 ms analysis window sits ~4 ms after the start
    return out


OCTAVE_MOVE_DB = 3.0      # "loudest": a note is renamed to the layer an octave away only when that layer is this much louder
LAYER_GRID_DB = -24.0     # "loudest": the layer an octave under the note, median over the notes: at or above this, it is part of the wave
PERIOD_LAYER_DB = -15.0   # "period": a layer an octave under the named note, at least this loud against it, names the note
AUTO_SPLIT = 0.3          # "auto": "loudest" when at least this share of the notes would move, else the lab's names stay


def _levels_at(seg, f: np.ndarray, sr: int, torch, nfft: int = 1 << 15) -> np.ndarray:
    """Level (dB) of the strongest bin within 3% of each frequency f (B, M) in each segment seg (B, n)."""
    S = torch.fft.rfft(seg, nfft).abs().cpu().numpy()
    fbin = sr / nfft
    out = np.full(f.shape, -200.0)
    for b in range(f.shape[0]):
        for m in range(f.shape[1]):
            fr = float(f[b, m])
            if not (20.0 < fr < 0.48 * sr):
                continue
            a, e = int(fr * 0.97 / fbin), int(fr * 1.03 / fbin) + 1
            out[b, m] = 20 * math.log10(float(S[b, a:e + 1].max()) + 1e-12)
    return out


def octave_layers(hits: list[dict], segs: list, sr: int, torch, dev, share_thr: float, lo: float, hi: float,
                  mode: str = "auto") -> dict:
    """Name every clear note (harmonic share >= share_thr) by ONE octave convention, IN PLACE on
    hits[j]["f0r"] (segs[j] is hit j's windowed pitch segment), and measure the layer an octave under the
    named note. mode "period": by its lowest layer (the waveform's period, what an
    autocorrelation pitch reads): moved down an octave when a layer there is within PERIOD_LAYER_DB of
    the note; the wave's own first harmonic then carries that layer (grid 1). mode "loudest": by its
    loudest layer (moved where the other is OCTAVE_MOVE_DB louder), "grid": 2 when the layer under it is
    on most notes (median >= LAYER_GRID_DB): a wave that repeats every two periods carries it. mode
    "auto": "loudest" when at least AUTO_SPLIT of the notes would move and the layer under the loudest
    is that loud, else "none" (the lab's names stay; only the layers are measured)."""
    idx = [j for j, h in enumerate(hits) if h.get("share", 0.0) >= share_thr and j < len(segs)]
    if len(idx) < 4:
        return {"notes": len(idx), "grid": 1, "why": "too few clear notes"}
    mult = np.array([0.5, 1.0, 2.0])
    up = down = 0
    rows = []
    for c in range(0, len(idx), 256):
        part = idx[c:c + 256]
        seg = torch.stack([segs[j] for j in part]).to(dev)
        f = np.array([hits[j]["f0r"] for j in part])
        rows += list(zip(_levels_at(seg, f[:, None] * mult[None, :], sr, torch), part, f))
    would = sum(1 for row, _, _ in rows if row[2] - row[1] >= OCTAVE_MOVE_DB or row[0] - row[1] >= OCTAVE_MOVE_DB)
    asked = mode
    if mode == "auto":
        # the lab named the notes by both layers (a third or more would move) and the layer below is a real part
        # of the sound: one convention by the loudest layer, the lower layer in the wave (grid 2). Else the lab's names stay.
        below = [row[0] - row[1] if not (row[2] - row[1] >= OCTAVE_MOVE_DB) else row[1] - row[2] for row, _, _ in rows]
        mode = "loudest" if (would / len(rows) >= AUTO_SPLIT and float(np.median(below)) >= LAYER_GRID_DB) else "none"
    for row, j, fj in rows:
        if True:
            h = hits[j]
            h["f0_before_octave"] = float(fj)
            if mode == "none":
                continue
            if mode == "period":
                if row[0] - row[1] >= PERIOD_LAYER_DB and fj / 2 >= max(30.0, lo / 2.5):
                    h["f0r"], h["octave_move"] = fj / 2, -1
                    down += 1
            elif row[2] - row[1] >= OCTAVE_MOVE_DB and 2 * fj < 0.2 * sr:
                h["f0r"], h["octave_move"] = 2 * fj, 1
                up += 1
            elif row[0] - row[1] >= OCTAVE_MOVE_DB and fj / 2 >= 30.0:
                h["f0r"], h["octave_move"] = fj / 2, -1
                down += 1
    # the layer under each (renamed) note, and its odd partials (1.5 x): a full wave or a sine?
    sub, odd = [], []
    for c in range(0, len(idx), 256):
        part = idx[c:c + 256]
        seg = torch.stack([segs[j] for j in part]).to(dev)
        f = np.array([hits[j]["f0r"] for j in part])
        L = _levels_at(seg, f[:, None] * np.array([0.5, 1.0, 1.5])[None, :], sr, torch)
        sub += list(L[:, 0] - L[:, 1])
        odd += list(L[:, 2] - L[:, 1])
    sub, odd = np.array(sub), np.array(odd)
    med = float(np.median(sub))
    grid = 2 if (mode == "loudest" and med >= LAYER_GRID_DB and float(np.mean(sub >= LAYER_GRID_DB - 6)) >= 0.6) else 1
    return {"notes": len(idx), "mode": mode, "asked": asked, "would_move_by_loudest": round(would / len(rows), 2), "moved_up": up, "moved_down": down, "layer_below_db_median": round(med, 1),
            "layer_below_db_iqr": [round(float(np.percentile(sub, 25)), 1), round(float(np.percentile(sub, 75)), 1)],
            "odd_partials_of_it_db_median": round(float(np.median(odd)), 1), "grid": grid,
            "rule": (f"a note is named by its lowest layer (moved down an octave where a layer there is within {-PERIOD_LAYER_DB:.0f} dB of it)"
                     if mode == "period" else
                     f"a note is named by its loudest octave layer (moved when the other layer is {OCTAVE_MOVE_DB:.0f} dB louder); "
                     f"the layer an octave under it joins the wave when its median is at or above {LAYER_GRID_DB:.0f} dB")}


def stacked_targets(stacks: list[dict], sr: int, n: int, pre: float, torch, dev, octave: bool, share_thr: float,
                    mode: str = "period") -> list[dict]:
    """The cleaning step's stacked per-pitch targets ([{"path", "midi"}]: many hits of one pitch,
    aligned on the attack and averaged) as fit instances: each placed with its attack at `pre` in a
    window of n samples, its pitch read by the comb near its midi (and named by its loudest layer when
    `octave`). Stacks whose sound is not clearly harmonic are left out."""
    out = []
    for s in stacks:
        p = Path(s.get("path") or "")
        if not p.is_file():
            continue
        x = _read_audio(p, sr, torch).mean(dim=0)
        if len(x) < int(0.08 * sr):
            continue
        k = max(1, int(0.004 * sr))
        xn = x.numpy()
        env = np.sqrt(np.convolve(xn.astype(np.float64) ** 2, np.ones(k) / k, mode="same"))
        on = int(np.argmax(env > 0.1 * env.max()))
        m = float(s["midi"])
        c = midi_to_hz(m)
        seg_n = int(0.12 * sr)
        a = on + int(0.03 * sr)
        e = min(len(x), a + seg_n)
        if e - a < int(0.05 * sr):
            continue
        seg = torch.zeros(seg_n)
        seg[: e - a] = x[a:e] * torch.hann_window(e - a)
        f, sh = refine_pitch(seg.view(1, -1).to(dev), sr, c * 2 ** (-1.5 / 12), c * 2 ** (1.5 / 12), torch)
        f, sh = float(f[0]), float(sh[0])
        if sh < share_thr:
            continue
        f_lab = f
        if octave:
            L = _levels_at(seg.view(1, -1).to(dev), np.array([[f / 2, f, 2 * f]]), sr, torch)[0]
            if mode == "period":
                if L[0] - L[1] >= PERIOD_LAYER_DB and f / 2 >= 30.0:
                    f = f / 2
            elif L[2] - L[1] >= OCTAVE_MOVE_DB:
                f = 2 * f
            elif L[0] - L[1] >= OCTAVE_MOVE_DB:
                f = f / 2
        y = torch.zeros(n)
        a0 = on - int(round(pre * sr))
        src0, dst0 = max(0, a0), max(0, -a0)
        ln = min(len(x) - src0, n - dst0)
        y[dst0:dst0 + ln] = x[src0:src0 + ln]
        sound = (len(x) - on) / sr
        out.append({"audio": y, "gate": max(0.05, sound - 0.02), "tmask_end": pre + min(sound, n / sr - pre) - 0.005,
                    "h": {"src": "stack", "stack": p.name, "f0r": f, "f0_before_octave": f_lab, "share": sh, "t": -1.0, "end": -1.0,
                          "t_fit": -1.0, "note_t": -1.0, "note_end": -1.0, "db": 0.0}})
    return out


def measure_harmonics(tgt, f0, sr: int, pre: float, torch, count: int = WT_K) -> list[float]:
    """Median level (dB under the strongest) of harmonics 1..count of f0 over the instances' sustains
    (f0 = half the note's pitch for a wave that repeats every two periods)."""
    B, n = tgt.shape
    a = int((pre + 0.03) * sr)
    seg = tgt[:, a: a + int(0.15 * sr)]
    nfft = 1 << 16
    S = torch.fft.rfft(seg * torch.hann_window(seg.shape[1]), nfft).abs()
    fbin = sr / nfft
    rows = []
    for b in range(B):
        hz = float(f0[b]) * np.arange(1, count + 1)
        lv = []
        for h in hz:
            if h > 0.45 * sr:
                lv.append(np.nan)
                continue
            c = int(round(h / fbin))
            r = max(2, int(0.02 * h / fbin))
            lv.append(float(S[b, max(0, c - r): c + r + 1].max()))
        lv = np.array(lv)
        rows.append(20 * np.log10(lv / np.nanmax(lv) + 1e-9))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(np.array(rows), axis=0)
    med = np.where(np.isfinite(med), med, -70.0)
    med = np.clip(med - med.max(), -70.0, 0.0)
    return [round(float(v), 1) for v in med]


def measure_vel_brightness(tgt, gains_db: np.ndarray, sr: int, pre: float, torch) -> float:
    """Octaves of spectral centroid per dB of note level across the instances (louder notes brighter?).
    0 unless the relation is clear (|r| >= 0.35); kept within 0..0.08."""
    a = int((pre + 0.02) * sr)
    S = torch.fft.rfft(tgt[:, a: a + int(0.12 * sr)] * torch.hann_window(min(int(0.12 * sr), tgt.shape[1] - a), device=tgt.device), 8192).abs() ** 2
    f = torch.fft.rfftfreq(8192, 1 / sr).to(tgt.device)
    cen = torch.log2(((S * f).sum(1) / S.sum(1).clamp_min(1e-20)).clamp_min(1.0)).cpu().numpy()
    g = np.asarray(gains_db, dtype=np.float64)
    if len(g) < 8 or g.std() < 1.0 or cen.std() < 1e-6:
        return 0.0
    r = float(np.corrcoef(g, cen)[0, 1])
    slope = float(np.polyfit(g, cen, 1)[0])
    return round(min(0.08, max(0.0, slope)), 4) if abs(r) >= 0.35 else 0.0


# ------------------------------------------------------------------------------------------ fitting

def _weights_fn(data: dict, dev, torch):
    f0 = data["f0"].to(dev) / float(data.get("grid") or 1)          # the harmonic grid: half the note for a two-period wave
    tend = data["tmask_end"].to(dev)
    pre = data["pre"]
    lead_in = 0.02 if (data["legato"] or data.get("prev") is not None) else 0.0   # else: the frames before the onset hold an unmodelled tail
    between = float(data.get("between", 0.4))        # what a cell BETWEEN the harmonics counts (detune, reverb, noise live there; so does bleed)

    def fn(n_fft, f, ft):
        B = f0.shape[0]
        ratio = f.view(1, -1) / f0.view(B, 1)
        k = ratio.round().clamp_min(1.0)
        tol = torch.clamp(0.03 * f.view(1, -1), min=1.5 * float(f[1]))
        near = ((ratio - k).abs() * f0.view(B, 1) <= tol).float()
        Wf = (between + (1 - between) * near) * (ratio >= 0.45)
        Wt = ((ft.view(1, -1) >= pre - lead_in) & (ft.view(1, -1) <= tend.view(B, 1))).float()
        return Wf.unsqueeze(2) * Wt.unsqueeze(1)
    return fn


START_EDGE = 0.02       # how close to a knob's end a start point may sit (sigmoid slope there: 2% of its best)


class Space:
    """Real-unit values <-> unconstrained tensors (a sigmoid over each knob's range)."""

    def __init__(self, torch, dev):
        self.torch, self.dev = torch, dev
        self.names = list(SPACE)

    def decode(self, raw: dict, disc: dict, fixed: dict) -> dict:
        torch = self.torch
        P = dict(fixed)
        P.update(disc)
        for k in self.names:
            lo, hi, log = SPACE[k][:3]
            s = torch.sigmoid(raw[k])
            P[k] = torch.exp(math.log(lo) + s * (math.log(hi) - math.log(lo))) if log else lo + s * (hi - lo)
        P["osc_mix"] = torch.softmax(raw["osc_mix"], dim=0)
        if disc["osc"] == "wavetable":
            P["harmonics_db"] = -70.0 * torch.sigmoid(raw["harmonics"])
        return P

    def encode_value(self, k: str, v: float):
        lo, hi, log = SPACE[k][:3]
        v = min(max(v, lo), hi)
        s = (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) if log else (v - lo) / (hi - lo)
        s = min(max(s, START_EDGE), 1 - START_EDGE)
        return math.log(s / (1 - s))

    def sample(self, gen, harm_db, start: dict | None = None, spread: float = 1.0) -> dict:
        torch = self.torch
        raw = {}
        for k in self.names:
            if start is not None:
                raw[k] = torch.tensor(self.encode_value(k, float(start[k]))) + spread * torch.randn((), generator=gen)
            else:
                u = torch.rand((), generator=gen).clamp(0.02, 0.98)
                raw[k] = torch.log(u / (1 - u))
        # sensible odds: effects are mostly off or mostly on
        for k, off in (("pre_mix", 0.4), ("post_mix", 0.4), ("reverb_db", 0.5), ("noise_db", 0.5), ("sub_db", 0.5)):
            if start is None and float(torch.rand((), generator=gen)) < off:
                raw[k] = torch.tensor(-4.0)
        if start is None and float(torch.rand((), generator=gen)) < 0.5:
            raw["pitch_env_st"] = torch.tensor(self.encode_value("pitch_env_st", 0.0))
        if start is None and float(torch.rand((), generator=gen)) < 0.3:
            raw["filter_env_oct"] = torch.tensor(self.encode_value("filter_env_oct", 0.0))
        raw["osc_mix"] = torch.randn(4, generator=gen) * 2.0
        h = torch.tensor(harm_db, dtype=torch.float32).clamp(-69.0, -0.5)
        s = (-h / 70.0)
        raw["harmonics"] = torch.log(s / (1 - s))
        return {k: v.to(self.dev).float().requires_grad_(False) for k, v in raw.items()}

    def to_real(self, raw: dict, disc: dict, fixed: dict) -> dict:
        P = self.decode(raw, disc, fixed)
        out = {}
        for k, v in P.items():
            if k == "osc_mix":
                out[k] = {m: round(float(x), 4) for m, x in zip(MIX, v)}
            elif k == "harmonics_db":
                out[k] = [round(float(x), 1) for x in v] if self.torch.is_tensor(v) else v
            elif self.torch.is_tensor(v):
                out[k] = float(v)
            else:
                out[k] = v
        if out.get("osc") != "wavetable":
            out["harmonics_db"] = None
        return out


def fit_job(job: dict, log=print) -> dict:
    """The whole fit for one instrument (runs in the torch env). Returns the result dict and writes
    params.json + audio into job["dest"]."""
    import torch
    dsp = _dsp()
    cfg = job["cfg"]
    dev = dsp.setup(int(cfg.get("threads", 2)), cfg.get("device"))
    dest = Path(job["dest"])
    dest.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    data = prepare(job, torch, dev)
    sr, n = data["sr"], data["n"]
    tgt = data["target"].to(dev)
    B = tgt.shape[0]
    low = data["ref_hz"] < 160
    ffts = (512, 1024, 2048, 4096) if low and sr <= 24000 else ((1024, 2048, 4096, 8192) if low else (256, 512, 1024, 2048))
    ffts = tuple(f for f in ffts if f <= n) or (min(1024, n),)
    mr = dsp.MRSTFT(tgt, sr, ffts, _weights_fn(data, dev, torch), float(cfg.get("range_db", 50.0)))
    syn = Synth(sr, dev)
    space = Space(torch, dev)
    fixed = {"ref_hz": data["ref_hz"], "pump": data["pump"], "stereo_spread": 0.0, "vel_bright_oct_per_db": 0.0, "grid": int(data.get("grid") or 1)}
    seeds = list(range(1, B + 1))
    # cleanest first: the search and the first descent listen only to the solo hits (the master where the
    # part plays alone) and the stacked targets when there are enough of them; the stem's hits join after
    tier = data["tier"].to(dev)
    clean = (tier <= 1).float()
    n_clean = int(clean.sum())
    w_first = clean if n_clean >= int(cfg.get("min_clean", 12)) else torch.ones(B, device=dev)
    w_all = clean + (1 - clean) * (float(cfg.get("stem_weight", 0.35)) if n_clean >= int(cfg.get("min_clean", 12)) else 1.0)
    wsum = lambda l, w: (l * w).sum() / w.sum().clamp_min(1e-6)
    f0, t0, gate, bp = data["f0"], data["t0"], data["gate"], data["beat_phase"]
    prev = data["prev"]
    pseeds = [1000 + s_ for s_ in seeds]
    onset = torch.zeros((), device=dev)

    def run(raw, disc, on=None):
        P = space.decode(raw, disc, fixed)
        y = syn.notes(P, f0, t0.to(dev) - (on if on is not None else onset), gate, n, seeds, bp)
        if prev is not None:
            y = y + prev["gain"].to(dev).view(-1, 1) * syn.notes(P, prev["f0"], prev["t0"], prev["gate"], n, pseeds, None)
        l, g_ = mr.per_note(y)
        # tie-breakers (hundredths of a dB): what the windows cannot see stays short / off
        reg = 0.03 * torch.log(P["release_ms"] / 40.0) ** 2 + 0.004 * (P["reverb_db"] + 70.0) + 0.002 * (P["noise_db"] + 80.0) \
            + 0.002 * (P["sub_db"] + 70.0) + 0.02 * P["pitch_env_st"].abs() + 0.02 * P["filter_env_oct"].abs() \
            + 0.1 * (P["pre_mix"] + P["post_mix"])
        return l + reg, g_

    gen = torch.Generator().manual_seed(int(cfg.get("seed", 0)))
    pop_n, top_n = int(cfg.get("population", 96)), int(cfg.get("restarts", 4))
    steps, polish = int(cfg.get("steps", 300)), int(cfg.get("polish", 200))
    allow = {k: tuple(cfg.get("allow", {}).get(k) or v) for k, v in DISCRETE.items()}

    def pick(opts):
        return opts[int(torch.randint(len(opts), (1,), generator=gen))]

    pop = []
    with torch.no_grad():
        for i in range(pop_n):
            disc = {k: pick(v) for k, v in allow.items()}
            raw = space.sample(gen, data["harmonics_db"])
            try:
                l, _ = run(raw, disc)
                l = float(wsum(l, w_first))
            except Exception as e:  # a wild corner of the space must not end the search
                log(f"   candidate failed: {type(e).__name__}: {e}")
                continue
            if math.isfinite(l):
                pop.append((l, raw, disc))
    # plain patches a person would start from: one bare wave, fast attack, full sustain, everything else off
    plain = dict(default_params(), cutoff_hz=18000.0, keytrack=0.0, attack_ms=5.0, sustain=0.9, release_ms=80.0)
    with torch.no_grad():
        for arch, shape in (("classic", 0), ("classic", 1), ("classic", 3), ("wavetable", 0)):
            if arch not in allow["osc"]:
                continue
            for v in (1, 3):
                if v not in allow["voices"]:
                    continue
                disc = {"osc": arch, "voices": v, "filter": allow["filter"][0], "dist": allow["dist"][0]}
                raw = space.sample(gen, data["harmonics_db"], start=plain, spread=0.0)
                raw["osc_mix"] = torch.tensor([6.0 if i == shape else -2.0 for i in range(4)], device=dev)
                l, _ = run(raw, disc)
                if math.isfinite(float(l.mean())):
                    pop.append((float(wsum(l, w_first)), raw, disc))
        # seeded starts a producer would try on a big lead / bass: a unison and a driven wave, so the descent
        # starts where a heavy sound lives instead of having to walk there from a bare wave
        for arch in [a_ for a_ in ("classic", "wavetable") if a_ in allow["osc"]]:
            for v in [v_ for v_ in (1, 3, 7) if v_ in allow["voices"]]:
                for drive in ("none", "pre", "post"):
                    st_ = dict(plain, detune_cents=15.0 if v > 1 else 8.0, unison_blend=0.8, sub_db=-40.0)
                    if drive == "pre":
                        st_.update(pre_drive_db=12.0, pre_mix=0.7)
                    elif drive == "post":
                        st_.update(post_drive_db=12.0, post_mix=0.7)
                    disc = {"osc": arch, "voices": v, "filter": allow["filter"][0], "dist": allow["dist"][0]}
                    raw = space.sample(gen, data["harmonics_db"], start=st_, spread=0.0)
                    raw["osc_mix"] = torch.tensor([6.0, -2.0, -2.0, -2.0], device=dev)
                    try:
                        l, _ = run(raw, disc)
                    except Exception as e:
                        log(f"   seeded start failed: {type(e).__name__}: {e}")
                        continue
                    if math.isfinite(float(l.mean())):
                        pop.append((float(wsum(l, w_first)), raw, disc))
    pop.sort(key=lambda c: c[0])
    log(f"   search: {len(pop)} candidates, best {pop[0][0]:.2f} dB, median {pop[len(pop) // 2][0]:.2f} dB ({time.monotonic() - t_start:.0f}s)")
    # the restarts: the best overall + the best of each oscillator kind, then the next best
    starts, seen = [], set()
    for arch in allow["osc"]:
        c = next((c for c in pop if c[2]["osc"] == arch), None)
        if c is not None and id(c) not in seen:
            starts.append(c)
            seen.add(id(c))
    # ... and the best unison and the best driven start, so one voice / no drive is a result, not a default
    def _driven(c):
        P_ = space.decode(c[1], c[2], fixed)
        return float(P_["pre_mix"]) > 0.3 and float(P_["pre_drive_db"]) > 6 or float(P_["post_mix"]) > 0.3 and float(P_["post_drive_db"]) > 6
    for test in (lambda c: int(c[2]["voices"]) >= 3, _driven):
        if len(starts) >= top_n:
            break
        c = next((c for c in pop if test(c)), None)
        if c is not None and id(c) not in seen:
            starts.append(c)
            seen.add(id(c))
    for c in pop:
        if len(starts) >= top_n:
            break
        if id(c) not in seen:
            starts.append(c)
            seen.add(id(c))

    def descend(raw, disc, steps, lr, fit_onset=True, w=None, frozen=()):
        raw = {k: v.clone().requires_grad_(k not in frozen) for k, v in raw.items()}
        w = w_all if w is None else w
        on = torch.zeros((), device=dev, requires_grad=True)
        params = [v for k, v in raw.items() if (k != "harmonics" or disc["osc"] == "wavetable") and k not in frozen]
        opt = torch.optim.Adam([{"params": params, "lr": lr}, {"params": [on], "lr": 0.0005 if fit_onset else 0.0}])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.1)
        best = (1e9, None, 0.0)
        for s in range(steps):
            opt.zero_grad()
            l, _ = run(raw, disc, on.clamp(-0.008, 0.008))
            loss = wsum(l, w)
            if not torch.isfinite(loss):
                break
            if float(loss) < best[0]:
                best = (float(loss), {k: v.detach().clone() for k, v in raw.items()}, float(on.detach().clamp(-0.008, 0.008)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()
        return best

    # staged unfreezing: first the wave, drive, filter and envelopes on the cleanest instances (the unison
    # and the reverb, which fill the space between the harmonics, held), then everything on all of them
    late = ("detune_cents", "unison_blend", "reverb_s", "reverb_db")
    results = []
    for l0, raw, disc in starts:
        ts = time.monotonic()
        a_steps = int(steps * float(cfg.get("stage_a", 0.35)))
        la, rawa, ona = descend(raw, disc, a_steps, float(cfg.get("lr", 0.06)), w=w_first, frozen=late) if a_steps else (l0, raw, 0.0)
        l1, raw1, on1 = descend(rawa if rawa is not None else raw, disc, steps - a_steps, float(cfg.get("lr", 0.06)))
        if raw1 is None:
            continue
        results.append((l1, raw1, disc, on1))
        log(f"   restart {disc}: {l0:.2f} -> {la:.2f} (clean, unison held) -> {l1:.2f} dB ({time.monotonic() - ts:.0f}s)")
    results.sort(key=lambda c: c[0])
    # a simpler patch within 4% of the best wins: classic before wavetable (knobs a person can read)
    best = results[0]
    for c in results:
        if c[2]["osc"] == "classic" and c[0] <= best[0] * float(cfg.get("classic_margin", 1.04)):
            best = c
            break
    l1, raw1, disc, on1 = best
    if not data["legato"]:
        # each instance's own onset, by the synth itself: the shift (+-20 ms) at which this patch explains it best
        for _ in range(int(cfg.get("align_rounds", 2))):
            with torch.no_grad():
                shifts = torch.linspace(-0.02, 0.02, 11, device=dev)
                ls = torch.stack([run(raw1, disc, on1 + sh)[0] for sh in shifts])        # (11, B)
                pick_i = ls.argmin(dim=0)
                delta = shifts[pick_i].cpu()
            t0 = t0 - delta
            for h, dv in zip(data["chosen"], delta.numpy()):
                h["t_fit"] = float(h["t_fit"] + dv)
            l2, raw2, on2 = descend(raw1, disc, polish, float(cfg.get("lr", 0.06)) * 0.5)
            if raw2 is not None:
                l1, raw1, on1 = l2, raw2, on2
            log(f"   aligned: mean |shift| {float(delta.abs().mean()) * 1000:.1f} ms -> {l1:.2f} dB")
    l2, raw2, on2 = descend(raw1, disc, polish, float(cfg.get("lr", 0.06)) * 0.3)
    if raw2 is not None and l2 < l1:
        l1, raw1, on1 = l2, raw2, on2
    fit_seconds = time.monotonic() - t_start
    params = space.to_real(raw1, disc, fixed)
    alt = [dict(space.to_real(r, d, fixed), loss_db=round(l, 3)) for l, r, d, _ in results if d is not disc][:3]
    # nuisances + the measured extras
    with torch.no_grad():
        onset = torch.tensor(on1, device=dev)
        l_note, g_note = run(raw1, disc)
    g = g_note.cpu().numpy()
    song_like = (data["tier"] != 1).numpy()
    params["level_db"] = round(float(np.median(g[song_like] if song_like.any() else g)), 2)
    side = data["side_db"]
    params["stereo_spread"], params["stereo_detune_cents"] = 0.0, 0.0
    params["vel_bright_oct_per_db"] = measure_vel_brightness(tgt, g, sr, data["pre"], torch)
    params["pump"] = data["pump"]
    params["ref_hz"] = round(data["ref_hz"], 3)
    params["grid"] = osc_grid(params)
    for k in SPACE:
        params[k] = round(float(params[k]), 4)
    meta = {
        "version": VERSION, "instrument": job["id"], "role": job.get("role"), "slug": job.get("slug"),
        "loss_db": round(float(wsum(l_note, w_all)), 3), "loss_per_note_db": [round(float(v), 2) for v in l_note.cpu().numpy()],
        "search_best_db": round(pop[0][0], 3), "restarts": [{"structure": d, "loss_db": round(l, 3)} for l, _, d, _ in results],
        "fit_seconds": round(fit_seconds, 1), "device": str(dev), "fit_sr": sr, "stft": list(ffts),
        "instances": B, "hits": len(data["hits"]), "window_ms": round(1000 * n / sr), "onset_ms": round(1000 * on1, 2),
        "held_notes": bool(data["legato"]), "side_db": round(side, 1),
        "previous_note_modelled_on": int(prev["n"]) if prev is not None else 0,
        "instances_by_source": {"solo (the master where the part plays alone)": int((data["tier"] == 0).sum()),
                                "stacked per-pitch targets": int((data["tier"] == 1).sum()), "stem": int((data["tier"] == 2).sum())},
        "solo_spans_s": data.get("solo_spans") or [],
        "loss_clean_db": round(float(wsum(l_note, clean)), 3) if n_clean else None,
        "octave_layers": data.get("layers"),
        "instance_notes": [{"t": round(h["t_fit"], 4), "hz": round(h["f0r"], 2), "note": note_name(hz_to_midi(h["f0r"])),
                            "src": h.get("src", "stem"), "harmonic_share": round(h["share"], 3), "gain_db": round(float(gv), 2),
                            "loss_db": round(float(lv), 2)}
                           for h, gv, lv in zip(data["chosen"], g, l_note.cpu().numpy())],
        "clean_stem": bool(job.get("clean_stem") and Path(job["clean_stem"]).exists()),
    }
    params["fit"] = meta
    params["units"] = {k: SPACE[k][3] for k in SPACE}
    params["words"] = describe(params)
    if alt:
        _write_json(dest / "params_alt.json", alt)
    # the song's notes: every hit at its refined pitch, level from the hit's own level against the instances'
    notes = song_notes(data, params, g, on1)
    _write_json(dest / "notes.json", {"notes": notes, "beats": [round(float(b), 4) for b in data["beats"]]})
    out = {"params": params, "notes": notes, "data": data, "raw": raw1, "disc": disc, "dev": dev, "seconds": fit_seconds}
    return out


def song_notes(data: dict, params: dict, gains: np.ndarray, onset: float = 0.0) -> list[dict]:
    """The instrument's own notes for the demo: held notes for a pumping part, one note per hit
    otherwise. A hit's level = its stem level against the fitted instances' (their fitted gain is
    known), so the demo follows the song's accents."""
    hits = data["hits"]
    pairs = [(g, h) for g, h in zip(gains, data["chosen"]) if h.get("src") != "stack"] or list(zip(gains, data["chosen"]))
    off = float(np.median([g - h.get("db", 0.0) for g, h in pairs])) - float(params["level_db"])
    ok = hits if data["legato"] else [h for h in hits if h["share"] >= 0.2 or h.get("lab_ok")]
    notes = []
    if data["legato"]:
        seen = set()
        for h in ok:
            key = round(h["note_t"], 3)
            if key in seen:
                continue
            seen.add(key)
            notes.append({"t": round(h["note_t"], 4), "dur": round(h["note_end"] - h["note_t"], 4), "hz": round(h["f0r"], 3),
                          "midi": int(round(hz_to_midi(h["f0r"]))), "db": 0.0})
    else:
        for h in ok:
            db = float(np.clip(h.get("db", 0.0) + off, -18.0, 9.0))
            t_on = h.get("t_fit", h["t"]) + onset
            notes.append({"t": round(t_on, 4), "dur": round(max(0.03, h["end"] - t_on), 4), "hz": round(h["f0r"], 3),
                          "midi": int(round(hz_to_midi(h["f0r"]))), "db": round(db, 2)})
    return notes


def describe(p: dict) -> str:
    """The patch in plain words, in the order a person would dial it in."""
    if p["osc"] == "wavetable":
        osc = "one measured single-cycle wave (cycle.wav)"
    else:
        parts = [f"{m} {round(100 * p['osc_mix'][m])}%" for m in MIX if p["osc_mix"][m] >= 0.05]
        osc = " + ".join(parts) + (f" (pulse width {round(100 * p['pulse_width'])}%)" if p["osc_mix"]["pulse"] >= 0.05 else "")
    v = int(p["voices"])
    s = [f"Oscillator: {osc}; " + (f"{v} unison voices, detune {p['detune_cents']:.1f} cents, blend {p['unison_blend']:.2f}" if v > 1 else "one voice") + "."]
    if v == 1 and float(p.get("stereo_detune_cents") or 0) > 0 and float(p.get("stereo_spread") or 0) > 0.02:
        s.append(f"Width: the voice is doubled ({p['stereo_detune_cents']:.0f} cents either way) and the two copies panned {round(100 * p['stereo_spread'])}% apart.")
    elif v > 1 and float(p.get("stereo_spread") or 0) > 0.02:
        s.append(f"Width: unison stereo spread {round(100 * p['stereo_spread'])}%.")
    if p["sub_db"] > -40:
        s.append(f"Sub oscillator (sine, one octave down) at {p['sub_db']:.0f} dB.")
    if p["noise_db"] > -50:
        s.append(f"Noise at {p['noise_db']:.0f} dB.")
    if p["pre_mix"] > 0.05 and p["pre_drive_db"] > 1:
        s.append(f"Distortion before the filter: {p['dist']}, drive {p['pre_drive_db']:.0f} dB, mix {round(100 * p['pre_mix'])}%.")
    kinds = {"lp12": "low-pass 12 dB", "lp24": "low-pass 24 dB", "bp12": "band-pass", "hp12": "high-pass 12 dB"}
    s.append(f"Filter: {kinds[p['filter']]} at {p['cutoff_hz']:.0f} Hz (at {note_name(hz_to_midi(p['ref_hz']))}), resonance Q {p['resonance']:.2f}, "
             f"key tracking {round(100 * p['keytrack'])}%" + (f", envelope {p['filter_env_oct']:+.1f} octaves over {p['filter_env_ms']:.0f} ms" if abs(p["filter_env_oct"]) > 0.1 else "") + ".")
    s.append(f"Amp: attack {p['attack_ms']:.1f} ms, decay {p['decay_ms']:.0f} ms, sustain {20 * math.log10(max(p['sustain'], 1e-3)):.1f} dB, release {p['release_ms']:.0f} ms.")
    if abs(p["pitch_env_st"]) > 0.15:
        s.append(f"Pitch: each note starts {p['pitch_env_st']:+.1f} semitones off and settles in {p['pitch_env_ms']:.0f} ms.")
    if p["post_mix"] > 0.05 and p["post_drive_db"] > 1:
        s.append(f"Distortion after the amp: {p['dist']}, drive {p['post_drive_db']:.0f} dB, mix {round(100 * p['post_mix'])}%.")
    if p["reverb_db"] > -40:
        s.append(f"Reverb: {p['reverb_s']:.2f} s at {p['reverb_db']:.0f} dB.")
    if p.get("pump"):
        s.append(f"Pump: the level dips {p['pump']['depth_db']:.0f} dB on every beat (lowest {round(100 * p['pump']['dip_at'])}% into the beat, "
                 f"loudest {round(100 * p['pump']['peak_at'])}%); the notes themselves are held.")
    return " ".join(s)


# ------------------------------------------------------------------------------------------ products (torch)

def write_products(res: dict, job: dict, log=print) -> dict:
    """note.wav, cycle.wav, demo_song.wav, the multisample and its SFZ (torch env)."""
    import torch
    import soundfile as sf
    dest = Path(job["dest"])
    params, notes, data, dev = res["params"], res["notes"], res["data"], res["dev"]
    cfg = job["cfg"]
    made = {}
    made["width"] = calibrate_width(params, float(params["fit"]["side_db"]), dev,
                                    float(np.median([n["dur"] for n in notes])) if notes else 0.3)
    params["words"] = describe(params)
    _write_json(dest / "params.json", params)
    # one note at the reference pitch
    ref_m = int(round(hz_to_midi(params["ref_hz"])))
    dur = float(np.median([n["dur"] for n in notes])) if notes else 0.3
    y = render(params, [{"t": 0.02, "dur": dur, "midi": ref_m}], SR_OUT, True, device=dev,
               beats=None if not params.get("pump") else list(np.arange(0, 8) * float(np.median(np.diff(data["beats"])))))
    _write_wav(dest / "note.wav", _norm(y, -3.0), SR_OUT)
    made["note"] = "note.wav"
    # the oscillator's single cycle with the pre-filter drive baked in (one voice): TripleOscillator's user wave
    keys = sorted({int(n_["midi"]) for n_ in notes}) if notes else [int(round(hz_to_midi(params["ref_hz"])))]
    spread = 2 ** (float(params["detune_cents"]) / 1200) if int(params["voices"]) > 1 else 2 ** (float(params.get("stereo_detune_cents") or 0) / 1200)
    top = max([float(n_["hz"]) for n_ in notes] or [float(params["ref_hz"])]) * spread
    cyc, sub_oct, info = single_cycle(params, dev, top)
    _write_wav(dest / "cycle.wav", cyc, SR_OUT)
    made["cycle"] = {"file": "cycle.wav", "samples": len(cyc), "plays_octaves_below": 1 if sub_oct else 0, **info}
    # one cycle per octave of keys: each holds every partial that stays under LMMS's Nyquist at that
    # octave's top key, so the low notes keep the top end a single cycle (cut for the highest note) loses
    octs = []                       # (one octave either side too: a melody track may play the part an octave away)
    for o in range(max(0, min(keys) // 12 - 1), min(10, max(keys) // 12 + 1) + 1):
        c_, _, inf_ = single_cycle(params, dev, midi_to_hz(12 * o + 11) * spread)
        name_ = f"cycles/cycle-keys-{12 * o:03d}-{12 * o + 11:03d}.wav"
        _write_wav(dest / name_, c_, SR_OUT)
        octs.append({"file": name_, "keys": [12 * o, 12 * o + 11], "notes": sum(1 for k in keys if k // 12 == o), **inf_})
    made["cycles"] = octs
    # the song's own notes
    t1 = time.monotonic()
    if notes:
        secs = float(cfg.get("demo_seconds") or 0) or None
        nn = [n_ for n_ in notes if secs is None or n_["t"] < secs]
        y = render(params, nn, SR_OUT, True, seconds=secs, beats=list(data["beats"]), device=dev)
        peak = float(np.abs(y).max()) or 1.0
        g = min(1.0, 0.98 / peak)
        _write_wav(dest / "demo_song.wav", y * g, SR_OUT)
        made["demo_song"] = {"file": "demo_song.wav", "notes": len(nn), "gain_applied_db": round(20 * math.log10(g), 2),
                             "render_seconds": round(time.monotonic() - t1, 1)}
    # multisample
    if cfg.get("multisample", True) and notes:
        made["multisample"] = write_multisample(params, notes, dest, dev, int(cfg.get("multisample_pad", 12)))
    return made


WIDE_DETUNE_CENTS = 3.0        # a choice, not a measurement: how far apart the two copies of a single voice are tuned


def calibrate_width(params: dict, side_db: float, dev, dur: float = 0.3) -> dict:
    """Set the stereo spread so one rendered note has the stem's side level (side against mid, dB).
    With a unison the voices are panned apart by the spread; a single voice is doubled (two copies
    WIDE_DETUNE_CENTS either way) and the copies panned apart. Measured, not fitted: the fit listens
    in mono. A stem under -25 dB of side is left mono."""
    single = int(params["voices"]) == 1
    params["stereo_detune_cents"] = 0.0
    if side_db < -25.0:
        params["stereo_spread"] = 0.0
        return {"knob": "stereo_spread", "value": 0.0, "stem_side_db": round(side_db, 1), "why": "the stem is close to mono"}
    if single:
        params["stereo_detune_cents"] = WIDE_DETUNE_CENTS
    P = dict(params, pump=None)
    note = [{"t": 0.0, "dur": max(0.15, min(dur, 1.0)), "hz": float(params["ref_hz"])}]

    def side_of(v: float) -> float:
        P["stereo_spread"] = v
        y = render(P, note, SR_OUT, True, device=dev)
        m, s_ = (y[:, 0] + y[:, 1]) / 2, (y[:, 0] - y[:, 1]) / 2
        return 10 * math.log10((float((s_ ** 2).mean()) + 1e-12) / (float((m ** 2).mean()) + 1e-12))
    lo, hi = 0.0, 1.0
    got_top = side_of(1.0)
    if got_top <= side_db:
        v = 1.0
    else:
        for _ in range(7):
            mid = (lo + hi) / 2
            if side_of(mid) < side_db:
                lo = mid
            else:
                hi = mid
        v = (lo + hi) / 2
    params["stereo_spread"] = round(v, 3)
    return {"knob": "stereo_spread", "value": round(v, 3), "doubled_single_voice": single, "stem_side_db": round(side_db, 1),
            "render_side_db": round(side_of(v), 1), "max_reachable_side_db": round(got_top, 1)}


def products_job(job: dict, log=print) -> dict:
    """Rewrite everything a fit derives from params.json + notes.json (width, note.wav, cycle.wav,
    demo_song.wav, the multisample) without fitting again: after a hand edit of params.json, or when
    the product code changed. Torch env."""
    dsp = _dsp()
    dest = Path(job["dest"])
    dev = dsp.setup(int(job["cfg"].get("threads", 2)), job["cfg"].get("device"))
    params = json.loads((dest / "params.json").read_text(encoding="utf-8"))
    nj = json.loads((dest / "notes.json").read_text(encoding="utf-8"))
    res = {"params": params, "notes": nj["notes"], "data": {"beats": np.asarray(nj.get("beats") or job.get("beats") or [], dtype=np.float64)}, "dev": dev}
    return write_products(res, job, log)


LMMS_SR = 44100          # LMMS plays (live and `lmms render`) at 44.1 kHz unless told otherwise
CYCLE_N = 2048           # samples per note period in a user wave


def single_cycle(params: dict, dev=None, top_hz: float | None = None, play_sr: int = LMMS_SR) -> tuple[np.ndarray, bool, dict]:
    """The oscillator's wave as LMMS's TripleOscillator can play it: 2048 samples per note period, one
    voice, the pre-filter shaper applied (a static shaper on one periodic voice is still one cycle).
    When the wave repeats every two periods (a sub sine, or a wavetable on grid 2: an octave-below
    layer) the table holds TWO periods (4096 samples; LMMS plays it an octave down).

    Band limit: TripleOscillator reads a user wave with no band limiting, so the table keeps exactly the
    partials that stay under play_sr / 2 at `top_hz` (the highest note it will play, unison detune
    included; default an octave over the reference). The shaper is applied on a 16x finer table first,
    so its new partials are cut there instead of folding back. Returns (wave, two periods?, facts)."""
    import torch
    syn = Synth(SR_OUT, dev or torch.device("cpu"))
    P = dict(params)
    ref = float(P["ref_hz"])
    g = osc_grid(P)
    sub = g == 1 and float(P["sub_db"]) > -40.0
    per = 2 if (g == 2 or sub) else 1                    # note periods in the table
    top = float(top_hz or 2 * ref)
    keep_n = max(1, min(CYCLE_N * per // 2 - 1, int((0.5 * play_sr * 0.999) // (top / per))))   # partials of the table's fundamental
    fine = 16 * CYCLE_N * per
    with torch.no_grad():
        spec = syn.cycle_spectrum(P)                     # harmonics of the note (classic) or of the grid (wavetable)
        K = spec.shape[0]
        # the wave as the synth plays it at the reference note: its own band limit there, peak 1
        lim = int(0.47 * SR_OUT // (ref / g))
        kk = torch.arange(1, K + 1, device=syn.dev)
        spec = spec * (kk <= lim).to(spec.dtype)
        full = torch.zeros(fine // 2 + 1, dtype=spec.dtype, device=syn.dev)
        step = per // g                                   # a note harmonic k is table partial k * per (grid partials map 1:1)
        idx = torch.arange(1, K + 1, device=syn.dev) * step
        ok = idx < fine // 2
        full[idx[ok]] = spec[ok]
        x = torch.fft.irfft(full * (-1j) * (fine / 2), n=fine)
        x = x / x.abs().max().clamp_min(1e-6)
        if sub:
            x = x + 10 ** (float(P["sub_db"]) / 20) * torch.sin(2 * math.pi * torch.arange(fine, device=syn.dev) / fine)
        x = syn._shape(x, P, syn._t(P["pre_drive_db"]), syn._t(P["pre_mix"]))
        X = torch.fft.rfft(x)
        X[0] = 0
        X[keep_n + 1:] = 0
        n_out = CYCLE_N * per
        y = torch.fft.irfft(X[: n_out // 2 + 1], n=n_out) * (n_out / fine)
        y = y / y.abs().max().clamp_min(1e-6) * 0.98
        lv = 20 * torch.log10(X[1: keep_n + 1].abs() / X[1: keep_n + 1].abs().max().clamp_min(1e-12) + 1e-12)
        live = int((lv > -60).sum())
    facts = {"top_hz": round(top, 1), "top_note": note_name(hz_to_midi(top)), "partials": keep_n, "partials_above_minus60_db": live,
             "note_harmonics": keep_n // per, "reaches_hz_at_top": round(keep_n * top / per), "alias_safe_at_sr": play_sr}
    return y.cpu().numpy().astype(np.float32), per == 2, facts


def write_multisample(params: dict, notes: list[dict], dest: Path, dev, pad: int = 12) -> dict:
    """Every MIDI note from an octave (`pad` semitones) under the lowest played to an octave over the
    highest, two velocity layers, 2.5 s held with a loop over the sustain (crossfaded into itself; a
    sound that decays to nothing is rendered to its end and not looped), + the SFZ."""
    import torch
    ms = dest / "multisample"
    ms.mkdir(parents=True, exist_ok=True)
    played = sorted({int(n["midi"]) for n in notes})
    lo, hi = max(12, played[0] - pad), min(120, played[-1] + pad)
    P = dict(params)
    P["pump"] = None                                   # movement belongs to the song, not to the sample
    P["level_db"] = 0.0
    sustained = float(P["sustain"]) > 0.05
    hold = 2.5 if sustained else min(4.0, max(0.3, float(P["attack_ms"]) / 1000 + float(P["decay_ms"]) / 1000 * 1.2))
    layers = [("soft", -12.0), ("hard", 0.0)]
    P["vel_bright_oct_per_db"] = float(params.get("vel_bright_oct_per_db") or 0.0)   # measured; 0 = the layers differ in level only
    regions = []
    peak = 0.0
    rendered = {}
    for name, vdb in layers:
        for m in range(lo, hi + 1):
            y = render(P, [{"t": 0.0, "dur": hold, "midi": m, "db": vdb}], SR_OUT, True, device=dev)
            rendered[(name, m)] = y
            peak = max(peak, float(np.abs(y).max()))
    g = 0.9 / (peak or 1.0)
    for name, vdb in layers:
        for m in range(lo, hi + 1):
            y = rendered[(name, m)] * g
            f = midi_to_hz(m)
            reg = {"key": m, "layer": name, "file": f"n{m:03d}_{name}.wav"}
            if sustained:
                per = SR_OUT / f
                ls = int(1.0 * SR_OUT)
                cycles = max(1, round((1.4 * SR_OUT) / per))
                le = ls + int(round(cycles * per))
                xf = int(0.2 * SR_OUT)
                y = y[: le + 1].copy()
                r = np.linspace(0.0, 1.0, xf, dtype=np.float32)[:, None]
                y[le - xf:le] = y[le - xf:le] * np.sqrt(1 - r) + y[ls - xf:ls] * np.sqrt(r)
                y = y[:le]
                reg.update(loop_start=ls, loop_end=le - 1)
            _write_wav(ms / reg["file"], y, SR_OUT)
            regions.append(reg)
    (dest / "multisample.sfz").write_text(sfz_text(regions, params, lo, hi, sustained), encoding="utf-8", newline="\n")
    return {"sfz": "multisample.sfz", "folder": "multisample", "keys": [lo, hi], "layers": [n for n, _ in layers],
            "files": len(regions), "held_s": hold, "looped": sustained, "gain_db": round(20 * math.log10(g), 2)}


def sfz_text(regions: list[dict], params: dict, lo: int, hi: int, looped: bool) -> str:
    rel = max(0.005, float(params["release_ms"]) / 1000 / 2)     # SFZ release = time constant-ish; ours is 40 dB
    out = [f"// {params.get('fit', {}).get('instrument', 'instrument')}: rebuilt by rea-audio's differentiable synth (dsynth.pitched)",
           "// every key has its own sample; two velocity layers (soft = 12 dB under; darker only if the song's quiet notes were)",
           "<control> default_path=multisample/",
           f"<global> ampeg_release={rel:.3f} amp_veltrack=60" + (" loop_mode=loop_continuous" if looped else " loop_mode=no_loop")]
    for layer, lov, hiv in (("soft", 1, 79), ("hard", 80, 127)):
        out.append(f"<group> lovel={lov} hivel={hiv}")
        for r in [r for r in regions if r["layer"] == layer]:
            lk = 0 if r["key"] == lo else r["key"]
            hk = 127 if r["key"] == hi else r["key"]
            line = f"<region> sample={r['file']} pitch_keycenter={r['key']} lokey={lk} hikey={hk}"
            if "loop_start" in r:
                line += f" loop_start={r['loop_start']} loop_end={r['loop_end']}"
            out.append(line)
    return "\n".join(out) + "\n"


def _norm(y: np.ndarray, peak_db: float) -> np.ndarray:
    p = float(np.abs(y).max()) or 1.0
    return y * (10 ** (peak_db / 20) / p)


def _write_wav(path: Path, y: np.ndarray, sr: int) -> Path:
    import soundfile as sf
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.wav")
    sf.write(str(tmp), np.clip(y, -1.0, 1.0), sr, subtype="PCM_16")
    os.replace(tmp, path)
    return path


def _write_json(path: Path, obj) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return path


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o).__name__)


# =========================================================================================== main env

MOON = Path("D:/cache/tmp/moon")
DEFAULT_DEST = MOON / "pitched"
CLEAN_ROOT = MOON / "clean"


def default_cfg(role: str, quick: bool = False) -> dict:
    cfg = {"fit_sr": 24000 if role in BASS_ROLES else 48000, "instances": 48, "population": 96, "restarts": 3,
           "steps": 250, "polish": 150, "align_rounds": 1, "lr": 0.06, "threads": 2, "seed": 0, "range_db": 50.0, "multisample": True}
    if quick:
        cfg.update(instances=16, population=24, restarts=2, steps=60, polish=30, multisample=False, demo_seconds=20.0)
    return cfg


def clean_target(slug: str, inst_id: str, stem: str | None = None) -> Path | None:
    """A cleaner full-length stem for this instrument, when the cleaning step left one: its report
    (D:/cache/tmp/moon/clean/<slug>/<inst>/report.json) names the separator whose stem leaves the least
    behind ("pick"), and that separator's stems are under clean/<slug>/stems/<separator>/<stem>.wav.
    None when there is none or the pick is the stem the breakdown already has ("demucs")."""
    d = CLEAN_ROOT / slug / inst_id
    try:
        rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    pick = str(rep.get("pick") or "").split("+")[0]
    names = [stem] if stem else []
    names += [x for x in ((rep.get("variants") or {}).get(rep.get("pick")) or {}).get("stems") or [] if x not in names]
    for n in names:
        f = CLEAN_ROOT / slug / "stems" / pick / f"{n}.wav"
        if pick and pick != "demucs" and f.is_file():
            return f
    return None


def _span_db(path: Path, a: float, b: float) -> float | None:
    import soundfile as sf
    try:
        with sf.SoundFile(str(path)) as f:
            f.seek(int(a * f.samplerate))
            y = f.read(int((b - a) * f.samplerate), dtype="float32", always_2d=True)
    except (OSError, RuntimeError):
        return None
    return 10 * math.log10(float((y.astype(np.float64) ** 2).mean()) + 1e-20) if len(y) else None


def solo_target(out: Path, inst_id: str, stem: Path, min_s: float = 0.25, max_gap_db: float = 1.5) -> dict | None:
    """Where this part plays ALONE in the master: the cleaning step's alone spans (its report under
    CLEAN_ROOT, the pick's `single.alone_spans_s`), each kept only when the part's own stem holds the
    master's level there (within max_gap_db: nothing else is playing). {"audio": master.wav, "spans":
    [[t0, t1], ...], "checked": [...]} or None."""
    out = Path(out)
    master = out / "work" / "master.wav"
    try:
        rep = json.loads((CLEAN_ROOT / out.name / inst_id / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not master.is_file():
        return None
    single = rep.get("single") or ((rep.get("variants") or {}).get(rep.get("pick")) or {}).get("single") or {}
    spans, checked = [], []
    for a, b in single.get("alone_spans_s") or []:
        if b - a < min_s:
            continue
        m_db, s_db = _span_db(master, a, b), _span_db(Path(stem), a, b)
        ok = m_db is not None and s_db is not None and s_db >= m_db - max_gap_db
        checked.append({"span_s": [a, b], "master_db": round(m_db, 1) if m_db is not None else None,
                        "stem_db": round(s_db, 1) if s_db is not None else None, "alone": bool(ok)})
        if ok:
            spans.append([float(a), float(b)])
    return {"audio": str(master), "spans": spans, "checked": checked} if spans else None


def stacked_files(slug: str, inst_id: str) -> list[dict]:
    """The cleaning step's stacked per-pitch targets (CLEAN_ROOT/<slug>/<inst>/pitch-NN.wav)."""
    d = CLEAN_ROOT / slug / inst_id
    out = []
    for f in sorted(d.glob("pitch-*.wav")) if d.is_dir() else []:
        try:
            out.append({"path": str(f), "midi": int(f.stem.split("-")[1])})
        except (IndexError, ValueError):
            continue
    return out


def song_beats(out: Path) -> list[float]:
    """The song's beat times: every beat of every bar of track.json (the regularised grid the rest of
    the breakdown uses), else the raw beat tracker output (work/beats.json, which can skip beats)."""
    out = Path(out)
    beats: list[float] = []
    try:
        track = json.loads((out / "track.json").read_text(encoding="utf-8"))
        for b in track.get("bars") or []:
            k = int(b.get("beats") or (track.get("rhythm") or {}).get("beats_per_bar") or 4)
            beats += [b["t0"] + i * (b["t1"] - b["t0"]) / k for i in range(k)]
    except (OSError, ValueError, KeyError):
        beats = []
    if len(beats) < 4:
        try:
            beats = (json.loads((out / "work" / "beats.json").read_text(encoding="utf-8")) or {}).get("beats") or []
        except (OSError, ValueError):
            beats = []
    return [round(float(b), 4) for b in sorted(beats)]


def build_job(out: Path, inst_id: str, dest: Path | None = None, cfg: dict | None = None, quick: bool = False) -> dict:
    """The job file for the runner, from a breakdown folder (out/<slug>) and an instrument id."""
    out = Path(out)
    lab = json.loads((out / "work" / "instruments.json").read_text(encoding="utf-8"))
    inst = next(i for i in lab["instruments"] if i["id"] == inst_id)
    stem = out / "work" / "stems" / f"{inst['stem']}.wav"
    same = sorted(h["t"] for i in lab["instruments"] if i.get("stem") == inst["stem"] for h in i.get("hit_list") or [])
    beats = song_beats(out)
    pump = ((inst.get("low_end") or {}).get("pump") or {})
    c = default_cfg(inst["role"], quick)
    if inst["role"] in BASS_ROLES:
        c["allow"] = {"filter": ["lp12", "lp24"]}        # a bass is built on a low-pass; band / high-pass fits are tilts in disguise
    c.update(cfg or {})
    dest = Path(dest or DEFAULT_DEST) / out.name / inst_id
    clean = clean_target(out.name, inst_id, inst.get("stem")) if c.get("use_clean", True) else None
    solo = solo_target(out, inst_id, clean or stem) if c.get("use_solo", True) else None
    stacks = stacked_files(out.name, inst_id) if c.get("use_stacks", True) else []
    return {"id": inst_id, "slug": out.name, "role": inst["role"], "out": str(out), "stem": str(stem), "dest": str(dest),
            "clean_stem": str(clean) if clean else None, "solo": solo, "stacks": stacks,
            "hits": inst.get("hit_list") or [], "stem_onsets": same, "beats": beats,
            "pitch_hz": (inst.get("pitch") or {}).get("hz"), "spans": (inst.get("where") or {}).get("spans"),
            "pump_hint": bool(inst["role"] == "reverse bass"), "cfg": c,
            "sample": str(out / (inst.get("sample") or {}).get("sample", "-")),
            "best_hit_at_s": (inst.get("sample") or {}).get("best_hit_at_s")}


def run_runner(args: list, dest: Path, label: str, timeout: int = 3600) -> float:
    from .. import config, util
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    return util.run_model(config.TORCH_PY, [config.RUNNERS / "dsynth_fit.py", *args], dest, label, timeout)


def fit_instrument(out: Path, inst_id: str, dest: Path | None = None, cfg: dict | None = None, quick: bool = False,
                   lmms: bool = True, judge_it: bool = True) -> dict:
    """Fit one instrument end to end: job -> runner (fit, renders, multisample) -> LMMS mapping +
    LMMS's own render -> scores. Returns the report (also DIR/report.json)."""
    job = build_job(out, inst_id, dest, cfg, quick)
    d = Path(job["dest"])
    d.mkdir(parents=True, exist_ok=True)
    _write_json(d / "job.json", job)
    secs = run_runner(["fit", d / "job.json"], d, f"dsynth fit {job['slug']}/{inst_id}")
    rep = {"dir": str(d), "runner_seconds": round(secs, 1)}
    if lmms:
        try:
            rep["lmms"] = lmms_check(d)
        except Exception as e:
            rep["lmms"] = {"error": f"{type(e).__name__}: {e}"}
    if judge_it:
        try:
            rep["judge"] = judge(d)
        except Exception as e:
            rep["judge"] = {"error": f"{type(e).__name__}: {e}"}
    _write_json(d / "report.json", rep)
    return rep


def refresh(folder: Path, lmms: bool = True, judge_it: bool = True) -> dict:
    """Rewrite a fitted folder's products from its params.json (after a hand edit, or new product code),
    then the LMMS check and the scores again. No fitting."""
    d = Path(folder)
    secs = run_runner(["products", d / "job.json"], d, f"dsynth products {d.parent.name}/{d.name}")
    rep = {"dir": str(d), "products_seconds": round(secs, 1)}
    if lmms:
        try:
            rep["lmms"] = lmms_check(d)
        except Exception as e:
            rep["lmms"] = {"error": f"{type(e).__name__}: {e}"}
    if judge_it:
        try:
            rep["judge"] = judge(d)
        except Exception as e:
            rep["judge"] = {"error": f"{type(e).__name__}: {e}"}
    _write_json(d / "report.json", rep)
    return rep


def render_file(params_json: Path, notes_json: Path, wav: Path, seconds: float | None = None) -> Path:
    """render() from the main env: runs the runner in the torch env. notes_json = {"notes": [...],
    "beats": [...]} (what a fit writes as notes.json)."""
    a = ["render", params_json, notes_json, wav]
    if seconds:
        a += ["--seconds", seconds]
    run_runner(a, Path(wav).parent, f"dsynth render {Path(wav).name}")
    return Path(wav)


# ------------------------------------------------------------------------------------------ LMMS

LMMS_OSC_PEAK = 1.0            # TripleOscillator: a full-scale user wave at vol 100 peaks at 1.0 before the envelope
TPQ = 48


def _f(x: float, nd: int = 4) -> str:
    s = f"{float(x):.{nd}f}".rstrip("0").rstrip(".")
    return s if s not in ("", "-0") else "0"


def lmms_patch(params: dict) -> dict:
    """The knobs LMMS's envelopes / filter take, in the units of rea_audio.remake.lmms_instruments
    (its patch_envelopes builds <eldata> from this)."""
    return {"type": "tonal", "wave": 3, "voices": int(params["voices"]), "detune_cents": float(params["detune_cents"]),
            "cutoff_hz": float(params["cutoff_hz"]), "resonance": float(params["resonance"]),
            "cutoff_env_oct": float(params["filter_env_oct"]), "cutoff_decay_ms": float(params["filter_env_ms"]) / 2.0,
            # ours is a straight line in amplitude; LMMS's is a straight line SQUARED (half level 0.71 of the way up), and
            # patch_envelopes takes 0.7 of what it is given: 1.57 x ours puts LMMS's half-level point on ours
            "attack_ms": 1.57 * float(params["attack_ms"]), "decay_ms": float(params["decay_ms"]), "sustain": float(params["sustain"]),
            "release_ms": float(params["release_ms"]), "noise_db": float(params["noise_db"])}


def shaper_curve(kind: str, drive_db: float, mix: float, points: int = 200) -> list[float]:
    """Our post-amp shaper as LMMS's Waveshaper graph: output for input (j + 1) / points."""
    g = 10 ** (drive_db / 20)
    out = []
    for j in range(points):
        x = (j + 1) / points
        u = x * g
        if kind == "tanh":
            y = math.tanh(u)
        elif kind == "hard clip":
            y = max(-1.0, min(1.0, u))
        else:
            y = 4 * abs((u + 1) / 4 - math.floor((u + 1) / 4 + 0.5)) - 1
        out.append((1 - mix) * x + mix * y)
    return out


def lmms_width(params: dict) -> dict | None:
    """How TripleOscillator's oscillators are panned so LMMS's render has the part's measured side level
    (params["fit"]["side_db"], side against mid): {"pan": 0..1 for the outer oscillators, "centre": the
    centre oscillator's level against its share}. LMMS pans linearly (the far channel at 1 - |pan|);
    detuned oscillators are treated as uncorrelated. A hand or LMMS-measured value in params["lmms_width"]
    wins. None for a mono part."""
    v = int(params["voices"])
    sp = float(params.get("stereo_spread") or 0.0)
    sdc = float(params.get("stereo_detune_cents") or 0.0)
    if sp < 0.02 or (v == 1 and sdc <= 0):
        return None
    if isinstance(params.get("lmms_width"), dict):
        return params["lmms_width"]
    side_db = (params.get("fit") or {}).get("side_db")
    if side_db is None:
        return {"pan": min(1.0, sp), "centre": 1.0, "from": "stereo_spread"}
    rho = 10 ** (float(side_db) / 10)
    if v <= 2:                                            # two oscillators panned apart, nothing in the centre
        r = math.sqrt(rho)
        return {"pan": round(min(1.0, 2 * r / (1 + r)), 4), "centre": 1.0, "target_side_db": round(float(side_db), 1)}
    b = float(params["unison_blend"])
    a, c = b / (1 + 2 * b), 1.0 / (1 + 2 * b)

    def ratio(p_, c_):
        return 2 * a * a * (p_ / 2) ** 2 / (c_ * c_ + 2 * a * a * (1 - p_ / 2) ** 2)
    if ratio(1.0, c) < rho:                               # out of reach with the centre at its share: turn it down
        c2 = math.sqrt(max(0.0, a * a / 2 * (1 / rho - 1)))
        return {"pan": 1.0, "centre": round(c2 / c, 4), "target_side_db": round(float(side_db), 1)}
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ratio(mid, c) < rho else (lo, mid)
    return {"pan": round((lo + hi) / 2, 4), "centre": 1.0, "target_side_db": round(float(side_db), 1)}


def triple_osc_element(params: dict, cycle: Path, sub_octave: bool, gain: float = 1.0):
    """<instrument name="tripleoscillator"> for a fitted patch. The oscillator's wave (drive before
    the filter and the sub oscillator baked in) is the user wave of every oscillator; unison is spread
    over the three oscillators, each tuned differently left and right for 5 / 7 voices."""
    import xml.etree.ElementTree as ET
    v = int(params["voices"])
    d = float(params["detune_cents"])
    b = float(params["unison_blend"])
    sdc = float(params.get("stereo_detune_cents") or 0.0)
    sp = float(params.get("stereo_spread") or 0.0)
    pans = [0.0, 0.0, 0.0]
    W = lmms_width(params)
    if W is not None and float(W.get("centre", 1.0)) < 0.5:
        W = None             # a part wider than three panned oscillators can be (side near or over mid): the old decorrelated mapping
    pw = 100.0 * (W["pan"] if W else sp)
    if v == 1 and sdc > 0 and sp > 0:                  # the doubled single voice: two oscillators, panned apart
        vols, fine, pans = [0.5, 0.5, 0.0], [(-sdc, -sdc), (sdc, sdc), (0, 0)], [-pw, pw, 0.0]
    elif v == 1:
        vols, fine = [1.0, 0.0, 0.0], [(0, 0), (0, 0), (0, 0)]
    elif v == 2:
        vols, fine, pans = [0.5, 0.5, 0.0], [(-d, -d), (d, d), (0, 0)], [-pw, pw, 0.0]
    elif v == 3 and (sp < 0.02 or W is None):
        w = np.array([b, 1.0, b])
        vols, fine, pans = list(w / w.sum()), [(-d, -d), (0, 0), (d, d)], [-100.0 * sp, 0.0, 100.0 * sp]
    elif sp < 0.02:                                    # 5 / 7 voices on a mono part: three, nothing differs left to right
        w = np.array([b, 1.0, b])
        vols, fine = list(w / w.sum()), [(-d, -d), (0, 0), (d, d)]
    elif W is None:                                    # 5 / 7 voices on a very wide part -> six: three pairs, left and right tuned apart
        w = np.array([b, (1 + b) / 2, 1.0])
        vols, fine = list(w / w.sum()), [(-d, d), (-0.55 * d, 0.55 * d), (-0.12 * d, 0.12 * d)]
    else:                                              # a wide unison: three oscillators, the outer two panned so LMMS has the part's width
        w = np.array([b, 1.0, b])
        w = w / w.sum()
        w[1] *= float(W.get("centre", 1.0)) if W else 1.0
        u = np.linspace(-1, 1, v)
        de = d * (float(np.sqrt(np.mean(u[u != 0] ** 2))) if v > 3 else 1.0)    # the voices' spread in one pair of oscillators
        vols, fine, pans = list(w), [(-de, -de), (0, 0), (de, de)], [-pw, 0.0, pw]
    wave = [7, 7, 7]
    user = [Path(cycle).absolute().as_posix()] * 3
    noise = float(params["noise_db"])
    if noise > -45.0 and v <= 2:
        vols[2], wave[2], user[2] = 10 ** (noise / 20.0), 6, ""
    a = {}
    for i in range(3):
        a[f"vol{i}"] = _f(min(200.0, 100.0 * vols[i] * gain), 2)
        a[f"pan{i}"] = _f(pans[i], 1)
        a[f"coarse{i}"] = "-12" if (sub_octave and wave[i] == 7) else "0"
        a[f"finel{i}"] = _f(max(-100.0, min(100.0, fine[i][0])), 1)
        a[f"finer{i}"] = _f(max(-100.0, min(100.0, fine[i][1])), 1)
        a[f"phoffset{i}"] = str((i * 137) % 360)
        # width comes from the pans (measured); only the very wide fallback decorrelates left and right by a phase offset
        a[f"stphdetun{i}"] = str((i * 61) % 360) if (v > 2 and sp >= 0.02 and W is None) else "0"
        a[f"wavetype{i}"] = str(wave[i])
        a[f"modalgo{i + 1}"] = "2"
        a[f"userwavefile{i}"] = user[i]
    inst = ET.Element("instrument", {"name": "tripleoscillator"})
    ET.SubElement(inst, "tripleoscillator", a)
    return inst


LMMS_FTYPE = {"lp12": "0", "lp24": "7", "bp12": "2", "hp12": "1"}     # BasicFilters.h: LowPass, DoubleLowPass, BandPass_CSG, HiPass


ENGINES = ("tripleoscillator",)          # "zynaddsubfx" on request: see zyn_element (LMMS 1.2.2 ignored its filter values)


def lmms_track(params: dict, folder: Path, name: str, level: float = 1.0, vol_id: int | None = None,
               engine: str = "tripleoscillator", cycle: Path | None = None):
    """(<track> element without its patterns, notes: what LMMS cannot do) for a fitted patch.
    Chain in LMMS: TripleOscillator (user wave = cycle.wav) with LMMS's filter + envelopes, or
    ZynAddSubFX (engine="zynaddsubfx": its own unison, filter, key tracking, pitch envelope) -> track
    volume (the pump automation drives it) -> Waveshaper (our drive after the amp) -> ReverbSC ->
    Amplifier (the level). `level` is the linear gain that puts the part where it sits in the song."""
    import xml.etree.ElementTree as ET
    from ..remake import lmms_instruments as li
    folder = Path(folder)
    cyc = Path(cycle) if cycle is not None else folder / "cycle.wav"
    import soundfile as sf
    sub_oct = sf.info(str(cyc)).frames > 3000
    post = float(params["post_mix"]) > 0.05 and float(params["post_drive_db"]) > 1.0
    rev = float(params["reverb_db"]) > -40.0
    missing = []
    tr = ET.Element("track", {"type": "0", "name": name, "muted": "0", "solo": "0"})
    it = ET.SubElement(tr, "instrumenttrack", {"pan": "0", "pitch": "0", "pitchrange": "1", "fxch": "0", "basenote": "57",
                                               "usemasterpitch": "1"})
    use_fx = post or rev
    zyn = engine == "zynaddsubfx"
    amp_vol = min(200.0, 100.0 * level)                       # the Amplifier at the end of the chain (when there is one)
    rest = (100.0 * level) / max(amp_vol, 1e-6)               # what it could not take
    if use_fx:
        track_vol = 100.0 if post else min(200.0, 100.0 * rest)      # before a shaper the level must stay where the patch put it
        inst_gain = 1.0
    else:
        track_vol = min(200.0, 100.0 * level)
        inst_gain = (100.0 * level) / max(track_vol, 1e-6)
    if vol_id is None:
        it.set("vol", _f(track_vol, 2))
    else:
        ET.SubElement(it, "vol", {"value": _f(track_vol, 2), "id": str(vol_id), "scale_type": "linear"})
    cut = float(params["cutoff_hz"])
    filt_on = params["filter"] != "lp12" or cut < 13500.0 or float(params["resonance"]) > 0.9 or abs(float(params["filter_env_oct"])) > 0.05
    if zyn:
        it.set("basenote", "45")          # measured: LMMS 1.2.2 plays ZynAddSubFX an octave under the key at base note 57
        zi, znotes = zyn_element(params, cyc)
        it.append(zi)
        missing += znotes
        it.append(li.eldata())
    else:
        it.append(triple_osc_element(params, cyc, sub_oct, inst_gain))
        el = li.patch_envelopes(lmms_patch(params))
        if filt_on:
            el.set("ftype", LMMS_FTYPE[params["filter"]])
            el.set("fwet", "1")
            el.set("fcut", _f(min(14000.0, max(1.0, cut)), 1))
            el.set("fres", _f(min(10.0, max(0.01, float(params["resonance"]))), 2))
        it.append(el)
    fx = ET.SubElement(it, "fxchain", {"numofeffects": "0", "enabled": "1" if use_fx else "0"})
    n_fx = 0

    def effect(name_: str, wet: float = 1.0):
        return ET.SubElement(fx, "effect", {"name": name_, "on": "1", "wet": _f(wet, 3), "gate": "0", "autoquit": "1",
                                            "autoquit_numerator": "4", "autoquit_denominator": "4", "syncmode": "0"})
    if post:
        e = effect("waveshaper")
        curve = shaper_curve(params["dist"], float(params["post_drive_db"]), float(params["post_mix"]))
        ET.SubElement(e, "waveshapercontrols", {"inputGain": "1", "outputGain": _f(rest, 3), "clipInput": "0",
                                                "waveShape": base64.b64encode(struct.pack("<200f", *curve)).decode("ascii")})
        ET.SubElement(e, "key")
        n_fx += 1
    if rev:
        wet = 10 ** (float(params["reverb_db"]) / 20)
        e = effect("reverbsc", wet=min(1.0, wet / (1 + wet)))
        size = min(0.98, max(0.3, 0.85 + 0.1 * math.log2(max(float(params["reverb_s"]), 0.05) / 1.5)))
        ET.SubElement(e, "ReverbSCControls", {"input_gain": "0", "size": _f(size, 3), "color": "10000", "output_gain": "0"})
        ET.SubElement(e, "key")
        n_fx += 1
        missing.append("reverb: ReverbSC stands in for our plain decaying reverb (size set from the decay time by a rule of thumb, not matched)")
    if use_fx:
        e = effect("amplifier")
        ET.SubElement(e, "AmplifierControls", {"volume": _f(amp_vol, 2), "pan": "0", "left": "100", "right": "100"})
        ET.SubElement(e, "key")
        n_fx += 1
    fx.set("numofeffects", str(n_fx))
    if zyn:
        if post:
            missing.append("the level going into the Waveshaper is ZynAddSubFX's own, not the patch's: the drive after the amp is approximate")
        return tr, missing
    if abs(float(params["pitch_env_st"])) > 0.3:
        missing.append(f"pitch envelope ({params['pitch_env_st']:+.1f} st over {params['pitch_env_ms']:.0f} ms): TripleOscillator has none")
    if float(params["keytrack"]) > 0.15 and filt_on:
        missing.append(f"filter key tracking ({round(100 * float(params['keytrack']))}%): LMMS's filter does not follow the note; the cutoff is right at {note_name(hz_to_midi(params['ref_hz']))}")
    if int(params["voices"]) > 1 and float(params["pre_mix"]) > 0.05:
        missing.append("drive before the filter is baked into each voice's wave: the voices are shaped one by one, not as their sum")
    if int(params["voices"]) > 3:
        missing.append(f"{params['voices']} unison voices become 3 (one per oscillator" + ("; the outer two panned to the part's width)"
                       if float(params.get("stereo_spread") or 0.0) >= 0.02 else "; the part is mono)"))
    if float(params["noise_db"]) > -45 and int(params["voices"]) > 2:
        missing.append("the noise layer: all three oscillators are taken by the unison")
    return tr, missing


def octave_cycles(folder: Path) -> list[dict]:
    """The per-octave cycles a fit wrote (fit.json made.cycles): [{"file", "keys": [lo, hi], ...}]."""
    try:
        fit = json.loads((Path(folder) / "fit.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [c for c in ((fit.get("made") or {}).get("cycles") or []) if (Path(folder) / c["file"]).is_file()]


def lmms_tracks(params: dict, folder: Path, name: str, notes: list[dict], level: float = 1.0, vol_id: int | None = None,
                engine: str = "tripleoscillator") -> list[tuple]:
    """For a song's wiring: [(<track> element, the notes it plays), ...], one TripleOscillator track per
    octave of keys on that octave's own band-limited cycle (cycles/, fit.json made.cycles) so every
    note keeps every partial LMMS can play without aliasing; one track on cycle.wav when the fit wrote
    no per-octave cycles, or for a pumping part (one volume to automate). notes need "midi"."""
    cyc = octave_cycles(folder) if (not params.get("pump") and engine == "tripleoscillator") else []
    out = []
    if cyc:
        for c in cyc:
            ns = [n for n in notes if c["keys"][0] <= int(n["midi"]) <= c["keys"][1]]
            if ns:
                tr, _ = lmms_track(params, folder, f"{name} keys {c['keys'][0]}-{c['keys'][1]}", level, vol_id, engine,
                                   cycle=Path(folder) / c["file"])
                out.append((tr, ns))
        lost = [n for n in notes if not any(c["keys"][0] <= int(n["midi"]) <= c["keys"][1] for c in cyc)]
        if lost:                                   # keys the fit never played: the one cycle (cut for its own top note)
            tr, _ = lmms_track(params, folder, f"{name} other keys", level, vol_id, engine)
            out.append((tr, lost))
        return out
    tr, _ = lmms_track(params, folder, name, level, vol_id, engine)
    return [(tr, list(notes))]


def lmms_project(params: dict, notes: list[dict], beats: list[float], folder: Path, name: str = "dsynth", bpm: int | None = None,
                 level: float = 1.0, engine: str = "tripleoscillator", split_octaves: bool = False) -> tuple[str, dict]:
    """A one-track LMMS project playing `notes` (seconds) with the fitted patch, on real time: the
    project's tempo is a whole BPM and every note is placed at its own second (so the render lines up
    with the song, not with LMMS's grid). The pump, if the patch has one, is a volume automation track
    following the song's beat times. Returns (xml, info)."""
    import xml.etree.ElementTree as ET
    per = float(np.median(np.diff(beats))) if len(beats) > 2 else 0.5
    bpm = int(bpm or round(60.0 / per))
    tick = lambda s: int(round(s * bpm * TPQ / 60.0))
    root = ET.Element("lmms-project", {"version": "1.0", "type": "song", "creator": "LMMS", "creatorversion": "1.2.2"})
    ET.SubElement(root, "head", {"timesig_numerator": "4", "timesig_denominator": "4", "mastervol": "100", "masterpitch": "0", "bpm": str(bpm)})
    song = ET.SubElement(root, "song")
    tc = ET.SubElement(song, "trackcontainer", {"type": "song"})
    pump = params.get("pump")
    vol_id = 1900500 if pump else None
    post = float(params["post_mix"]) > 0.05 and float(params["post_drive_db"]) > 1.0
    # one track per octave of keys, each on its own band-limited cycle (not for a pumping part: one volume to automate)
    groups = [(None, notes)]
    cyc = octave_cycles(folder) if (split_octaves and not pump and engine == "tripleoscillator") else []
    if cyc:
        groups = [(c, [n for n in notes if c["keys"][0] <= int(n["midi"]) <= c["keys"][1]]) for c in cyc]
        groups = [(c, ns) for c, ns in groups if ns]
    tr = None
    for c, ns in groups:
        nm = name if c is None else f"{name} keys {c['keys'][0]}-{c['keys'][1]}"
        tr_, missing = lmms_track(params, folder, nm, level, vol_id, engine, cycle=(Path(folder) / c["file"]) if c else None)
        tr = tr if tr is not None else tr_
        tc.append(tr_)
        pat = ET.SubElement(tr_, "pattern", {"pos": "0", "name": nm, "type": "1", "muted": "0", "steps": "16"})
        for n in ns:
            a = tick(n["t"])
            ln = max(1, tick(n["t"] + n["dur"]) - a)
            key = max(0, min(107, int(n["midi"]) - 12))
            vol = 100 if post else int(max(3, min(200, round(100.0 * 10 ** (float(n.get("db", 0.0)) / 20)))))
            ET.SubElement(pat, "note", {"pos": str(a), "len": str(ln), "key": str(key), "vol": str(vol), "pan": "0"})
    if pump and len(beats) > 2 and notes:
        base = float(tr.find("instrumenttrack").find("vol").get("value"))
        curve = np.array(pump["curve_db"])
        nb = len(curve)
        t_lo, t_hi = min(n["t"] for n in notes), max(n["t"] + n["dur"] for n in notes)
        at = ET.SubElement(tc, "track", {"type": "5", "name": f"Pump: {name} dips {round(pump['depth_db'])} dB on every beat", "muted": "0", "solo": "0"})
        ET.SubElement(at, "automationtrack")
        pts = []
        per_beat = 16
        bts = np.asarray(beats, float)
        for a, b in zip(bts[:-1], bts[1:]):
            if b < t_lo - per or a > t_hi + per:
                continue
            for j in range(per_beat):
                ph = j / per_beat
                x = ph * nb - 0.5
                i0 = int(math.floor(x)) % nb
                fr = x - math.floor(x)
                db = curve[i0] * (1 - fr) + curve[(i0 + 1) % nb] * fr
                pts.append((tick(a + ph * (b - a)), round(base * 10 ** (db / 20.0), 2)))
        pts = sorted(dict(pts).items())
        if pts:
            p0 = pts[0][0]
            ap = ET.SubElement(at, "automationpattern", {"pos": str(p0), "len": str(pts[-1][0] - p0 + 1), "name": "Pump", "prog": "1",
                                                         "tens": "1", "mute": "0"})
            for k, v in pts:
                ET.SubElement(ap, "time", {"pos": str(k - p0), "value": str(v)})
            ET.SubElement(ap, "object", {"id": str(vol_id)})
    ET.indent(root, space=" ")
    xml = '<?xml version="1.0"?>\n<!DOCTYPE lmms-project>\n' + ET.tostring(root, encoding="unicode") + "\n"
    return xml, {"engine": engine, "bpm": bpm, "notes": len(notes), "not_in_lmms": missing, "pump_automation": bool(pump),
                 "tracks": len(groups), "cycles": [c["file"] if c else "cycle.wav" for c, _ in groups]}


def _mono(path: Path, sr: int) -> np.ndarray:
    import soundfile as sf
    y, sr0 = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr0 != sr:
        import librosa
        y = librosa.resample(y, orig_sr=sr0, target_sr=sr)
    return y


def lmms_check(folder: Path, seconds: float = 30.0, engines=ENGINES) -> dict:
    """Write DIR/lmms/check_<engine>.mmp (the song's notes, the first `seconds` of them) for each LMMS
    instrument, have LMMS render it headless and compare LMMS's audio with our own render of the same
    notes. Two renders per engine: the first measures the level LMMS gives the patch, the second is
    written with the level corrected (LMMS's filters and ZynAddSubFX's gain staging are not ours)."""
    from ..remake import lmms_instruments as li
    folder = Path(folder)
    params = json.loads((folder / "params.json").read_text(encoding="utf-8"))
    nj = json.loads((folder / "notes.json").read_text(encoding="utf-8"))
    notes = nj["notes"]
    if not notes:
        return {"error": "no notes"}
    t_lo = max(0.0, min(n["t"] for n in notes))
    part = [n for n in notes if n["t"] < t_lo + seconds]
    d = folder / "lmms"
    d.mkdir(parents=True, exist_ok=True)
    exe = li.lmms_exe()
    demo = folder / "demo_song.wav"
    ours = _mono(demo, li.MSR) if demo.exists() else None
    demo_gain = 1.0
    fit = json.loads((folder / "fit.json").read_text(encoding="utf-8")) if (folder / "fit.json").exists() else {}
    demo_gain = 10 ** (float(((fit.get("made") or {}).get("demo_song") or {}).get("gain_applied_db") or 0.0) / 20)
    name = str(params.get("fit", {}).get("instrument", "dsynth"))
    out = {"span_s": [round(t_lo, 2), round(t_lo + seconds, 2)], "lmms": str(exe) if exe else None, "pids": []}
    variants = [(eng, eng, False) for eng in engines]
    if "tripleoscillator" in engines and octave_cycles(folder) and not params.get("pump"):
        variants.append(("tripleoscillator-octaves", "tripleoscillator", True))
    for key, eng, split in variants:
        level = 10 ** (float(params.get("level_db") or 0.0) / 20) * demo_gain
        info = {}
        first = None
        mmp = d / f"check_{key}.mmp"
        wav = d / f"check_{key}.wav"
        for attempt in range(2):
            xml, info = lmms_project(params, part, nj.get("beats") or [], folder, name=name, level=level, engine=eng, split_octaves=split)
            tmp = mmp.with_suffix(".mmp.tmp")
            tmp.write_text(xml, encoding="utf-8", newline="\n")
            os.replace(tmp, mmp)
            info["mmp"] = str(mmp)
            if exe is None:
                info.update(rendered=False, why="lmms.exe not found")
                break
            if wav.exists():
                wav.unlink()
            t0 = time.monotonic()
            code = li.run_lmms(["render", str(mmp), "-o", str(wav), "-f", "wav"], d, 600.0, exe)
            out["pids"] += list(li.PIDS)[-1:]
            info.update(rendered=wav.exists(), exit=code, render_seconds=round(time.monotonic() - t0, 1), level=round(level, 4))
            if not wav.exists() or ours is None:
                break
            a = _mono(wav, li.MSR)
            n = min(len(a), len(ours), int((t_lo + seconds) * li.MSR))
            if n < li.MSR or float(np.abs(a[:n]).max()) < 1e-5:
                info["silent"] = True
                break
            mask = li.note_mask([{"start": x["t"], "end": x["t"] + x["dur"]} for x in part], n // li.HOP + 1)
            sc = li.score(a[:n], ours[:n], mask)
            info["lmms_vs_ours"] = sc
            info["wav"] = str(wav)
            # width: LMMS's side level against the part's measured one (the pans are set by a model that treats
            # detuned oscillators as uncorrelated; one measured correction, kept in params.json for the song's track)
            got = _side_db(wav, t_lo, t_lo + seconds)
            target = (params.get("fit") or {}).get("side_db")
            W = lmms_width(params)
            info["width"] = {"lmms_side_db": got, "target_side_db": target, "ours_side_db": _side_db(demo, t_lo, t_lo + seconds) if demo.exists() else None,
                             "pans": W}
            redo_w = False
            if attempt == 0 and W is not None and float(W.get("centre", 1.0)) >= 0.5 and target is not None and got is not None \
                    and abs(got - float(target)) > 1.0 \
                    and not split and not params.get("lmms_width"):
                model = lmms_width(dict(params, lmms_width=None))
                k = 10 ** ((got - float(model.get("target_side_db", target))) / 10)          # measured / modelled side ratio
                want = 10 * math.log10(10 ** (float(target) / 10) / max(k, 1e-6))
                W2 = lmms_width(dict(params, lmms_width=None, fit=dict(params.get("fit") or {}, side_db=want)))
                params["lmms_width"] = dict(W2, measured_side_db_at_first=got, target_side_db=round(float(target), 1),
                                            how="the model's pans corrected once by LMMS's own render (lmms_check)")
                _write_json(folder / "params.json", params)
                redo_w = True
            g = float(sc.get("gain") or 1.0)
            redo_g = attempt == 0 and abs(20 * math.log10(max(g, 1e-6))) > 0.7
            if redo_g:
                first = round(20 * math.log10(g), 2)
                level *= g
            if redo_g or redo_w:
                info["level_correction_db"] = first
                continue
            if attempt == 1 and first is not None:
                info["level_correction_db"] = first
            break
        out[key] = info
    return out


def _side_db(wav: Path, t0: float, t1: float) -> float | None:
    """Side against mid (dB) of a stereo file between t0 and t1 seconds."""
    import soundfile as sf
    try:
        y, sr = sf.read(str(wav), dtype="float64", always_2d=True)
    except (OSError, RuntimeError):
        return None
    y = y[int(t0 * sr): int(t1 * sr)]
    if y.shape[1] < 2 or not len(y):
        return None
    m, s = (y[:, 0] + y[:, 1]) / 2, (y[:, 0] - y[:, 1]) / 2
    return round(10 * math.log10((float((s ** 2).mean()) + 1e-20) / (float((m ** 2).mean()) + 1e-20)), 1)


# ------------------------------------------------------------------------------------------ ZynAddSubFX

def _zyn_dt(ms: float) -> int:
    """Envelope time -> ZynAddSubFX's 0..127 (EnvelopeParams: ms = (2^(12 v / 127) - 1) * 10)."""
    return int(max(0, min(127, round(127.0 / 12.0 * math.log2(max(ms, 0.0) / 10.0 + 1.0)))))


def cycle_harmonics(cycle: Path, count: int = 128) -> tuple[np.ndarray, bool]:
    """(levels in dB under the strongest of the first `count` harmonics of the table, sub-octave table?)."""
    import soundfile as sf
    x, _ = sf.read(str(cycle), dtype="float64", always_2d=True)
    x = x[:, 0]
    S = np.abs(np.fft.rfft(x))[1:count + 1]
    S = S / (S.max() or 1.0)
    return 20 * np.log10(S + 1e-9), len(x) > 3000


def zyn_element(params: dict, cycle: Path):
    """<instrument name="zynaddsubfx"> (LMMS 1.2.2 ships ZynAddSubFX 2.4) for a fitted patch: one
    ADsynth voice whose oscillator is the fitted cycle as harmonic levels (drive before the filter and
    the sub oscillator baked in, as in cycle.wav), unison, the global filter with its envelope and key
    tracking, the amp envelope and the pitch envelope. A second voice is white noise when the patch has
    a noise layer. Parameter laws are ZynAddSubFX's own (EnvelopeParams, FilterParams, ADnoteParameters)."""
    import xml.etree.ElementTree as ET
    p = params
    db, sub_oct = cycle_harmonics(cycle)

    def par(parent, name, value):
        ET.SubElement(parent, "par", {"name": name, "value": str(int(round(value)))})

    def flag(parent, name, on):
        ET.SubElement(parent, "par_bool", {"name": name, "value": "yes" if on else "no"})

    def env(parent, tag, **kw):
        e = ET.SubElement(parent, tag)
        flag(e, "free_mode", False)
        par(e, "env_points", kw.pop("points"))
        par(e, "env_sustain", kw.pop("sus"))
        par(e, "env_stretch", 0)
        flag(e, "forced_release", kw.pop("forced", True))
        flag(e, "linear_envelope", False)
        for k in ("A_dt", "D_dt", "R_dt", "A_val", "D_val", "S_val", "R_val"):
            par(e, k, kw.get(k, 64))
        return e

    inst = ET.Element("instrument", {"name": "zynaddsubfx"})
    z = ET.SubElement(inst, "zynaddsubfx", {"rescenterfreq": "64", "forwardmidicc": "0", "filterfreq": "64", "modifiedcontrollers": "",
                                            "portamento": "0", "resbandwidth": "64", "filterq": "64", "bandwidth": "64", "fmgain": "127"})
    data = ET.SubElement(z, "ZynAddSubFX-data", {"version-major": "2", "version-minor": "4", "version-revision": "1",
                                                 "ZynAddSubFX-author": "Nasca Octavian Paul"})
    base = ET.SubElement(data, "BASE_PARAMETERS")
    for k, v in (("max_midi_parts", 16), ("max_kit_items_per_instrument", 16), ("max_system_effects", 4), ("max_insertion_effects", 8),
                 ("max_instrument_effects", 3), ("max_addsynth_voices", 8)):
        par(base, k, v)
    master = ET.SubElement(data, "MASTER")
    par(master, "volume", 80)
    par(master, "key_shift", 64)
    part = ET.SubElement(master, "PART", {"id": "0"})
    flag(part, "enabled", True)
    par(part, "volume", 96)
    par(part, "panning", 64)
    par(part, "min_key", 0)
    par(part, "max_key", 127)
    par(part, "key_shift", 64)
    par(part, "rcv_chn", 0)
    par(part, "velocity_sensing", 64)
    par(part, "velocity_offset", 64)
    flag(part, "note_on", True)
    flag(part, "poly_mode", True)
    par(part, "legato_mode", 0)
    par(part, "key_limit", 15)
    ins = ET.SubElement(part, "INSTRUMENT")
    kit = ET.SubElement(ins, "INSTRUMENT_KIT")
    par(kit, "kit_mode", 0)
    flag(kit, "drum_mode", False)
    item = ET.SubElement(kit, "INSTRUMENT_KIT_ITEM", {"id": "0"})
    flag(item, "enabled", True)
    flag(item, "muted", False)
    par(item, "min_key", 0)
    par(item, "max_key", 127)
    par(item, "send_to_instrument_effect", 0)
    flag(item, "add_enabled", True)
    ad = ET.SubElement(item, "ADD_SYNTH_PARAMETERS")
    flag(ad, "stereo", True)
    amp = ET.SubElement(ad, "AMPLITUDE_PARAMETERS")
    par(amp, "volume", 90)
    par(amp, "panning", 64)
    par(amp, "velocity_sensing", 64)
    par(amp, "punch_strength", 0)
    s_db = 20 * math.log10(max(float(p["sustain"]), 0.01))
    env(amp, "AMPLITUDE_ENVELOPE", points=4, sus=2, A_dt=_zyn_dt(float(p["attack_ms"])), D_dt=_zyn_dt(float(p["decay_ms"]) / 2.0),
        R_dt=_zyn_dt(float(p["release_ms"])), S_val=max(0, min(127, 127 * (1 + s_db / 40.0))))
    fr = ET.SubElement(ad, "FREQUENCY_PARAMETERS")
    par(fr, "detune", 8192)
    par(fr, "coarse_detune", 15 * 1024 if sub_oct else 0)     # octave -1 is stored as 15
    par(fr, "detune_type", 1)
    st = float(p["pitch_env_st"])
    a_val = 64 + math.copysign(64.0 / 6.0 * math.log2(abs(st) + 1.0), st) if abs(st) > 0.05 else 64
    env(fr, "FREQUENCY_ENVELOPE", points=3, sus=1, forced=False, A_dt=_zyn_dt(float(p["pitch_env_ms"]) / 2.0), R_dt=60,
        A_val=max(0, min(127, a_val)), R_val=64)
    fl = ET.SubElement(ad, "FILTER_PARAMETERS")
    par(fl, "velocity_sensing_amplitude", 0)
    par(fl, "velocity_sensing", 64)
    f = ET.SubElement(fl, "FILTER")
    kt = float(os.environ.get("REA_AUDIO_ZYN_KEYTRACK", "0")) * min(0.98, max(0.0, float(p["keytrack"])))
    x = math.log2(max(float(p["cutoff_hz"]), 20.0) / 1000.0) - kt * math.log2(float(p["ref_hz"]) / 440.0)
    ztype = {"lp12": 2, "lp24": 2, "bp12": 4, "hp12": 3}[p["filter"]]
    par(f, "category", 0)
    par(f, "type", ztype)
    par(f, "freq", max(0, min(127, 64 * (x / 5.0 + 1.0))))
    par(f, "q", max(0, min(127, 127 * math.sqrt(max(0.0, math.log(float(p["resonance"]) + 0.9) / math.log(1000.0))))))
    par(f, "stages", 1 if p["filter"] == "lp24" else 0)
    par(f, "freq_track", 64 + 64 * kt)
    par(f, "gain", 64)
    eo = max(-6.0, min(5.9, float(p["filter_env_oct"])))
    ev = max(0, min(127, 64 + 64 * eo / 6.0))
    env(fl, "FILTER_ENVELOPE", points=4, sus=2, A_dt=0, D_dt=_zyn_dt(float(p["filter_env_ms"]) / 2.0), R_dt=_zyn_dt(float(p["release_ms"])),
        A_val=ev, D_val=ev, S_val=64, R_val=64)
    res = ET.SubElement(ad, "RESONANCE")
    flag(res, "enabled", False)
    v = int(p["voices"])
    vo = ET.SubElement(ad, "VOICE", {"id": "0"})
    flag(vo, "enabled", True)
    par(vo, "type", 0)
    par(vo, "delay", 0)
    flag(vo, "resonance", False)
    par(vo, "ext_oscil", -1)
    par(vo, "ext_fm_oscil", -1)
    par(vo, "oscil_phase", 64)
    par(vo, "oscil_fm_phase", 64)
    flag(vo, "filter_enabled", False)
    flag(vo, "filter_bypass", False)
    par(vo, "fm_enabled", 0)
    par(vo, "unison_size", max(1, v))
    spread = 2.0 * float(p["detune_cents"]) if v > 1 else 0.0       # ours: +- detune; Zyn: the whole spread, (2 v / 127)^2 * 50 cents
    par(vo, "unison_frequency_spread", max(0, min(127, 127.0 / 2.0 * math.sqrt(spread / 50.0))))
    par(vo, "unison_stereo_spread", max(0, min(127, 127 * float(p.get("stereo_spread") or 0.0))))
    par(vo, "unison_vibratto", 0)
    par(vo, "unison_vibratto_speed", 64)
    par(vo, "unison_invert_phase", 0)
    osc = ET.SubElement(vo, "OSCIL")
    par(osc, "harmonic_mag_type", 2)                                  # -60 dB scale: level = -60 * (1 - (mag - 64) / 64) dB
    par(osc, "base_function", 0)
    par(osc, "base_function_par", 64)
    par(osc, "wave_shaping", 64)
    par(osc, "wave_shaping_function", 0)
    par(osc, "filter_type", 0)
    par(osc, "rand", 0)
    hs = ET.SubElement(osc, "HARMONICS")
    for i, d in enumerate(db):
        if d > -58.0:
            h = ET.SubElement(hs, "HARMONIC", {"id": str(i + 1)})
            par(h, "mag", max(65, min(127, 64 + 64 * (1 + d / 60.0))))
            par(h, "phase", 64)
    va = ET.SubElement(vo, "AMPLITUDE_PARAMETERS")
    par(va, "panning", 64)
    par(va, "volume", 100)
    flag(va, "volume_minus", False)
    par(va, "velocity_sensing", 127)
    flag(va, "amp_envelope_enabled", False)
    flag(va, "amp_lfo_enabled", False)
    vf = ET.SubElement(vo, "FREQUENCY_PARAMETERS")
    flag(vf, "fixed_freq", False)
    par(vf, "detune", 8192)
    par(vf, "coarse_detune", 0)
    par(vf, "detune_type", 0)
    flag(vf, "freq_envelope_enabled", False)
    flag(vf, "freq_lfo_enabled", False)
    notes = []
    noise = float(p["noise_db"])
    if noise > -45.0:
        vn = ET.SubElement(ad, "VOICE", {"id": "1"})
        flag(vn, "enabled", True)
        par(vn, "type", 1)                                            # white noise
        flag(vn, "filter_enabled", False)
        na = ET.SubElement(vn, "AMPLITUDE_PARAMETERS")
        par(na, "panning", 64)
        par(na, "volume", max(0, min(127, 127 * (1 + noise / 60.0))))  # voice volume: -60 dB * (1 - v / 127)
        par(na, "velocity_sensing", 127)
        flag(na, "amp_envelope_enabled", False)
        notes.append("the noise layer's level follows ZynAddSubFX's voice-volume law (60 dB over the knob), not matched by ear")
    flag(item, "sub_enabled", False)
    flag(item, "pad_enabled", False)
    notes.append("the oscillator's harmonics carry their levels only (all in sine phase): the wave's shape on a scope differs, its spectrum does not")
    notes.append("the amp decay is a straight line in dB (ZynAddSubFX), ours is exponential towards the sustain level")
    if v > 1 and float(p["pre_mix"]) > 0.05:
        notes.append("drive before the filter is baked into each voice's wave: the voices are shaped one by one, not as their sum")
    return inst, notes


# ------------------------------------------------------------------------------------------ judging

def _eval_module():
    import importlib.util
    from .. import config
    p = config.ROOT / "scripts" / "eval_recreation.py"
    spec = importlib.util.spec_from_file_location("eval_recreation", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def judge(folder: Path) -> dict:
    """Score the rebuild, before and after, with judges that were not its objective:
    - sample: scripts/eval_recreation.metrics against the lab's cut sample (sample.wav). BEFORE = the
      lab's recreated.wav (fitted to that very sample); AFTER = one note of our patch at the sample's
      pitch (judge_note.wav; needs the torch env). The sample carries its moment's bleed, so this judge
      favours whatever was fitted to it.
    - stem: lmms_instruments.score of the whole demo against the separated stem over the frames where
      the notes sound. BEFORE = what the LMMS audition measured for each way of making the sound
      (work/lmms_sounds.json: sample / synth / synth-sample).
    - ear: rea_audio.ear.compare, when that module exists."""
    from ..remake import lmms_instruments as li
    folder = Path(folder)
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    params = json.loads((folder / "params.json").read_text(encoding="utf-8"))
    nj = json.loads((folder / "notes.json").read_text(encoding="utf-8"))
    out = Path(job["out"])
    res: dict = {}
    ev = _eval_module()
    demo = folder / "demo_song.wav"
    sample = Path(job["sample"])
    inst_dir = sample.parent
    f0 = float(job.get("pitch_hz") or params["ref_hz"])
    if sample.is_file():
        s = ev._load(sample)
        before = inst_dir / "recreated.wav"
        if before.is_file():
            res["sample_before"] = ev.metrics(s, ev._load(before), f0)
        # AFTER = one note of the patch at the sample's own pitch, held like the part's notes (a pumping
        # part: held through one beat of its pump, starting on the beat as the lab's stacked hit does)
        try:
            pitch = ev._comb_f0(ev._from_attack(s), f0) or f0
            secs = len(s) / ev.SR
            durs = sorted(n["dur"] for n in nj["notes"]) or [0.2]
            pump = bool(params.get("pump"))
            beats = nj.get("beats") or []
            per = float(np.median(np.diff(beats))) if len(beats) > 2 else 0.5
            one = {"notes": [{"t": 0.02, "dur": secs if pump else float(min(durs[len(durs) // 2], max(0.05, secs - 0.03))), "hz": float(pitch),
                              "held": 2.0 if pump else 0.0}],
                   "beats": [0.02 + k * per for k in range(-2, 12)] if pump else []}
            _write_json(folder / "judge_note.json", one)
            render_file(folder / "params.json", folder / "judge_note.json", folder / "judge_note.wav", seconds=secs + 0.15)
            res["sample_after"] = ev.metrics(s, ev._load(folder / "judge_note.wav"), f0)
        except Exception as e:
            res["sample_after"] = {"error": f"{type(e).__name__}: {e}"}
        at = job.get("best_hit_at_s")
        if demo.is_file() and at is not None:
            d = ev._load(demo)
            # the same judge on our demo where the lab's best hit sits in the song (other notes can be sounding there,
            # and the note there need not be the stacked sample's pitch): context, not the headline
            a = max(0, int((float(at) - 0.03) * ev.SR))
            cut = d[a: a + len(s) + int(0.05 * ev.SR)]
            if len(cut) > 0.5 * len(s) and float(np.abs(cut).max()) > 1e-4:
                res["sample_after_in_song"] = ev.metrics(s, cut, f0)
    stem = li.stem_audio(out, Path(job["stem"]).stem)
    if stem is not None and demo.is_file():
        y = _mono(demo, li.MSR)
        frames = min(len(y), len(stem)) // li.HOP + 1
        mask = li.note_mask([{"start": n["t"], "end": n["t"] + n["dur"]} for n in nj["notes"]], frames)
        res["stem_after"] = li.score(y, stem, mask)
        snd = (json.loads((out / "work" / "lmms_sounds.json").read_text(encoding="utf-8")) if (out / "work" / "lmms_sounds.json").is_file() else {})
        sc = ((snd.get("sounds") or {}).get(job["id"]) or {})
        if sc:
            res["stem_before"] = {"chosen": sc.get("how"), **{k: {m: v.get(m) for m in ("mel_db", "onset_f", "env_r")} for k, v in (sc.get("scores") or {}).items()}}
    res["fit_loss_db"] = params.get("fit", {}).get("loss_db")
    try:
        from .. import ear  # noqa: F401  (another module, may not exist yet)
        res["ear"] = _ear(ear, folder, job, out)
    except ImportError:
        res["ear"] = None
    except Exception as e:
        res["ear"] = {"error": f"{type(e).__name__}: {e}"}
    return res


OLD_TRACK_WORDS = {"reverse bass": "Pumping bass", "sub bass": "Sub bass", "bass": "_Bass", "lead": "Melody", "screech": "Screech"}
LMMS_EVAL = Path("D:/cache/tmp/lmms-eval")


def _ear(ear, folder: Path, job: dict, out: Path):
    """rea_audio.ear.compare (0-100, the listener-shaped judge) for our demo and for what came before:
    the lab's cut sample and its old patch note, each played on the instrument's own hits (ear.place),
    and the old LMMS track render when one is on disk."""
    import soundfile as sf
    ref, ctx = ear.reference_for(out, job["id"])
    if job.get("clean_stem") and Path(job["clean_stem"]).exists():
        ref = dict(ref, clean=job["clean_stem"])
    dur = sf.info(job["stem"]).duration

    def brief(r: dict) -> dict:
        return {"score": r.get("score"), "verdict": r.get("verdict"), "errs": r.get("errs"), "words": r.get("words")}
    got = {}
    demo = folder / "demo_song.wav"
    if demo.is_file():
        got["after: dsynth demo"] = brief(ear.compare(str(demo), ref, dict(ctx)))
    span = None
    for eng in ENGINES:
        lm = folder / "lmms" / f"check_{eng}.wav"
        if lm.is_file():
            span = [0.0, sf.info(str(lm)).duration - 1.0]
            got[f"after: dsynth in LMMS ({eng})"] = brief(ear.compare(str(lm), ref, dict(ctx, span=span)))
    if span and demo.is_file():
        got["after: dsynth demo, same stretch"] = brief(ear.compare(str(demo), ref, dict(ctx, span=span)))
    inst_dir = Path(job["sample"]).parent
    for label, name in (("before: sample cut from the song, on the hits", "sample.wav"), ("before: old patch note as a sample, on the hits", "recreated.wav")):
        f = inst_dir / name
        if f.is_file():
            try:
                cand = (ear.place(str(f), ctx["hits"], dur, job.get("pitch_hz"), ctx.get("pitched", True)), 44100)
                got[label] = brief(ear.compare(cand, ref, dict(ctx)))
            except Exception as e:
                got[label] = {"error": f"{type(e).__name__}: {e}"}
    word = OLD_TRACK_WORDS.get(job.get("role") or "")
    old = sorted((LMMS_EVAL / job["slug"] / "compare" / "after").glob(f"job*/tracks/*{word}*.wav")) if word else []
    if old:
        try:
            track = json.loads((out / "track.json").read_text(encoding="utf-8"))
            got[f"before: old LMMS track ({old[0].name})"] = brief(ear.compare(str(old[0]), ref, dict(ctx, warp=ear.lmms_warp(track))))
        except Exception as e:
            got["before: old LMMS track"] = {"error": f"{type(e).__name__}: {e}"}
    return got


# ------------------------------------------------------------------------------------------ CLI

def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m rea_audio.dsynth.pitched", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="fit one instrument of a breakdown")
    f.add_argument("out")
    f.add_argument("inst")
    f.add_argument("--dest", default=None)
    f.add_argument("--quick", action="store_true")
    f.add_argument("--no-lmms", action="store_true")
    f.add_argument("--set", action="append", default=[], help="cfg key=value (JSON value)")
    r = sub.add_parser("render", help="render notes with a fitted patch")
    r.add_argument("params")
    r.add_argument("notes")
    r.add_argument("wav")
    r.add_argument("--seconds", type=float, default=None)
    pr = sub.add_parser("products", help="rewrite DIR's renders / multisample / LMMS check / scores from its params.json")
    pr.add_argument("dir")
    l = sub.add_parser("lmms", help="write DIR/lmms/check.mmp and render it with LMMS")
    l.add_argument("dir")
    j = sub.add_parser("judge", help="score DIR against the sample and the stem")
    j.add_argument("dir")
    a = ap.parse_args(argv)
    if a.cmd == "fit":
        cfg = {}
        for kv in a.set:
            k, v = kv.split("=", 1)
            cfg[k] = json.loads(v)
        rep = fit_instrument(Path(a.out), a.inst, a.dest, cfg, a.quick, lmms=not a.no_lmms)
    elif a.cmd == "render":
        rep = {"wav": str(render_file(Path(a.params), Path(a.notes), Path(a.wav), a.seconds))}
    elif a.cmd == "products":
        rep = refresh(Path(a.dir))
    elif a.cmd == "lmms":
        rep = lmms_check(Path(a.dir))
    else:
        rep = judge(Path(a.dir))
    print(json.dumps(rep, indent=1, default=_json_default))
    return 0


if __name__ == "__main__":
    sys.exit(main())
