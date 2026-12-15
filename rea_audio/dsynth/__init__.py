"""Differentiable synths: rebuild an instrument by analysis-by-synthesis, in torch, on the GPU.

    pitched.py   leads, basses, pads, plucks: oscillators + unison + filter + envelopes + distortion,
                 fitted jointly to many note instances cut from a stem (see its docstring)
    drums.py     kicks, snares, hats (another module of the same package)
    dsp.py       the torch DSP both share (STFT, losses, wavetable oscillator, filters, shapers)

This package never imports torch at import time: `import rea_audio.dsynth.pitched` works in the main
(torch-free) environment, where it offers the params schema, the LMMS / SFZ writers and wrappers that
run the heavy work in rea-audio's torch env (rea_audio/runners/dsynth_fit.py via util.run_model).
dsp.py does import torch and is only imported by code that runs in the torch env.
"""
