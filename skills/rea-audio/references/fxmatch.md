# Read and copy an effects chain (`rea-audio fxmatch`)

Give `fxmatch` a dry take and the same take after its processing: a vocal before and after its chain, or a stem
before and after a plug-in. It works out what the chain did and shows how well that explains the result. It can
then put another file through the same chain. It runs no model.

```sh
rea-audio fxmatch dry.wav processed.wav -o fx
rea-audio fxmatch dry.wav processed.wav --apply other-take.wav -o fx
```

The processed file is aligned to the dry one first, so plug-in latency does not matter. The fit uses up to the
first 60 s.

## The chain it estimates

The order is compressor, then saturation, then a linear part that holds the EQ and the reverb.

- **Compressor** (feed-forward, Giannoulis, Massberg and Reiss, JAES 2012). It reports threshold, ratio, knee,
  attack, release and make-up gain.
  - The gain it applied is measured as the processed level against what a purely linear chain would give, frame by
    frame. That way EQ and reverb don't read as compression.
  - The static curve is fitted on frames whose level holds still, then the attack and release on the gain's
    movement. A coordinate search on the waveform residual then settles the values.
  - A compressor is reported only if it explains the result at least 1 dB better than a linear chain alone.
  - The make-up gain is the chain's overall level at 200 Hz to 2 kHz.
- **Saturation**: a tanh drive, kept only if it improves the fit by 1 dB or more. It is reported as the distortion
  it adds on a sine at the signal's peak.
- **Linear part**: one impulse response per output channel, from Welch cross-spectra. Its two halves are read
  separately:
  - **EQ**: the direct sound (the first 2.5 ms after the peak), per 1/3 octave. The words give it against the
    200 Hz to 2 kHz level.
  - **Reverb**:
    - RT60, from the Schroeder backward integral, cut where the estimate meets its own noise floor (Lundeby
      style), with T20 extrapolated to 60 dB;
    - RT60 per octave, and the words say when the tail is darker or brighter;
    - pre-delay;
    - wet level against the direct sound.

    A tail below -30 dB is reported as no reverb.
- **Stereo**: side against mid above the dry's, or "dry was mono". A stereo dry is matched channel to channel. A
  mono dry is matched to each output channel, which is how a mono vocal into a stereo reverb is read.

## How good the match is

`fit_db` is the level of processed minus model against processed. It is always reported.

| fit_db | Meaning |
|---|---|
| -20 dB or lower | The chain is well explained. |
| About -12 dB | Mostly explained. |
| Higher than -12 dB | Something important is missing from the model: modulation (chorus, flanger, phaser), a gate or expander, pitch or time effects, a multiband or sidechained compressor, or a non-linear reverb. |

`fit_linear_only_db` is the same number for a linear chain alone. The gap between the two is what the dynamics
explain. Listen to `Residual.wav`: it holds what the model missed.

Report the fit with the settings. Never claim a match without it.

On a known chain (4:1 compressor at -20 dB, +6 dB at 3 kHz, a 1.2 s room with 25 ms pre-delay at -10 dB), the
estimates came back as:

- ratio 4:1, threshold -20.7 dB, release 100 ms;
- +5.2 dB at the 3.2 kHz third-octave;
- RT60 1.18 s, pre-delay 25 ms, wet -10.1 dB;
- `fit_db` -24, against -13 for a linear chain alone.

On a 10 s music clip, the reverb time read short (0.93 s), because a short excerpt says little about a long tail.
Give it more audio when you can.

## Files

| File | What it holds |
|---|---|
| `FX.md` | The chain in words |
| `fx.json` | Every setting |
| `Model.wav` | The dry take through the estimated chain |
| `Residual.wav` | Processed minus model |
| `IR.wav` or `IR-L.wav` / `IR-R.wav` | EQ and reverb together, ready for any convolution plug-in |
| `Applied.wav` | With `--apply`, the new file through the chain. It is turned down to a -1 dBFS peak if the chain would clip it, and the JSON says so. |
