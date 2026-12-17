# Proof of a change (`rea-audio proof`)

Every claim that a repair, a mix move or a plug-in "worked" needs numbers and a listen. `proof` takes the audio
before and after one change and writes them down. It runs no model, so it works on any machine and gives the same
numbers twice.

```sh
rea-audio proof noisy.wav cleaned.wav -o proof
rea-audio proof noisy.wav cleaned.wav --ref studio-take.wav -o proof   # with a clean original
```

The folder holds `PROOF.md` (a table to paste into a report), `proof.json`, `Removed.wav` and `Listen.html`.

- **Latency.** After is aligned to Before first (a look-ahead limiter or a linear-phase EQ adds delay).
  `latency_samples` says by how much. `unmatched_samples` counts Before's samples that After does not cover.
- **Loudness.** Integrated LUFS (BS.1770 via pyloudnorm), loudness range (EBU Tech 3342 style), true peak (4x
  oversampled), sample peak, crest factor, DC and samples at full scale, for both files.
- **Tone.** The level change per octave band from 31.5 Hz to 16 kHz. A de-esser should move 4k and 8k, not 250 Hz.
- **Distance.** Multi-resolution STFT distance: spectral convergence plus log-magnitude, over 512, 1024 and 2048
  windows. It is the loss family audio ML papers report. Lower means closer, and 0 means identical.
- **Removed.** Before minus After on one clock. Listen to it every time. A denoiser that took consonants, or a
  de-clicker that took transients, leaves words and hits here. `relative_db` is its level against Before, and
  `loudest_moments` lists where to listen.
- **Reference.** With `--ref`, the SI-SDR of Before and After against the clean original, and the improvement.
- **Flags.** Plain sentences when a number crosses a line: true peak over -1 dBTP, new clipping, a loudness
  change of 1 LU or more (level-match before judging by ear), added latency, a removed layer above -20 dB of
  Before, or After further from the reference than Before.

Report the flags with the result. A change with a flag is not wrong, but say why it is fine.

Not measured yet: speech intelligibility (WER), speaker similarity and perceptual quality scores. Those need
models. Until they are added, check speech repairs by ear against the transcript.
