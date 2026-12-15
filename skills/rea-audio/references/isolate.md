# Extract dialogue from one file

Use `rea-audio isolate` for speech under music, sound effects or noise. If the user's question is about the difference between two exports, use [diff](difference.md). Keep any known clean voice and music out of the extraction folder. Never fill missing speech by generating or transcribing from a known script.

## Start with the original

```sh
rea-audio setup --only bandit
rea-audio isolate recording.wav --start 35 --seconds 24 -o listen
```

The source is local. BandIt v2 uses the verified multilingual ONNX weights (CC BY-SA 4.0). The optional `rea-audio setup --only bandit-gpu` installs the GPU runtime. The CPU can take longer than real time. Only run one model job at once. The player contains audio and should stay private unless the person has cleared the material.

- **Auto** looks for an almost identical backing loop in the first 45 seconds, with a period of at least half a second and three complete passes. It checks the proposed period against the whole excerpt before subtracting a sample-wise median. If accepted, the model hears the residual. If declined, it hears the original mix. Speech in the same position on most passes may disappear. Choose a shorter region with --start and --seconds for a local loop.
- **dialogue** skips the loop search. Use for a normal film mix, a voice repeating in time with music, or a comparison with auto.
- **repeat** writes Foreground.wav without using any model. Any change can come through, including percussion, crowd sounds or a changed chord. It declines if the recording lacks a qualifying loop.
- **faint** runs 17 spectral estimates over up to 12 seconds, first changing playback rate and context and then iteratively emphasizing candidate regions. Each refinement applies a bounded mask back to the original spectrum. There is no text input, reference voice or synthesis. This can amplify misleading fragments. Use `--start 0 --seconds 6 --method faint` for a difficult excerpt. It can take several minutes on CPU.

## Inspect the output

Listen.html embeds a short loop from the most energetic part of the estimate. The monitor readout gives each listening gain. Dialogue.wav (or Foreground.wav) and Remainder.wav are unboosted 48 kHz mono floating-point audio. Their sum is the mono decode over the selected region. Original stereo placement is lost. The remainder can include speech. Do not describe it as a clean instrumental.

isolate.json records the method, source clock, duration in frames, relative levels, loop support, model, provider and player offset. A low estimate level is a warning. It is not a probability that a voice exists. Never report words you cannot independently hear.

On eligible floating-point stereo WAVs, faint also checks for changes in sample spacing. If a common layer is mixed onto a scaled digital recording, left minus right can retain the old quantization grid where the two channels separately no longer follow it. The check requires a stable grid in that difference and sustained departures within channels. Times are in source seconds. Other processing can cause the same signature. This diagnostic does not classify content or reconstruct a waveform. Most formats and recordings yield no result.

## Test fairly

Before hearing a clean stem, render a new mix in a folder with no companion exports. Compare a short passage, an instrumental gap and a difficult section. If references exist, use them only for scoring afterward. Record failures, including nonverbal sounds misidentified as speech. A staged repeated-bed example does not establish recovery at the same level on arbitrary music. Never treat a null reconstruction error for estimate plus remainder as a speech accuracy score.
