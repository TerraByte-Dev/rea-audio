# Sync two mics and reduce spill

Use two mono files recorded at the **same event**. Choose a stretch with at least 24 seconds in each file
and some sound that reaches both mics. Put the reference first. B can start up to about 10 seconds earlier
or later. For two performances of the same part, use [align](align.md).

```sh
rea-audio mics host.wav guest.wav -o scan
rea-audio mics host.wav guest.wav --repair -o edit
```

The first command measures. The second requests new WAVs. Each run needs a new directory.
Use local files with a sample rate of at least 8 kHz. FFmpeg decodes both into memory.

## Read the decision

Standard output matches `mics.json`. Check `edit.status` first.

| Status | Next step |
| --- | --- |
| `off` | Read `timing` and ask for an edit only if needed. |
| `unchanged` | Keep the originals. There was no supported correction. |
| `abstain` | Report `edit.reason`. Check for different events, gaps or a clock change mid-recording. |
| `written` | Open `Listen.html`. Switch between the original and edited excerpts at the same playback gain. |

`A.wav` and `B.wav` cover the common interval at A’s sample rate. Place them together at
`edit.a_trim_samples` on A’s original timeline. Keep both source files to preserve the ends.
The output carries no original timecode. The output folder contains real speech.

## Check clock drift

A positive `timing.offset_ms` means the same sound arrives later in B. A positive `rate_ppm`
means B accumulates extra samples. The tool estimates a single rate for the recording.

- Inspect `windows.tsv` for local delays. A shift that follows the louder mic can come from the distance
  between speakers. The fit accounts for two distinct paths when it finds enough alternating turns.
- `fixed_error_ms` and `fitted_error_ms` compare a constant offset with the chosen model on held-out
  two-second windows. Every third window is reserved for checking.
- For a timing edit, compare `edit.verification.input_ms` and `output_ms`. These are median absolute
  delays measured again on the audio, allowing for the two paths. Listen to the early and late mixes.
  Reject a correction that makes one end sound hollow.

A moving mic, a jump cut or a changing clock can defeat a single rate estimate. Inspect each continuous
stretch separately if the delay jumps.

## Check speaker spill

With separate close mics, some of the other person’s voice leaks into each track. When the level and
arrival patterns support two distinct positions, `edit.bleed_reduced` is true. The edit turns down bands
dominated by the other mic and backs off when both people speak at similar levels.

Solo each track and its **Removed** preview. Check that quiet answers, consonants and laughter survive.
A short response can disappear under a much louder voice. The tool cannot identify the speaker or recover
a missing word. Some room sound will remain.

Add `A-Removed.wav` to `A.wav` at unity gain to recover A before spill reduction. The same holds for B.
This recovers the aligned interval only. `edit.addback_max_abs` checks the sum. `bypassed_peak_regions`
counts areas left alone near overloads.
