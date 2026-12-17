# Hear what changed

Use two exports of the **same performance**. Good pairs include a mix and its encode, a dry bounce and a processed one, or two exports with a single edit. For a different performance or new synth, use trace or the remake audition instead.

```sh
rea-audio diff mix.wav mix.mp3 -o changes
rea-audio diff first.wav revision.wav --match-level --at 12 -o edit
```

Open Listen.html offline and start quietly. The player loops up to ten seconds near the strongest difference, or starts at --at in A's clock. A and B share one monitor gain. X plays a randomly chosen A or B, fixed until a guess. Build a record of guesses before interpreting a close call. Switch the boost off to hear the difference at the same gain. Its displayed boost is for playback only. The embedded excerpts are 16-bit listening copies. The full stereo WAV and measurements are the evidence.

## When the background was played or rendered again (`--robust`)

The exact diff subtracts samples, so it needs one render. As soon as B's background was recorded on another clock,
played again, mixed with another EQ or level, or passed through a codec, every sample differs and the exact diff
refuses ("Weak alignment") or returns the whole background. For those pairs add `--robust`:

```sh
rea-audio diff with-voice.wav without-voice.wav --robust -o robust
rea-audio diff with-voice.wav without-voice.wav --robust --strength 2 -o robust-harder
```

It follows B's timing with a lag curve (drift, tempo wander, small edits). Where the waveforms share a signal it
locks each window to the sample with a whitened correlation, which finds the direct sound even when B is
reverberant. It then explains B two ways: a long linear filter fitted from B to A (a fixed room, mic, speaker, EQ
or polarity, cancelled with phase) and a spectral match (EQ, level and a per-band gain that follows a new balance or
a re-played part). A cell counts as only in A when neither explanation covers it. `Difference.wav` is what is only in A,
`OnlyInB.wav` is what is only in B (on A's clock), and `B-on-A-clock.wav` is B resampled so A/B switching stays
in sync. In diff.json, `time_map` gives the drift in ppm, the lag range and how many windows were sample-exact.
`eq_b_to_a_db` and `level_b_to_a_db` show the matching that was applied.

Expect an estimate, not a null. The output keeps the added part's strongest cells and loses detail where the
background covers it. Musical noise is normal. `--strength` above 1 removes more background and more of the part.
When "only in A" holds more than about −15 dB of A, it warns: the two files probably do not share a background.
For one mix with no second take, use `isolate` (`--method repeat` for a looping bed).

## When the backgrounds are different music (`--stems`)

An added vocal over a new backing track, a remix with swapped drums or the same part laid over another song: no
whole-mix comparison can do these, because nothing in B covers A. `--stems` splits both files into six stems
(htdemucs_6s, from `rea-audio setup`) and compares them part by part:

```sh
rea-audio diff new-version.wav old-version.wav --stems -o parts
rea-audio diff a.wav b.wav --stems-a out/a/work/stems --stems-b out/b/work/stems -o parts   # reuse breakdowns
```

Each of A's stems is `only in A` (B's stem is silent), `shared` (the same part, compared with `--robust` on the
mixes' clock) or `replaced` (another part: low onset agreement, or most of it unexplained). `Difference.wav` sums
the only-in-A stems and the leftovers of the shared ones. Replaced stems are written as `Replaced-<stem>.wav`, not
mixed in, because a swap is not an addition. diff.json lists every stem's verdict and levels. Separation leaks, so a
quiet part can show up in a neighbouring stem: check `level_in_a_db` before trusting a small one.

`--separator deformer` splits into DeFormer's 12 stems instead (strings, wind, keys, acoustic and electric guitar apart, and more): a swapped string section is then its own verdict, not a change somewhere in `other`. It needs a GPU and DeFormer's own install, and its licence is non-commercial. See [stems](stems.md).

Real-song check: `python scripts/background_change_real.py STEMS_DIR STEMS_DIR ... -o real-test` (eval/RESULTS.md).

Synthetic check: `python scripts/background_change.py -o bg-test` (results in eval/RESULTS.md).

## Read the evidence

- Both inputs are decoded to stereo at 44,100 Hz. A positive offset means skip that many samples in B. The estimate uses waveform correlation on energetic excerpts, within five seconds and at most one third of the shorter file. Look for repeated patterns, unmatched leading material, clock drift and one-sided changes. If the correlation is weak, inspect both files before choosing a manual offset. Use --offset-samples 0 only when you know the clocks already match.
- The full Difference.wav contains **A − gain_b × B** for their common time only, in floating point. The peak can exceed full scale. Turn playback down first. Heads and tails outside the overlap are counted separately in diff.json. An exact null applies to the decoded overlap, not the file bytes.
- Leave gain_b at one to preserve real level changes. Use --match-level only to remove one global volume or polarity change. It estimates a signed scale using the median across active 100 ms windows. No time stretch or mastering curve is applied.
- In diff.json, format audio-diff/1, start_a and start_b count samples from the start of each decoded file. The five strongest nonzero 100 ms windows are spaced at least a second apart. Each lists positions on both clocks. relative_db compares difference energy with A. A null dB value means silence or an undefined reference.
- A difference may include processing, timing, noise or stereo changes. It cannot identify a codec by itself or recover a missing source from one mix. Small pitch, timing or nonlinear mastering changes can keep the entire track audible. For lossy encoding the difference contains newly introduced errors too.

## Three experiments for a new session

1. **Can you hear the hidden line?** Use a short original beat and an authorized voice recording. From a checkout with rea-audio installed, run `python scripts/hidden_edit.py bed.wav line.wav --length 6 -o trial`. Keep the line shorter than the excerpt. The script inserts a quiet copy in A, offsets B by 1,363 samples and halves B's level. It recovers the line and compares every output sample against the known insertion. Inspect proof.json and Test/Listen.html. Label this as a controlled edit.
2. **What does the MP3 change?** Encode an original lossless mix with `ffmpeg -i mix.wav -c:a libmp3lame -b:a 96k low.mp3`. Compare with `rea-audio diff mix.wav low.mp3 -o low`. Repeat at 320k. Lock both players to the same --at. Have the listener try X before hearing the boosted difference.
3. **Did a repair erase a consonant?** Compare an old speech recording with the restored export. Listen at a peak time and immediately before it. If intelligible syllables survive in the difference, revisit the settings. Only report a repair after checking the actual result.
