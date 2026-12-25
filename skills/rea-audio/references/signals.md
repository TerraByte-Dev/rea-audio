# Find recurring tones and echoes

```sh
rea-audio signals call.wav -o scan
```

Use a local mono or stereo recording and a new output folder. FFmpeg decodes the first audio stream at its
original sample rate. The scan runs in memory. For a long recording, start with a short excerpt and keep its
start time.

Open **scan/Listen.html** and select a timestamp to hear the surrounding audio. Import **scan/labels.txt**
into Audacity to keep the markers on an editing timeline. Times start at zero in the decoded audio.

## Read the result

Standard output and `scan/signals.json` contain the same JSON. Channels start at 1.

| Field | Use |
| --- | --- |
| `sha256` | Match the report to the exact input file. |
| `channels[].tones[]` | Read `kind` and the group's median `hz`. Expand `events` for `start_s`, `end_s` and `hz` per match. |
| `channels[].echo` | A `candidate` gives `delay_samples`, `delay_ms`, signed `gain` and `support` (fraction of active windows). An `abstain` gives a reason. |
| `reduction.status` | `off` for a scan, `written` for an edit, or `abstain` with a reason. |

A beep can drift while it sounds. The scan groups nearby peaks in 80 ms windows spaced about 10 ms apart.
Treat boundaries as estimates. `bursts` requires repeated short tones. `persistent` requires at least two
seconds and 30% of the clip. Speech and music can match either pattern. Listen before naming a source.

## Check an echo

If you have both microphone tracks, start with [mics](mics.md). It can measure whether the delay changes.

Use a stretch with at least nine seconds of active audio. The test looks for one copy delayed by 30–600 ms
at a steady level. It compares the delay across separate three-second windows. Repeated rhythms can fool it.
For room decay or several reflections, use [room](room.md).

If the user wants an edit, run the command again in a new folder.

```sh
rea-audio signals call.wav --reduce-echo -o edit
```

1. Read `edit/signals.json`. On `abstain`, report the reason and keep the original.
2. On `written`, switch between **Source**, **Reduced** and **Removed** in `edit/Listen.html`.
   Expect a quieter, delayed voice in **Removed**. Keep the original if **Reduced** sounds hollow or drops words.
3. Keep both WAVs. Adding `Reduced.wav` and `Removed.wav` at unity gain reconstructs the decoded input
   within rounding error. `reduction.addback_max_abs` measures that error. It cannot tell you whether the edit sounds good.

The report folder contains a decoded copy of the recording. Keep it private when sharing measurements.
