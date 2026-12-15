# Open-ended audio work for agents

Start with the user's verb. Finding a sound, diagnosing it, imitating it,
restoring a performance and composing with a source are different jobs.
A recording can supply evidence, performance timing, audio material, or all
three. Preserve whichever of those the person wants to keep.

## First five minutes

1. Write a testable question in one sentence. For a vague “make it better”,
   identify an audible defect or stage a reversible comparison first.
2. Keep the original. Note the file, time base, channel layout, sample rate,
   and any changes already applied. Use the permission appropriate to the
   material. Local analysis and public demos have different audiences.
3. Find a revealing 2–10 second passage and a second passage that might
   break the idea. Listen at a comfortable matched level. Check the onset,
   tail and gaps, then the same passage in context.
4. Run `rea-audio tools` and `rea-audio tools COMMAND`. Pick the lightest
   route that supplies useful evidence. Read [workflows](workflows.md) for
   field meanings. Preserve the data before writing an exporter.
5. Return an audition, a reusable artifact and the recipe that produced it.
   Separate measurements, estimates, editorial choices and unknowns.
   State what the test ruled out and what you still cannot tell by ear.

## Recipes worth combining

### Find the cleanest instance of a noisy mechanical sound

Run `rea-audio map machine.wav spare.wav --window 0.3 -o search`, then
`rea-audio neighbors search --source 0 --at 12.3 --other`. Listen to candidates
in Map.html. Adjacent matches may be the same event. Inspect the waveform
on both sides and retain enough lead-in and release. Use
`rea-audio cut spare.wav --start 2.26 --end 3.06 -o click.wav` with the
actual times you found. Compare a quiet hit and a loud hit before exporting
variations for a game. Cosine similarity can match the room instead of the
object. Try a negative control such as background sound from the same room.

### Build a playable object, then swap its material

Use `rea-audio flip click.wav -o band`. Listen to each source fragment beside
its instrument. Read the pitch estimate and look for a null. To isolate
the effect of material, use `rea-audio flip coin.wav --score band/Score.mid -o metal`.
Compare the same bars of the bass and snare. For an object with a weak attack,
try a tighter crop around a clean impact. If the brief forbids samples, use
the [native synthesis route](remake.md) instead.

### Turn a score into cues for a game, film or live visuals

The following is an independent exporter. Run it where `band/flip.json`
exists. It produces a tab-separated label track and a JSON cue list.
Use the labels on Mix.wav. For source labels use `regions` on Source.wav.

```python
import json
from pathlib import Path

d = json.loads(Path("band/flip.json").read_text(encoding="utf8"))
assert d["schema"] == "rea-audio/flip/1"
rate = d["rate"]
cues = []
for e in d["events"]:
    assert 0 <= e["start"] < e["end"] <= d["length"]
    if e["role"] == "source":
        continue
    cues.append(dict(start=e["start"]/rate, end=e["end"]/rate,
                     part=e["role"], key=e["key"], amount=e["velocity"]/127))
with open("cues.json", "x", encoding="utf8") as f:
    json.dump(cues, f, indent=1)
with open("labels.txt", "x", encoding="utf8") as f:
    for c in cues:
        f.write(f"{c['start']:.6f}\t{c['end']:.6f}\t{c['part']} {c['key']}\n")
```

For a video, derive each frame time from its index divided by frame rate.
Use note-on time to start an action and velocity for its size. For a live
player use the audio clock. Seek by looking up the latest event for each
part. Compare the first and final visible hits against the audio. Velocity
is a performance instruction. For an actual volume meter, measure the
rendered stem in short windows.

### Write a variation that preserves the rhythm

Use the installed Python environment with `mido`. This moves the lead up a
minor third and leaves the drum velocities, note durations and other tracks alone.

```python
import mido

score = mido.MidiFile("band/Score.mid")
for track in score.tracks:
    if track.name.strip().lower() == "lead":
        for msg in track:
            if msg.type in ("note_on", "note_off"):
                assert msg.note <= 124
                msg.note += 3
with open("Variation.mid", "xb") as f:
    score.save(file=f)
```

Run `rea-audio flip click.wav --score Variation.mid -o variation` with the
same source. Verify both onset lists. Listen for notes that clash with
the unchanged chords. This is an isolated edit experiment. For a full
key change move keys and bass by the same interval too.

### Tell a returning motif from a similar texture

Use `trace` for a pitched phrase and `map` for timbre. A strong melodic
match under transposition paired with weak timbral similarity can suggest
a new arrangement. Listen to the aligned pair and an unrelated phrase
with the same beat. Never infer who sampled whom from those scores.
See [workflows](workflows.md) and the command help for limits.

### Recover a performance and audit what went missing

Run `rea-audio restore transfer.wav -o repair`. Audition Removed.wav first
at low volume. Pick a click, a held tone and a quiet gap. Verify
`Restored + Removed ≈ input` on the decoded signal. This checks bookkeeping.
Hearing a pick, consonant or bass note in the removed material is a separate
reason to reject a repair. For recording character, try
`rea-audio chain show breakdown` and
`rea-audio chain apply breakdown clean.wav --verify -o colored.wav` on
a different recording. See [medium](medium.md). Matching a bandwidth or
noise floor cannot establish the machine that made the recording.

### Check what changed in a voice conversion

Use synthetic or authorized audio. Keep the reference, bank and player
private. Make two conversions with different strengths from the same source.
Compare a vowel, a plosive, a breath and a word absent from the reference.
Read the reference frame ranges in bank.json and the four neighbors per
performance frame in neighbors.npz. Plot reference usage against time.
Repeated retrieval can flag limited coverage. A projection cannot establish
identity or naturalness. Report any dropped syllables or timing drift.
See [voice workflows](workflows.md) and [speech](speech.md).

### Diagnose a weak reconstruction

Use `rea-audio inspect breakdown --at 12.5` on a completed song breakdown.
Pick an exposed phrase. Listen to the reference, the closest isolated part
and the rendered mix at matched levels. Check onset offsets first, then
pitch movement, decay, noise between notes, stereo balance and loudness.
For a guitar, compare short muted notes and held notes separately. Change
one variable and test a second passage. Keep the old candidate until the
new one survives both. When the request calls for native LMMS instruments,
inspect the project and preset, render in a fresh session and check for
sample dependencies or hidden effects. See [remake](remake.md).

## When there is no matching command

Work backwards from what the destination actually reads. Pick the smallest
intermediate file containing the necessary evidence. A sound map supplies
window times and vectors. A voice bank supplies reference features. MIDI
supplies notes and tempo. WAV stems supply the real amplitude envelope.
AUDIO.md routes you to deeper song evidence. If none contains the needed
measurement, make it directly from a decoded copy and document the method.

Write the adapter alongside the new output. Document units, clock, channel
order, rounding, assumptions and what each score means. Load the export
again with an independent reader. Check duration, event count, sync,
silence, peak and a real audition where applicable. If the destination
itself was unavailable, state exactly which checks ran. Leave the next
agent a short command to repeat the experiment on a new file.
