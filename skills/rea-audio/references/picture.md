# Music for a cut

Watch the picture silent once. Write down the moment that changes the scene, the
sound that must remain clear and where the music should stop. Play the source.
If the sound itself is the proof, let it play alone.

## Try six seconds

Save this as timing.json. A small wooden knock gets an answer. The stamp has
two seconds to itself. A different instrument brings the phrase home.

```json
{
  "seconds": 6, "bpm": 100, "music_lufs": -21,
  "markers": [[0, "Question"], [2, "Stamp"], [4, "Answer"]],
  "rests": [[1.9, 4]],
  "events": [
    [0, "wood", 62, 0.21, -16, -0.18],
    [0.42, "wood", 69, 0.21, -19, 0.16],
    [0.86, "felt", 65, 0.91, -16, 0],
    [4, "bass", 38, 1.7, -16, 0],
    [4.1, "reed", 65, 0.34, -19, 0.1],
    [4.55, "reed", 62, 1.1, -18, 0.1]
  ]
}
```

Run `rea-audio picture timing.json -o take1`. Use a fresh output directory for
each take. Each row holds start in seconds, patch, MIDI pitch, duration in
seconds, level in dB and pan from −1 to 1. Other patches include `tine`, `wire`,
`motor`, `hush` and `glass`. Score.mid holds editable notes, approximate General
MIDI programs and markers. Music.wav holds the actual stereo synthesis. Keep
Cues.json and score.json alongside it.

For a six-second H.264 picture aligned to time zero, use
`rea-audio picture timing.json --video dry.mp4 -o take2`. The existing audio
plays under the score. For a different dry stem add `--replace --action foley.wav`.
Using `--replace` alone drops all input audio from the new copy. Listen to
Picture.mp4, including the first action, the stamp at 2s and the last decay.
Check for competing dialogue. Match loudness before comparing against the original.
The supported duration is 0.4 to 180 seconds for a mixed print.

## Studio frame cues

A motion.cues.v1 JSON file works as the positional input too. Sections and frame
times supply the timing. Action types influence rhythm and instrumentation.
Keys supplies scales when configured. The built-in natural minor scale works
without Keys. The composer doesn't infer the story by watching a video. Give
it distinct sections and cues, then audition and edit Cues.json for the scene.
For example, replace the last two notes with the rhythm of the second knock.
To replay edits, feed the resulting Cues.json to the same command with a fresh
destination. Check the actual AAC export after every change.
