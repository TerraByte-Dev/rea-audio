# One WAV, four worlds

Turn a track into motion without keyframing each beat. Start with [Night Bus](../../docs/mix.wav) or a recording of your own. Everything runs locally. These examples start at the repo root with [uv](https://docs.astral.sh/uv/) and FFmpeg on PATH.

```sh
uv run --python 3.11 rea-audio motion docs/mix.wav --fps 30 -o drives
```

Open `drives/Motion.json`. The eight-second example gives 240 frames. Use it in your own animation, or pick one scene for the optional GPU render. The renderer needs desktop OpenGL 3.3, a working standalone context and an FFmpeg build with libx264. Tested on Windows with NVIDIA. The analysis works without graphics hardware.

```sh
uv run --python 3.11 --with moderngl==5.12.0 python scripts/conductor/render.py docs/mix.wav drives city --width 720
```

Open `drives/Film.mp4`. Substitute `glass`, `marble` or `pilot` for `city`. Use fresh output folders for each render. Use 480 for a quick proof or 1080 for a 4:5 master. The renderer checks the recording hash. It preserves the source audio performance, encoded to AAC.

| Scene | What drives the image | Try changing |
| --- | --- | --- |
| city | Each detected attack adds a building until the grid fills. Bass, level and high frequencies set its height. | The height weights in [render.py](render.py) and the window colors in [city.glsl](city.glsl) |
| marble | Positive spectral changes set landing times. The ball moves along a curved path between keys. | The detection threshold for soft piano notes |
| pilot | A smoothed spectral peak and midrange level steer a pixel pilot. The gates follow the computed flight path. | Use a whistle, voice or animal call. Try a different sprite. |
| glass | Spectral peaks and bass select patterns on a virtual plate. | Change the frequency mapping in [render.py](render.py) or the nodal function in [glass.glsl](glass.glsl) |

## Build a fifth world

```js
// Use in a frame callback. Supply the parsed JSON as map.
function sceneAt(map, seconds) {
  const frame = Math.max(0, Math.min(map.frames - 1, Math.floor(seconds * map.fps)))
  const [level, bass, mid, air, peakHz, flux] = map.values[frame]
  return { radius: 12 + bass * 88, sparkle: air, speed: mid, brightness: level, peakHz, flux }
}
```

Try asking an agent to build a firefly swarm from an acoustic recording. Spawn an insect on each attack, steer it with the midrange and let the swarm settle during quiet windows. Preview a loud passage and a pause before rendering the whole piece.

`events` stores attack times and their nearest frames. `quiet` and `regions` come from [cues](../../GUIDE.md#find-edit-points-and-trigger-sounds). Level and three energy bands are scaled to the 98th percentile of this clip. Bass covers 32–155 Hz, mid covers 155–2600 Hz and air covers 2600–15000 Hz. Flux measures increasing spectral energy relative to its maximum. Peak Hz is the strongest bin from 240–1800 Hz. It can follow a harmonic or another instrument. It does not identify a singer or transcribe notes.

Use media between 0.1 and 120 seconds long. The clock begins on the first decoded audio sample. Account for source offsets when editing video. Choose 24, 25, 30, 48, 50 or 60 fps. The four scenes need clear transients, and the marble scene accepts up to 1024 landings. The pilot is a precomputed flight. The plate is an artistic model. Its patterns do not measure physical vibration.
