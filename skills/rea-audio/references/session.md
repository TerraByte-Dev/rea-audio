# Prep a mix session (`rea-audio session`)

A folder of raw tracks in, a session ready to mix out. Your files are never changed: the project points at them.

```sh
rea-audio session tracks/ -o prep                         # finds a "rough mix" in the folder by itself
rea-audio session tracks/ --match rough.wav -o prep       # or say which file it is
rea-audio session tracks/ --align --copy -o prep          # line up close mics, copy the audio in
```

| Output | What it is |
|---|---|
| `Session.RPP` | REAPER project: named, coloured folders, faders, pans, polarity, a marker on every fault |
| `Session.dawproject` | the same session for Bitwig Studio, Studio One 6.5+ and Cubase 14+ |
| `SESSION.md` | what to check before mixing, with the command that fixes each fault, and everything that was done |
| `Rough.wav` | what the faders add up to |
| `session.json` | all of it for a script or an agent |

## What it does, and how it decides

- **What each track is.** From the file name (`KickIn`, `SN btm`, `OH_L`, `BGV 3`, `AcGtr`), then the folder name. If
  both say nothing ("Audio 17"), from the sound, but only kick, drums or bass, and it is labelled a guess. Anything
  else stays `?`.
- **Faults.** `qc` runs on every track. Each fault becomes a marker on the timeline and a command in `SESSION.md`.
- **Rough mix.** If one file is a rough or reference mix, the faders and pans that rebuild it are solved from the audio
  and set, along with any track it had upside down. `SESSION.md` says how much of the rough the tracks explain. If they
  explain less than half, nothing is set.
- **No rough mix.** Faders stay at 0 dB, because tracks exported from a session at unity already are the producer's
  balance. `--balance` sets a plain starting point by role instead. It is not a mix.
- **Level.** One clip gain for all tracks, so that the sum peaks at -6 dBFS.
- **Microphones on one source.** Every pair of tracks is cross-correlated. Pairs that hear the same source are listed
  with their delay and what they do to each other when summed. Without a rough mix, a track that cancels the others gets
  its polarity button pressed. The overheads stay as they are and the close mics follow them.
- **`--align`** moves the earlier of two close mics (kick in and out, snare top and bottom, DI and amp) onto the later
  one. It is off by default because the distance can be the sound.
- **Timeline.** Files with different BWF timecodes go where the timecode says. A file whose header has the wrong sample
  rate (right length only at another rate) is called out, because it plays at the wrong pitch.
- **Tidying.** Empty tracks and exact duplicates are muted. `OH L` and `OH R` are panned apart. The tempo comes from a
  file name ("98 bpm"), `--bpm`, or the audio, and stays unset if nothing keeps time.

`--copy` puts the audio inside the project, so the folder can be moved or sent. Some DAWs only read a DAWproject with
its audio inside, so use it if yours can't find the files.

## Measured on real recordings

- **Reading a rough mix.** Three CC0 multitracks (8, 8 and 11 tracks) were mixed with random faders over a 14 dB range
  and random pans. A plain rough comes back exactly. With an EQ and a limiter on the master, faders land within 0.3 to
  0.7 dB (median). With EQ, compression and reverb on every track, and with a mastered mix on top of that, within 0.5 to
  1.1 dB, worst track 4.1 dB.
- **Mics on one source.** In 7,092 pairs of unrelated recordings, no false match. In 640 pairs of one voice recorded at
  1 m and across the room (VOiCES), about half the 15-second clips were matched in the driest room and none in the most
  reverberant, so far mics on short takes are often not listed. The delays it reports stay within 0.2 ms per room.
- **Delay.** A bass and a saturated copy 1.41 ms later: read as 1.41 ms.
- **Tempo.** 140 and 140 BPM on two sessions documented at 140. None invented for speech or free time.
- **Roles by sound.** On 27 tracks named only by number: all 3 kicks, all 4 basses and 7 of the 10 other drum tracks
  labelled right, 2 of those 10 left as `?`, and no melodic track mislabelled. A track of "random thuds" was called a
  kick. Of 40 speech recordings, 39 stayed `?` and one with heavy rumble was called bass. The rules were set on these
  same recordings, so expect less on yours.

The DAWproject file validates against Bitwig's published schema. The REAPER project follows files REAPER has saved.
Neither is a substitute for opening it: check the first one you make in your DAW.
