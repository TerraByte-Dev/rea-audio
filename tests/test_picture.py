"""Deterministic timing and delivery checks, no third-party recordings."""
import json
import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf
from rea_audio import picture as p


def motion():
    return dict(schema="motion.cues.v1",fps=30,frames=180,
                sections=[dict(kind="busy",dur=90,**{"from":0}),
                          dict(kind="silent",dur=90,**{"from":90})],
                cues=[dict(f=36,kind="impact"),dict(f=43,kind="tick")])


def test_motion_score_is_tied_to_frames(tmp_path):
    cue = motion()
    a = p.arrange(cue)
    x,midi = p.render(a)
    assert np.any(x) and not np.any(x[p.SR*3:])
    assert abs(midi.length-6)<.001
    assert any(e[0]==1.2 for e in a["events"])
    cue["bed"]={"voice":{"file":"private.wav"}}
    assert a==p.arrange(cue)
    cue["cues"][0]["f"]=30
    shifted = p.arrange(cue)
    assert shifted["seed"] == a["seed"] and shifted["key"] == a["key"]
    assert any(e[0] == 1 for e in shifted["events"])
    assert not any(e[0] == 1.2 for e in shifted["events"])


def test_repeated_clicks_let_the_reassembly_set_the_downbeat():
    cue = motion()
    cue["cues"] = [dict(f=i,kind=kind) for i,kind in
                   [(0,"key"),(6,"tick"),(12,"tick"),(15,"impact"),(33,"tick")]]
    plan = p.arrange(cue)
    assert any(v=="tine" and t==.5 for t,v,*_ in plan["events"])
    assert all(t>=.5 for t,v,*_ in plan["events"] if v=="bass")
    assert any(v=="wood" and t==.5 for t,v,*_ in plan["events"])
    assert plan == p.arrange(cue)


def test_short_motion_print_and_no_overwrite(tmp_path):
    s=tmp_path/"sheet.json"
    s.write_text(json.dumps(dict(schema="motion.cues.v1",fps=30,frames=9)))
    folder=tmp_path/"out"
    report=p.write(s,folder)
    assert sf.info(folder/"Music.wav").frames==14400
    assert report["music_sha256"]==p.digest(folder/"Music.wav")
    with pytest.raises(ValueError,match="fresh"):p.write(s,folder)


def test_loop_wrap_and_midi_releases():
    plan=dict(seconds=1,loop=True,events=[[.92,"wire",69,.4,-14,.2]])
    x,m=p.render(plan)
    assert np.max(abs(x[:500]))>.01
    assert not np.any(x[30000:40000])
    assert 0<m.length<=1.001
    for event in ([-1,"wood",65,.5,-12,0],[0,"unknown",62,.2,-12,0],[0,"reed",61,float("nan"),-14,0]):
        with pytest.raises(ValueError):p.render(dict(seconds=1,events=[event]))


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"),reason="FFmpeg needed")
def test_comparison_keeps_picture_and_action(tmp_path):
    base=tmp_path/"source.mp4"
    subprocess.run(["ffmpeg","-v","error","-nostdin","-f","lavfi","-i","color=c=blue:s=96x128:d=3:r=30",
        "-f","lavfi","-i","sine=frequency=310:duration=3","-c:v","libx264","-c:a","aac",base],check=True)
    sheet=tmp_path/"score.json"
    sheet.write_text(json.dumps(dict(seconds=3,events=[[.5,"wood",63,.5,-12,0],[1.5,"tine",70,.9,-12,0]])))
    dest=tmp_path/"scored"
    before=p.digest(base)
    stats=p.write(sheet,dest,video=base)
    assert p.digest(base)==before==stats["action_sha256"]
    assert p.stream_hash(dest/"Picture.mp4")==p.stream_hash(base)
    assert stats["encoded"]["dbtp"]<=-1
    with pytest.raises(ValueError,match="replace"):
        p.write(sheet,tmp_path/"fresh",video=base,action=dest/"Mix.wav")
    assert not (tmp_path/"fresh").exists()
