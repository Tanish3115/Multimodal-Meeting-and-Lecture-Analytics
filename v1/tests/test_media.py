import subprocess
from pathlib import Path
from backend.app.media import executable, extract_audio,probe

def test_valid_audio_and_video_and_no_audio_rejection(client,tmp_path):
 wav=tmp_path/"tone.wav"
 subprocess.run([executable("ffmpeg"),"-nostdin","-v","error","-f","lavfi","-i","sine=frequency=440:duration=1","-y",str(wav)],check=True)
 with wav.open("rb") as f:r=client.post("/api/recordings",files={"file":("tone.wav",f,"audio/wav")})
 assert r.status_code==201 and r.json()["media_type"]=="audio"
 video=tmp_path/"video.mp4"
 subprocess.run([executable("ffmpeg"),"-nostdin","-v","error","-f","lavfi","-i","color=c=blue:s=160x120:d=1","-i",str(wav),"-shortest","-c:v","mpeg4","-y",str(video)],check=True)
 with video.open("rb") as f:r=client.post("/api/recordings",files={"file":("video.mp4",f,"video/mp4")})
 assert r.status_code==201 and r.json()["media_type"]=="video"
 output=tmp_path/"processed.wav";extract_audio(video,output)
 import wave
 with wave.open(str(output)) as f:assert f.getframerate()==16000 and f.getnchannels()==1
 silent=tmp_path/"no-audio.mp4"
 subprocess.run([executable("ffmpeg"),"-nostdin","-v","error","-f","lavfi","-i","color=c=red:s=160x120:d=1","-an","-c:v","mpeg4","-y",str(silent)],check=True)
 with silent.open("rb") as f:r=client.post("/api/recordings",files={"file":("no-audio.mp4",f,"video/mp4")})
 assert r.status_code==422 and "audio stream" in r.json()["detail"]
