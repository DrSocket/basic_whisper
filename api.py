#!/usr/bin/env python3
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse
import subprocess
import datetime
import tempfile
import os
import pyaudio
import wave
import threading
import time
import numpy as np
from pydantic import BaseModel

app = FastAPI()

recording_active = False
recorded_file = None

class RecordingRequest(BaseModel):
    duration: int = 5

class SmartRecordingRequest(BaseModel):
    silence_duration: float = 2.0
    volume_threshold: float = 0.01
    max_duration: int = 60

def record_audio(duration):
    global recording_active, recorded_file
    
    CHUNK = 1024
    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    RATE = 44100
    
    p = pyaudio.PyAudio()
    
    stream = p.open(format=FORMAT,
                    channels=CHANNELS,
                    rate=RATE,
                    input=True,
                    frames_per_buffer=CHUNK)
    
    frames = []
    recording_active = True
    
    for i in range(0, int(RATE / CHUNK * duration)):
        if not recording_active:
            break
        data = stream.read(CHUNK)
        frames.append(data)
    
    stream.stop_stream()
    stream.close()
    p.terminate()
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    recorded_file = f"data/recording_{timestamp}.wav"
    
    wf = wave.open(recorded_file, 'wb')
    wf.setnchannels(CHANNELS)
    wf.setsampwidth(p.get_sample_size(FORMAT))
    wf.setframerate(RATE)
    wf.writeframes(b''.join(frames))
    wf.close()
    
    recording_active = False

def smart_record_audio(silence_duration, volume_threshold, max_duration):
    global recording_active, recorded_file
    
    CHUNK = 1024
    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    RATE = 44100
    
    p = pyaudio.PyAudio()
    
    stream = p.open(format=FORMAT,
                    channels=CHANNELS,
                    rate=RATE,
                    input=True,
                    frames_per_buffer=CHUNK)
    
    frames = []
    recording_active = True
    silence_start = None
    has_spoken = False
    
    max_frames = int(RATE / CHUNK * max_duration)
    
    for i in range(max_frames):
        if not recording_active:
            break
            
        data = stream.read(CHUNK)
        frames.append(data)
        
        # Convert audio chunk to numpy array for volume analysis
        audio_data = np.frombuffer(data, dtype=np.int16)
        volume = np.sqrt(np.mean(audio_data**2)) / 32768.0  # Normalize to 0-1
        
        if volume > volume_threshold:
            # Speech detected
            has_spoken = True
            silence_start = None
        else:
            # Silence detected
            if has_spoken and silence_start is None:
                silence_start = time.time()
            elif has_spoken and silence_start is not None:
                if time.time() - silence_start >= silence_duration:
                    break  # End recording after silence period
    
    stream.stop_stream()
    stream.close()
    p.terminate()
    
    if not has_spoken:
        recording_active = False
        return None  # No speech detected
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    recorded_file = f"data/smart_recording_{timestamp}.wav"
    
    wf = wave.open(recorded_file, 'wb')
    wf.setnchannels(CHANNELS)
    wf.setsampwidth(p.get_sample_size(FORMAT))
    wf.setframerate(RATE)
    wf.writeframes(b''.join(frames))
    wf.close()
    
    recording_active = False
    return recorded_file

def transcribe_audio_file(audio_file):
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"data/{timestamp}.txt"
    
    cmd = [
        "whisper-cli", 
        "-m", "models/ggml-base.en.bin",
        "-f", audio_file,
        "-otxt",
        "-of", f"data/{timestamp}"
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        
        with open(f"data/{timestamp}.txt", 'r') as f:
            transcription = f.read().strip()
        
        return {
            "transcription": transcription,
            "output_file": f"data/{timestamp}.txt",
            "audio_file": audio_file
        }
    except subprocess.CalledProcessError as e:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {e}")

@app.get("/")
async def root():
    return {"message": "Whisper API Server"}

@app.post("/record")
async def start_recording(request: RecordingRequest):
    global recording_active
    
    if recording_active:
        return JSONResponse({"error": "Recording already in progress"}, status_code=400)
    
    thread = threading.Thread(target=record_audio, args=(request.duration,))
    thread.start()
    
    return {"message": f"Recording started for {request.duration} seconds"}

@app.get("/record/status")
async def recording_status():
    global recording_active, recorded_file
    return {
        "recording": recording_active,
        "last_file": recorded_file
    }

@app.post("/record/stop")
async def stop_recording():
    global recording_active
    recording_active = False
    return {"message": "Recording stopped"}

@app.post("/transcribe")
async def transcribe_upload(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(('.wav', '.mp3', '.m4a', '.flac', '.ogg')):
        raise HTTPException(status_code=400, detail="Unsupported audio format")
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as temp_file:
        content = await file.read()
        temp_file.write(content)
        temp_audio_path = temp_file.name
    
    try:
        result = transcribe_audio_file(temp_audio_path)
        return result
    finally:
        os.unlink(temp_audio_path)

@app.post("/record-and-transcribe")
async def record_and_transcribe(request: RecordingRequest):
    global recording_active, recorded_file
    
    if recording_active:
        return JSONResponse({"error": "Recording already in progress"}, status_code=400)
    
    thread = threading.Thread(target=record_audio, args=(request.duration,))
    thread.start()
    thread.join()
    
    if recorded_file and os.path.exists(recorded_file):
        result = transcribe_audio_file(recorded_file)
        return result
    else:
        raise HTTPException(status_code=500, detail="Recording failed")

@app.post("/smart-record-and-transcribe")
async def smart_record_and_transcribe(request: SmartRecordingRequest):
    global recording_active, recorded_file
    
    if recording_active:
        return JSONResponse({"error": "Recording already in progress"}, status_code=400)
    
    def run_smart_recording():
        return smart_record_audio(request.silence_duration, request.volume_threshold, request.max_duration)
    
    thread = threading.Thread(target=lambda: setattr(thread, 'result', run_smart_recording()))
    thread.start()
    thread.join()
    
    audio_file = getattr(thread, 'result', None)
    
    if audio_file is None:
        return JSONResponse({"error": "No speech detected"}, status_code=400)
    
    if audio_file and os.path.exists(audio_file):
        result = transcribe_audio_file(audio_file)
        result["recording_type"] = "voice_activity_detection"
        return result
    else:
        raise HTTPException(status_code=500, detail="Smart recording failed")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)