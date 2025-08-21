#!/usr/bin/env python3
import os
import sys
import subprocess
import datetime

def transcribe_audio(audio_file):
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
        print(f"Transcription saved to: {output_file}")
        return output_file
    except subprocess.CalledProcessError as e:
        print(f"Error during transcription: {e}")
        print(f"stdout: {e.stdout}")
        print(f"stderr: {e.stderr}")
        return None

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python transcribe.py <audio_file>")
        sys.exit(1)
    
    audio_file = sys.argv[1]
    if not os.path.exists(audio_file):
        print(f"Error: Audio file '{audio_file}' not found")
        sys.exit(1)
    
    transcribe_audio(audio_file)