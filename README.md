# Whisper Transcription API

Local GPU-accelerated speech-to-text API using Whisper.cpp on M4 Mac.

## Setup

### Prerequisites
- macOS with M4 chip
- Python 3.11+
- Homebrew

### Installation

1. **Install system dependencies:**
   ```bash
   brew install whisper-cpp portaudio
   ```

2. **Download Whisper model:**
   ```bash
   mkdir -p models
   curl -L https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin -o models/ggml-base.en.bin
   ```

3. **Setup Python environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

4. **Create data directory:**
   ```bash
   mkdir -p data
   ```

## Usage

### Start API Server
```bash
source venv/bin/activate
python api.py
```

Server runs on `http://localhost:8000`

### API Endpoints

#### 1. Smart Voice Activity Detection (Recommended)
```bash
curl -X POST "http://localhost:8000/smart-record-and-transcribe" \
  -H "Content-Type: application/json" \
  -d '{"silence_duration": 2.0, "volume_threshold": 0.01, "max_duration": 60}'
```
*Automatically starts recording, detects when you speak, and stops after 2 seconds of silence.*

#### 2. Record and Transcribe (Fixed Duration)
```bash
curl -X POST "http://localhost:8000/record-and-transcribe" \
  -H "Content-Type: application/json" \
  -d '{"duration": 5}'
```

#### 3. Start Recording (Manual Control)
```bash
curl -X POST "http://localhost:8000/record" \
  -H "Content-Type: application/json" \
  -d '{"duration": 10}'
```

#### 4. Check Recording Status
```bash
curl http://localhost:8000/record/status
```

#### 5. Stop Recording
```bash
curl -X POST http://localhost:8000/record/stop
```

#### 6. Upload and Transcribe File
```bash
curl -X POST "http://localhost:8000/transcribe" \
  -F "file=@your-audio-file.wav"
```

### Command Line Transcription
```bash
python transcribe.py your-audio-file.wav
```

## File Structure
```
whisper/
├── api.py              # FastAPI server
├── transcribe.py       # CLI transcription script
├── requirements.txt    # Python dependencies
├── README.md          # This file
├── venv/              # Python virtual environment
├── models/            # Whisper model files
│   └── ggml-base.en.bin
└── data/              # Transcription outputs
    └── YYYYMMDD_HHMMSS.txt
```

## Dependencies
- **whisper-cpp**: Local GPU-accelerated inference
- **portaudio**: Audio recording support
- **FastAPI**: Web API framework
- **pyaudio**: Python audio interface
- **uvicorn**: ASGI server

## Output Format
Transcriptions are saved with timestamp filenames:
- Format: `YYYYMMDD_HHMMSS.txt`
- Example: `20250821_143022.txt`