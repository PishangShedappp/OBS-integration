# OBS Live Captions (local)

This project streams audio from your mic/Voicemeeter into a FastAPI server running Faster-Whisper, and broadcasts transcriptions to an OBS Browser source overlay.

## Components
- `enhanced_obs_server.py`: FastAPI WebSocket server + Faster-Whisper transcription
- `obs_audio_client.py`: Streams audio (mic/Voicemeeter Virtual Input) to the server
- `obs_overlay.html`: Local HTML overlay for OBS Browser Source

## Install dependencies
If you don't already have them, install:

- Python 3.10+ (3.11 recommended)
- Packages:
  - fastapi
  - uvicorn[standard]
  - websockets
  - numpy
  - pyaudio
  - faster-whisper

On Windows, if installing `pyaudio` via `pip` fails, try installing with pipwin and then retry:

1) `pip install pipwin`
2) `pipwin install pyaudio`

## Start the server
In one terminal:

- `python enhanced_obs_server.py`

You should see the model load and the server listen on `0.0.0.0:8000`.

Tip: If you don't have an NVIDIA GPU/CUDA installed, edit `enhanced_obs_server.py` and set:
```
DEVICE = "cpu"
COMPUTE_TYPE = "int8"  # or "float32" if int8 not desired
```

## Start the audio client
In a second terminal, list your input devices to find Voicemeeter/Virtual Cable:

- `python obs_audio_client.py --list-devices`

Then run the client with the chosen device index (replace N):

- `python obs_audio_client.py --device-index N`

If your server is not on localhost or a different port, override:

- `python obs_audio_client.py --uri ws://<host>:8000/live-captioning --device-index N`

You should see "Connected to ws://.../live-captioning" and occasional "Transcription: { ... }" prints once it starts recognizing speech.

## Add the overlay in OBS
1. In OBS, add a Browser Source.
2. Enable "Local file" and browse to `obs_overlay.html` in this folder.
3. Set Width/Height to your canvas (e.g., 1920x1080) and check "Shutdown source when not visible" off if you want it to keep the connection.
4. Position it where you want.

The overlay connects to `ws://localhost:8000/obs-overlay` and will update when the server emits captions.

## How it flows
- Audio client -> `ws://localhost:8000/live-captioning` (binary PCM 16kHz audio)
- Server transcribes every chunk and broadcasts captions -> `ws://localhost:8000/obs-overlay`
- `obs_overlay.html` displays incoming `transcription` messages.

## Troubleshooting
- Overlay stuck at "Live captions will appear here...":
  - Ensure the overlay connects to `/obs-overlay` (not `/live-captioning`).
  - Ensure the audio client is running and actually sending audio (correct device index).
  - Watch the server console; you should see overlay connections and no errors.
- High latency: reduce `CHUNK_DURATION_SECONDS` in `enhanced_obs_server.py` (e.g., 1.0-2.0 seconds).
- GPU/CUDA issues: set `DEVICE = "cpu"` and lower the model size (e.g., `MODEL_SIZE = "small"` or `"base"`).
- PyAudio install on Windows: use `pipwin` as noted above.
- No text ever appears: check your mic/Voicemeeter levels, confirm 16kHz mono input, and verify the server is receiving data (add prints if needed).

## Notes
- By default, `CHUNK_DURATION_SECONDS = 5.0` to keep the code simple; you can trade latency and accuracy here.
- The overlay is kept simple and only shows the latest phrase. You can enhance it to buffer multiple lines or style differently.
