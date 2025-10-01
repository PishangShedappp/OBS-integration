import asyncio
import numpy as np
import io
import time
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from faster_whisper import WhisperModel
import uvicorn

# --- Configuration ---
# NOTE: Set this based on your client's audio format!
SAMPLE_RATE = 16000  # OBS/Client must stream at 16000 Hz
CHUNK_DURATION_SECONDS = 5.0  # How long of an audio chunk to process at a time (trade-off: latency vs. accuracy)
BYTES_PER_SAMPLE = 2  # 16-bit PCM audio (S16_LE)
MIN_SILENCE_DURATION_MS = 300  # Shorter silence check for faster feedback

# Initialize the faster-whisper model (Load once on startup)
MODEL_SIZE = "medium"
# Use "cuda" if you have an NVIDIA GPU, otherwise use "cpu"
DEVICE = "cuda"
COMPUTE_TYPE = "float16"  # Use "float16" for GPU for speed

try:
    # Model is loaded globally for faster startup of requests
    model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
    print(f"Faster-Whisper Model '{MODEL_SIZE}' loaded on {DEVICE}")
except Exception as e:
    print(f"Error loading model: {e}. Check your device and compute_type settings.")
    model = None

app = FastAPI()

# Global dictionary to track the last end time for non-speech detection
last_end_time_map = {}


@app.websocket("/live-captioning")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint to receive audio stream and send back transcription."""
    await websocket.accept()
    print("New WebSocket connection accepted.")

    # Each connection gets its own buffer and last_end_time tracker
    audio_buffer = np.array([], dtype=np.float32)
    session_id = str(time.time())  # Simple unique ID for the session
    last_end_time_map[session_id] = 0.0

    # Number of bytes in a full chunk
    chunk_size_bytes = int(SAMPLE_RATE * CHUNK_DURATION_SECONDS * BYTES_PER_SAMPLE)

    try:
        while True:
            # 1. Receive audio data from the client
            raw_bytes = await websocket.receive_bytes()

            # Convert raw bytes (S16_LE) to float32 numpy array,
            # which is what Whisper expects (normalized from -1.0 to 1.0)
            audio_chunk = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0

            # 2. Append to the continuous audio buffer
            audio_buffer = np.concatenate([audio_buffer, audio_chunk])

            # 3. Process only if the buffer is large enough
            if len(audio_buffer) >= int(SAMPLE_RATE * CHUNK_DURATION_SECONDS):

                # Create a temporary array to process, leaving the remaining for the next loop
                process_data = audio_buffer

                # --- Transcription ---
                segments, _ = model.transcribe(
                    process_data,
                    language='en',  # Set your target language or use None for auto-detection
                    beam_size=5,
                    # VAD filter helps filter out large chunks of silence before running inference
                    vad_filter=True,
                    vad_parameters=dict(min_silence_duration_ms=MIN_SILENCE_DURATION_MS),
                    word_timestamps=False  # Keep this off for low-latency
                )

                # Get the results and clear the buffer for the *confirmed* end time
                current_segments = list(segments)

                # If we got any segments, process and send them
                if current_segments:
                    for segment in current_segments:
                        start = segment.start + last_end_time_map[session_id]
                        end = segment.end + last_end_time_map[session_id]
                        text = segment.text.strip()

                        # Detect and send NON-SPEECH (gap) before the segment starts
                        gap_start = last_end_time_map[session_id]
                        gap_end = start
                        if (gap_end - gap_start) > 0.3:  # Report gaps > 300ms
                            await websocket.send_text(
                                f"{{'type': 'non-speech', 'start': {gap_start:.2f}, 'end': {gap_end:.2f}}}")

                        # Send the SPEECH segment
                        await websocket.send_text(
                            f"{{'type': 'speech', 'start': {start:.2f}, 'end': {end:.2f}, 'text': '{text}'}}")

                        # Update the last confirmed time
                        last_end_time_map[session_id] = end

                    # Trimming the audio buffer is highly complex in a simple example.
                    # For this *simplified* stream, we assume we process the whole thing
                    # for the best accuracy, and then reset the buffer.
                    audio_buffer = np.array([], dtype=np.float32)
                else:
                    # If no speech was detected in the chunk, keep the buffer small to avoid memory overflow
                    # In a real app, you'd use a more sophisticated VAD check here.
                    audio_buffer = np.array([], dtype=np.float32)

                    # Update the current time based on the amount of audio we've *consumed*
                    # This prevents the final output times from being wrong.
                    last_end_time_map[session_id] += CHUNK_DURATION_SECONDS

    except WebSocketDisconnect:
        print("Client disconnected.")
    except Exception as e:
        print(f"An error occurred: {e}")
        try:
            await websocket.close()
        except Exception:
            pass
    finally:
        # Clean up the session tracking
        if session_id in last_end_time_map:
            del last_end_time_map[session_id]
        print(f"WebSocket session closed for {session_id}.")


if __name__ == "__main__":
    # You need to run this with 'uvicorn main:app --host 0.0.0.0 --port 8000'
    uvicorn.run(app, host="0.0.0.0", port=8000)