# enhanced_obs_server.py
import asyncio
import numpy as np
import io
import time
import os
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from faster_whisper import WhisperModel
import uvicorn
import json
from typing import Dict, List, Set

# Add these at the top of your file
HALLUCINATION_PHRASES = {
    "terima kasih kerana menonton",
    "terima kasih",
    "sayang",
    "saya cuba menunjukkan suara",
    "saya akan lakukannya di sini",
    "saya akan buatnya di sini"
}

ENERGY_THRESHOLD = 0.015  # Adjust based on your environment

def has_speech(audio_data, threshold=ENERGY_THRESHOLD):
    """Check if audio has sufficient energy to contain speech"""
    return np.abs(audio_data).mean() > threshold

def is_likely_hallucination(text: str) -> bool:
    """Detect common hallucination patterns"""
    text_lower = text.lower().strip()
    
    # Check against known phrases
    if any(phrase in text_lower for phrase in HALLUCINATION_PHRASES):
        return True
    
    # Check for very short or empty text
    if len(text_lower) < 5:
        return True
    
    # Check for excessive repetition
    words = text_lower.split()
    if len(words) > 2 and len(set(words)) / len(words) < 0.5:
        return True
        
    return False

"""Low-latency configuration (env overridable)"""
BEAM_SIZE = int(os.getenv("BEAM_SIZE", "5"))  # 1=greedy, fastest
LANGUAGE = os.getenv("LANGUAGE", "ms")

MODEL_SIZE = os.getenv("MODEL_SIZE", "medium")
DEVICE = os.getenv("DEVICE", "cuda")
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "float32")

# Define missing constants
SAMPLE_RATE = 16000  # Standard sample rate for Whisper
CHUNK_DURATION_SECONDS = 5  # Process audio in 5-second chunks
OVERLAP_SECONDS = 1  # 1-second overlap to avoid cutting words

model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
print(f"Faster-Whisper Model '{MODEL_SIZE}' loaded on {DEVICE}")

app = FastAPI()

# Track connections and their buffers
connections: Dict[str, dict] = {}
overlay_clients: Set[WebSocket] = set()
last_caption_text: str = ""


@app.websocket("/live-captioning")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    session_id = str(time.time())

    connections[session_id] = {
        'websocket': websocket,
        'audio_buffer': np.array([], dtype=np.float32),
        'last_end_time': 0.0,
        'connected_at': time.time()
    }

    print(f"New connection: {session_id}")

    try:
        while True:
            raw_bytes = await websocket.receive_bytes()
            audio_chunk = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0

            conn_data = connections[session_id]
            conn_data['audio_buffer'] = np.concatenate([conn_data['audio_buffer'], audio_chunk])

            if len(conn_data['audio_buffer']) >= int(SAMPLE_RATE * CHUNK_DURATION_SECONDS):
                process_data = conn_data['audio_buffer']

                segments, _ = model.transcribe(
                    process_data,
                    language=LANGUAGE,
                    beam_size=BEAM_SIZE,
                    vad_filter=True,
                    vad_parameters=dict(
                        threshold=0.5,  # Default is 0.5, try 0.6-0.7 for stricter detection
                        min_speech_duration_ms=250,  # Ignore very short sounds
                        min_silence_duration_ms=2000  # Require longer silence to split
                    ),
                    word_timestamps=False,
                )

                current_segments = list(segments)

                if current_segments:
                    for segment in current_segments:
                        start = segment.start + conn_data['last_end_time']
                        end = segment.end + conn_data['last_end_time']
                        text = segment.text.strip()

                        # Send transcription data
                        response = {
                            'type': 'transcription',
                            'start': round(start, 2),
                            'end': round(end, 2),
                            'text': text,
                            'timestamp': time.time()
                        }

                        # Send back to the audio client
                        await websocket.send_text(json.dumps(response))

                        # Update last caption and broadcast to overlay clients
                        global last_caption_text
                        last_caption_text = text
                        await broadcast_to_overlays({
                            'type': 'transcription',
                            'text': text,
                            'start': round(start, 2),
                            'end': round(end, 2),
                        })
                        conn_data['last_end_time'] = end

                    # Keep a small overlap for context to avoid cutting words
                    keep_samples = int(OVERLAP_SECONDS * SAMPLE_RATE)
                    conn_data['audio_buffer'] = process_data[-keep_samples:] if keep_samples > 0 else np.array([], dtype=np.float32)
                    # Advance time by processed length minus overlap
                    conn_data['last_end_time'] += max(CHUNK_DURATION_SECONDS - OVERLAP_SECONDS, 0.0)
                else:
                    # No segments detected, still move the timeline and keep overlap
                    keep_samples = int(OVERLAP_SECONDS * SAMPLE_RATE)
                    conn_data['audio_buffer'] = process_data[-keep_samples:] if keep_samples > 0 else np.array([], dtype=np.float32)
                    conn_data['last_end_time'] += max(CHUNK_DURATION_SECONDS - OVERLAP_SECONDS, 0.0)

    except WebSocketDisconnect:
        print(f"Connection closed: {session_id}")
    except Exception as e:
        print(f"Error in connection {session_id}: {e}")
    finally:
        if session_id in connections:
            del connections[session_id]


@app.websocket("/obs-overlay")
async def obs_overlay_endpoint(websocket: WebSocket):
    """WebSocket endpoint for OBS browser source overlay"""
    await websocket.accept()
    overlay_clients.add(websocket)

    try:
        # Send current transcription to new connection (if any)
        await websocket.send_text(json.dumps({'type': 'init', 'text': last_caption_text}))

        # Keep the connection alive; we don't expect messages from overlay
        while True:
            try:
                # Wait for any ping/messages; timeout keeps coroutine cancellable
                await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
            except asyncio.TimeoutError:
                # Periodic no-op to keep the task alive
                continue
    except WebSocketDisconnect:
        pass
    finally:
        if websocket in overlay_clients:
            overlay_clients.remove(websocket)


async def broadcast_to_overlays(message: dict):
    """Broadcast a JSON-serializable message to all connected overlay clients."""
    if not overlay_clients:
        return
    dead_clients = []
    text = json.dumps(message)
    for client in list(overlay_clients):
        try:
            await client.send_text(text)
        except Exception:
            dead_clients.append(client)
    for dc in dead_clients:
        if dc in overlay_clients:
            overlay_clients.remove(dc)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)