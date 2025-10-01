import asyncio
import websockets
import pyaudio
import numpy as np
import time

# --- Configuration (MUST match server settings) ---
SAMPLE_RATE = 16000  # 16000 Hz
CHUNK_DURATION_SECONDS = 5.0
BYTES_PER_SAMPLE = 2  # 16-bit PCM audio (S16_LE)
CHANNELS = 1
FORMAT = pyaudio.paInt16
# Calculate chunk size in frames (samples)
CHUNK_FRAMES = int(SAMPLE_RATE * CHUNK_DURATION_SECONDS)

# WebSocket Server URL
WS_URL = "ws://localhost:8000/live-captioning"


async def record_and_stream():
    """Captures microphone audio and streams it to the FastAPI WebSocket server."""
    audio = pyaudio.PyAudio()

    # Open the microphone stream
    stream = audio.open(format=FORMAT,
                        channels=CHANNELS,
                        rate=SAMPLE_RATE,
                        input=True,
                        frames_per_buffer=1024)  # Smaller buffer for lower latency capture

    print(
        f"🎤 Recording from mic at {SAMPLE_RATE}Hz. Chunking audio into {CHUNK_FRAMES} frames ({CHUNK_DURATION_SECONDS} seconds).")

    try:
        async with websockets.connect(WS_URL) as websocket:
            print(f"🔗 Connected to {WS_URL}. Start speaking!")

            # Use a smaller buffer for reading from PyAudio and accumulate them
            # into chunks of the required size for the server.
            # Using 1024 frames for low latency reading from the mic
            READ_CHUNK_FRAMES = 1024

            # Buffer to accumulate audio until a full CHUNK_FRAMES is reached
            audio_data_buffer = b''

            # 1. Start a separate task to receive transcription results
            receive_task = asyncio.create_task(receive_transcription(websocket))

            # 2. Main loop to capture and send audio
            while True:
                # Read a small chunk from the microphone
                raw_data = await asyncio.to_thread(stream.read, READ_CHUNK_FRAMES, exception_on_overflow=False)
                audio_data_buffer += raw_data

                # Check if we have enough data to send a full server chunk
                if len(audio_data_buffer) >= CHUNK_FRAMES * BYTES_PER_SAMPLE:
                    # Take the full chunk size
                    chunk_to_send = audio_data_buffer[:CHUNK_FRAMES * BYTES_PER_SAMPLE]

                    # Keep the remainder for the next loop
                    audio_data_buffer = audio_data_buffer[CHUNK_FRAMES * BYTES_PER_SAMPLE:]

                    # Send the raw bytes to the server
                    await websocket.send(chunk_to_send)
                    # print(f"-> Sent {len(chunk_to_send)} bytes.")


    except websockets.exceptions.ConnectionClosedOK:
        print("❌ Connection closed by server.")
    except ConnectionRefusedError:
        print(f"❌ Connection Refused. Is the server running at {WS_URL}?")
    except KeyboardInterrupt:
        print("\n👋 Client shutting down.")
    finally:
        # Stop and close the stream
        stream.stop_stream()
        stream.close()
        audio.terminate()
        # Cancel the receive task if it's still running
        if 'receive_task' in locals() and not receive_task.done():
            receive_task.cancel()
        print("Microphone stream closed.")


async def receive_transcription(websocket: websockets.WebSocketClientProtocol):
    """Receives and prints transcription results from the server."""
    try:
        while True:
            # The server sends back text messages
            message = await websocket.recv()
            print(f"\n<- Result: {message}")
    except websockets.exceptions.ConnectionClosed:
        # Connection closed is expected when the sender task finishes
        pass


if __name__ == "__main__":
    try:
        asyncio.run(record_and_stream())
    except KeyboardInterrupt:
        print("\nExiting program.")