# obs_audio_client.py
import asyncio
import websockets
import pyaudio
import json
import time
import argparse

# Audio configuration (must match your server settings)
SAMPLE_RATE = 16000
CHUNK_SIZE = 512  # Smaller chunks for lower latency
FORMAT = pyaudio.paInt16
CHANNELS = 1


def list_input_devices(p: pyaudio.PyAudio):
    print("Available input devices:")
    for i in range(p.get_device_count()):
        info = p.get_device_info_by_index(i)
        if int(info.get('maxInputChannels', 0)) > 0:
            print(f"  [{i}] {info.get('name')} - {int(info.get('defaultSampleRate'))} Hz, channels: {info.get('maxInputChannels')}")


async def stream_audio_to_websocket(websocket_uri, input_device_index=None, chunk_size=CHUNK_SIZE, sample_rate=SAMPLE_RATE):
    """Stream audio from microphone/Virtual Audio Cable to WebSocket"""
    audio = pyaudio.PyAudio()

    # Open audio stream (you can change input_device_index for Virtual Audio Cable)
    stream = audio.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=sample_rate,
        input=True,
        frames_per_buffer=chunk_size,
        input_device_index=input_device_index
    )

    try:
        async with websockets.connect(websocket_uri) as websocket:
            print(f"Connected to {websocket_uri}")

            while True:
                # Read audio data
                data = stream.read(chunk_size, exception_on_overflow=False)

                # Send audio data to WebSocket
                await websocket.send(data)

                # Optionally receive and print transcriptions
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=0.01)
                    print(f"Transcription: {response}")
                except asyncio.TimeoutError:
                    pass  # No response yet, continue streaming

    except websockets.exceptions.ConnectionClosed:
        print("WebSocket connection closed")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        stream.stop_stream()
        stream.close()
        audio.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OBS audio client: stream mic/Voicemeeter audio to Whisper server")
    parser.add_argument("--uri", default="ws://157.157.221.29:8000/live-captioning", help="WebSocket URI of the server")
    parser.add_argument("--device-index", type=int, default=None, help="Input device index (use --list-devices to find)")
    parser.add_argument("--list-devices", action="store_true", help="List available input devices and exit")
    parser.add_argument("--chunk", type=int, default=CHUNK_SIZE, help="Frames per buffer (lower = lower latency)")
    parser.add_argument("--rate", type=int, default=SAMPLE_RATE, help="Sample rate (must match server, default 16000)")
    args = parser.parse_args()

    if args.list_devices:
        pa = pyaudio.PyAudio()
        try:
            list_input_devices(pa)
        finally:
            pa.terminate()
    else:
        asyncio.run(stream_audio_to_websocket(args.uri, args.device_index, args.chunk, args.rate))