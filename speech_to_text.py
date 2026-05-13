from __future__ import annotations

import os
import sys
import struct
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from dotenv import load_dotenv
from groq import Groq

load_dotenv()


SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".mp4", ".m4a", ".ogg", ".flac", ".webm", ".mpeg"}

MIC_SAMPLE_RATE  = 16_000   # Hz  — Whisper's native sample rate
MIC_CHANNELS     = 1        # mono
MIC_CHUNK_SECS   = 2        # seconds of audio per Groq request
MIC_FORMAT_BYTES = 2        # int16 = 2 bytes per sample


#Helper functions for both file and mic transcription paths
def _get_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY not set.\n"
            "1. Sign up free at https://console.groq.com\n"
            "2. Create an API key under 'API Keys'\n"
            "3. Add  GROQ_API_KEY=gsk_...  to your .env file"
        )
    return Groq(api_key=api_key)


def _whisper(client: Groq, audio_bytes: bytes, filename: str = "audio.wav", language: Optional[str] = None) -> str:
    #Send audio bytes to Groq Whisper Large V3, return transcript string.
    kwargs: dict = dict(
        file=(filename, audio_bytes),
        model="whisper-large-v3",
        response_format="text",
        temperature=0.0,   # deterministic — critical for medical terminology
    )
    if language:
        kwargs["language"] = language
    return str(client.audio.transcriptions.create(**kwargs)).strip()


def _pcm_to_wav(pcm_bytes: bytes) -> bytes:
    #Wrap raw PCM int16 bytes in a WAV header so Groq can parse it
    data_size   = len(pcm_bytes)
    byte_rate   = MIC_SAMPLE_RATE * MIC_CHANNELS * MIC_FORMAT_BYTES
    block_align = MIC_CHANNELS * MIC_FORMAT_BYTES
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + data_size, b"WAVE",
        b"fmt ", 16, 1, MIC_CHANNELS, MIC_SAMPLE_RATE,
        byte_rate, block_align, MIC_FORMAT_BYTES * 8,
        b"data", data_size,
    )
    return header + pcm_bytes


#sends the audio file to Groq Whisper
def transcribe_file(audio_path: str | Path, language: Optional[str] = None) -> str:
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if audio_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported format '{audio_path.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    client = _get_client()
    with open(audio_path, "rb") as f:
        return _whisper(client, f.read(), filename=audio_path.name, language=language)


def transcribe_audio(audio_path: str) -> str:
    """Compatibility wrapper used by app.py."""
    return transcribe_file(audio_path)


def transcribe_file_bytes(audio_bytes: bytes, filename: str = "audio.wav", language: Optional[str] = None) -> str:
    #Transcribe raw audio bytes (e.g. from a FastAPI UploadFile).
    
    suffix = Path(filename).suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name
    try:
        return transcribe_file(tmp_path, language=language)
    finally:
        os.unlink(tmp_path)


# 2. MIC STREAMING  →  2-second batches sent to Groq in parallel
def transcribe_stream(
    duration_seconds: Optional[float] = None,
    chunk_seconds: float = MIC_CHUNK_SECS,
    language: Optional[str] = None,
    on_chunk: Optional[Callable[[str], None]] = None,
) -> str:
    """
    Record from the default microphone in `chunk_seconds` batches.
    Each batch is sent to Groq Whisper in a background thread so recording
    continues uninterrupted. Results are printed as they arrive and stitched
    into a final transcript at the end.

    Latency profile:
      - Recording lag  : chunk_seconds (2 s default)
      - Groq RTT       : ~200-400 ms
      - Effective lag  : ~2-3 s   ← feels near-real-time for dictation

    Args:
        duration_seconds : Stop after N seconds. None = run until Ctrl-C.
        chunk_seconds    : Batch size in seconds (default 2).
        language         : ISO-639-1 code. None = auto-detect.
        on_chunk         : Optional callback(str) after each chunk transcript.

    Returns:
        Full stitched transcript as a single string.

    Requires:
        pip install pyaudio
        Ubuntu: sudo apt-get install portaudio19-dev python3-pyaudio
    """
    try:
        import pyaudio  # type: ignore
    except ImportError:
        raise ImportError(
            "PyAudio is required for microphone input.\n"
            "  pip install pyaudio\n"
            "  Ubuntu: sudo apt-get install portaudio19-dev python3-pyaudio"
        )

    client     = _get_client()
    finals     : list[tuple[int, str]] = []  # (chunk_index, text) — preserves order
    lock       = threading.Lock()
    threads    : list[threading.Thread] = []

    samples_per_chunk = int(MIC_SAMPLE_RATE * chunk_seconds)

    pa = pyaudio.PyAudio()
    stream = pa.open(
        format=pyaudio.paInt16,
        channels=MIC_CHANNELS,
        rate=MIC_SAMPLE_RATE,
        input=True,
        frames_per_buffer=samples_per_chunk,
    )

    print(f"[STT] 🎙  Recording in {chunk_seconds}s chunks via Groq Whisper Large V3…", flush=True)
    print(f"[STT]     Press Ctrl-C to stop.", flush=True)

    start_time  = time.time()
    chunk_index = 0

    def _transcribe_chunk(wav: bytes, idx: int) -> None:
        """Background thread: send one chunk to Groq, store result."""
        try:
            t0   = time.perf_counter()
            text = _whisper(client, wav, filename="chunk.wav", language=language)
            ms   = (time.perf_counter() - t0) * 1000
            if text:
                with lock:
                    finals.append((idx, text))
                print(f"\r[STT] chunk {idx:02d} ({ms:.0f}ms): {text}", flush=True)
                if on_chunk:
                    on_chunk(text)
        except Exception as exc:
            print(f"\n[STT] chunk {idx} error: {exc}", file=sys.stderr, flush=True)

    try:
        while True:
            # ── Duration limit check ─────────────────────────────────────────
            elapsed = time.time() - start_time
            if duration_seconds and elapsed >= duration_seconds:
                print(f"\n[STT] Duration limit ({duration_seconds}s) reached.", flush=True)
                break

            # ── Record one chunk ─────────────────────────────────────────────
            pcm_frames : list[bytes] = []
            samples_read = 0
            chunk_start  = time.time()

            while samples_read < samples_per_chunk:
                # Don't overshoot the duration limit
                if duration_seconds:
                    remaining = duration_seconds - (time.time() - start_time)
                    if remaining <= 0:
                        break

                read_n = min(samples_per_chunk - samples_read, 1024)
                data   = stream.read(read_n, exception_on_overflow=False)
                pcm_frames.append(data)
                samples_read += read_n

            if not pcm_frames:
                break

            pcm_bytes = b"".join(pcm_frames)

            # Skip chunks that are too short (< 0.1 s) — Groq rejects them
            min_bytes = int(MIC_SAMPLE_RATE * 0.1) * MIC_FORMAT_BYTES
            if len(pcm_bytes) < min_bytes:
                continue

            wav_bytes = _pcm_to_wav(pcm_bytes)
            chunk_index += 1

            t = threading.Thread(
                target=_transcribe_chunk,
                args=(wav_bytes, chunk_index),
                daemon=True,
            )
            threads.append(t)
            t.start()

    except KeyboardInterrupt:
        print("\n[STT] Stopped by user.", flush=True)
    finally:
        stream.stop_stream()
        stream.close()
        pa.terminate()

    # Wait for all in-flight Groq requests to finish
    print("[STT] Waiting for final chunks…", flush=True)
    for t in threads:
        t.join(timeout=10.0)

    # Sort by original chunk order and join
    finals.sort(key=lambda x: x[0])
    full_transcript = " ".join(text for _, text in finals).strip()

    print(f"\n[STT] ✅ Complete transcript ({len(full_transcript)} chars):")
    print(full_transcript)
    return full_transcript


# ─────────────────────────────────────────────────────────────────────────────
# CLI smoke-test:  python speech_to_text.py file audio.wav
#                  python speech_to_text.py mic --duration 15
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    ap  = argparse.ArgumentParser(description="MediCate STT — Groq Whisper Large V3")
    sub = ap.add_subparsers(dest="cmd")

    pf = sub.add_parser("file", help="Transcribe an audio file")
    pf.add_argument("path", help="Path to audio file")
    pf.add_argument("--lang", default=None, help="ISO-639-1 code, e.g. en")

    pm = sub.add_parser("mic", help="Record mic in 2s chunks → Groq")
    pm.add_argument("--duration", type=float, default=None, help="Max seconds to record")
    pm.add_argument("--chunk",    type=float, default=2.0,  help="Chunk size in seconds")
    pm.add_argument("--lang",     default=None)

    args = ap.parse_args()

    if args.cmd == "file":
        print(transcribe_file(args.path, language=args.lang))
    elif args.cmd == "mic":
        print(transcribe_stream(
            duration_seconds=args.duration,
            chunk_seconds=args.chunk,
            language=args.lang,
        ))
    else:
        ap.print_help()
