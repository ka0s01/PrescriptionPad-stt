from __future__ import annotations

import os
import struct
from typing import Optional

from groq import Groq

from app.core.config import (
    GROQ_WHISPER_MODEL,
    MIC_SAMPLE_RATE,
    MIC_CHANNELS,
    MIC_FORMAT_BYTES,
)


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
        model=GROQ_WHISPER_MODEL,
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
