"""
app.py
======
FastAPI server for MediCate.

Pipeline (single endpoint, two input modes):
  Audio  ──►  Groq Whisper Large V3  ──►  raw transcript
          ──►  Mistral (Ollama)       ──►  structured prescription JSON

Endpoints
---------
  POST /transcribe/file
      Multipart form-data
        - file     : audio file (wav, mp3, m4a, flac, ogg, webm)
        - language : (optional) ISO-639-1 code, e.g. "en"
      Returns: PrescriptionResponse

  POST /transcribe/mic
      JSON body: { "duration_seconds": 15 }
      Records from the server's microphone in 2-second Groq batches.
      Returns: PrescriptionResponse
      Note: microphone is on the server host — use locally.

  GET  /health
      Returns: { "status": "ok", "version": "1.0.0" }

Interactive docs: http://localhost:8000/docs

Run
---
  uvicorn app:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import os
import time
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

load_dotenv()

from speech_to_text import transcribe_file_bytes, transcribe_stream
from parser import parse_prescription


# ─────────────────────────────────────────────────────────────────────────────
# App
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="MediCate STT API",
    description=(
        "Converts doctor audio (file upload or live microphone) into a "
        "structured prescription JSON.\n\n"
        "**STT**: Groq Whisper Large V3  \n"
        "**Parser**: Mistral via Ollama (local)"
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# Schemas
# ─────────────────────────────────────────────────────────────────────────────

class MicRequest(BaseModel):
    duration_seconds: Optional[float] = Field(
        default=10.0,
        description="Seconds to record from microphone (max 300).",
        gt=0,
        le=300,
    )
    chunk_seconds: float = Field(
        default=2.0,
        description="Batch size sent to Groq per chunk. Lower = more responsive.",
        gt=0.5,
        le=10.0,
    )


class PrescriptionResponse(BaseModel):
    transcript:       str   = Field(description="Raw transcript from Groq Whisper")
    prescription:     dict  = Field(description="Structured prescription JSON")
    elapsed_stt_ms:   float = Field(description="Time for STT step (ms)")
    elapsed_parse_ms: float = Field(description="Time for parser step (ms)")
    elapsed_total_ms: float = Field(description="Total pipeline time (ms)")


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline helper
# ─────────────────────────────────────────────────────────────────────────────

def _parse_and_respond(transcript: str, stt_ms: float) -> PrescriptionResponse:
    """Run the Ollama/Mistral parser on a transcript and wrap into response."""
    t0 = time.perf_counter()
    try:
        prescription = parse_prescription(transcript)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Parser error (is Ollama running? → ollama serve): {exc}",
        )
    parse_ms = (time.perf_counter() - t0) * 1000

    return PrescriptionResponse(
        transcript=transcript,
        prescription=prescription,
        elapsed_stt_ms=round(stt_ms, 1),
        elapsed_parse_ms=round(parse_ms, 1),
        elapsed_total_ms=round(stt_ms + parse_ms, 1),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["Meta"])
async def health():
    """Liveness check."""
    return {"status": "ok", "version": app.version}


@app.post(
    "/transcribe/file",
    response_model=PrescriptionResponse,
    tags=["Transcription"],
    summary="Upload audio file → prescription JSON",
)
async def transcribe_file_endpoint(
    file: UploadFile = File(..., description="Audio file: wav, mp3, m4a, flac, ogg, webm"),
    language: Optional[str] = Form(default=None, description="ISO-639-1 code e.g. 'en'"),
):
    """
    **File upload flow** — powered by Groq Whisper Large V3

    1. Receive audio via multipart upload
    2. Transcribe with Groq (~200-400 ms)
    3. Parse with Mistral/Ollama
    4. Return structured prescription JSON + timing stats
    """
    filename     = file.filename or "audio.wav"
    content_type = (file.content_type or "").lower()

    # Loose MIME check — browsers send various audio/* subtypes
    allowed = ("audio/", "video/", "application/octet-stream")
    if not any(content_type.startswith(p) for p in allowed):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Expected an audio file, got content-type='{content_type}'.",
        )

    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    # ── STT ──────────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    try:
        transcript = transcribe_file_bytes(audio_bytes, filename=filename, language=language)
    except EnvironmentError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Groq STT error: {exc}")
    stt_ms = (time.perf_counter() - t0) * 1000

    if not transcript:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="STT returned empty transcript — check audio quality or language.",
        )

    return _parse_and_respond(transcript, stt_ms)


@app.post(
    "/transcribe/mic",
    response_model=PrescriptionResponse,
    tags=["Transcription"],
    summary="Record microphone → prescription JSON",
)
async def transcribe_mic_endpoint(body: MicRequest = MicRequest()):
    """
    **Microphone flow** — Groq Whisper in 2-second batch chunks

    1. Record from default microphone for `duration_seconds`
    2. Every `chunk_seconds` of audio is sent to Groq in a background thread
    3. Chunk transcripts are stitched in order
    4. Full transcript is parsed by Mistral/Ollama
    5. Structured prescription JSON is returned

    > ⚠️ The microphone is read from the **server host machine**.
    > Run this server locally when using this endpoint.
    """
    t0 = time.perf_counter()
    try:
        transcript = transcribe_stream(
            duration_seconds=body.duration_seconds,
            chunk_seconds=body.chunk_seconds,
        )
    except EnvironmentError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Mic/STT error: {exc}")
    stt_ms = (time.perf_counter() - t0) * 1000

    if not transcript:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No speech detected — check microphone and try again.",
        )

    return _parse_and_respond(transcript, stt_ms)


# ─────────────────────────────────────────────────────────────────────────────
# Dev entry-point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True, log_level="info")
