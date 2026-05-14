from __future__ import annotations

import time
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.core.config import APP_VERSION
from app.schemas.prescription_schema import MicRequest, PrescriptionResponse
from app.services.prescription_service import parse_prescription
from app.services.stt_service import transcribe_file_bytes, transcribe_stream

router = APIRouter()


def _parse_and_respond(transcript: str, stt_ms: float) -> PrescriptionResponse:
    """Run the parser on a transcript and wrap into response."""
    t0 = time.perf_counter()
    try:
        prescription = parse_prescription(transcript)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Parser error: {exc}",
        )
    parse_ms = (time.perf_counter() - t0) * 1000

    return PrescriptionResponse(
        transcript=transcript,
        prescription=prescription,
        elapsed_stt_ms=round(stt_ms, 1),
        elapsed_parse_ms=round(parse_ms, 1),
        elapsed_total_ms=round(stt_ms + parse_ms, 1),
    )


@router.get("/health", tags=["Meta"])
async def health():
    """Liveness check."""
    return {"status": "ok", "version": APP_VERSION}


@router.post(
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
    3. Parse with Groq Llama 3.3 70B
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


@router.post(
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
    4. Full transcript is parsed by Groq Llama 3.3 70B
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
