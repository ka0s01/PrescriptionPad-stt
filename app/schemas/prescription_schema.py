from typing import Optional

from pydantic import BaseModel, Field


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
