"""
main.py
=======
FastAPI entry point for MediCate STT API.

Pipeline (single endpoint, two input modes):
  Audio  ──►  Groq Whisper Large V3  ──►  raw transcript
          ──►  Groq Llama 3.3 70B    ──►  structured prescription JSON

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
  uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.endpoints import router
from app.core.config import APP_VERSION


app = FastAPI(
    title="MediCate STT API",
    description=(
        "Converts doctor audio (file upload or live microphone) into a "
        "structured prescription JSON.\n\n"
        "**STT**: Groq Whisper Large V3  \n"
        "**Parser**: Groq Llama 3.3 70B"
    ),
    version=APP_VERSION,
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

app.include_router(router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True, log_level="info")
