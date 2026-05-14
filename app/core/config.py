APP_VERSION = "1.0.0"

GROQ_LLM_MODEL     = "llama-3.3-70b-versatile"
GROQ_WHISPER_MODEL = "whisper-large-v3"

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".mp4", ".m4a", ".ogg", ".flac", ".webm", ".mpeg"}

MIC_SAMPLE_RATE  = 16_000   # Hz  — Whisper's native sample rate
MIC_CHANNELS     = 1        # mono
MIC_CHUNK_SECS   = 2        # seconds of audio per Groq request
MIC_FORMAT_BYTES = 2        # int16 = 2 bytes per sample
