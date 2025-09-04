
import os
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv

# Load .env from a mounted /config/.env (override any existing)
print(f"[DEBUG] Loading configuration...")
print(f"[DEBUG] Current working directory: {os.getcwd()}")
print(f"[DEBUG] Looking for .env in: /config/.env")

if os.path.exists("/config/.env"):
    print(f"[DEBUG] Loading .env from: /config/.env")
    load_dotenv("/config/.env", override=True)
else:
    print(f"[DEBUG] No .env file found at /config/.env")
    
# Also load local .env if present (non-override)
load_dotenv(".env", override=False)

# Log key configuration values (without sensitive data)
print(f"[DEBUG] STT_PROVIDER: {os.getenv('STT_PROVIDER', 'not set')}")
print(f"[DEBUG] TEXT_MODEL: {os.getenv('TEXT_MODEL', 'not set')}")
print(f"[DEBUG] DIARIZATION_ENABLED: {os.getenv('DIARIZATION_ENABLED', 'not set')}")
print(f"[DEBUG] OPENAI_API_KEY: {'set' if os.getenv('OPENAI_API_KEY') else 'not set'}")

@dataclass
class Config:
    # Audio
    speed: float = float(os.getenv("AUDIO_SPEED", "2.0"))
    # Diarization
    diarization_enabled: bool = os.getenv("DIARIZATION_ENABLED", "true").lower() in {"1","true","yes","on"}
    pyannote_model: Optional[str] = os.getenv("PYANNOTE_MODEL", "pyannote/speaker-diarization-3.1")
    hf_token: Optional[str] = os.getenv("HUGGINGFACE_TOKEN") or os.getenv("PYANNOTE_AUTH_TOKEN")
    # Providers
    stt_provider: str = os.getenv("STT_PROVIDER", "openai")  # openai|deepgram|assemblyai|whisper
    # OpenAI
    openai_api_key: Optional[str] = os.getenv("OPENAI_API_KEY")
    transcribe_model: Optional[str] = os.getenv("TRANSCRIBE_MODEL", "whisper-1")  # default whisper-1 to get timestamps
    text_model: Optional[str] = os.getenv("TEXT_MODEL", "gpt-4o-mini")
    # Local Whisper
    whisper_model: str = os.getenv("WHISPER_MODEL", "small")
    # Output / persistence
    output_dir: str = os.getenv("OUTPUT_DIR", "/data/output")
    # Misc
    app_base_url: str = os.getenv("APP_BASE_URL", "")  # for absolute links if reverse-proxied
