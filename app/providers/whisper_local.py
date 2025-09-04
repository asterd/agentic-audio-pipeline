
from typing import Tuple, List, Dict, Any, Optional
import os

class LocalWhisperSTT:
    """
    Local transcription with timestamps using openai-whisper.
    """
    def __init__(self, model: str = "small"):
        import whisper  # type: ignore
        self.whisper = whisper
        self.model = self.whisper.load_model(model)

    def transcribe(self, audio_path: str) -> Tuple[str, Optional[List[Dict[str, Any]]]]:
        result = self.model.transcribe(audio_path)
        text = (result.get("text") or "").strip()
        segs = []
        for s in result.get("segments", []):
            segs.append({"start": float(s.get("start", 0.0)),
                         "end": float(s.get("end", 0.0)),
                         "text": (s.get("text") or "").strip()})
        return text, segs
