
from typing import Protocol, Tuple, List, Dict, Any, Optional

class STTProvider(Protocol):
    def transcribe(self, audio_path: str) -> Tuple[str, Optional[List[Dict[str, Any]]]]:
        """
        Returns (full_text, stt_segments) where stt_segments is a list of {start,end,text}.
        """
        ...
