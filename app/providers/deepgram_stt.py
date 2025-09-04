
from typing import Tuple, List, Dict, Any, Optional
import os, requests

class DeepgramSTT:
    def __init__(self, api_key: Optional[str] = None, model: str = "nova-2"):
        self.api_key = api_key or os.getenv("DEEPGRAM_API_KEY")
        self.model = model
        if not self.api_key:
            raise RuntimeError("DEEPGRAM_API_KEY non impostata.")

    def transcribe(self, audio_path: str) -> Tuple[str, Optional[List[Dict[str, Any]]]]:
        url = "https://api.deepgram.com/v1/listen"
        headers = {"Authorization": f"Token {self.api_key}"}
        params = {"model": self.model, "punctuate": "true", "diarize": "false", "utterances": "false"}
        with open(audio_path, "rb") as f:
            resp = requests.post(url, headers=headers, params=params, data=f)
        resp.raise_for_status()
        data = resp.json()
        text = data.get("results", {}).get("channels", [{}])[0].get("alternatives", [{}])[0].get("transcript", "")
        # Deepgram free path here doesn't include timestamps; advanced options can.
        return text.strip(), None
