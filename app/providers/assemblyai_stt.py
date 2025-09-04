
from typing import Tuple, List, Dict, Any, Optional
import os, time, requests

class AssemblyAISTT:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key or os.getenv("ASSEMBLYAI_API_KEY")
        if not self.api_key:
            raise RuntimeError("ASSEMBLYAI_API_KEY non impostata.")
        self.model = model

    def transcribe(self, audio_path: str) -> Tuple[str, Optional[List[Dict[str, Any]]]]:
        headers = {"authorization": self.api_key}
        with open(audio_path, "rb") as f:
            up = requests.post("https://api.assemblyai.com/v2/upload", headers=headers, data=f)
        up.raise_for_status()
        audio_url = up.json()["upload_url"]
        payload = {"audio_url": audio_url}
        if self.model:
            payload["speech_model"] = self.model
        tr = requests.post("https://api.assemblyai.com/v2/transcript", headers=headers, json=payload)
        tr.raise_for_status()
        tid = tr.json()["id"]
        while True:
            r = requests.get(f"https://api.assemblyai.com/v2/transcript/{tid}", headers=headers)
            r.raise_for_status()
            j = r.json()
            if j["status"] == "completed":
                # segments available in j["words"] if word_boost etc. enabled; basic path returns text only
                return (j.get("text","") or "").strip(), None
            if j["status"] == "error":
                raise RuntimeError(j.get("error","AssemblyAI error"))
            time.sleep(2)
