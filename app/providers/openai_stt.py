
from typing import Tuple, List, Dict, Any, Optional
import os
import json

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

class OpenAISTT:
    """
    Default provider. If model == whisper-1 -> use verbose_json to get timestamps.
    For other models, returns plain text and no segments.
    """
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        if OpenAI is None:
            raise RuntimeError("openai package non installato.")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        print(f"[DEBUG] OpenAISTT init - API key: {'present' if self.api_key else 'MISSING'}")
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY non impostata.")
        
        try:
            self.client = OpenAI(api_key=self.api_key)
            print(f"[DEBUG] OpenAI STT client created successfully")
        except Exception as e:
            print(f"[ERROR] Failed to create OpenAI STT client: {e}")
            raise
            
        self.model = model or os.getenv("TRANSCRIBE_MODEL", "whisper-1")
        print(f"[DEBUG] OpenAI STT model: {self.model}")

    def transcribe(self, audio_path: str) -> Tuple[str, Optional[List[Dict[str, Any]]]]:
        print(f"[DEBUG] OpenAI transcription starting for: {audio_path}")
        print(f"[DEBUG] File exists: {os.path.exists(audio_path)}")
        if os.path.exists(audio_path):
            file_size = os.path.getsize(audio_path)
            print(f"[DEBUG] File size: {file_size} bytes")
        
        try:
            with open(audio_path, "rb") as f:
                print(f"[DEBUG] File opened successfully, using model: {self.model}")
                
                if self.model == "whisper-1":
                    print(f"[DEBUG] Using verbose_json format for whisper-1")
                    # verbose_json includes segments with start/end/text
                    resp = self.client.audio.transcriptions.create(
                        model="whisper-1", file=f, response_format="verbose_json"
                    )
                    print(f"[DEBUG] OpenAI API call completed")
                    print(f"[DEBUG] Response type: {type(resp)}")
                    
                    # Handle the TranscriptionVerbose object properly
                    if hasattr(resp, 'text') and hasattr(resp, 'segments'):
                        # It's a TranscriptionVerbose object
                        text = resp.text
                        segments_data = resp.segments
                        print(f"[DEBUG] Using TranscriptionVerbose object directly")
                    elif isinstance(resp, dict):
                        # It's already a dictionary
                        text = resp.get("text", "")
                        segments_data = resp.get("segments", [])
                        print(f"[DEBUG] Using dict response directly")
                    else:
                        # Fallback: try to parse as JSON
                        print(f"[DEBUG] Attempting JSON parsing of response")
                        data = json.loads(str(resp))
                        text = data.get("text", "")
                        segments_data = data.get("segments", [])
                    
                    print(f"[DEBUG] Transcribed text length: {len(text)} chars")
                    print(f"[DEBUG] Text preview: {text[:100]}..." if len(text) > 100 else f"[DEBUG] Full text: {text}")
                    
                    segs = []
                    print(f"[DEBUG] Found {len(segments_data)} segments")
                    
                    for i, s in enumerate(segments_data):
                        # Handle both dict and object segments
                        if hasattr(s, 'start'):
                            # It's an object
                            start = float(s.start)
                            end = float(s.end)
                            segment_text = s.text.strip()
                        else:
                            # It's a dict
                            start = float(s.get("start", 0.0))
                            end = float(s.get("end", 0.0))
                            segment_text = s.get("text", "").strip()
                        
                        seg = {"start": start, "end": end, "text": segment_text}
                        segs.append(seg)
                        
                        if i < 3:  # Log first 3 segments
                            print(f"[DEBUG] Segment {i}: {seg}")
                    
                    print(f"[DEBUG] Transcription successful, returning {len(segs)} segments")
                    return text.strip(), segs
                else:
                    print(f"[DEBUG] Using plain text format for model: {self.model}")
                    # Fallback: plain text only
                    resp = self.client.audio.transcriptions.create(
                        model=self.model, file=f, response_format="text"
                    )
                    print(f"[DEBUG] OpenAI API call completed")
                    print(f"[DEBUG] Response type: {type(resp)}")
                    
                    # Handle different response types
                    if hasattr(resp, 'text'):
                        # It's a Transcription object with .text attribute
                        result_text = resp.text
                        print(f"[DEBUG] Using Transcription object .text attribute")
                    elif isinstance(resp, str):
                        # It's already a string
                        result_text = resp
                        print(f"[DEBUG] Using string response directly")
                    else:
                        # Fallback
                        result_text = str(resp)
                        print(f"[DEBUG] Converting response to string")
                    
                    print(f"[DEBUG] Transcribed text length: {len(result_text)} chars")
                    print(f"[DEBUG] Transcription successful, no segments (plain text mode)")
                    return result_text.strip(), None
                    
        except Exception as e:
            print(f"[ERROR] OpenAI transcription failed: {e}")
            print(f"[ERROR] Exception type: {type(e)}")
            import traceback
            print(f"[ERROR] Full traceback: {traceback.format_exc()}")
            raise
