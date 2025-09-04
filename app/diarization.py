
from typing import List, Dict, Any, Optional

def _import_pyannote():
    try:
        from pyannote.audio import Pipeline  # type: ignore
        return Pipeline
    except Exception as e:
        raise RuntimeError("pyannote.audio non installato o non configurato.") from e

def run_diarization(audio_path: str, model_id: str, hf_token: Optional[str]) -> List[Dict[str, Any]]:
    print(f"[DEBUG] Starting diarization with model: {model_id}")
    print(f"[DEBUG] HF token: {'present' if hf_token else 'not provided'}")
    
    try:
        Pipeline = _import_pyannote()
        print(f"[DEBUG] PyAnnote imported successfully")
        
        kwargs = {}
        if hf_token:
            kwargs["use_auth_token"] = hf_token
            print(f"[DEBUG] Using HF token for authentication")
        
        print(f"[DEBUG] Loading pipeline from: {model_id}")
        pipeline = Pipeline.from_pretrained(model_id, **kwargs)
        print(f"[DEBUG] Pipeline loaded successfully")
        
        print(f"[DEBUG] Running diarization on: {audio_path}")
        diarization = pipeline(audio_path)
        print(f"[DEBUG] Diarization completed")

        segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            segments.append({"start": float(turn.start), "end": float(turn.end), "speaker": str(speaker)})
        
        segments.sort(key=lambda x: x["start"])
        print(f"[DEBUG] Found {len(segments)} diarization segments")
        
        # Log first few segments
        for i, seg in enumerate(segments[:3]):
            print(f"[DEBUG] Diarization segment {i}: {seg}")
            
        return segments
        
    except Exception as e:
        print(f"[ERROR] Diarization failed: {e}")
        print(f"[ERROR] Exception type: {type(e)}")
        import traceback
        print(f"[ERROR] Full traceback: {traceback.format_exc()}")
        
        # Check if it's an authentication/gated model issue
        error_str = str(e).lower()
        if ("gated" in error_str or "private" in error_str or "authenticate" in error_str or 
            "segmentation" in error_str):
            print(f"[ERROR] This appears to be a model access issue. Please:")
            print(f"[ERROR] 1. Visit https://hf.co/{model_id} to accept user conditions")
            print(f"[ERROR] 2. Visit https://hf.co/pyannote/segmentation-3.0 to accept user conditions")
            print(f"[ERROR] 3. Check if you need to accept other pyannote model conditions")
            print(f"[ERROR] 4. Ensure your HF token has access to all required models")
            print(f"[ERROR] 5. Or disable diarization by setting DIARIZATION_ENABLED=false")
            print(f"[ERROR] Note: The speaker-diarization pipeline requires multiple sub-models")
        
        raise
