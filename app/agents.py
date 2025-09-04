
import os, uuid, json
from dataclasses import dataclass
from typing import Optional, Dict, Any, List

from .utils import clean_and_speed_audio, ffprobe_duration, make_temp_file
from .llm import LLMClient
from .config import Config
from .diarization import run_diarization
from .align import attribute_segments_to_speakers, render_attributed_transcript

# Providers
from .providers.base import STTProvider
from .providers.openai_stt import OpenAISTT
try:
    from .providers.whisper_local import LocalWhisperSTT
except Exception:
    LocalWhisperSTT = None
try:
    from .providers.deepgram_stt import DeepgramSTT
except Exception:
    DeepgramSTT = None
try:
    from .providers.assemblyai_stt import AssemblyAISTT
except Exception:
    AssemblyAISTT = None

@dataclass
class AudioJob:
    input_path: str
    speed: float = 2.0
    cleaned_path: Optional[str] = None
    in_duration: Optional[float] = None
    out_duration: Optional[float] = None

class AudioAgent:
    def run(self, job: AudioJob) -> AudioJob:
        job.in_duration = ffprobe_duration(job.input_path)
        out_path = make_temp_file(".wav")
        clean_and_speed_audio(job.input_path, out_path, speed=job.speed)
        job.cleaned_path = out_path
        job.out_duration = ffprobe_duration(out_path)
        return job

def make_stt_provider(cfg: Config) -> STTProvider:
    prov = cfg.stt_provider.lower()
    if prov == "openai":
        return OpenAISTT(api_key=cfg.openai_api_key, model=cfg.transcribe_model)
    if prov == "whisper":
        if LocalWhisperSTT is None:
            raise RuntimeError("Local Whisper non disponibile: installa openai-whisper.")
        return LocalWhisperSTT(model=cfg.whisper_model)
    if prov == "deepgram":
        if DeepgramSTT is None:
            raise RuntimeError("Deepgram non disponibile: installa requests e configura la chiave.")
        return DeepgramSTT()
    if prov == "assemblyai":
        if AssemblyAISTT is None:
            raise RuntimeError("AssemblyAI non disponibile: installa requests e configura la chiave.")
        return AssemblyAISTT()
    raise ValueError(f"STT provider sconosciuto: {cfg.stt_provider}")

class TranscriptionAgent:
    def __init__(self, provider: STTProvider):
        self.provider = provider
        print(f"[DEBUG] TranscriptionAgent created with provider: {type(provider).__name__}")
        
    def run(self, audio_path: str):
        print(f"[DEBUG] TranscriptionAgent.run starting for: {audio_path}")
        try:
            result = self.provider.transcribe(audio_path)
            print(f"[DEBUG] TranscriptionAgent.run completed successfully")
            return result
        except Exception as e:
            print(f"[ERROR] TranscriptionAgent.run failed: {e}")
            import traceback
            print(f"[ERROR] Full traceback: {traceback.format_exc()}")
            raise

class AnalysisAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm
    def run(self, transcript_for_analysis: str, model: Optional[str] = None):
        return self.llm.analyze_call(transcript_for_analysis, model=model)

class Orchestrator:
    def __init__(self, cfg: Optional[Config] = None, llm: Optional[LLMClient] = None):
        self.cfg = cfg or Config()
        self.llm = llm or LLMClient(api_key=self.cfg.openai_api_key)
        self.audio_agent = AudioAgent()
        self.tr_agent = TranscriptionAgent(make_stt_provider(self.cfg))
        self.an_agent = AnalysisAgent(self.llm)

    def process(self, input_path: str, speed: Optional[float] = None) -> Dict[str, Any]:
        print(f"[DEBUG] Orchestrator.process started for: {input_path}")
        speed = speed or self.cfg.speed
        audio_job = AudioJob(input_path=input_path, speed=speed)
        
        print(f"[DEBUG] Running audio agent...")
        audio_job = self.audio_agent.run(audio_job)
        print(f"[DEBUG] Audio processing completed. Duration: {audio_job.out_duration}s")

        # Transcribe (prefer segments with start/end/text)
        print(f"[DEBUG] Starting transcription with provider: {self.cfg.stt_provider}")
        full_text, stt_segments = self.tr_agent.run(audio_job.cleaned_path)
        print(f"[DEBUG] Transcription completed. Text length: {len(full_text if full_text else '')} chars")
        stt_segments = stt_segments or [{"start":0.0, "end":audio_job.out_duration or 0.0, "text":full_text}]

        # Diarization
        diar_segments: List[Dict[str, Any]] = []
        if self.cfg.diarization_enabled:
            print(f"[DEBUG] Starting diarization with model: {self.cfg.pyannote_model}")
            diar_segments = run_diarization(audio_job.cleaned_path, self.cfg.pyannote_model, self.cfg.hf_token)
            print(f"[DEBUG] Diarization completed. Found {len(diar_segments)} segments")
        else:
            print(f"[DEBUG] Diarization disabled")

        # Attribution of text to speakers
        speaker_turns: List[Dict[str, Any]] = []
        if diar_segments:
            print(f"[DEBUG] Attributing segments to speakers...")
            speaker_turns = attribute_segments_to_speakers(stt_segments, diar_segments)
        else:
            # If no diarization, label as "UNKNOWN"
            speaker_turns = [{"start":s["start"],"end":s["end"],"speaker":"SPEAKER_00","text":s["text"]} for s in stt_segments]
        print(f"[DEBUG] Speaker attribution completed. {len(speaker_turns)} turns")

        attributed_text = render_attributed_transcript(speaker_turns)
        print(f"[DEBUG] Attributed text length: {len(attributed_text)} chars")

        # Analysis uses attributed transcript to better infer "Cliente"
        print(f"[DEBUG] Starting LLM analysis with model: {self.cfg.text_model}")
        analysis = self.an_agent.run(attributed_text, model=self.cfg.text_model)
        print(f"[DEBUG] LLM analysis completed")

        return {
            "meta": {
                "id": str(uuid.uuid4()),
                "speed": speed,
                "input_path": input_path,
                "cleaned_path": audio_job.cleaned_path,
                "in_duration_sec": audio_job.in_duration,
                "out_duration_sec": audio_job.out_duration,
                "stt_provider": self.cfg.stt_provider,
                "diarization_enabled": self.cfg.diarization_enabled,
                "pyannote_model": self.cfg.pyannote_model if self.cfg.diarization_enabled else None,
            },
            "transcript": full_text,
            "stt_segments": stt_segments,
            "diarized_segments": diar_segments or None,
            "speaker_turns": speaker_turns,
            "attributed_transcript": attributed_text,
            "analysis": analysis
        }
