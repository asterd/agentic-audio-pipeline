
from typing import List, Dict, Any

def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))

def attribute_segments_to_speakers(stt_segments: List[Dict[str, Any]], diar_segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Assign each STT segment (with start,end,text) to the diarization speaker segment with max overlap.
    Returns a list of speaker turns with merged contiguous segments of the same speaker.
    """
    turns: List[Dict[str, Any]] = []
    for s in stt_segments:
        s_start = float(s.get("start", 0.0))
        s_end = float(s.get("end", 0.0))
        text = (s.get("text") or "").strip()
        if not text:
            continue
        # find best diar segment
        best = None
        best_ov = 0.0
        for d in diar_segments:
            ov = _overlap(s_start, s_end, d["start"], d["end"])
            if ov > best_ov:
                best_ov = ov
                best = d
        if best is None:
            # if no overlap, attach to closest by start time
            best = min(diar_segments, key=lambda d: abs(d["start"] - s_start))
        speaker = best["speaker"]
        start = min(s_start, best["start"])
        end = max(s_end, best["end"])
        # merge with previous if same speaker and close in time
        if turns and turns[-1]["speaker"] == speaker and (s_start - turns[-1]["end"]) <= 1.0:
            turns[-1]["end"] = max(turns[-1]["end"], s_end)
            turns[-1]["text"] = (turns[-1]["text"] + " " + text).strip()
        else:
            turns.append({"start": s_start, "end": s_end, "speaker": speaker, "text": text})
    return turns

def render_attributed_transcript(turns: List[Dict[str, Any]]) -> str:
    lines = []
    for t in turns:
        lines.append(f"[{t['start']:.2f}s–{t['end']:.2f}s] {t['speaker']}: {t['text']}")
    return "\n".join(lines)
