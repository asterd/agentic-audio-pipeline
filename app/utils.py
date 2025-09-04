
import subprocess
import shlex
import os
import tempfile
from typing import Tuple, Optional

def run(cmd: str) -> Tuple[int, str, str]:
    proc = subprocess.Popen(shlex.split(cmd), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out, err = proc.communicate()
    return proc.returncode, out, err

def which(program: str) -> Optional[str]:
    for path in os.environ.get("PATH", "").split(os.pathsep):
        full = os.path.join(path, program)
        if os.path.isfile(full) and os.access(full, os.X_OK):
            return full
    return None

def ensure_ffmpeg_or_raise():
    if which("ffmpeg") is None or which("ffprobe") is None:
        raise RuntimeError("ffmpeg/ffprobe non trovati.")

def ffprobe_duration(path: str) -> float:
    ensure_ffmpeg_or_raise()
    code, out, err = run(f'ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "{path}"')
    if code != 0:
        raise RuntimeError(f"ffprobe error: {err}")
    try:
        return float(out.strip())
    except Exception:
        return 0.0

def atempo_chain(speed: float) -> str:
    if speed <= 0:
        raise ValueError("speed must be > 0")
    filters = []
    remaining = speed
    while remaining > 2.0:
        filters.append(2.0)
        remaining /= 2.0
    if abs(remaining - 1.0) > 1e-3:
        filters.append(remaining)
    chain = ",".join([f"atempo={min(2.0, max(0.5, round(x, 4)))}" for x in filters]) or "atempo=1.0"
    return chain

def clean_and_speed_audio(in_path: str, out_path: str, speed: float = 2.0) -> None:
    ensure_ffmpeg_or_raise()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    denoise = "afftdn=nr=12:nf=-25"
    chain = [
        "highpass=f=120, lowpass=f=3800",
        f"{denoise},areverse,{denoise},areverse",
        "dynaudnorm=f=150:g=15:s=5",
        atempo_chain(speed)
    ]
    filter_complex = ",".join(chain)
    cmd = f'ffmpeg -y -i "{in_path}" -ac 1 -ar 16000 -filter:a "{filter_complex}" -c:a pcm_s16le "{out_path}"'
    code, out, err = run(cmd)
    if code != 0:
        raise RuntimeError(f"ffmpeg failed: {err}")

def make_temp_file(suffix: str = ".wav") -> str:
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    return path
