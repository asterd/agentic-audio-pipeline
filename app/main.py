
import os, json
import argparse
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

from .agents import Orchestrator
from .utils import ensure_ffmpeg_or_raise
from .config import Config

app = FastAPI(title="Agentic Audio Analyzer v3")
templates = Jinja2Templates(directory=os.path.join(os.path.dirname(__file__), "templates"))

def ensure_output_dir(path: str):
    os.makedirs(path, exist_ok=True)

@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html>
      <head><title>Agentic Audio Analyzer v3</title></head>
      <body style="font-family: Inter, system-ui, Arial; max-width: 900px; margin: 2rem auto;">
        <h1>Agentic Audio Analyzer v3</h1>
        <p>Upload → pulizia+speed-up → trascrizione (OpenAI default, altri provider opzionali) → diarization (pyannote) → attribuzione speaker → analisi & sentiment del Cliente.</p>
        <form action="/analyze" method="post" enctype="multipart/form-data">
            <label>Audio file: <input type="file" name="file" required></label><br/><br/>
            <label>Velocità: 
                <select name="speed">
                    <option value="2.0">2x</option>
                    <option value="3.0">3x</option>
                </select>
            </label><br/><br/>
            <label>Salva JSON: <input type="checkbox" name="save_json" checked></label><br/><br/>
            <button type="submit">Analizza</button>
        </form>
        <p style="margin-top: 1rem; font-size: 0.9rem; color:#666">
          Le variabili vengono lette da <code>/config/.env</code> montato nel container.
        </p>
      </body>
    </html>
    """

@app.post("/analyze", response_class=HTMLResponse)
async def analyze(request: Request,
                  file: UploadFile = File(...),
                  speed: float = Form(2.0),
                  save_json: Optional[bool] = Form(False)):
    ensure_ffmpeg_or_raise()
    cfg = Config()
    import tempfile, shutil
    suffix = os.path.splitext(file.filename or "")[1] or ".wav"
    fd, in_path = tempfile.mkstemp(suffix=suffix); os.close(fd)
    with open(in_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        print(f"[DEBUG] Starting orchestrator with file: {file.filename}")
        orch = Orchestrator(cfg=cfg)
        print(f"[DEBUG] Orchestrator created, processing audio...")
        result = orch.process(in_path, speed=speed)
        print(f"[DEBUG] Processing completed successfully")
        print(f"[DEBUG] Result keys: {list(result.keys()) if result else 'None'}")

        # Save JSON if requested; always save with ID for download
        ensure_output_dir(cfg.output_dir)
        file_id = result["meta"]["id"]
        json_path = os.path.join(cfg.output_dir, f"{file_id}.json")
        with open(json_path, "w", encoding="utf-8") as jf:
            json.dump(result, jf, ensure_ascii=False, indent=2)

        # Build download URL
        base = cfg.app_base_url.rstrip("/")
        dl_url = f"{base}/download/{file_id}.json" if base else f"/download/{file_id}.json"

        ctx = {"request": request, "result": result, "download_url": dl_url}
        return templates.TemplateResponse("report.html", ctx)
    except Exception as e:
        return HTMLResponse(f"<h2>Errore</h2><pre>{e}</pre>", status_code=500)
    finally:
        try: os.remove(in_path)
        except Exception: pass

@app.get("/download/{json_name}")
def download(json_name: str):
    cfg = Config()
    path = os.path.join(cfg.output_dir, json_name)
    if not os.path.exists(path):
        return JSONResponse({"error":"File non trovato"}, status_code=404)
    return FileResponse(path, media_type="application/json", filename=json_name)

# JSON-only
@app.post("/analyze.json")
async def analyze_json(file: UploadFile = File(...), speed: float = Form(2.0)):
    ensure_ffmpeg_or_raise()
    cfg = Config()
    import tempfile, shutil
    suffix = os.path.splitext(file.filename or "")[1] or ".wav"
    fd, in_path = tempfile.mkstemp(suffix=suffix); os.close(fd)
    with open(in_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        orch = Orchestrator(cfg=cfg)
        result = orch.process(in_path, speed=speed)
        return JSONResponse(result)
    finally:
        try: os.remove(in_path)
        except Exception: pass

# -------- CLI --------
def cli():
    import argparse
    parser = argparse.ArgumentParser(description="Agentic audio pipeline v3 (CLI)")
    parser.add_argument("--input", required=True, help="Percorso del file audio da analizzare")
    parser.add_argument("--speed", type=float, default=None, help="Velocità (default da env)")
    parser.add_argument("--json_out", type=str, default=None, help="Salva JSON (oltre a /data/output)")
    parser.add_argument("--html_out", type=str, default=None, help="Salva HTML report localmente")
    args = parser.parse_args()

    cfg = Config()
    ensure_ffmpeg_or_raise()
    orch = Orchestrator(cfg=cfg)
    result = orch.process(args.input, speed=args.speed)

    # persist JSON with ID
    os.makedirs(cfg.output_dir, exist_ok=True)
    file_id = result["meta"]["id"]
    default_json = os.path.join(cfg.output_dir, f"{file_id}.json")
    with open(default_json, "w", encoding="utf-8") as jf:
        json.dump(result, jf, ensure_ascii=False, indent=2)
    print(f"[OK] JSON salvato: {default_json}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as jf:
            json.dump(result, jf, ensure_ascii=False, indent=2)
        print(f"[OK] JSON copiato anche in: {args.json_out}")

    if args.html_out:
        from jinja2 import Environment, FileSystemLoader, select_autoescape
        env = Environment(loader=FileSystemLoader(os.path.join(os.path.dirname(__file__), "templates")),
                          autoescape=select_autoescape())
        tpl = env.get_template("report.html")
        html = tpl.render(result=result, request=None, download_url=f"/download/{file_id}.json")
        with open(args.html_out, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"[OK] HTML salvato: {args.html_out}")

if __name__ == "__main__":
    cli()
