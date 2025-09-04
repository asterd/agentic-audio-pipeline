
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
      <head>
        <title>Agentic Audio Analyzer v3</title>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
          :root {
            --bg: #0b0b0c;
            --card: #141417;
            --text: #e9e9ec;
            --muted: #a1a1aa;
            --accent: #7c5cff;
            --accent-hover: #6d4dff;
            --border: #2a2a30;
            --success: #2ecc71;
          }
          
          * { box-sizing: border-box; }
          
          body {
            font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Ubuntu, Cantarell, Noto Sans, Arial;
            background: var(--bg);
            color: var(--text);
            margin: 0;
            padding: 1rem;
            min-height: 100vh;
          }
          
          .container {
            max-width: 600px;
            margin: 2rem auto;
          }
          
          .card {
            background: var(--card);
            border-radius: 16px;
            padding: 24px;
            box-shadow: 0 0 0 1px rgba(255,255,255,0.05) inset;
            margin-bottom: 18px;
          }
          
          h1 {
            margin: 0 0 0.5rem 0;
            font-size: 1.8rem;
            font-weight: 700;
          }
          
          .description {
            color: var(--muted);
            margin-bottom: 2rem;
            line-height: 1.5;
          }
          
          .form-group {
            margin-bottom: 1.5rem;
          }
          
          label {
            display: block;
            margin-bottom: 0.5rem;
            font-weight: 500;
            color: var(--text);
          }
          
          input[type="file"],
          select {
            width: 100%;
            padding: 12px;
            background: var(--bg);
            border: 1px solid var(--border);
            border-radius: 8px;
            color: var(--text);
            font-size: 1rem;
          }
          
          input[type="file"]:focus,
          select:focus {
            outline: none;
            border-color: var(--accent);
          }
          
          .checkbox-group {
            display: flex;
            align-items: center;
            gap: 0.5rem;
          }
          
          input[type="checkbox"] {
            width: auto;
          }
          
          .submit-btn {
            width: 100%;
            padding: 14px;
            background: var(--accent);
            color: white;
            border: none;
            border-radius: 10px;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s ease;
            position: relative;
            overflow: hidden;
          }
          
          .submit-btn:hover:not(:disabled) {
            background: var(--accent-hover);
          }
          
          .submit-btn:disabled {
            background: var(--muted);
            cursor: not-allowed;
            opacity: 0.7;
          }
          
          .submit-btn .btn-text {
            display: inline-block;
            transition: opacity 0.2s ease;
          }
          
          .submit-btn.loading .btn-text {
            opacity: 0;
          }
          
          .loading-spinner {
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            opacity: 0;
            transition: opacity 0.2s ease;
          }
          
          .submit-btn.loading .loading-spinner {
            opacity: 1;
          }
          
          .spinner {
            width: 20px;
            height: 20px;
            border: 2px solid rgba(255,255,255,0.3);
            border-radius: 50%;
            border-top-color: white;
            animation: spin 1s ease-in-out infinite;
          }
          
          @keyframes spin {
            to { transform: rotate(360deg); }
          }
          
          .progress-text {
            text-align: center;
            margin-top: 1rem;
            color: var(--muted);
            font-size: 0.9rem;
            opacity: 0;
            transition: opacity 0.3s ease;
          }
          
          .progress-text.show {
            opacity: 1;
          }
          
          .footer {
            text-align: center;
            color: var(--muted);
            font-size: 0.85rem;
            margin-top: 2rem;
          }
          
          code {
            background: var(--bg);
            padding: 2px 6px;
            border-radius: 4px;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
          }
        </style>
      </head>
      <body>
        <div class="container">
          <div class="card">
            <h1>Agentic Audio Analyzer v3</h1>
            <p class="description">
              Upload → pulizia+speed-up → trascrizione (OpenAI default, altri provider opzionali) → 
              diarization (pyannote) → attribuzione speaker → analisi & sentiment del Cliente.
            </p>
            
            <form id="uploadForm" action="/analyze" method="post" enctype="multipart/form-data">
              <div class="form-group">
                <label for="file">Audio file</label>
                <input type="file" id="file" name="file" accept="audio/*" required>
              </div>
              
              <div class="form-group">
                <label for="speed">Velocità</label>
                <select id="speed" name="speed">
                  <option value="2.0">2x</option>
                  <option value="3.0">3x</option>
                </select>
              </div>
              
              <div class="form-group">
                <div class="checkbox-group">
                  <input type="checkbox" id="save_json" name="save_json" checked>
                  <label for="save_json">Salva JSON</label>
                </div>
              </div>
              
              <button type="submit" class="submit-btn" id="submitBtn">
                <span class="btn-text">Analizza Audio</span>
                <div class="loading-spinner">
                  <div class="spinner"></div>
                </div>
              </button>
              
              <div class="progress-text" id="progressText">
                Elaborazione in corso... Questo potrebbe richiedere alcuni minuti.
              </div>
            </form>
          </div>
          
          <div class="footer">
            Le variabili vengono lette da <code>/config/.env</code> montato nel container.
          </div>
        </div>
        
        <script>
          document.getElementById('uploadForm').addEventListener('submit', function(e) {
            const submitBtn = document.getElementById('submitBtn');
            const progressText = document.getElementById('progressText');
            const fileInput = document.getElementById('file');
            
            // Validate file is selected
            if (!fileInput.files.length) {
              e.preventDefault();
              alert('Seleziona un file audio prima di procedere.');
              return;
            }
            
            // Show loading state
            submitBtn.disabled = true;
            submitBtn.classList.add('loading');
            progressText.classList.add('show');
            
            // Update progress text with file info
            const fileName = fileInput.files[0].name;
            progressText.innerHTML = `
              Elaborando <strong>${fileName}</strong>...<br>
              <small>Questo potrebbe richiedere alcuni minuti.</small>
            `;
          });
          
          // Reset form state on page load
          window.addEventListener('load', function() {
            const submitBtn = document.getElementById('submitBtn');
            const progressText = document.getElementById('progressText');
            
            submitBtn.disabled = false;
            submitBtn.classList.remove('loading');
            progressText.classList.remove('show');
          });
        </script>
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
