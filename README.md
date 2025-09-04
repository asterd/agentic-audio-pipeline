
# Agentic Audio Analyzer v3 (IT)

Questa versione aggiunge:
- **Diarizzazione** con **pyannote.audio** e **attribuzione del testo** agli speaker (speaker turns).
- **Sentiment del Cliente** più robusto (schema forzato + riparazione JSON).
- **Bottone "Scarica JSON"** nel report HTML.
- **.env montato** e letto da `/config/.env`.
- **Provider STT pluggable** (default **OpenAI**; disponibili anche **Whisper locale**, Deepgram, AssemblyAI).
- **Dockerfile completo** che installa ffmpeg, torch CPU, pyannote, whisper e pre-scarica i modelli (se fornisci token HF in build).

## Avvio rapido

```bash
docker build -t agentic-audio:v3 --build-arg HF_TOKEN=hf_XXXXXXXX .
# (HF_TOKEN opzionale ma consigliato per pre-scaricare il modello pyannote)

# Crea una cartella config con .env
mkdir -p config data
cat > config/.env << 'ENV'
OPENAI_API_KEY=sk-...
STT_PROVIDER=openai
TRANSCRIBE_MODEL=whisper-1
TEXT_MODEL=gpt-4o-mini
AUDIO_SPEED=2.0
DIARIZATION_ENABLED=true
PYANNOTE_MODEL=pyannote/speaker-diarization-3.1
OUTPUT_DIR=/data/output
APP_BASE_URL=
ENV

docker run --rm -it \
  -p 8000:8000 \
  -v $(pwd)/data:/data \
  -v $(pwd)/config:/config \
  agentic-audio:v3
```

Apri `http://localhost:8000`, carica un file audio → ottieni:
- transcript grezzo
- **transcript attribuito agli speaker** con timecode
- riassunto dettagliato (titolo, executive summary, temi, timeline)
- decisioni, azioni, rischi
- **sentiment del Cliente** (label, score, emozioni, rationale, citazioni)
- bottone **Scarica JSON**

Il JSON viene salvato con un ID univoco in `/data/output/<ID>.json` ed è scaricabile via `/download/<ID>.json`.

## CLI

```bash
docker run --rm -it \
  -v $(pwd)/data:/data -v $(pwd)/config:/config \
  agentic-audio:v3 bash

python -m app.main --input /data/input/chiamata.wav --json_out /data/output/res.json --html_out /data/output/res.html
```

## Note tecniche

- **Diarization**: `pyannote.audio` (necessita token HuggingFace se il modello è gated). Se passi `--build-arg HF_TOKEN=...` al build, il modello viene pre-caricato.
- **Attribuzione speaker**: allineamento semplice *segment-overlap* tra segmenti STT (con timestamp) e segmenti diarizzati → merge in “speaker turns” coerenti.
- **Timestamps STT**:
  - Con `TRANSCRIBE_MODEL=whisper-1` (OpenAI) usiamo `response_format=verbose_json` per avere `segments[{start,end,text}]`.
  - Con **Whisper locale** (openai-whisper) otteniamo segments similari.
  - Altri provider base possono restituire solo testo; in quel caso la diarizzazione verrà mostrata senza testo puntuale (o con assegnazione grezza).
- **Sentiment solido**:
  - Prompt schema rigoroso + `response_format={"type":"json_object"}`.
  - Se mancano campi (es. sentiment), eseguiamo un **pass di riparazione** per forzare i campi mancanti.
  - Fallback sicuro a “Neutral” se proprio non arriva il dato.
- **Pulizia audio**: ffmpeg → highpass/lowpass → doppio `afftdn` (forward+reverse) → `dynaudnorm` → `atempo` per 2x/3x.

## Estensioni facili
- Aggiungere supporto word-level alignment (es. con `aeneas`/`whisperx`) se vuoi quote ancora più precise.
- Provider più ricchi (Deepgram con utterances/timestamps, AAI word timestamps) sostituendo i rispettivi provider.

## Privacy
- I file rimangono nel container; il JSON è scritto in `/data/output`. Gestisci i volumi e retention secondo policy interne.


## HuggingFace diarization model - accept conditions
Per utilizzare correttamente il sistema, è necessario accettare i termini di utilizzo del modello di diarizzazione di pyannote.
Lo si può fare, con l'account a cui è correlata la chiave API di huggingface, visitando i seguenti URL:

https://hf.co/pyannote/speaker-diarization-3.1

https://hf.co/pyannote/segmentation-3.0

## Fast Run: Docker

### Build Image:
docker build -t agentic-audio:v3 --build-arg HF_TOKEN=hf_****** .

### Run Container in dev mode:
./run-dev.sh