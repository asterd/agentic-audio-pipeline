#!/bin/bash

# Script per eseguire il container in modalità development con codice montato

echo "Starting development container with code mount..."

# Verifica che le directory esistano
mkdir -p config data

# Esegui il container con mount del codice locale per debugging
docker run --rm -it \
  -p 8000:8000 \
  -v $(pwd)/app:/app/app \
  -v $(pwd)/data:/data \
  -v $(pwd)/config:/config \
  --name agentic-audio-dev \
  agentic-audio:v3

echo "Container stopped."