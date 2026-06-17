#!/usr/bin/env bash
# Usage: ./transcribe.sh <fichier_audio> [langue]
# Envoie un fichier au serveur LocalAI (endpoint compatible OpenAI).
set -euo pipefail

AUDIO="${1:?Usage: ./transcribe.sh <fichier_audio> [langue]}"
LANG="${2:-auto}"
HOST="${LOCALAI_HOST:-http://localhost:8088}"
MODEL="${LOCALAI_MODEL:-nemotron-streaming}"

if [ ! -f "$AUDIO" ]; then
  echo "Fichier introuvable: $AUDIO" >&2
  exit 1
fi

curl -sS "$HOST/v1/audio/transcriptions" \
  -H "Content-Type: multipart/form-data" \
  -F file="@${AUDIO}" \
  -F model="${MODEL}" \
  -F language="${LANG}"
echo
