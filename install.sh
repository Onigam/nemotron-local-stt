#!/usr/bin/env bash
#
# Installe tout le nécessaire pour la transcription locale Nemotron 3.5 ASR
# sur un Mac Apple Silicon (arm64) : binaire parakeet-cli (Metal) + modèle GGUF.
#
#   ./install.sh                 # installe (quantification q5_k par défaut)
#   GGUF_QUANT=f16 ./install.sh   # autre quantification (f16/q8_0/q6_k/q5_k/q4_k)
#
# Idempotent : relançable sans risque (saute ce qui est déjà présent).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PK_VER="v0.2.0"
PK_DIR="parakeet-${PK_VER}-bin-macos-metal-arm64"
PK_TARBALL="${PK_DIR}.tar.gz"
PK_URL="https://github.com/mudler/parakeet.cpp/releases/download/${PK_VER}/${PK_TARBALL}"

GGUF_QUANT="${GGUF_QUANT:-q5_k}"
GGUF="nemotron-3.5-asr-streaming-0.6b-${GGUF_QUANT}.gguf"
GGUF_URL="https://huggingface.co/mudler/parakeet-cpp-gguf/resolve/main/${GGUF}"

say()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
ok()   { printf '    \033[32m✓\033[0m %s\n' "$*"; }
warn() { printf '    \033[33m!\033[0m %s\n' "$*"; }

# --- 1. Vérifs système -------------------------------------------------------
say "Vérification du système"
[ "$(uname -s)" = "Darwin" ] || { echo "Ce script cible macOS."; exit 1; }
if [ "$(uname -m)" != "arm64" ]; then
  warn "Architecture $(uname -m) (non arm64). Le binaire Metal vise Apple Silicon ; ça risque de ne pas tourner."
fi
ok "macOS $(sw_vers -productVersion) sur $(uname -m)"

# --- 2. ffmpeg ---------------------------------------------------------------
say "ffmpeg (capture micro + décodage audio)"
if command -v ffmpeg >/dev/null 2>&1; then
  ok "déjà installé : $(ffmpeg -version | head -1 | cut -d' ' -f1-3)"
elif command -v brew >/dev/null 2>&1; then
  warn "absent — installation via Homebrew…"
  brew install ffmpeg
  ok "ffmpeg installé"
else
  echo "ffmpeg absent et Homebrew introuvable. Installe Homebrew (https://brew.sh) puis: brew install ffmpeg"
  exit 1
fi

# --- 3. python3 --------------------------------------------------------------
say "Python 3"
command -v python3 >/dev/null 2>&1 || { echo "python3 introuvable."; exit 1; }
ok "$(python3 --version)"

# --- 4. Binaire parakeet-cli (Metal) -----------------------------------------
say "Binaire parakeet-cli (${PK_VER}, Metal arm64)"
if [ -x "tools/${PK_DIR}/parakeet-cli" ]; then
  ok "déjà présent"
else
  mkdir -p tools
  warn "téléchargement…"
  curl -fSL -o "tools/${PK_TARBALL}" "$PK_URL"
  tar -xzf "tools/${PK_TARBALL}" -C tools
  rm -f "tools/${PK_TARBALL}"
  chmod +x "tools/${PK_DIR}/parakeet-cli"
  ok "installé dans tools/${PK_DIR}/"
fi

# --- 5. Modèle GGUF ----------------------------------------------------------
say "Modèle Nemotron 3.5 ASR (GGUF ${GGUF_QUANT})"
if [ -f "models/${GGUF}" ]; then
  ok "déjà présent ($(du -h "models/${GGUF}" | cut -f1))"
else
  mkdir -p models
  warn "téléchargement (~750 Mo pour q5_k)…"
  curl -fSL -o "models/${GGUF}" "$GGUF_URL"
  # Vérifie l'en-tête magique GGUF
  if [ "$(head -c 4 "models/${GGUF}")" != "GGUF" ]; then
    echo "Fichier téléchargé invalide (pas un GGUF)."; rm -f "models/${GGUF}"; exit 1
  fi
  ok "modèle installé ($(du -h "models/${GGUF}" | cut -f1))"
fi

# --- 6. Test de bout en bout -------------------------------------------------
say "Test rapide (info du modèle)"
"tools/${PK_DIR}/parakeet-cli" info "models/${GGUF}" >/dev/null 2>&1 \
  && ok "le binaire charge bien le modèle" \
  || warn "info a échoué (le modèle marche quand même en transcription)"

# Si la quantification choisie n'est pas q5_k, on aide stream.py à la trouver.
if [ "$GGUF_QUANT" != "q5_k" ]; then
  warn "Tu as choisi ${GGUF_QUANT} : exporte PARAKEET_GGUF pour que les scripts l'utilisent :"
  echo "      export PARAKEET_GGUF=\"$ROOT/models/${GGUF}\""
fi

cat <<EOF

$(say "Terminé ✅")
Tout est local. Essaie maintenant :

  # 🎤 micro en direct (Ctrl-C pour arrêter) — découpe sur les silences (VAD)
  python3 stream.py mic fr

  # 📁 transcrire un fichier (mp3/wav/m4a…) -> .txt + .srt
  python3 stream.py reunion.mp3 fr

Au 1er lancement micro, macOS demandera l'accès au microphone pour ton terminal
(Réglages Système ▸ Confidentialité et sécurité ▸ Microphone).
EOF
