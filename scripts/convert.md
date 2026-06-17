# Conversion du modèle en GGUF (si non fourni par la galerie LocalAI)

Le backend `parakeet-cpp` consomme un fichier GGUF. Si LocalAI ne le télécharge
pas automatiquement, on le convertit une seule fois depuis les poids HuggingFace.

```bash
# 1) Cloner parakeet.cpp
git clone https://github.com/mudler/parakeet.cpp
cd parakeet.cpp

# 2) Environnement Python pour la conversion (uv, Python 3.12 conseillé)
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt   # ou les deps indiquées dans le repo

# 3) Convertir Nemotron 3.5 ASR -> GGUF f16
.venv/bin/python scripts/convert_parakeet_to_gguf.py \
    --model nvidia/nemotron-3.5-asr-streaming-0.6b \
    --dtype f16 \
    --output nemotron-0.6b-f16.gguf

# 4) (Optionnel) quantifier pour réduire la taille / accélérer
parakeet-cli quantize nemotron-0.6b-f16.gguf nemotron-0.6b-q5k.gguf q5_k
```

Place ensuite le `.gguf` à côté de `models/nemotron-streaming.yaml`
(ou ajuste le champ `model:` du YAML vers son chemin).

## Test rapide en CLI (sans LocalAI)

```bash
parakeet-cli transcribe --model nemotron-0.6b-f16.gguf --input audio.wav --lang fr
parakeet-cli transcribe --model nemotron-0.6b-f16.gguf --input audio.wav --stream --timestamps
```

> Note: types de quantif. supportés à la conversion: f32, f16, q8_0.
> Pour les K-quants (q5_k...), partir d'un export f32.
> Vérifie les noms exacts des scripts dans le repo cloné (ils peuvent évoluer).
