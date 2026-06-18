# nemotron-local-stt

**Reconnaissance vocale 100 % locale sur Mac (Apple Silicon)** avec le modèle
**NVIDIA Nemotron 3.5 ASR** (`nvidia/nemotron-3.5-asr-streaming-0.6b`, 0,6 Md de
paramètres, ~40 langues), via le runtime optimisé **parakeet.cpp** (C++/ggml, Metal).

- 🎤 **Transcription micro en direct** (streaming, découpe intelligente sur les silences)
- 📁 **Transcription de fichiers** audio (mp3/wav/m4a/…) → `.txt` + `.srt` (style Whisper)
- 🔒 **Tout tourne en local** : aucune donnée n'est envoyée sur Internet, aucune clé API
- ⚡ **Rapide** (Metal sur Apple Silicon) et **hors-ligne** une fois installé

> Pourquoi pas le runtime officiel NeMo de NVIDIA ? Il exige un **GPU NVIDIA + CUDA**,
> indisponible sur Mac. `parakeet.cpp` produit une sortie *byte-identical* à NeMo (WER 0)
> tout en tournant sur CPU/Metal — donc parfait pour un Mac Apple Silicon.

---

## Prérequis

- **Mac Apple Silicon** (M1/M2/M3/M4, `arm64`)
- **macOS** récent, **Python 3** (fourni avec macOS ou via Homebrew)
- **ffmpeg** (installé automatiquement par le script si Homebrew est présent)
- ~1 Go d'espace disque (modèle + binaire)

---

## Installation en 1 commande

```bash
git clone https://github.com/Onigam/nemotron-local-stt.git
cd nemotron-local-stt
./install.sh
```

Le script `install.sh` réplique l'installation pas à pas :
1. vérifie le système (macOS arm64),
2. installe **ffmpeg** si besoin (via Homebrew),
3. télécharge le binaire natif **`parakeet-cli`** (Metal) dans `tools/`,
4. télécharge le **modèle GGUF** (`q5_k` par défaut, ~750 Mo) dans `models/`,
5. fait un test de chargement.

Autre quantification (qualité ↑ / taille ↑) :
```bash
GGUF_QUANT=f16 ./install.sh        # f16 | q8_0 | q6_k | q5_k | q4_k
```

> ℹ️ **D'où vient le modèle ?** Le fichier `nemotron-3.5-asr-streaming-0.6b-*.gguf` est
> le modèle officiel **[`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)**,
> simplement **converti au format GGUF** (et validé WER 0 vs NeMo) par l'équipe LocalAI.
> Il est hébergé dans leur dépôt-collection [`mudler/parakeet-cpp-gguf`](https://huggingface.co/mudler/parakeet-cpp-gguf),
> qui regroupe tous les modèles parakeet/nemotron en GGUF. C'est donc bien le modèle
> NVIDIA, prêt à l'emploi pour le runtime `parakeet.cpp`.

<details>
<summary>Installation manuelle (équivalent du script)</summary>

```bash
# 1. ffmpeg
brew install ffmpeg

# 2. binaire parakeet-cli (Metal, arm64)
mkdir -p tools && cd tools
curl -LO https://github.com/mudler/parakeet.cpp/releases/download/v0.2.0/parakeet-v0.2.0-bin-macos-metal-arm64.tar.gz
tar -xzf parakeet-v0.2.0-bin-macos-metal-arm64.tar.gz
chmod +x parakeet-v0.2.0-bin-macos-metal-arm64/parakeet-cli
cd ..

# 3. modèle GGUF (déjà converti par l'équipe LocalAI, validé WER 0 vs NeMo)
mkdir -p models
curl -L -o models/nemotron-3.5-asr-streaming-0.6b-q5_k.gguf \
  https://huggingface.co/mudler/parakeet-cpp-gguf/resolve/main/nemotron-3.5-asr-streaming-0.6b-q5_k.gguf
```
</details>

---

## Utilisation

### 🎤 Micro en direct (streaming)

```bash
python3 stream.py mic fr        # langue forcée (fr)
python3 stream.py mic           # auto-détection de langue
```

Parle, puis **Ctrl-C** pour arrêter. Le texte s'affiche phrase par phrase au fur et
à mesure, et la session est enregistrée dans `sessions/mic-<horodatage>.{txt,srt}`.

**Découpe intelligente (VAD)** : au lieu de couper toutes les N secondes (ce qui
hache les phrases et fait perdre le contexte), le script détecte les **silences** et
ne clôt une phrase qu'à une **pause naturelle**. Résultat : chaque transcription est
une phrase complète → meilleure précision.

### 📁 Fichier audio → `.txt` + `.srt`

```bash
python3 stream.py reunion.mp3 fr      # affichage par segment + reunion.txt + reunion.srt
python3 transcribe.py podcast.wav     # variante (auto-détection)
```

Le `.srt` généré (avec timeline `HH:MM:SS,mmm`) est directement utilisable comme
sous-titres dans un lecteur vidéo.

### Démo

Session micro (`python3 stream.py mic fr`) :

```text
[mic] écoute sur micro :1  (VAD: découpe sur silences, langue=fr)
[mic] bruit≈18. Parle ! (Ctrl-C pour arrêter)
────────────────────────────────────────────────────────────────
[00:00:00,320 → 00:00:04,320]  Bonjour à tous, aujourd'hui nous allons tester la transcription.
[00:00:04,560 → 00:00:07,120]  Le modèle découpe le texte en plusieurs segments.
[00:00:07,440 → 00:00:10,000]  Chaque segment possède un horodatage de début et de fin.
^C
[mic] arrêt…
[ok] texte -> sessions/mic-20260617-153618.txt
[ok] srt   -> sessions/mic-20260617-153618.srt
```

Le `.srt` correspondant (prêt pour un lecteur vidéo) :

```srt
1
00:00:00,320 --> 00:00:04,320
Bonjour à tous, aujourd'hui nous allons tester la transcription.

2
00:00:04,560 --> 00:00:07,120
Le modèle découpe le texte en plusieurs segments.
```

---

## Réglages (variables d'environnement)

| Variable | Défaut | Rôle |
|---|---|---|
| `MIC_DEVICE` | `:1` | Micro avfoundation. Lister : `ffmpeg -f avfoundation -list_devices true -i ""`. Peut aussi être un **chemin de fichier** pour prévisualiser le découpage VAD. |
| `SILENCE_MS` | `700` | Durée de silence (ms) qui clôt une phrase. ↓ = plus réactif, ↑ = attend des pauses plus nettes. |
| `VAD_FACTOR` | `3.0` | Sensibilité : seuil = bruit ambiant × ce facteur. ↓ = capte une voix plus basse. |
| `MIN_MS` | `250` | Durée minimale d'une phrase utile. |
| `MAX_SEC` | `15` | Plafond de sécurité par phrase (monologue sans pause). |
| `PARAKEET_GGUF` | `models/…q5_k.gguf` | Chemin du modèle (à régler si autre quantification). |
| `PARAKEET_BIN` | `tools/…/parakeet-cli` | Chemin du binaire. |
| `THREADS` | (auto) | Nombre de threads CPU. |

Exemples :
```bash
SILENCE_MS=500 python3 stream.py mic fr     # coupe plus vite
VAD_FACTOR=2.5 python3 stream.py mic fr     # plus sensible
```

---

## Langues supportées

Le modèle couvre **40 langues-locales** dans un seul fichier. Passe le code à `stream.py`
(2 lettres comme `fr`, locale complète comme `fr-FR`, ou `auto` pour la détection) :

```bash
python3 stream.py mic en        # anglais
python3 stream.py reunion.mp3 de # allemand
python3 stream.py mic            # auto-détection
```

| Niveau | Détail | Langues (locales) |
|---|---|---|
| ✅ **Prêtes à l'emploi** | transcription directe, haute qualité | anglais (`en-US`,`en-GB`), espagnol (`es-US`,`es-ES`), **français (`fr-FR`,`fr-CA`)**, italien (`it-IT`), portugais (`pt-BR`,`pt-PT`), néerlandais (`nl-NL`), allemand (`de-DE`), turc (`tr-TR`), russe (`ru-RU`), arabe (`ar-AR`), hindi (`hi-IN`), japonais (`ja-JP`), coréen (`ko-KR`), vietnamien (`vi-VN`), ukrainien (`uk-UA`) |
| 🟡 **Large couverture** | utilisable, qualité variable | polonais (`pl-PL`), suédois (`sv-SE`), tchèque (`cs-CZ`), norvégien bokmål (`nb-NO`), danois (`da-DK`), bulgare (`bg-BG`), finnois (`fi-FI`), croate (`hr-HR`), slovaque (`sk-SK`), mandarin (`zh-CN`), hongrois (`hu-HU`), roumain (`ro-RO`), estonien (`et-EE`) |
| 🔵 **À adapter** | nécessite un fine-tuning pour la prod | grec (`el-GR`), lituanien (`lt-LT`), letton (`lv-LV`), maltais (`mt-MT`), slovène (`sl-SI`), hébreu (`he-IL`), thaï (`th-TH`), norvégien nynorsk (`nn-NO`) |

> Source : [fiche officielle du modèle](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b).
> Ponctuation et majuscules sont gérées nativement dans toutes les locales.

---

## Comment ça marche

```
🎤 micro ──▶ ffmpeg (PCM brut) ──▶ VAD (Python, découpe sur silences)
                                          │  phrase complète
                                          ▼
                                 parakeet-cli (Metal) ──▶ modèle GGUF (local)
                                          │
                                          ▼
                                 texte ──▶ terminal + .txt + .srt
```

La transcription tourne dans un **thread séparé** pour ne perdre aucun son pendant
le traitement. Les timestamps par mot fournis par `parakeet-cli` servent à
reconstruire les segments et le `.srt`.

---

## Bonus : serveur API compatible OpenAI (optionnel, via LocalAI/Docker)

Si tu veux exposer la transcription comme une **API HTTP compatible OpenAI**
(`/v1/audio/transcriptions`) — pratique pour brancher dans un pipeline d'agents :

```bash
# Lancer LocalAI (Docker), en montant le dossier models/
docker run -d --name local-ai -p 8088:8080 \
  -v "$PWD/models:/models" localai/localai:latest --models-path /models

# Installer le backend parakeet-cpp
curl -X POST http://localhost:8088/backends/apply \
  -H "Content-Type: application/json" -d '{"id":"localai@parakeet-cpp"}'
```

La config du modèle est dans [`models/nemotron-streaming.yaml`](models/nemotron-streaming.yaml).
Ensuite :
```bash
./transcribe.sh audio.wav fr
# ou
curl http://localhost:8088/v1/audio/transcriptions \
  -F file="@audio.wav" -F model="nemotron-streaming" -F language="fr"
```
Depuis un agent (SDK OpenAI) : `base_url="http://localhost:8088/v1"`, `model="nemotron-streaming"`.

> ⚠️ Dans Docker sur Mac, l'inférence est en **CPU** (pas de Metal) ; pour la vitesse
> max, préfère `stream.py` (natif, Metal). Conversion manuelle du GGUF si besoin :
> voir [`scripts/convert.md`](scripts/convert.md).

---

## Vie privée / 100 % local

Au runtime, **aucune connexion réseau** : micro → ffmpeg → parakeet-cli → modèle local
→ fichiers. Le réseau ne sert qu'**une seule fois**, à l'installation (téléchargement
du binaire et du modèle). Tu peux le vérifier : coupe le Wi-Fi et `stream.py mic`
fonctionne identiquement.

---

## Crédits & licences

- Modèle : [`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) — licence **OpenMDW-1.1**
- Runtime : [`parakeet.cpp`](https://github.com/mudler/parakeet.cpp) (MIT) & [LocalAI](https://github.com/mudler/LocalAI) (MIT)
- GGUF pré-convertis : [`mudler/parakeet-cpp-gguf`](https://huggingface.co/mudler/parakeet-cpp-gguf)
- Scripts de ce repo : licence **MIT** (voir [LICENSE](LICENSE))
