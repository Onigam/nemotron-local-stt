#!/usr/bin/env python3
"""
Transcrit un fichier audio via LocalAI (Nemotron 3.5 ASR / backend parakeet-cpp)
et, comme Whisper :
  - affiche le texte segment par segment dans le terminal au fil du traitement,
  - écrit <nom>.txt  (texte seul),
  - écrit <nom>.srt  (sous-titres avec timeline).

Pur stdlib, aucune dépendance à installer.

Usage:
    python3 transcribe.py <audio> [langue]
    python3 transcribe.py reunion.wav fr
    python3 transcribe.py reunion.wav          # auto-détection de langue

Variables d'env: LOCALAI_HOST (def: http://localhost:8088), LOCALAI_MODEL (def: nemotron-streaming)
"""
import json
import mimetypes
import os
import re
import sys
import uuid
from pathlib import Path
from urllib import request, error

HOST = os.environ.get("LOCALAI_HOST", "http://localhost:8088").rstrip("/")
MODEL = os.environ.get("LOCALAI_MODEL", "nemotron-streaming")

# Tags de langue que le modèle peut émettre en fin de texte, ex: <fr-FR>, <en-US>
LANG_TAG_RE = re.compile(r"\s*<[a-z]{2}-[A-Z]{2}>\s*")


def build_multipart(audio_path: Path, language: str | None):
    """Construit un corps multipart/form-data (stdlib, sans dépendance)."""
    boundary = "----nemotron" + uuid.uuid4().hex
    fields = {"model": MODEL}
    if language:
        fields["language"] = language

    parts = []
    for name, value in fields.items():
        parts.append(f"--{boundary}\r\n".encode())
        parts.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        parts.append(f"{value}\r\n".encode())

    ctype = mimetypes.guess_type(audio_path.name)[0] or "application/octet-stream"
    parts.append(f"--{boundary}\r\n".encode())
    parts.append(
        f'Content-Disposition: form-data; name="file"; filename="{audio_path.name}"\r\n'.encode()
    )
    parts.append(f"Content-Type: {ctype}\r\n\r\n".encode())
    parts.append(audio_path.read_bytes())
    parts.append(b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())

    body = b"".join(parts)
    return body, f"multipart/form-data; boundary={boundary}"


def srt_time(seconds: float) -> str:
    """Secondes -> 'HH:MM:SS,mmm' (format SRT)."""
    if seconds < 0:
        seconds = 0.0
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def clean(text: str) -> str:
    return LANG_TAG_RE.sub(" ", text).strip()


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    audio = Path(sys.argv[1])
    language = sys.argv[2] if len(sys.argv) > 2 else None
    if not audio.is_file():
        sys.exit(f"Fichier introuvable: {audio}")

    body, content_type = build_multipart(audio, language)
    url = f"{HOST}/v1/audio/transcriptions"
    req = request.Request(url, data=body, headers={"Content-Type": content_type}, method="POST")

    lang_label = language or "auto"
    print(f"[transcribe] {audio.name}  (modèle={MODEL}, langue={lang_label})")
    print(f"[transcribe] envoi à {url} ...", flush=True)

    try:
        with request.urlopen(req, timeout=900) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except error.HTTPError as e:
        sys.exit(f"Erreur HTTP {e.code}: {e.read().decode('utf-8', 'replace')}")
    except error.URLError as e:
        sys.exit(f"Connexion impossible à {HOST} ({e.reason}). LocalAI est-il démarré ? (docker start local-ai)")

    segments = data.get("segments") or []

    srt_entries = []
    txt_lines = []
    idx = 0
    print("─" * 60)
    for seg in segments:
        text = clean(seg.get("text", ""))
        if not text:  # ignore les segments vides ou purement <xx-XX>
            continue
        start = float(seg.get("start", 0) or 0)
        end = float(seg.get("end", start) or start)
        idx += 1
        # Affichage segment par segment dans le terminal
        print(f"[{srt_time(start)} --> {srt_time(end)}]  {text}", flush=True)
        srt_entries.append(f"{idx}\n{srt_time(start)} --> {srt_time(end)}\n{text}\n")
        txt_lines.append(text)
    print("─" * 60)

    # Repli: si pas de segments exploitables, utiliser le champ texte global
    full_text = "\n".join(txt_lines).strip() or clean(data.get("text", ""))

    base = audio.with_suffix("")
    txt_path = base.with_suffix(".txt")
    srt_path = base.with_suffix(".srt")
    txt_path.write_text(full_text + "\n", encoding="utf-8")
    srt_path.write_text("\n".join(srt_entries) + "\n", encoding="utf-8")

    print(f"[ok] texte  -> {txt_path}")
    print(f"[ok] srt    -> {srt_path}")
    if not segments:
        print("[note] aucun segment renvoyé (audio silencieux ?)")


if __name__ == "__main__":
    main()
