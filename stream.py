#!/usr/bin/env python3
"""
stream.py — transcription "live" avec Nemotron 3.5 ASR (parakeet-cli natif, Metal).

Deux entrées :
  python3 stream.py mic [langue]            # micro live ; Ctrl-C pour arrêter
  python3 stream.py <fichier> [langue]      # fichier mp3/wav/m4a/... (transcription d'un coup)

Le mode micro découpe l'audio sur les SILENCES (détection d'activité vocale), pas sur
une horloge : chaque transcription = une phrase complète, jamais coupée en plein milieu.

Affiche le texte segment par segment au fil de l'eau, puis écrit :
  - <nom>.txt   (texte seul)
  - <nom>.srt   (sous-titres avec timeline, style Whisper)
En mode micro, les sorties vont dans ./sessions/mic-<horodatage>.{txt,srt}.

Tourne en local, hors-ligne, sur Metal (pas besoin du serveur LocalAI/Docker).

Variables d'env :
  PARAKEET_BIN   chemin du binaire (défaut: tools/.../parakeet-cli)
  PARAKEET_GGUF  chemin du modèle gguf (défaut: models/...q5_k.gguf)
  MIC_DEVICE     micro avfoundation (défaut ":1") ; OU un chemin de fichier pour
                 prévisualiser le découpage VAD sur un enregistrement
  SILENCE_MS     silence (ms) qui clôt une phrase (défaut 700)
  MIN_MS         durée mini d'une phrase utile (défaut 250)
  MAX_SEC        plafond de sécurité par phrase (défaut 15)
  VAD_FACTOR     sensibilité : seuil = bruit_ambiant x ce facteur (défaut 3.0)
  THREADS        nb de threads parakeet-cli (optionnel)
"""
import array
import json
import math
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import wave
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BIN = Path(os.environ.get(
    "PARAKEET_BIN",
    ROOT / "tools" / "parakeet-v0.2.0-bin-macos-metal-arm64" / "parakeet-cli",
))
GGUF = Path(os.environ.get(
    "PARAKEET_GGUF",
    ROOT / "models" / "nemotron-3.5-asr-streaming-0.6b-q5_k.gguf",
))
MIC_DEVICE = os.environ.get("MIC_DEVICE", ":1")
THREADS = os.environ.get("THREADS")

# --- Paramètres VAD (découpe sur les silences, pas sur une horloge) ---
SR = 16000                                              # fréquence d'échantillonnage
FRAME_MS = 30                                           # taille d'une trame d'analyse
SILENCE_MS = int(os.environ.get("SILENCE_MS", "700"))   # silence pour clore une phrase
MIN_MS = int(os.environ.get("MIN_MS", "250"))           # durée mini d'une phrase utile
MAX_SEC = float(os.environ.get("MAX_SEC", "15"))        # plafond de sécurité (monologue)
PRE_PAD_MS = 300                                        # audio gardé avant le début détecté
VAD_FACTOR = float(os.environ.get("VAD_FACTOR", "3.0")) # seuil = bruit_ambiant x facteur

LANG_TAG_RE = re.compile(r"^<[a-z]{2}-[A-Z]{2}>$")  # ex: <fr-FR>, <en-US>


def die(msg: str, code: int = 1):
    print(msg, file=sys.stderr)
    sys.exit(code)


def check_env():
    if not BIN.is_file():
        die(f"Binaire introuvable: {BIN}\n(télécharge parakeet-cli ou règle PARAKEET_BIN)")
    if not GGUF.is_file():
        die(f"Modèle GGUF introuvable: {GGUF}\n(règle PARAKEET_GGUF)")
    if not shutil.which("ffmpeg"):
        die("ffmpeg introuvable dans le PATH.")


def run_parakeet(wav: Path, lang: str | None) -> dict:
    """Lance parakeet-cli en JSON sur un WAV et renvoie le dict parsé."""
    cmd = [str(BIN), "transcribe", "--model", str(GGUF),
           "--input", str(wav), "--timestamps", "--json"]
    if lang and lang != "auto":
        cmd += ["--lang", lang]
    if THREADS:
        cmd += ["--threads", THREADS]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    # La sortie JSON est la dernière ligne commençant par '{' (le reste = logs Metal sur stderr).
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                break
    return {}


def segments_from_words(words: list, offset: float = 0.0) -> list:
    """Regroupe les mots en segments (phrases), coupés sur les tags de langue <xx-XX>."""
    segs, cur = [], []

    def flush():
        if not cur:
            return
        text = " ".join(w["w"].strip() for w in cur).strip()
        if text:
            segs.append({
                "start": float(cur[0].get("start", 0) or 0) + offset,
                "end": float(cur[-1].get("end", 0) or 0) + offset,
                "text": text,
            })
        cur.clear()

    for wd in words:
        w = (wd.get("w") or "").strip()
        if not w:
            continue
        if LANG_TAG_RE.match(w):   # fin de phrase
            flush()
            continue
        cur.append(wd)
    flush()
    return segs


def srt_time(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def print_segment(seg: dict):
    print(f"[{srt_time(seg['start'])} → {srt_time(seg['end'])}]  {seg['text']}", flush=True)


def write_outputs(segments: list, base: Path):
    txt = base.with_suffix(".txt")
    srt = base.with_suffix(".srt")
    txt.write_text("\n".join(s["text"] for s in segments) + "\n", encoding="utf-8")
    srt.write_text(
        "\n".join(f"{i}\n{srt_time(s['start'])} --> {srt_time(s['end'])}\n{s['text']}\n"
                  for i, s in enumerate(segments, 1)) + "\n",
        encoding="utf-8",
    )
    print(f"\n[ok] texte -> {txt}")
    print(f"[ok] srt   -> {srt}")


# ----------------------------- MODE FICHIER -----------------------------
def mode_file(path: Path, lang: str | None):
    if not path.is_file():
        die(f"Fichier introuvable: {path}")
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "in.wav"
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error",
             "-i", str(path), "-ar", "16000", "-ac", "1", "-y", str(wav)],
            check=True,
        )
        print(f"[file] {path.name}  (langue={lang or 'auto'})  -> transcription...")
        data = run_parakeet(wav, lang)
    segs = segments_from_words(data.get("words", []))
    print("─" * 64)
    for s in segs:
        print_segment(s)
    print("─" * 64)
    if not segs:
        print("[note] aucun texte (audio silencieux ?)")
    write_outputs(segs, path.with_suffix(""))


# ------------------------------ MODE MICRO (VAD) ------------------------------
def rms(frame: bytes) -> float:
    """Énergie RMS d'une trame PCM 16-bit (audioop ayant disparu en Python 3.13+)."""
    a = array.array("h")
    a.frombytes(frame)
    if not a:
        return 0.0
    return math.sqrt(sum(x * x for x in a) / len(a))


def mode_mic(lang: str | None):
    sessions = ROOT / "sessions"
    sessions.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = sessions / f"mic-{stamp}"
    tmp = Path(tempfile.mkdtemp(prefix="mic_"))

    frame_bytes = int(SR * FRAME_MS / 1000) * 2          # octets par trame (mono 16-bit)
    silence_frames = max(1, SILENCE_MS // FRAME_MS)
    min_frames = max(1, MIN_MS // FRAME_MS)
    max_frames = int(MAX_SEC * 1000 / FRAME_MS)
    prepad_frames = max(0, PRE_PAD_MS // FRAME_MS)

    # Entrée : micro avfoundation, OU un fichier (pour tester/prévisualiser le découpage,
    # lu en temps réel avec -re). On sort du PCM brut s16le lu trame par trame.
    if Path(MIC_DEVICE).is_file():
        src = ["-re", "-i", MIC_DEVICE]
        label = f"fichier {MIC_DEVICE}"
    else:
        src = ["-f", "avfoundation", "-i", MIC_DEVICE]
        label = f"micro {MIC_DEVICE}"
    ff = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", *src,
         "-ar", str(SR), "-ac", "1", "-f", "s16le", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
    )

    print(f"[mic] écoute sur {label}  (VAD: découpe sur silences, langue={lang or 'auto'})")
    print("[mic] calibration du bruit ambiant…", flush=True)

    # File de phrases finalisées -> traitées par un thread dédié (pour ne pas perdre
    # d'audio pendant la transcription, qui bloque ~0.8s).
    segments = []
    work: "queue.Queue" = queue.Queue()

    def worker():
        n = 0
        while True:
            item = work.get()
            if item is None:
                break
            pcm, start_t = item
            n += 1
            wav = tmp / f"utt_{n:05d}.wav"
            with wave.open(str(wav), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SR)
                w.writeframes(pcm)
            data = run_parakeet(wav, lang)
            wav.unlink(missing_ok=True)
            for s in segments_from_words(data.get("words", []), offset=start_t):
                print_segment(s)
                segments.append(s)
            work.task_done()

    wt = threading.Thread(target=worker, daemon=True)
    wt.start()

    def read_frame() -> bytes:
        """Lit exactement une trame depuis ffmpeg (ou moins en fin de flux)."""
        buf = b""
        while len(buf) < frame_bytes:
            chunk = ff.stdout.read(frame_bytes - len(buf))
            if not chunk:
                break
            buf += chunk
        return buf

    total = 0            # nb de trames lues (pour l'horodatage absolu)
    triggered = False
    voiced: list[bytes] = []
    ring: list[bytes] = []     # pré-tampon avant le déclenchement
    silence_run = 0
    utt_start = 0.0

    def finalize():
        nonlocal voiced, triggered, silence_run
        if len(voiced) >= min_frames:
            work.put((b"".join(voiced), utt_start))
        voiced = []
        triggered = False
        silence_run = 0

    try:
        # --- calibration : ~0.5s de bruit ambiant -> seuil ---
        cal = []
        for _ in range(int(500 / FRAME_MS)):
            f = read_frame()
            if len(f) < frame_bytes:
                break
            cal.append(rms(f))
            total += 1
        # 10e percentile (≈ le plus silencieux) plutôt que la médiane : robuste même
        # si la calibration contient déjà de la parole.
        noise = (sorted(cal)[max(0, len(cal) // 10)] if cal else 50.0)
        print(f"[mic] bruit≈{noise:.0f}. Parle ! (Ctrl-C pour arrêter)")
        print("─" * 64)

        while True:
            f = read_frame()
            if len(f) < frame_bytes:           # flux terminé
                if ff.poll() is not None:
                    err = ff.stderr.read().decode("utf-8", "replace") if ff.stderr else ""
                    if err.strip():
                        print(f"\n[ffmpeg] {err.strip().splitlines()[-1]}", file=sys.stderr)
                        print("[astuce] Autorise le micro : Réglages Système ▸ "
                              "Confidentialité et sécurité ▸ Microphone.", file=sys.stderr)
                break
            total += 1
            r = rms(f)
            threshold = max(noise * VAD_FACTOR, 120.0)   # seuil dynamique (plancher anti-souffle)
            speech = r > threshold
            # plancher de bruit adaptatif : suit l'ambiance pendant les silences
            if not speech and not triggered:
                noise = 0.9 * noise + 0.1 * r

            if not triggered:
                ring.append(f)
                if len(ring) > prepad_frames:
                    ring.pop(0)
                if speech:
                    triggered = True
                    voiced = list(ring) + [f]
                    ring = []
                    utt_start = (total - len(voiced)) * FRAME_MS / 1000.0
                    silence_run = 0
            else:
                voiced.append(f)
                if speech:
                    silence_run = 0
                else:
                    silence_run += 1
                    if silence_run >= silence_frames:   # fin de phrase
                        finalize()
                if len(voiced) >= max_frames:           # plafond de sécurité
                    finalize()
    except KeyboardInterrupt:
        print("\n[mic] arrêt…")
    finally:
        if triggered:
            finalize()
        if ff.poll() is None:
            ff.terminate()
            try:
                ff.wait(timeout=2)
            except subprocess.TimeoutExpired:
                ff.kill()
                ff.wait()
        work.put(None)
        wt.join(timeout=30)
        shutil.rmtree(tmp, ignore_errors=True)

    print("─" * 64)
    if segments:
        write_outputs(segments, base)
    else:
        print("[note] rien de transcrit (silence ou micro non autorisé).")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    # Flush ligne par ligne (utile si la sortie est redirigée vers un fichier/pipe)
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    # Garantir un arrêt propre : restaure SIGINT (parfois hérité en "ignore"),
    # et traite SIGTERM (kill) comme un Ctrl-C pour écrire les fichiers de sortie.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    check_env()
    target = sys.argv[1]
    lang = sys.argv[2] if len(sys.argv) > 2 else None
    if target == "mic":
        mode_mic(lang)
    else:
        mode_file(Path(target), lang)


if __name__ == "__main__":
    main()
