import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import imageio_ffmpeg
import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
CONFIG_PATH = APP_DIR / "config.json"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "Saida"
DEFAULT_OUTPUT_DIR.mkdir(exist_ok=True)
MODELS_DIR = ROOT_DIR / "modelos"
MODELS_DIR.mkdir(exist_ok=True)
BATCH_TEMP_ROOT = Path(tempfile.gettempdir()) / "wpp_audio_studio_batches"
BATCH_TEMP_ROOT.mkdir(parents=True, exist_ok=True)

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()

_config_lock = threading.Lock()
_model_lock = threading.Lock()
_loaded_models = {}
_model_status = {"state": "idle", "model": None}


def load_output_dir() -> Path:
    if CONFIG_PATH.exists():
        try:
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            saved = Path(data.get("output_dir", ""))
            if saved.exists() and saved.is_dir():
                return saved
        except Exception:
            pass
    DEFAULT_OUTPUT_DIR.mkdir(exist_ok=True)
    return DEFAULT_OUTPUT_DIR


def save_output_dir(path: Path) -> None:
    CONFIG_PATH.write_text(
        json.dumps({"output_dir": str(path)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


OUTPUT_DIR = load_output_dir()


def get_whisper_model(model_size: str = "base"):
    from faster_whisper import WhisperModel

    with _model_lock:
        if model_size in _loaded_models:
            return _loaded_models[model_size]
        _model_status["state"] = "loading"
        _model_status["model"] = model_size
        try:
            model = WhisperModel(
                model_size,
                device="cpu",
                compute_type="int8",
                download_root=str(MODELS_DIR),
            )
            _loaded_models[model_size] = model
            _model_status["state"] = "ready"
            return model
        except Exception:
            _model_status["state"] = "idle"
            raise


def sanitize_filename(name: str) -> str:
    name = Path(name).name
    stem = Path(name).stem
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem).strip(" .")
    if not stem:
        stem = f"audio_{int(time.time())}"
    return stem


def unique_output_path(stem: str, ext: str) -> Path:
    with _config_lock:
        out_dir = OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    candidate = out_dir / f"{stem}{ext}"
    counter = 1
    while candidate.exists():
        candidate = out_dir / f"{stem}_{counter}{ext}"
        counter += 1
    return candidate


def convert_to_mp3(input_path: Path, output_path: Path) -> None:
    cmd = [
        FFMPEG_EXE,
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-b:a",
        "192k",
        str(output_path),
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=creationflags,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"Erro no FFmpeg ao converter para MP3: {err[-400:]}")


def merge_audios_to_mp3(input_paths: list[Path], output_path: Path) -> None:
    if len(input_paths) == 1:
        convert_to_mp3(input_paths[0], output_path)
        return

    cmd = [FFMPEG_EXE, "-y"]
    filter_parts = []
    concat_inputs = []
    for idx, p in enumerate(input_paths):
        cmd.extend(["-i", str(p)])
        filter_parts.append(
            f"[{idx}:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo[a{idx}]"
        )
        concat_inputs.append(f"[a{idx}]")

    filter_complex = (
        ";".join(filter_parts)
        + ";"
        + "".join(concat_inputs)
        + f"concat=n={len(input_paths)}:v=0:a=1[outa]"
    )
    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "[outa]",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(output_path),
        ]
    )
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=creationflags,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"Erro no FFmpeg ao juntar áudios: {err[-400:]}")


def decode_audio_ffmpeg(input_path: Path, sample_rate: int = 16000) -> np.ndarray:
    cmd = [
        FFMPEG_EXE,
        "-nostdin",
        "-threads",
        "0",
        "-i",
        str(input_path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=creationflags,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"Erro ao decodificar áudio com FFmpeg: {err[-400:]}")
    return np.frombuffer(proc.stdout, dtype=np.float32)


def format_timestamp(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def transcribe_audio(input_path: Path, model_size: str = "base", language: str = "pt"):
    model = get_whisper_model(model_size)
    audio_array = decode_audio_ffmpeg(input_path, sample_rate=16000)
    lang_arg = None if language in ("auto", "", None) else language
    segments_gen, info = model.transcribe(
        audio_array,
        language=lang_arg,
        beam_size=5,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
    )
    segments = []
    full_parts = []
    for seg in segments_gen:
        text = seg.text.strip()
        if text:
            segments.append(
                {
                    "start": round(seg.start, 2),
                    "end": round(seg.end, 2),
                    "time": f"{format_timestamp(seg.start)} - {format_timestamp(seg.end)}",
                    "text": text,
                }
            )
            full_parts.append(text)
    full_text = " ".join(full_parts).strip()
    return {
        "text": full_text,
        "segments": segments,
        "language": info.language,
        "language_probability": round(float(info.language_probability), 2),
        "duration": round(float(info.duration), 2),
    }


def choose_folder_dialog(initial_dir: Path) -> str | None:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        selected = filedialog.askdirectory(
            parent=root,
            title="Escolha a pasta para salvar os arquivos MP3 e TXT",
            initialdir=str(initial_dir),
        )
        return selected or None
    finally:
        root.destroy()


class AppHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, data: dict, status: int = 200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            html_path = APP_DIR / "index.html"
            data = html_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/api/status":
            with _config_lock:
                out_dir = str(OUTPUT_DIR)
            self._send_json(
                {
                    "ok": True,
                    "app": "whatsapp-audio-studio",
                    "output_dir": out_dir,
                    "model_status": _model_status,
                    "loaded_models": list(_loaded_models.keys()),
                }
            )
            return

        if path.startswith("/api/download/"):
            filename = urllib.parse.unquote(path[len("/api/download/") :])
            filename = Path(filename).name
            with _config_lock:
                file_path = OUTPUT_DIR / filename
            if not file_path.exists() or not file_path.is_file():
                self._send_json({"error": "Arquivo não encontrado."}, status=404)
                return
            ext = file_path.suffix.lower()
            ctype = "audio/mpeg" if ext == ".mp3" else "text/plain; charset=utf-8"
            data = file_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header(
                "Content-Disposition",
                f'inline; filename="{urllib.parse.quote(filename)}"',
            )
            self.end_headers()
            self.wfile.write(data)
            return

        self._send_json({"error": "Rota não encontrada."}, status=404)

    def do_POST(self):
        global OUTPUT_DIR
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/open-folder":
            try:
                with _config_lock:
                    out_dir = OUTPUT_DIR
                out_dir.mkdir(parents=True, exist_ok=True)
                if os.name == "nt":
                    os.startfile(str(out_dir))
                self._send_json({"ok": True, "output_dir": str(out_dir)})
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, status=500)
            return

        if path == "/api/choose-folder":
            try:
                with _config_lock:
                    current = OUTPUT_DIR
                selected = choose_folder_dialog(current)
                if selected:
                    new_dir = Path(selected)
                    new_dir.mkdir(parents=True, exist_ok=True)
                    with _config_lock:
                        OUTPUT_DIR = new_dir
                    save_output_dir(new_dir)
                with _config_lock:
                    final_dir = str(OUTPUT_DIR)
                self._send_json(
                    {"ok": True, "changed": bool(selected), "output_dir": final_dir}
                )
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, status=500)
            return

        if path == "/api/shutdown":
            self._send_json({"ok": True})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return

        if path == "/api/merge-upload":
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                if content_length <= 0:
                    self._send_json({"ok": False, "error": "Arquivo vazio."}, status=400)
                    return

                raw_batch = re.sub(
                    r"[^a-zA-Z0-9_-]", "", self.headers.get("X-Batch-Id", "default")
                )
                raw_index = re.sub(r"[^0-9]", "", self.headers.get("X-Index", "0")) or "0"
                raw_filename = urllib.parse.unquote(
                    self.headers.get("X-Filename", "audio.ogg")
                )

                batch_dir = BATCH_TEMP_ROOT / raw_batch
                batch_dir.mkdir(parents=True, exist_ok=True)

                orig_ext = Path(raw_filename).suffix or ".ogg"
                safe_stem = sanitize_filename(raw_filename)
                saved_name = f"{int(raw_index):04d}_{safe_stem}{orig_ext}"
                file_path = batch_dir / saved_name
                file_bytes = self.rfile.read(content_length)
                file_path.write_bytes(file_bytes)

                self._send_json(
                    {"ok": True, "saved_name": saved_name, "original_name": raw_filename}
                )
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, status=500)
            return

        if path == "/api/merge-run":
            batch_dir = None
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
                raw_batch = re.sub(
                    r"[^a-zA-Z0-9_-]", "", str(payload.get("batch_id", ""))
                )
                if not raw_batch:
                    self._send_json({"ok": False, "error": "Batch inválido."}, status=400)
                    return

                batch_dir = BATCH_TEMP_ROOT / raw_batch
                if not batch_dir.exists():
                    self._send_json(
                        {"ok": False, "error": "Arquivos do lote não encontrados."},
                        status=404,
                    )
                    return

                files = sorted([p for p in batch_dir.iterdir() if p.is_file()])
                if not files:
                    self._send_json(
                        {"ok": False, "error": "Nenhum arquivo enviado."}, status=400
                    )
                    return

                do_convert = bool(payload.get("convert_mp3", True))
                do_transcribe = bool(payload.get("transcribe", True))
                model_size = str(payload.get("model", "base")).strip() or "base"
                if model_size not in ("tiny", "base", "small"):
                    model_size = "base"
                language = str(payload.get("language", "pt")).strip() or "pt"
                original_names = payload.get("original_names") or [f.name for f in files]

                stem = f"WhatsApp_Combinado_{time.strftime('%Y%m%d_%H%M%S')}"
                with _config_lock:
                    out_dir_str = str(OUTPUT_DIR)

                result = {
                    "ok": True,
                    "original_name": f"Arquivo único ({len(files)} áudios combinados)",
                    "output_dir": out_dir_str,
                    "mp3_file": None,
                    "mp3_url": None,
                    "txt_file": None,
                    "txt_url": None,
                    "transcription": None,
                }

                t0 = time.time()

                if do_convert:
                    mp3_path = unique_output_path(stem, ".mp3")
                    merge_audios_to_mp3(files, mp3_path)
                    result["mp3_file"] = mp3_path.name
                    result["mp3_url"] = f"/api/download/{urllib.parse.quote(mp3_path.name)}"

                if do_transcribe:
                    combined_sections = []
                    combined_segments = []
                    total_duration = 0.0
                    detected_lang = language

                    for idx, file_path in enumerate(files):
                        orig_label = (
                            original_names[idx]
                            if idx < len(original_names)
                            else file_path.name
                        )
                        trans = transcribe_audio(
                            file_path, model_size=model_size, language=language
                        )
                        detected_lang = trans.get("language") or detected_lang
                        text_part = trans["text"] or "(Nenhuma fala detectada neste áudio)"
                        combined_sections.append(f"[{idx + 1}] {orig_label}\n{text_part}")

                        for seg in trans.get("segments", []):
                            combined_segments.append(
                                {
                                    "start": round(total_duration + seg["start"], 2),
                                    "end": round(total_duration + seg["end"], 2),
                                    "time": f"{format_timestamp(total_duration + seg['start'])} - {format_timestamp(total_duration + seg['end'])}",
                                    "text": f"[{orig_label}] {seg['text']}",
                                }
                            )
                        total_duration += float(trans.get("duration", 0.0))

                    full_text = "\n\n".join(combined_sections).strip()
                    txt_path = unique_output_path(stem, ".txt")
                    txt_path.write_text(full_text, encoding="utf-8")

                    result["transcription"] = {
                        "text": full_text,
                        "segments": combined_segments,
                        "language": detected_lang,
                        "duration": round(total_duration, 2),
                    }
                    result["txt_file"] = txt_path.name
                    result["txt_url"] = f"/api/download/{urllib.parse.quote(txt_path.name)}"

                result["elapsed_seconds"] = round(time.time() - t0, 2)
                self._send_json(result)
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, status=500)
            finally:
                if batch_dir and batch_dir.exists():
                    shutil.rmtree(batch_dir, ignore_errors=True)
            return

        if path == "/api/process":
            temp_dir = None
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                if content_length <= 0:
                    self._send_json({"ok": False, "error": "Arquivo vazio."}, status=400)
                    return

                raw_filename = urllib.parse.unquote(
                    self.headers.get("X-Filename", "audio.ogg")
                )
                do_convert = self.headers.get("X-Convert-Mp3", "true").lower() == "true"
                do_transcribe = (
                    self.headers.get("X-Transcribe", "true").lower() == "true"
                )
                model_size = self.headers.get("X-Model", "base").strip() or "base"
                if model_size not in ("tiny", "base", "small"):
                    model_size = "base"
                language = self.headers.get("X-Language", "pt").strip() or "pt"

                file_bytes = self.rfile.read(content_length)
                temp_dir = Path(tempfile.mkdtemp(prefix="wpp_audio_"))
                orig_ext = Path(raw_filename).suffix or ".ogg"
                input_path = temp_dir / f"input{orig_ext}"
                input_path.write_bytes(file_bytes)

                stem = sanitize_filename(raw_filename)
                with _config_lock:
                    out_dir_str = str(OUTPUT_DIR)

                result = {
                    "ok": True,
                    "original_name": raw_filename,
                    "output_dir": out_dir_str,
                    "mp3_file": None,
                    "mp3_url": None,
                    "txt_file": None,
                    "txt_url": None,
                    "transcription": None,
                }

                t0 = time.time()

                if do_convert:
                    mp3_path = unique_output_path(stem, ".mp3")
                    convert_to_mp3(input_path, mp3_path)
                    result["mp3_file"] = mp3_path.name
                    result["mp3_url"] = f"/api/download/{urllib.parse.quote(mp3_path.name)}"

                if do_transcribe:
                    trans = transcribe_audio(
                        input_path, model_size=model_size, language=language
                    )
                    result["transcription"] = trans
                    txt_path = unique_output_path(stem, ".txt")
                    txt_content = trans["text"] or "(Nenhuma fala detectada no áudio)"
                    txt_path.write_text(txt_content, encoding="utf-8")
                    result["txt_file"] = txt_path.name
                    result["txt_url"] = f"/api/download/{urllib.parse.quote(txt_path.name)}"

                result["elapsed_seconds"] = round(time.time() - t0, 2)
                self._send_json(result)
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, status=500)
            finally:
                if temp_dir and temp_dir.exists():
                    shutil.rmtree(temp_dir, ignore_errors=True)
            return

        self._send_json({"error": "Rota não encontrada."}, status=404)


def is_app_already_running(port: int = 8765) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=0.6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("app") == "whatsapp-audio-studio"
    except Exception:
        return False


def find_free_port(preferred: int = 8765) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def open_app_window(url: str):
    time.sleep(0.35)
    browser_candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for exe in browser_candidates:
        if os.path.exists(exe):
            try:
                subprocess.Popen([exe, f"--app={url}"])
                return
            except Exception:
                pass
    webbrowser.open(url)


def main():
    preferred_port = 8765
    if is_app_already_running(preferred_port):
        if "--no-browser" not in sys.argv:
            open_app_window(f"http://127.0.0.1:{preferred_port}")
        return

    port = find_free_port(preferred_port)
    server = ThreadingHTTPServer(("127.0.0.1", port), AppHandler)
    url = f"http://127.0.0.1:{port}"
    print(f"WhatsApp Audio Studio rodando em {url}")
    if "--no-browser" not in sys.argv:
        threading.Thread(target=open_app_window, args=(url,), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
