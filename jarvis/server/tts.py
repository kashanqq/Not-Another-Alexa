"""
Fish Speech s2 pro TTS via subprocess HTTP API server.

Architecture:
  init_model()  →  starts `python -m fish_speech.webui.api_server` as subprocess
  generate_chunk_wav()  →  POST http://127.0.0.1:7865/v1/tts  →  WAV bytes → PCM int16

This is the official stable interface of fish-speech.
Internal Python API is unstable between versions.
"""
import os
import re
import time
import subprocess
import struct
import io
import threading
import numpy as np
import torch

MODEL_DIR    = os.environ.get("FISH_SPEECH_MODEL_DIR", "/model/fish_speech")
REF_AUDIO    = os.environ.get("FISH_REF_AUDIO",         "/model/reference.wav")
API_PORT     = 7865
API_URL      = f"http://127.0.0.1:{API_PORT}"
SAMPLE_RATE  = 44100   # Fish Speech outputs 44.1 kHz


class TTSError(Exception):
    pass


class TTSModule:
    def __init__(self):
        self.server_proc: subprocess.Popen | None = None
        self.sample_rate = SAMPLE_RATE
        self._lock = threading.Lock()

    # Load / start
    def init_model(self):
        with self._lock:
            if self._server_alive():
                return
            self._start_server()

    def _server_alive(self) -> bool:
        if self.server_proc and self.server_proc.poll() is None:
            try:
                import httpx
                r = httpx.get(f"{API_URL}/v1/health", timeout=2)
                return r.status_code == 200
            except Exception:
                return False
        return False

    def _download_if_needed(self):
        os.makedirs(MODEL_DIR, exist_ok=True)
        # Check for model presence (config.json from s2-pro)
        config_json = os.path.join(MODEL_DIR, "config.json")
        if os.path.exists(config_json):
            print("⚡ Found Fish Speech s2-pro cache, skipping download!")
            return
        print("⏬ Downloading Fish Speech s2-pro (~2GB)...")
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id="fishaudio/s2-pro",
            local_dir=MODEL_DIR,
            ignore_patterns=["*.git*", "*.md", "*.txt", "examples/*"],
        )
        print("✅ Fish Speech s2-pro downloaded!")

    def _find_decoder_pth(self) -> str:
        # s2-pro uses codec.pth
        codec_path = os.path.join(MODEL_DIR, "codec.pth")
        if os.path.exists(codec_path):
            return codec_path
        # fallback — any .pth
        for f in sorted(os.listdir(MODEL_DIR)):
            if f.endswith(".pth"):
                return os.path.join(MODEL_DIR, f)
        raise TTSError(f"No .pth decoder file found in {MODEL_DIR}")

    def _patch_reference_loader(self):
        """Fix torchaudio bug in reference_loader.py (UnboundLocalError)."""
        import glob
        patterns = [
            "/root/fish_speech_repo/fish_speech/inference_engine/reference_loader.py",
            "/usr/local/lib/python3.11/site-packages/fish_speech/inference_engine/reference_loader.py",
        ]
        for path in patterns:
            for fpath in glob.glob(path):
                try:
                    with open(fpath, "r") as f:
                        code = f.read()
                    if "import torchaudio" not in code.split("\n")[0:10]:
                        # Add import torchaudio at the beginning of the file after other imports
                        if "import torchaudio" not in code:
                            code = "import torchaudio\n" + code
                            with open(fpath, "w") as f:
                                f.write(code)
                            print(f"🔧 Patched {fpath}: added import torchaudio")
                except Exception as e:
                    print(f"⚠️ Патч {fpath}: {e}")

    def _start_server(self):
        self._patch_reference_loader()
        self._download_if_needed()
        decoder_pth = self._find_decoder_pth()
        device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"🔊 Starting Fish Speech API server on port {API_PORT}...")

        import json

        REPO_DIR = "/root/fish_speech_repo"
        api_script = os.path.join(REPO_DIR, "tools", "api_server.py")

        if not os.path.exists(api_script):
            raise TTSError(
                f"tools/api_server.py not found ({api_script}). "
                "Need modal deploy with git clone."
            )

        cmd = [
            "python", api_script,
            "--listen", f"127.0.0.1:{API_PORT}",
            "--llama-checkpoint-path", MODEL_DIR,
            "--decoder-checkpoint-path", decoder_pth,
            "--decoder-config-name", "modded_dac_vq",
            "--device", device,
        ]
        
        env = os.environ.copy()
        env["PYTHONPATH"] = REPO_DIR  # tools.server.* need REPO_DIR in sys.path

        print(f"🔧 Starting: {' '.join(cmd)}")

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
            cwd=REPO_DIR,  # pyrootutils looks for .project-root in CWD
        )
        # Log output IMMEDIATELY — to see errors if the server crashes
        threading.Thread(target=self._log_server, args=(proc,), daemon=True).start()

        if self._wait_for_server(proc, timeout=120):
            self.server_proc = proc
            print(f"✅ Fish Speech API server ready on {API_URL}!")
            return

        proc.terminate()
        raise TTSError("Fish Speech API server did not start within 120 sec")

    def _wait_for_server(self, proc: subprocess.Popen, timeout: int = 120) -> bool:
        import httpx
        deadline = time.time() + timeout
        while time.time() < deadline:
            if proc.poll() is not None:
                return False   # процесс упал
            for url in [f"{API_URL}/v1/health", f"{API_URL}/docs"]:
                try:
                    r = httpx.get(url, timeout=2)
                    if r.status_code < 500:
                        return True
                except Exception:
                    pass
            time.sleep(2)
        return False

    def _log_server(self, proc: subprocess.Popen):
        for line in proc.stdout:
            print(f"[Fish Speech] {line.rstrip()}")

    # Audio generation
    def clean_text(self, text: str) -> str:
        text = re.sub(r'[*_`#~]', '', text)
        text = re.sub(r'^\d+\.\s+', '', text, flags=re.MULTILINE)
        return text.strip()

    def _get_ref_b64(self) -> str | None:
        if not os.path.exists(REF_AUDIO):
            return None
        import base64
        with open(REF_AUDIO, "rb") as f:
            return base64.b64encode(f.read()).decode()

    def generate_chunk_wav(self, text: str) -> bytes:
        """Synthesizes text → RAW PCM int16 bytes (44100 Hz, mono)."""
        self.init_model()
        text = self.clean_text(text)
        if not text:
            return b""

        import httpx

        ref_b64 = self._get_ref_b64()
        payload: dict = {
            "text": text,
            "format": "wav",
            "streaming": False,
            "normalize": True,
            "latency": "normal",
            "max_new_tokens": 1024,
            "top_p": 0.7,
            "repetition_penalty": 1.2,
            "temperature": 0.7,
        }
        if ref_b64:
            payload["references"] = [{"audio": ref_b64, "text": ""}]

        try:
            r = httpx.post(
                f"{API_URL}/v1/tts",
                json=payload,
                timeout=60,
                headers={"Content-Type": "application/json", "Accept": "audio/wav"},
            )
            r.raise_for_status()

            wav_bytes = r.content
            # Parse WAV header and extract PCM data
            return self._wav_to_pcm16(wav_bytes)

        except Exception as e:
            print(f"❌ Fish Speech HTTP error: {e}")
            import traceback
            traceback.print_exc()
            return b""

    def _wav_to_pcm16(self, wav_bytes: bytes) -> bytes:
        """Extracts PCM int16 data from WAV file."""
        try:
            import wave
            with wave.open(io.BytesIO(wav_bytes), 'rb') as wf:
                self.sample_rate = wf.getframerate()
                raw = wf.readframes(wf.getnframes())
                nchannels = wf.getnchannels()
                sampwidth = wf.getsampwidth()

            audio = np.frombuffer(raw, dtype=np.int16 if sampwidth == 2 else np.int32)

            # Stereo → mono
            if nchannels == 2:
                audio = audio.reshape(-1, 2).mean(axis=1).astype(np.int16)

            # Normalize if needed
            audio_f = audio.astype(np.float32) / 32768.0
            max_val = np.max(np.abs(audio_f))
            if max_val > 0:
                audio_f = audio_f / max_val * 0.9

            # Fade-in/out
            fade = min(int(self.sample_rate * 0.008), len(audio_f) // 4)
            if fade > 0:
                audio_f[:fade]  *= np.linspace(0, 1, fade)
                audio_f[-fade:] *= np.linspace(1, 0, fade)

            return (audio_f * 32767.0).clip(-32768, 32767).astype(np.int16).tobytes()
        except Exception as e:
            print(f"⚠️ WAV parsing failed ({e}), returning raw bytes")
            return wav_bytes


# TextChunker — cuts LLM stream into TTS chunks
class TextChunker:
    def __init__(self):
        self.buffer = ''
        self.MIN_CHUNK_LEN = 40
        self.MAX_CHUNK_LEN = 250
        self.is_first_chunk = True

    def clean_markdown(self, text: str) -> str:
        text = re.sub(r'[*_`#~]', '', text)
        text = re.sub(r'^\d+\.\s+', '', text, flags=re.MULTILINE)
        return text

    def add_text_and_get_chunks(self, text: str) -> list:
        self.buffer += self.clean_markdown(text)
        chunks = []
        while True:
            chunk = self._extract_chunk()
            if not chunk:
                break
            chunks.append(chunk)
        return chunks

    def _extract_chunk(self):
        if self.is_first_chunk:
            best = -1
            for p in ['.', '!', '?']:
                i = self.buffer.find(p)
                if i != -1 and (best == -1 or i < best):
                    best = i
            if best != -1:
                chunk = self.buffer[:best + 1].strip()
                self.buffer = self.buffer[best + 1:].lstrip()
                if chunk:
                    self.is_first_chunk = False
                    return chunk

        if len(self.buffer) < self.MIN_CHUNK_LEN:
            return None

        best = -1
        for p in ['.', '!', '?']:
            i = self.buffer.find(p, self.MIN_CHUNK_LEN)
            if i != -1 and (best == -1 or i < best):
                best = i

        if best != -1:
            chunk = self.buffer[:best + 1].strip()
            self.buffer = self.buffer[best + 1:].lstrip()
            return chunk or None

        if len(self.buffer) >= self.MAX_CHUNK_LEN:
            sp = self.buffer.rfind(" ", 0, self.MAX_CHUNK_LEN)
            cut = sp if sp > self.MIN_CHUNK_LEN else self.MAX_CHUNK_LEN
            chunk = self.buffer[:cut].strip()
            self.buffer = self.buffer[cut:].lstrip()
            return chunk

        return None

    def flush(self):
        chunk = self.buffer.strip()
        self.buffer = ""
        return chunk if chunk else None
