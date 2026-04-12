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
import asyncio
import numpy as np
import torch
from dotenv import load_dotenv

load_dotenv()

MODEL_DIR    = os.getenv("FISH_SPEECH_MODEL_DIR", "/model/fish_speech")
REF_AUDIO    = os.getenv("FISH_REF_AUDIO", "/model/reference.wav")
API_PORT     = 7865
# If FISH_SPEECH_API_URL is set, TTS calls go to an external container (no local subprocess)
API_URL      = os.getenv("FISH_SPEECH_API_URL", f"http://127.0.0.1:{API_PORT}")
IS_EXTERNAL  = "127.0.0.1" not in API_URL and "localhost" not in API_URL
SAMPLE_RATE  = 44100   # Fish Speech outputs 44.1 kHz


class TTSError(Exception):
    pass


class TTSModule:
    def __init__(self):
        self.server_proc: subprocess.Popen | None = None
        self.sample_rate = SAMPLE_RATE
        self._lock = asyncio.Lock()
        self._ready = False   # Set True once server confirmed alive — skip init on every chunk

    async def init_model(self):
        # Fast path: already initialized, skip completely
        if self._ready:
            return

        async with self._lock:
            # Double-checked locking — another coroutine may have initialized while we waited
            if self._ready:
                return

            if IS_EXTERNAL:
                # External container — wait for it to be ready
                if await self._server_alive():
                    self._ready = True
                    return
                print(f"⏳ Waiting for external Fish Speech at {API_URL}...")
                import httpx
                # Wait up to 600 seconds for cold start/compilation (Modal blocks the request while starting)
                for _ in range(120):
                    try:
                        async with httpx.AsyncClient() as client:
                            r = await client.get(f"{API_URL}/v1/health", timeout=300.0)
                            if r.status_code < 500:
                                print(f"✅ External Fish Speech ready at {API_URL}")
                                self._ready = True
                                return
                    except Exception:
                        pass
                    await asyncio.sleep(5)
                return

            # Local mode only if not external
            if await self._server_alive():
                self._ready = True
                return
            self._start_server()
            self._ready = True

    async def warm_up(self) -> bool:
        """Send a tiny test request to confirm TTS generates audio end-to-end."""
        try:
            pcm = await self.generate_chunk_wav("Test.")
            if pcm and len(pcm) > 0:
                print(f"✅ [TTS] Warm-up OK, got {len(pcm)} bytes of PCM")
                return True
            print("⚠️ [TTS] Warm-up returned empty audio")
            return False
        except Exception as e:
            print(f"⚠️ [TTS] Warm-up failed: {e}")
            return False

    async def _server_alive(self) -> bool:
        # If we started the subprocess ourselves, check it's still running
        if not IS_EXTERNAL and self.server_proc is not None:
            if self.server_proc.poll() is not None:
                return False
        try:
            import httpx
            async with httpx.AsyncClient() as client:
                r = await client.get(f"{API_URL}/v1/health", timeout=5)  # 5s — Modal can be slow
                return r.status_code == 200
        except Exception:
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
        """Fix torchaudio bug in reference_loader.py (UnboundLocalError).
        
        Fish Speech has `import torchaudio` inside a try/except or local scope,
        causing UnboundLocalError when it's referenced later. We force a 
        module-level import at line 0 and comment out local ones.
        """
        paths = [
            "/root/fish_speech_repo/fish_speech/inference_engine/reference_loader.py",
            "/usr/local/lib/python3.11/site-packages/fish_speech/inference_engine/reference_loader.py",
            # Local Windows fallbacks
            os.path.join(os.getcwd(), "Dataset", "fish-speech", "fish_speech", "inference_engine", "reference_loader.py"),
            os.path.join(os.getcwd(), "fish-speech", "fish_speech", "inference_engine", "reference_loader.py"),
        ]
        import re
        for fpath in paths:
            try:
                if not os.path.exists(fpath):
                    continue
                with open(fpath, "r") as f:
                    content = f.read()
                
                # Check if already patched
                if content.startswith("import torchaudio") and "# import torchaudio" in content:
                    print(f"✅ {fpath} already patched.")
                    continue
                
                # Force top-level import
                if not content.startswith("import torchaudio"):
                    content = "import torchaudio\n" + content
                
                # Comment out indented imports
                content = re.sub(r'^(\s+)import torchaudio', r'\1# import torchaudio', content, flags=re.MULTILINE)
                
                with open(fpath, "w") as f:
                    f.write(content)
                print(f"🔧 Patched {fpath}: moved torchaudio to top-level and commented out local imports.")
            except Exception as e:
                print(f"⚠️ Patch {fpath}: {e}")

    def _start_server(self):
        self._patch_reference_loader()
        self._download_if_needed()
        decoder_pth = self._find_decoder_pth()
        device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"🔊 Starting Fish Speech API server on port {API_PORT}...")

        import json

        REPO_DIR = "/root/fish_speech_repo"
        # Local Windows/Dev fallback
        if not os.path.exists(REPO_DIR):
            potential_paths = [
                os.path.join(os.getcwd(), "Dataset", "fish-speech"),
                os.path.join(os.getcwd(), "fish-speech"),
            ]
            for p in potential_paths:
                if os.path.exists(p):
                    REPO_DIR = p
                    break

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

    _LOG_SKIP_PATTERNS = (
        "it/s]",          # tqdm progress bars
        "|          |",    # tqdm bar chars
        "UserWarning",     # torch inductor noise
        "warnings.warn",
        "Online softmax",
        "<|im_start|>",   # fish speech internal prompt dump
        "<|im_end|>",
        "<|voice|>",
        "site-packages/torch",
    )

    def _log_server(self, proc: subprocess.Popen):
        for line in proc.stdout:
            stripped = line.rstrip()
            if any(p in stripped for p in self._LOG_SKIP_PATTERNS):
                continue
            print(f"[Fish Speech] {stripped}")

    # Audio generation
    def clean_text(self, text: str) -> str:
        text = re.sub(r'[*_`#~]', '', text)
        text = re.sub(r'^\d+\.\s+', '', text, flags=re.MULTILINE)
        return text.strip()

    def _get_ref_b64(self) -> str | None:
        """Returns base64 encoded reference audio."""
        if not os.path.exists(REF_AUDIO):
            return None
        import base64
        with open(REF_AUDIO, "rb") as f:
            return base64.b64encode(f.read()).decode()

    async def warm_up(self) -> bool:
        """Send a real TTS request with a LONG timeout to wait out torch.compile().
        Returns True if synthesis succeeded, False on timeout/error.
        Fish Speech compile can take 330+ seconds — must use >600s timeout.
        """
        print("🔥 [TTS] Warm-up synthesis started (waiting for torch.compile, may take 5+ min)...")
        import httpx
        payload = {
            "text": "Инициализация завершена.",
            "format": "wav",
            "streaming": True,
            "normalize": True,
            "latency": "normal",
            "max_new_tokens": 512,
            "top_p": 0.7,
            "temperature": 0.7,
        }
        t0 = time.time()
        try:
            # Must use a dedicated client with very long timeout — compile takes 300-400s
            async with httpx.AsyncClient(timeout=700.0, follow_redirects=True) as client:
                async with client.stream("POST", f"{API_URL}/v1/tts", json=payload) as r:
                    if r.status_code != 200:
                        print(f"⚠️ [TTS] Warm-up got status {r.status_code}")
                        return False
                    # Drain the stream fully to confirm it works end-to-end
                    async for _ in r.aiter_bytes():
                        pass
            elapsed = time.time() - t0
            print(f"✅ [TTS] Warm-up done in {elapsed:.1f}s — torch compiled, ready for real requests.")
            return True
        except Exception as e:
            elapsed = time.time() - t0
            print(f"⚠️ [TTS] Warm-up failed after {elapsed:.1f}s: {e}")
            return False

    async def generate_chunk_wav(self, text: str) -> bytes:
        """Synthesizes text → RAW PCM int16 bytes (44100 Hz, mono)."""
        await self.init_model()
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
            async with httpx.AsyncClient(timeout=180.0, follow_redirects=True) as client:
                r = await client.post(
                    f"{API_URL}/v1/tts",
                    json=payload,
                    headers={"Content-Type": "application/json", "Accept": "audio/wav"},
                )
                if r.status_code != 200:
                    print(f"❌ Fish Speech Error ({r.status_code}): {r.text}")
                    return b""

                wav_bytes = r.content
                # Parse WAV header and extract PCM data
                return self._wav_to_pcm16(wav_bytes)

        except Exception as e:
            print(f"❌ Fish Speech HTTP error: {repr(e)}")
            import traceback
            traceback.print_exc()
            return b""

    async def async_generate_stream_pcm(self, text: str):
        """Synthesizes text → yields RAW PCM int16 bytes on-the-fly."""
        await self.init_model()
        text = self.clean_text(text)
        if not text:
            return

        import httpx
        ref_b64 = self._get_ref_b64()
        payload: dict = {
            "text": text,
            "format": "wav",       # Streaming only supports WAV format in recent Fish Speech versions
            "chunk_length": 20,    # Lower chunk size for much faster TTFT (default is 200)
            "streaming": True,     # True streaming
            "normalize": True,
            "latency": "balanced", # "balanced" or "normal"
            "max_new_tokens": 1024,
            "top_p": 0.7,
            "repetition_penalty": 1.2,
            "temperature": 0.7,
        }
        if ref_b64:
            payload["references"] = [{"audio": ref_b64, "text": ""}]

        try:
            print(f"📡 [Fish Speech] Requesting TTS for: '{text[:30]}...' via {API_URL}")
            async with httpx.AsyncClient(timeout=180.0, follow_redirects=True) as client:
                async with client.stream(
                    "POST",
                    f"{API_URL}/v1/tts",
                    json=payload,
                    headers={"Content-Type": "application/json", "Accept": "audio/wav"},
                ) as r:
                    print(f"📡 [Fish Speech] Received headers, status: {r.status_code}")
                    if r.status_code != 200:
                        body = await r.aread()
                        print(f"❌ Fish Speech Error ({r.status_code}): {body.decode()}")
                        return
                        
                    buffer = bytearray()
                    header_skipped = 0
                    async for chunk in r.aiter_bytes():
                        buffer.extend(chunk)
                        
                        # Strip 44-byte WAV header from the beginning of the stream
                        if header_skipped < 44:
                            skip_now = min(44 - header_skipped, len(buffer))
                            buffer = buffer[skip_now:]
                            header_skipped += skip_now
                            if not buffer:
                                continue
                        
                        # Provide safe int16 processing boundary (multiples of 2 bytes)
                        cut = len(buffer) - (len(buffer) % 2)
                        if cut > 0:
                            parse_chunk = buffer[:cut]
                            buffer = buffer[cut:]
                            yield self._process_raw_pcm_chunk(bytes(parse_chunk))

                    # Flush remainder
                    if buffer:
                        cut = len(buffer) - (len(buffer) % 2)
                        if cut > 0:
                            yield self._process_raw_pcm_chunk(bytes(buffer[:cut]))

        except Exception as e:
            print(f"❌ Fish Speech Stream error: {repr(e)}")
            import traceback
            traceback.print_exc()

    def _process_raw_pcm_chunk(self, raw: bytes) -> bytes:
        if not raw:
            return b""
        # Converts to standard format, applies simple scaling if needed
        audio = np.frombuffer(raw, dtype=np.int16)
        # Note: assuming Fish Speech streaming returns mono 44100Hz
        return audio.tobytes()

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
        self.MIN_CHUNK_LEN = 30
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
