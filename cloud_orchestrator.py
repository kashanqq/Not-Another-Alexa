import os
import modal

app = modal.App("jarvis-cloud")

# ==========================================
# Unified image: vLLM + Fish Speech TTS + STT + Agent
# Single A100-80GB — all localhost, zero network hops
# ==========================================
unified_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("ffmpeg", "curl", "git", "build-essential", "portaudio19-dev")
    .run_commands("rm -rf /var/lib/apt/lists/*")
    # vLLM first — it pins torch version everything else must respect
    .pip_install("vllm", "bitsandbytes")
    # Install torchaudio matching vLLM's torch (no extra index needed, vLLM already has CUDA torch)
    .pip_install("torchaudio", extra_options="--no-deps")
    .pip_install(
        "fastapi",
        "uvicorn",
        "python-multipart",
        "faster-whisper",
        "sentence-transformers",
        "httpx",
        "numpy<2",
        "websockets",
        "huggingface_hub",
        "librosa",
        "soundfile",
        "scipy",
        "ormsgpack"
    )
    # Latest transformers for Gemma 4 support
    .run_commands("pip install --no-cache-dir git+https://github.com/huggingface/transformers.git")
    # Fish Speech: clone + install WITHOUT pytorch_lightning chain (torchvision kills vLLM's torch)
    # We only need the inference engine, not training deps
    .run_commands(
        "git clone --depth=1 https://github.com/fishaudio/fish-speech.git /root/fish_speech_repo && "
        "CC=gcc CXX=g++ pip install --no-cache-dir --no-deps /root/fish_speech_repo && "
        # Runtime deps fish-speech needs for inference (no pytorch_lightning/torchvision chain)
        "pip install --no-cache-dir pyrootutils natsort einops vector_quantize_pytorch vocos zstandard loralib kui loguru rich pydantic-settings ormsgpack hydra-core omegaconf descript-audiotools descript-audio-codec pykakasi lightning sentencepiece && "
        "rm -rf /root/.cache/pip /tmp/*"
    )
    .add_local_dir("jarvis", remote_path="/root/jarvis")
)

# Volumes
xtts_vol = modal.Volume.from_name("jarvis-xtts-vol", create_if_missing=True)
hf_vol   = modal.Volume.from_name("jarvis-hf-vol-v2", create_if_missing=True)
llm_vol  = modal.Volume.from_name("jarvis-llm-vol", create_if_missing=True)
compile_vol = modal.Volume.from_name("jarvis-compile-cache-vol", create_if_missing=True)


# ==========================================
# SETUP: Download STT + embeddings + Fish Speech weights
#   modal run cloud_orchestrator.py::setup_volumes
# ==========================================
setup_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.2.1", "torchaudio==2.2.1", extra_options="--index-url https://download.pytorch.org/whl/cpu")
    .pip_install(
        "numpy<2",
        "huggingface_hub",
        "faster-whisper",
        "sentence-transformers",
        "transformers==4.37.2",
    )
)

@app.function(
    image=setup_image,
    volumes={
        "/model": xtts_vol,
        "/root/.cache/huggingface": hf_vol,
        "/llm": llm_vol,
    },
    timeout=3600,
)
def setup_volumes():
    """Download STT, embeddings, Fish Speech weights, and LLM."""
    import os
    from huggingface_hub import snapshot_download, hf_hub_download

    # ── 0. Cleanup: Delete broken/unsupported models to free space ──
    cleanup_paths = [
        "/llm/gemma-4-31b-it-abliterated-Q5_K_M.gguf",
        "/llm/Huihui-Qwen3.5-27B-abliterated.Q5_K_M.gguf",
        "/root/.cache/huggingface/hub/models--llmfan46--gemma-4-31B-it-uncensored-heretic",
        "/root/.cache/huggingface/hub/models--MaziyarPanahi--Qwen2.5-32B-Instruct-Abliterated-AWQ"
    ]
    for p in cleanup_paths:
        if os.path.exists(p):
            print(f"🗑️ Deleting old model: {p}")
            if os.path.isdir(p):
                import shutil
                shutil.rmtree(p)
            else:
                os.remove(p)
            print(f"✅ Deleted {p}")

    # ── 0.5 LLM: Gemma 4 26B A4B AWQ 8-bit ──
    print("⏬ Downloading Gemma 4 26B AWQ (~27GB)...")
    snapshot_download(
        repo_id="cyankiwi/gemma-4-26B-A4B-it-AWQ-8bit",
        ignore_patterns=["*.git*", "*.md"],
    )
    print("✅ LLM Model cached!")

    # ── 1. Fish Speech s2-pro → /model/fish_speech ──
    fish_dir = "/model/fish_speech"
    if os.path.exists(os.path.join(fish_dir, "config.json")):
        print("✅ Fish Speech s2-pro already cached, skipping.")
    else:
        print("⏬ Downloading Fish Speech s2-pro (~2GB)...")
        snapshot_download(
            repo_id="fishaudio/s2-pro",
            local_dir=fish_dir,
            ignore_patterns=["*.git*", "*.md", "*.txt", "examples/*"],
        )
        print("✅ Fish Speech s2-pro downloaded!")

    # ── 2. Faster-Whisper large-v2 → HF cache ──
    print("⏬ Downloading/verifying Faster-Whisper large-v2...")
    from faster_whisper import WhisperModel
    _ = WhisperModel("large-v2", device="cpu", compute_type="int8")
    del _
    print("✅ Faster-Whisper large-v2 cached!")

    # ── 3. Sentence-Transformers embeddings → HF cache ──
    print("⏬ Downloading/verifying sentence-transformers embeddings...")
    from sentence_transformers import SentenceTransformer
    _ = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
    del _
    print("✅ Embeddings model cached!")

    # ── Commit volumes ──
    print("\n📦 Committing volumes...")
    xtts_vol.commit()
    hf_vol.commit()
    print("🎉 Done!")






@app.function(
    image=unified_image,
    gpu="A100-80GB",
    volumes={
        "/model": xtts_vol,
        "/root/.cache/huggingface": hf_vol,
        "/root/.cache/torch": compile_vol,
        "/llm": llm_vol,
    },
    scaledown_window=1800,
    timeout=3600,
    max_containers=1,
)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def fastapi_app():
    import subprocess
    import time
    import os
    import re
    import threading
    import httpx

    REPO_DIR  = "/root/fish_speech_repo"
    MODEL_DIR = "/model/fish_speech"
    LLM_MODEL = "cyankiwi/gemma-4-26B-A4B-it-AWQ-8bit"

    # ── 1. LLM: Start vLLM using Gemma 4 MoE ──
    cmd_llm = [
        "python", "-m", "vllm.entrypoints.openai.api_server",
        "--model", LLM_MODEL,
        "--host", "127.0.0.1",
        "--port", "8080",
        "--enforce-eager",                    # Disable CUDA graphs/torch.compile to save VRAM
        "--gpu-memory-utilization", "0.50",   # 40GB for vLLM, enough for MoE + KV cache
        "--max-model-len", "2048",            # Reduced context for faster startup/lower VRAM
        "--trust-remote-code",
        "--no-enable-log-requests",           # Suppress per-request logs
    ]
    llm_env = os.environ.copy()
    llm_env["VLLM_V1_ENABLED"] = "0"          # Use stable V0 engine
    
    print(f"🚀 Starting vLLM: {' '.join(cmd_llm)}")
    llm_proc = subprocess.Popen(
        cmd_llm, env=llm_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    def _log_llm():
        for line in llm_proc.stdout:
            print(f"[vLLM] {line.rstrip()}")
    threading.Thread(target=_log_llm, daemon=True).start()

    # ── 2. Wait for vLLM BEFORE starting Fish Speech ────────────────────────
    print("⏳ Waiting for vLLM to initialize memory before starting TTS...")
    for _ in range(300):
        if llm_proc.poll() is not None: break
        try:
            r = httpx.get("http://127.0.0.1:8080/v1/models", timeout=2)
            if r.status_code == 200:
                print("✅ vLLM ready, now starting TTS!")
                break
        except Exception: pass
        time.sleep(5)

    # ── 3. TTS: Patch & start Fish Speech ───────────────────────────────────
    # Set persistent torch inductor cache to speed up cold starts
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/root/.cache/torch/inductor"
    # Combat CUDA fragmentation
    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    # Help vLLM estimate memory better
    os.environ["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"] = "1"
    
    ref_loader = os.path.join(REPO_DIR, "fish_speech", "inference_engine", "reference_loader.py")
    if os.path.exists(ref_loader):
        with open(ref_loader, "r") as f:
            content = f.read()
        if not content.startswith("import torchaudio"):
            content = "import torchaudio\n" + content
        content = re.sub(r'^(\s+)import torchaudio', r'\1# import torchaudio', content, flags=re.MULTILINE)
        with open(ref_loader, "w") as f:
            f.write(content)
        print(f"🔧 Patched {ref_loader}")

    codec_path = os.path.join(MODEL_DIR, "codec.pth")
    if not os.path.exists(codec_path):
        for fname in sorted(os.listdir(MODEL_DIR)):
            if fname.endswith(".pth"):
                codec_path = os.path.join(MODEL_DIR, fname)
                break

    api_script = os.path.join(REPO_DIR, "tools", "api_server.py")
    cmd_tts = [
        "python", api_script,
        "--listen", "127.0.0.1:7865",
        "--llama-checkpoint-path", MODEL_DIR,
        "--decoder-checkpoint-path", codec_path,
        "--decoder-config-name", "modded_dac_vq",
        "--device", "cuda",
        "--half",
        "--compile",
    ]
    tts_env = os.environ.copy()
    tts_env["PYTHONPATH"] = REPO_DIR

    print(f"🔊 Starting Fish Speech: {' '.join(cmd_tts)}")
    tts_proc = subprocess.Popen(
        cmd_tts, env=tts_env, cwd=REPO_DIR,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    def _log_tts():
        for line in tts_proc.stdout:
            print(f"[Fish Speech] {line.rstrip()}")
    threading.Thread(target=_log_tts, daemon=True).start()

    # ── 3. Wait for both ────────────────────────────────────────────────────
    print("⏳ Waiting for vLLM to load model...")
    for _ in range(300):
        if llm_proc.poll() is not None:
            print(f"❌ vLLM crashed (exit={llm_proc.returncode})")
            break
        try:
            r = httpx.get("http://127.0.0.1:8080/v1/models", timeout=2)
            if r.status_code == 200:
                print("✅ vLLM ready!")
                break
        except Exception:
            pass
        time.sleep(2)

    print("⏳ Waiting for Fish Speech...")
    for _ in range(300):
        if tts_proc.poll() is not None:
            print(f"❌ Fish Speech crashed (exit={tts_proc.returncode})")
            break
        try:
            r = httpx.get("http://127.0.0.1:7865/v1/health", timeout=2)
            if r.status_code == 200:
                print("✅ Fish Speech ready!")
                break
        except Exception:
            pass
        time.sleep(2)

    # ── 4. Environment ──────────────────────────────────────────────────────
    os.environ["VLLM_URL"] = "http://127.0.0.1:8080"
    os.environ["FISH_SPEECH_MODEL_DIR"] = MODEL_DIR
    os.environ["FISH_REF_AUDIO"] = "/model/reference.wav"
    # Critical: override any stale env pointing to old external TTS container
    os.environ["FISH_SPEECH_API_URL"] = "http://127.0.0.1:7865"

    from jarvis.server.main import app as web_app
    return web_app
