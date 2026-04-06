import os
import modal

app = modal.App("jarvis-cloud")

# ==========================================
# Container 1: Core Server (STT + LLM + Agent Loop)
#   - Faster-Whisper Large-v2 (STT)
#   - llama.cpp (LLM) as localhost subprocess
#   - Jarvis FastAPI WebSocket server
#   - Calls Fish Speech TTS on Container 2 over HTTP
# ==========================================
core_image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("ffmpeg", "curl", "zstd", "git", "build-essential", "cmake", "portaudio19-dev", "ninja-build")
    .pip_install("torch==2.2.1", "torchaudio==2.2.1", extra_options="--index-url https://download.pytorch.org/whl/cu121")
    .pip_install(
        "fastapi",
        "uvicorn",
        "python-multipart",
        "faster-whisper",
        "transformers==4.37.2",
        "sentence-transformers",
        "httpx",
        "numpy<2",
        "websockets",
        "huggingface_hub",
        "librosa",
        "soundfile",
        "scipy",
    )
    .run_commands(
        "ln -s /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1",
        "CC=gcc CXX=g++ LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda/lib64/stubs LDFLAGS='-L/usr/local/cuda/lib64/stubs' CMAKE_ARGS='-DGGML_CUDA=on' FORCE_CMAKE=1 pip install 'llama-cpp-python[server]>=0.2.89' --no-cache-dir"
    )
    .add_local_dir("jarvis", remote_path="/root/jarvis")
)

# ==========================================
# Container 2: Dedicated Fish Speech TTS
#   - Fish Speech s2-pro API server
#   - Exposed as HTTP endpoint for Container 1
# ==========================================
tts_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "curl", "git", "portaudio19-dev")
    .pip_install("torch==2.2.1", "torchaudio==2.2.1", extra_options="--index-url https://download.pytorch.org/whl/cu121")
    .pip_install(
        "huggingface_hub",
        "numpy<2",
        "httpx",
    )
    .run_commands(
        "git clone --depth=1 https://github.com/fishaudio/fish-speech.git /root/fish_speech_repo "
        "&& pip install -q /root/fish_speech_repo"
    )
)

# Volumes
xtts_vol = modal.Volume.from_name("jarvis-xtts-vol", create_if_missing=True)
hf_vol   = modal.Volume.from_name("jarvis-hf-vol-v2", create_if_missing=True)
llm_vol  = modal.Volume.from_name("jarvis-llm-vol", create_if_missing=True)


# ==========================================
# 1. CORE SERVER (STT + LLM + Agent Loop)
# ==========================================
@app.function(
    image=core_image,
    gpu="A10G",
    volumes={
        "/model": xtts_vol,              # memories.db + reference.wav
        "/root/.cache/huggingface": hf_vol,
        "/models": llm_vol               # LLM GGUF weights
    },
    scaledown_window=1800,
    timeout=3600,
    max_containers=1
)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def fastapi_app():
    import subprocess
    import time
    import os
    from huggingface_hub import hf_hub_download

    # --- LLM: download model & start llama.cpp as local subprocess ---
    print("📥 Downloading/Verifying Qwen 2.5 14B-Instruct GGUF Model...")
    model_path = hf_hub_download(
        repo_id="bartowski/Qwen2.5-14B-Instruct-GGUF",
        filename="Qwen2.5-14B-Instruct-Q5_K_M.gguf",
        local_dir="/models"
    )
    print(f"✅ LLM model ready at: {model_path}")

    # Use llama_cpp.server module directly or its entrypoint
    cmd = [
        "python", "-m", "llama_cpp.server",
        "--model", model_path,
        "--host", "127.0.0.1",
        "--port", "8080",
        "--n_gpu_layers", "-1",
        "--n_ctx", "4096",
        "--n_batch", "512",
        "--chat_format", "qwen",
        "--cache", "True",
    ]
    print(f"🚀 Starting llama.cpp: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    
    import threading
    def log_llama():
        for line in proc.stdout:
            print(f"[llama.cpp] {line.rstrip()}")
    threading.Thread(target=log_llama, daemon=True).start()

    # Wait for llama.cpp to be ready
    import httpx
    print("⏳ Waiting for llama.cpp to load model and bind port...")
    ready = False
    for _ in range(150): # wait up to 300 seconds (150*2)
        if proc.poll() is not None:
            print(f"❌ llama.cpp crashed with exit code {proc.returncode}")
            break
        try:
            r = httpx.get("http://127.0.0.1:8080/v1/models", timeout=2)
            if r.status_code == 200:
                ready = True
                print("✅ llama.cpp is fully loaded and ready!")
                break
        except Exception:
            pass
        time.sleep(2)
        
    if not ready:
        print("⚠️ llama.cpp did not start in time or crashed.")

    # --- Environment for Jarvis server ---
    os.environ["VLLM_URL"] = "http://127.0.0.1:8080"          # LLM is local now!
    os.environ["FISH_SPEECH_MODEL_DIR"] = "/model/fish_speech"
    os.environ["FISH_REF_AUDIO"] = "/model/reference.wav"
    # FISH_SPEECH_API_URL must be set to the TTS container's Modal URL.
    # Example: FISH_SPEECH_API_URL=https://your-org--jarvis-cloud-fish-speech-server.modal.run
    # Set it via `modal deploy --env FISH_SPEECH_API_URL=...` or Modal secrets.

    from jarvis.server.main import app as web_app
    return web_app


# ==========================================
# 2. DEDICATED TTS SERVER (Fish Speech)
# ==========================================
@app.function(
    image=tts_image,
    gpu="A10G",
    volumes={"/model": xtts_vol},        # fish_speech model weights + reference.wav
    scaledown_window=1800,
    timeout=3600,
    max_containers=1
)
@modal.concurrent(max_inputs=100)
@modal.web_server(7865)
def fish_speech_server():
    """
    Runs Fish Speech s2-pro API server.
    Exposed on port 7865 internally, public URL provided by Modal.
    """
    import subprocess
    import os
    import time
    import re

    MODEL_DIR = "/model/fish_speech"
    REPO_DIR  = "/root/fish_speech_repo"

    # --- Patch torchaudio bug in reference_loader.py ---
    # We must ensure torchaudio is global and not shadowed by local imports/assignments
    ref_loader = os.path.join(REPO_DIR, "fish_speech", "inference_engine", "reference_loader.py")
    if os.path.exists(ref_loader):
        with open(ref_loader, "r") as f:
            content = f.read()
        
        # 1. Ensure 'import torchaudio' is at the top
        if not content.startswith("import torchaudio"):
            content = "import torchaudio\n" + content
        
        # 2. Comment out any 'import torchaudio' inside functions (indented)
        # and ensure 'torchaudio' is NOT treated as a local variable
        content = re.sub(r'^(\s+)import torchaudio', r'\1# import torchaudio', content, flags=re.MULTILINE)
        
        # 3. Add 'global torchaudio' inside __init__ if needed, but commenting out local imports is usually enough
        
        with open(ref_loader, "w") as f:
            f.write(content)
        print(f"🔧 Patched {ref_loader}: moved torchaudio to top-level and commented out local imports.")
    else:
        print(f"⚠️ {ref_loader} not found for patching.")

    # --- Find decoder .pth ---
    codec_path = os.path.join(MODEL_DIR, "codec.pth")
    if not os.path.exists(codec_path):
        for fname in sorted(os.listdir(MODEL_DIR)):
            if fname.endswith(".pth"):
                codec_path = os.path.join(MODEL_DIR, fname)
                break

    api_script = os.path.join(REPO_DIR, "tools", "api_server.py")

    cmd = [
        "python", api_script,
        "--listen", "0.0.0.0:7865",
        "--llama-checkpoint-path", MODEL_DIR,
        "--decoder-checkpoint-path", codec_path,
        "--decoder-config-name", "modded_dac_vq",
        "--device", "cuda",
    ]

    env = os.environ.copy()
    env["PYTHONPATH"] = REPO_DIR

    print(f"🔊 Starting Fish Speech: {' '.join(cmd)}")
    subprocess.Popen(cmd, env=env, cwd=REPO_DIR)
