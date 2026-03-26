import os
import modal

app = modal.App("jarvis-cloud")

cloud_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "curl", "zstd", "git", "portaudio19-dev")  # git+portaudio
    # Installing Ollama
    .run_commands("for i in 1 2 3 4; do curl -fsSL https://ollama.com/install.sh | sh && break || sleep 5; done")
    .pip_install("torch==2.2.1", "torchaudio==2.2.1", extra_options="--index-url https://download.pytorch.org/whl/cu121")
    .pip_install(
        "fastapi",
        "uvicorn",
        "python-multipart",
        "faster-whisper",
        "transformers==4.37.2",
        "sentence-transformers",
        "httpx",
        "numpy",
        "websockets",
        "huggingface_hub",
        "librosa",
        "soundfile",
    )
    .run_commands(
        "git clone --depth=1 https://github.com/fishaudio/fish-speech.git /root/fish_speech_repo "
        "&& pip install -q /root/fish_speech_repo"
    )
    .add_local_dir("jarvis", remote_path="/root/jarvis")
)

# Подключаем диски
xtts_vol = modal.Volume.from_name("jarvis-xtts-vol", create_if_missing=True)
hf_vol = modal.Volume.from_name("jarvis-hf-vol-v2", create_if_missing=True)
ollama_vol = modal.Volume.from_name("jarvis-models", create_if_missing=True)

@app.function(
    image=cloud_image,
    gpu="A10G",
    volumes={
        "/model": xtts_vol, 
        "/root/.cache/huggingface": hf_vol,
        "/root/.ollama": ollama_vol  # Volume where Qwen weights are stored
    },
    scaledown_window=1800, # 30 minutes of hot waiting
    timeout=3600 # 1 hour timeout to prevent crashes(i recommend to set it to 5-30 mins)
)
@modal.asgi_app()
def fastapi_app():
    import subprocess
    import time
    
    print("Launching Ollama...")
    env = os.environ.copy()
    env["OLLAMA_MODELS"] = "/root/.ollama/models" # Path to the volume where Qwen weights are stored
    env["OLLAMA_HOST"] = "127.0.0.1"
    env["OLLAMA_KEEP_ALIVE"] = "24h"

    
    subprocess.Popen(["ollama", "serve"], env=env)
    time.sleep(3)
    
    # Setting up environment variables for the cloud
    os.environ["FISH_SPEECH_MODEL_DIR"] = "/model/fish_speech"  #  Fish Speech 1.5
    os.environ["FISH_REF_AUDIO"] = "/model/reference.wav"        # voice reference
    os.environ["OLLAMA_URL"] = "http://127.0.0.1:11434"
    
    from jarvis.server.main import app as web_app
    return web_app

@app.function(
    image=cloud_image,
    volumes={"/root/.ollama": ollama_vol},
    timeout=600,
    memory=16384
)
def download_model():
    """One-time function: downloads Qwen3 14B Q8_0 directly to our Ollama volume."""
    import subprocess
    import time
    print("Downloading hf.co/richardyoung/Qwen3-14B-abliterated-GGUF:Q8_0 to Ollama volume...")
    env = os.environ.copy()
    env["OLLAMA_MODELS"] = "/root/.ollama/models"
    proc = subprocess.Popen(["ollama", "serve"], env=env)
    time.sleep(3)
    subprocess.run(["ollama", "pull", "hf.co/richardyoung/Qwen3-14B-abliterated-GGUF:Q8_0"], env=env, check=True)
    proc.terminate()
    print("✅ Ready!")
