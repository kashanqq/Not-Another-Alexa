
# =========================================
# USE IT ONLY IF YOU NEED TO SWITCH MODEL!!
# =========================================

# run_on_modal.py
import modal

app = modal.App("jarvis-model-setup")

@app.function(
    gpu="a10g",
    timeout=3600,  # hour for download
    volumes={"/root/.ollama": modal.Volume.from_name("jarvis-models")}
)
def pull_model():
    import subprocess
    
    # Remove old
    subprocess.run(["ollama", "rm", "qwen3:14b"], check=False)
    
    # Download new
    result = subprocess.run(
        ["ollama", "pull", "huihui_ai/qwen3.5-abliterated:27b"],
        capture_output=False,  # show progress
        timeout=3600
    )
    print(f"Готово: {result.returncode}")

@app.local_entrypoint()
def main():
    pull_model.remote()