import io
import time
from faster_whisper import WhisperModel

# Using Large-v2 as requested for stability/speed ratio
MODEL_SIZE = "large-v2"

# Reduce STT weight to 1.5GB using int8, so that Qwen on 16.5GB and XTTS fit in 24GB
COMPUTE_TYPE = "int8"

# Lazy initialization: load the model only on first access, 
# so the server starts quickly if we only test the text route.
_model = None

def _get_model():
    global _model
    if _model is None:
        print(f"🔄 Initializing STT Whisper ({MODEL_SIZE})... This may take some time.")
        try:
            _model = WhisperModel(MODEL_SIZE, device="cuda", compute_type=COMPUTE_TYPE)
            print("✅ STT Whisper loaded on GPU!")
        except Exception as e:
            print(f"❌ Error loading Whisper model (trying CPU fallback): {e}")
            # Fallback for tests without CUDA
            _model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
            print("⚠️ STT Whisper loaded on CPU (very slow)!")
    return _model

def transcribe_audio_bytes(audio_bytes: bytes) -> str:
    """
    Accepts WAV file bytes, transcribes and returns text.
    Fixed Russian language for speed ('ru').
    Change language in code if needed.
    """
    if not audio_bytes:
        return ""
        
    try:
        model = _get_model()
        audio_stream = io.BytesIO(audio_bytes)
        
        # Settings for speed and accuracy
        start_time = time.time()
        segments, info = model.transcribe(
            audio_stream,
            beam_size=5,
            batch_size=8,                   # Faster batch processing
            language="ru",                  # Fixed Russian for speed
            condition_on_previous_text=False # Don't pull previous audio context
        )
        
        text = " ".join([segment.text for segment in segments]).strip()
        elapsed = time.time() - start_time
        
        print(f"🗣️ [STT] Recognized in {elapsed:.2f} sec: '{text}'")
        return text
        
    except Exception as e:
        print(f"❌ Error during transcription: {e}")
        return ""
