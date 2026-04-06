import os
import sys
import torch
import time
from faster_whisper import WhisperModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from threading import Thread

# 1. Models Configuration
STT_MODEL = "large-v2"
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct" # Lightweight Qwen
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"🚀 Initializing Benchmark on {DEVICE}...")

# 2. Loading STT (faster-whisper)
print(f"🎙️ Loading Faster-Whisper ({STT_MODEL})...")
stt_model = WhisperModel(STT_MODEL, device=DEVICE, compute_type="int8")

# 3. Loading LLM (Transformers)
print(f"🧠 Loading LLM ({LLM_MODEL})...")
tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
model = AutoModelForCausalLM.from_pretrained(
    LLM_MODEL,
    torch_dtype="auto",
    device_map="auto"
)

def run_stt(audio_path):
    print(f"👂 Transcribing {audio_path}...")
    start = time.time()
    segments, _ = stt_model.transcribe(audio_path, language="ru", beam_size=5)
    text = " ".join([s.text for s in segments]).strip()
    print(f"✅ Recognized in {time.time() - start:.2f}s: '{text}'")
    return text

def run_llm_stream(text):
    print(f"💬 J.A.R.V.I.S. Thinking...")
    
    messages = [
        {"role": "system", "content": "Ты — Джарвис, ироничный цифровой помощник. Отвечай кратко (1-2 предложения)."},
        {"role": "user", "content": text}
    ]
    
    text_input = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    model_inputs = tokenizer([text_input], return_tensors="pt").to(DEVICE)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    
    generate_kwargs = dict(
        model_inputs,
        streamer=streamer,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )

    thread = Thread(target=model.generate, kwargs=generate_kwargs)
    thread.start()
    
    print("🤖 Response: ", end="", flush=True)
    for new_text in streamer:
        print(new_text, end="", flush=True)
    print("\n" + "-"*30)

def main():
    print("\n🔥 Benchmark Ready!")
    print("Press Ctrl+C to exit.")
    
    # Example flow:
    # 1. If you have an audio file 'test.wav' in this folder:
    test_audio = "test.wav"
    
    if os.path.exists(test_audio):
        recognized_text = run_stt(test_audio)
        if recognized_text:
            run_llm_stream(recognized_text)
    else:
        print(f"⚠️ {test_audio} not found. Running with manual text input for now.")
        while True:
            user_input = input("User: ")
            if not user_input: break
            run_llm_stream(user_input)

if __name__ == "__main__":
    main()
