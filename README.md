# 🤖 J.A.R.V.I.S.
![Python version](https://img.shields.io/badge/python-3.11-blue.svg)
![Build: Modal](https://img.shields.io/badge/build-modal--optimized-orange)
![LLM: Abliterated](https://img.shields.io/badge/Google-Gemma-v4)
![Sarcasm](https://img.shields.io/badge/sarcasm-100%25-brightgreen)
![Status](https://img.shields.io/badge/status-bossING-red)

### *Just A Rather Very Intelligent System*

> "Because setting a timer for boiling eggs isn't the pinnacle of AI."

SUPPORT MORE THAN 80 LANGUAGES BY FASTER WHISPER AND FISH SPEECH.


A personal digital companion inspired by Iron Man. This isn't just another corporate chatbot; it's a fully-fledged, proactive agent living on your PC. It monitors your system, understands your context, and actually helps with daily tasks. Engineered for cloud computing (Modal/vLLM) with a lightweight Windows client.

---

# ⚠️ WARNING
If you don't have a spare RTX 3090/4090/5090 or access to cloud GPUs like Modal/Vast.ai, don't even try to run this. The project requires around 35-40 GB of video memory for comfortable streaming. Yes, that's a lot. But a living mind requires sacrifice (and transistors).

## 🚀 Core Features

### 🗣️ Next-Gen Voice Interface
- **Instant Response**: Powered by **vLLM with Prefix Caching** for ultra-low Time-To-First-Token (TTFT) latency.
- **STT (faster-whisper)**: Flawless, highly accurate Large-v2 speech recognition (batch_size=8) for speed and stability.
- **TTS (Fish Speech)**: Clear and emotional voice with streaming audio chunks via WebSockets.
- **Global Hotkey**: Just hold **`Ctrl+Space`** to talk to J.A.R.V.I.S. at any moment.

### 🧠 Brains & Attitude
- **Qwen 3.5 14B/Gemma 4 26B - Abliterated**: A heavy-hitting LLM tuned for a concise, ironic, and "alive" conversational style. Zero censorship, zero corporate fluff.
- **ReAct Agent Architecture**: J.A.R.V.I.S. doesn't just talk; he reasons and uses tools to interact with your OS.
- **Long-Term Memory**: Built-in **RAG** (Retrieval-Augmented Generation) using vector embeddings so he actually remembers your preferences and past conversations.

### 👁️ System Awareness & Proactivity
- **Activity Tracker**: The client watches your active windows, CPU/GPU/RAM load, and idle time.
- **Proactive Initiation**: He will literally start a conversation if you've been grinding code for hours straight or slacking off too long.
- **Steam Integration**: Sees your library, can suggest a game to chill, or launch it directly via the Steam API.

### Plans 📅
- **Add Google Calendar integration**: Jarvis will tell to you about your schedule and remind you about upcoming events.
- **Add Computer Vision features**: See what's on your screen, what you're doing, and react to it. Also see what's around you with your webcam and react to it.
- **Add or train a little LLM for cold-start**: Jarvis will tell to you news, weather, etc. while big LLM is loading.

---

## 🛠️ The Arsenal (Tools)
J.A.R.V.I.S. has autonomous access to:

- 📂 **`open_app`**: Launching any local files or applications.
- 🌐 **`web_search`**: Pulling fresh data from Google.
- ⌨️ **`type_text` & `press_keys`**: Typing and executing hotkeys on your behalf.
- 🎮 **`steam_command`**: Managing game processes (launch/run).
- 💾 **`remember`**: Saving crucial context to his long-term vector memory.

---

## 🏗️ Architecture
The system is split into two independent layers:

1. **Client (Windows)**: Sits quietly in your system tray. Captures audio, monitors OS context, and executes local actions.
2. **Server (Core)**: A high-performance FastAPI backend deployed on **Modal**. Handles the heavy lifting (LLM, STT, TTS) on A100 80GB Server GPU.

## ⚙️ Tech Stack
- **Backend**: Python, FastAPI, WebSockets.
- **Cloud Infrastructure**: [Modal](https://modal.com/) (A100 80GB Server GPU).
- **AI Models**:
  - **LLM**: Gemma 4 (Abliterated).
  - **STT**: faster-whisper (Large-v2 / int8 / batched).
  - **TTS**: Fish Speech s2-pro.
  - **Memory**: Sentence-Transformers.

---


### IMPORTANT

You can customize everything in the project. 
Current project consumes about 70GB VRAM, *BUT* you can optimize it to consume less VRAM by using smaller models or quantization. For example, you can use Qwen 3.5 7B model instead of 26B model, and use lighter Fish-Speech, like Fish-Speech 1.5 or 2 instead of s2-pro. Also you can use smaller faster-whisper model, like faster-whisper medium or small instead of Large-v2.
If you do it, consumes will be about 20gb vram, quality will be lower, and it will work on 90s cards. 
Anyway, i recommend to use cloud services like Modal or Vast.ai for running this project.

### In the future i will try to make able to run this project with out cloud services, and cold-start time will be less than 1 second.
Approximately i will make it to july of 2026.

## 🚀 Quick Start

### 📡 Server-Side (Modal)
Spin up the cloud backend:
1. **Install CLI**: `pip install modal`
2. **Authenticate**: `modal token new`
3. **Deploy**:
   ```bash
   modal run cloud_orchestrator.py
   ```
*(The orchestrator automatically provisions vLLM and the server infrastructure).*

### 💻 Client-Side (Windows)
1. **Dependencies**: `pip install -r requirements.txt`
2. **Setup**: Set your `SERVER_URL` in the `.env` file.
3. **Launch**:
   ```bash
   python -m jarvis.client.main
   ```

---

## ⌨️ Usage Guide
- **`Alt+Space`** — Hold to record your voice. Release to send the command.
- **System Tray** — Look for the **"J"** icon to monitor status or tweak settings.
- **Autonomous Mode** — Just leave it running. He'll chime in if your system hits an anomaly or you need a break.

---

## 🤝 Standing on the Shoulders of Giants
This project wouldn't be possible without these incredible technologies:

*   **[Fish Speech](https://github.com/fishaudio/fish-speech)** — For the most human-like TTS on the market.
*   **[HuiHui-AI](https://huggingface.co/huihui-ai)** — For the "Abliterated" LLM models that give J.A.R.V.I.S. his personality and reasoning.
*   **[Gemma 4](https://huggingface.co/google/gemma-4)** — For the most powerful LLM on the market.
*   **[faster-whisper](https://github.com/SYSTRAN/faster-whisper)** — For hearing the boss through all the noise with maximum efficiency.
*   **[vLLM](https://github.com/vllm-project/vllm)** — For the insanely fast token generation.
*   **[Modal](https://modal.com/)** — For the cloud infrastructure.

### I very want to some help or reccomendations for improving this project. 
### If you have any ideas, please share them with me. I will be very grateful.

If you need some help, just ask me.

Discord - chelovek_qq

*«As you wish, boss.» — J.A.R.V.I.S.*