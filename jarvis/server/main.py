import json
from enum import Enum
from typing import Dict, Any, Optional

from fastapi import FastAPI, UploadFile, File, Form, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
import librosa
import uvicorn
import io
import wave

# Create FastAPI application
app = FastAPI(title="J.A.R.V.I.S. Core Server", version="1.0.0")

# Module statuses for /health
class ModuleStatus(str, Enum):
    OK = "ok"
    ERROR = "error"
    INITIALIZING = "initializing"

class ServerStatus:
    stt: ModuleStatus = ModuleStatus.INITIALIZING
    llm: ModuleStatus = ModuleStatus.INITIALIZING
    tts: ModuleStatus = ModuleStatus.INITIALIZING
    orchestrator: ModuleStatus = ModuleStatus.INITIALIZING

state = ServerStatus()

@app.get("/health")
async def health_check():
    """
    Endpoint for checking the health of core modules.
    The client or monitoring system pings here.
    """
    return {
        "status": "online",
        "modules": {
            "stt": state.stt,
            "llm": state.llm,
            "tts": state.tts,
            "orchestrator": state.orchestrator
        }
    }


from jarvis.server.llm import LLMService
llm_service = LLMService()

@app.post("/text")
async def process_text(
    text: str = Form(...),
    metadata: str = Form("{}")  # JSON string from form
):
    """
    Processing text request (for tests or commands).
    Until TTS is integrated (Step 1.4), it returns a direct stream of text from LLM.
    """
    meta_json = json.loads(metadata)
    print(f"📥 [POST /text] Request: {text}")
    print(f"📊 [POST /text] Metadata: {meta_json}")

    async def llm_streamer():
        async for token in llm_service.generate_response_stream(text, meta_json):
            yield token.encode("utf-8")

    return StreamingResponse(
        llm_streamer(),
        media_type="text/plain"
    )

from jarvis.server.stt import transcribe_audio_bytes, _get_model

from jarvis.server.tts import TTSModule, TextChunker
tts_module = TTSModule()

# 🔥 WARM-UP MODELS AT SERVER START 🔥
print("🔥 Starting warm-up of STT, TTS and Embeddings...")
try:
    _get_model()              # Whisper STT
    state.stt = ModuleStatus.OK
    tts_module.init_model()   # TTS (XTTS or Fish Speech)
    state.tts = ModuleStatus.OK
    from jarvis.server.memory import memory_service
    memory_service._lazy_load_model()  # Embeddings for memory
    state.orchestrator = ModuleStatus.OK
    print("✅ All models loaded and ready!")
except Exception as e:
    state.stt = ModuleStatus.ERROR
    state.tts = ModuleStatus.ERROR
    print(f"⚠️ Warm-up error: {e}")

@app.post("/process")
async def process_voice(
    audio: UploadFile = File(...),
    metadata: str = Form("{}")
):
    """
    Main orchestrator endpoint for "Thin Client".
    1. Accepts WAV (multipart/form-data) from user microphone + activity JSON (metadata)
    2. STT -> recognizes text.
    3. LLM -> generates response in a stream.
    4. TTS -> speaks the text, breaks it into WAV chunks.
    5. Returns: Chunked Streaming WAV + possible HTTP headers X-PC-Command
    """
    meta_json = json.loads(metadata)
    audio_bytes = await audio.read()
    
    print(f"📥 [POST /process] Received audio: {len(audio_bytes)} bytes")
    print(f"📊 [POST /process] Metadata: {meta_json}")

    # STEP 1.2: Speech Recognition (STT)
    text_request = transcribe_audio_bytes(audio_bytes)
    print(f"User said: {text_request}")

    # STEP 1.5: Module assembly (Generating TTS audio chunks from LLM stream)
    async def audio_streamer():
        print("▶️ [Streaming] Starting response generation...")
        chunker = TextChunker()
        tokens_received = 0
        
        try:
            async for token in llm_service.generate_response_stream(text_request, meta_json):
                tokens_received += 1
                # Передаем токены в чанкер
                ready_chunks = chunker.add_text_and_get_chunks(token)
                for c in ready_chunks:
                    print(f"🎙️ [TTS] Synthesizing chunk: {c}", flush=True)
                    wav_chunk = tts_module.generate_chunk_wav(c)
                    if wav_chunk:
                        yield wav_chunk
                        
            # Generate remaining tail
            tail = chunker.flush()
            if tail:
                print(f"🎙️ [TTS tail] Synthesizing chunk: {tail}", flush=True)
                wav_chunk = tts_module.generate_chunk_wav(tail)
                if wav_chunk:
                    yield wav_chunk
                    
            print(f"⏹️ [Streaming] Completed. Tokens received: {tokens_received}")
        except Exception as e:
            print(f"❌ [Streaming] Fatal error in generator: {e}")

    headers = {}
    return StreamingResponse(
        audio_streamer(),
        media_type="audio/raw",
        headers=headers
    )


import base64

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket channel (Phase 4.Client-Side). Transmits audio (or trigger text) and returns audio stream or commands (tools).
    The connection is opened ONLY when something needs to be said or done.
    """
    await websocket.accept()
    print("🔌 WebSocket connected!")
    try:
        # 1. Waiting for the first initializing packet (Voice or Hidden text trigger)
        msg = await websocket.receive_text()
        req = json.loads(msg)
        
        meta_json = req.get("metadata", {})
        text_request = ""
        is_proactive = False
        
        if req.get("type") == "voice_request":
            audio_bytes = base64.b64decode(req.get("audio_b64", ""))
            text_request = transcribe_audio_bytes(audio_bytes)
            if not text_request:
                await websocket.send_text(json.dumps({"type": "end"}))
                return
            print(f"🗣️ User (WS) said: {text_request}")
            
        elif req.get("type") == "proactive_request":
            text_request = req.get("prompt", "")
            is_proactive = True
            print(f"⏰ [Proactive trigger]: {text_request}")
            
        else:
            await websocket.send_text(json.dumps({"type": "end"}))
            return
            
        #  PHASE 3: Agentic cycle (ReAct Loop)
        from jarvis.server.memory import memory_service
        
        for step in range(3):
            chunker = TextChunker()
            is_tool_call = False
            llm_buffer = ""
            
            import asyncio
            tts_queue = asyncio.Queue(maxsize=3)
            
            async def tts_consumer():
                while True:
                    text_chunk = await tts_queue.get()
                    if text_chunk is None:
                        tts_queue.task_done()
                        break
                    
                    print(f"🎙️ [TTS WS] Synthesizing: {text_chunk}", flush=True)
                    try:
                        wav_chunk = await asyncio.to_thread(tts_module.generate_chunk_wav, text_chunk)
                        if wav_chunk:
                            await websocket.send_text(json.dumps({
                                "type": "audio",
                                "audio_b64": base64.b64encode(wav_chunk).decode("utf-8")
                            }))
                    except Exception as e:
                        print(f"❌ Error in TTS Consumer: {e}")
                    finally:
                        tts_queue.task_done()

            consumer_task = asyncio.create_task(tts_consumer())
            
            # Для проактивного запроса скрываем его под видом системного/холостого, чтобы не засорять память как речь юзера
            inject_user = (step == 0) and (not is_proactive)
            pass_text = text_request if (step == 0) else ""
            
            try:
                async for token in llm_service.generate_response_stream(pass_text, meta_json, inject_user=inject_user):
                    llm_buffer += token
                    
                    if "{" in llm_buffer:
                        is_tool_call = True
                        continue 
                        
                    if not is_tool_call:
                        ready_chunks = chunker.add_text_and_get_chunks(token)
                        for c in ready_chunks:
                            await tts_queue.put(c)
            except Exception as e:
                print(f"❌ Error in LLM stream generation: {e}")
                await tts_queue.put(None)
                await tts_queue.join()
                await consumer_task
                break
            
            if is_tool_call:
                import re
                match = re.search(r'\{[^{}]+\}', llm_buffer, re.DOTALL)
                
                if match:
                    json_str = match.group(0)
                    try:
                        tool_data = json.loads(json_str)
                        tool_name = tool_data.get("tool")
                        if tool_name == "steamcommand": tool_name = "steam_command"
                        param = tool_data.get("param", "")
                        
                        print(f"🛠️ [Agent Step {step}] Call: {tool_name}({param})")
                        
                        # 1. Tools executed on the SERVER (Memory)
                        if tool_name == "remember":
                            res = memory_service.remember(param)
                            llm_service.add_to_history("user", f"[System Tool Result]: {res}")
                        
                        # 2. Tools executed on the CLIENT (PC, Web Search)
                        else:
                            # Instantly start synthesizing the voice "Doing it.", so there is no silence
                            ack_text = "Doing it."
                            if tool_name == "web_search": ack_text = "Opening search in this network."
                            elif tool_name == "open_app": ack_text = f"Launching this device."
                            elif tool_name == "steam_command": ack_text = "Connecting to Steam servers. Hope there's something interesting there."
                            
                            await tts_queue.put(ack_text)
                            
                            # Отправляем задачу клиенту
                            await websocket.send_text(json.dumps({
                                "type": "tool",
                                "tool": tool_name,
                                "param": param
                            }))
                            
                            # Block and wait for formal confirmation from the client "I'm done"
                            client_reply = await websocket.receive_text()
                            reply_json = json.loads(client_reply)
                            
                            content = "ОК"
                            if reply_json.get("type") == "tool_result":
                                content = reply_json.get("content", "ОК")
                                
                            # Record in history so Jarvis REMEMBERS that he has already done this
                            llm_service.add_to_history("assistant", f"[System] I successfully executed the command {tool_name} with parameter {param}. Result: {content}")
                            
                            # SPEED UP: Exit the loop immediately! 
                            await tts_queue.put(None)
                            await tts_queue.join()
                            await consumer_task
                            
                            await websocket.send_text(json.dumps({"type": "end"}))
                            return # Exit the endpoint
                        
                        # For the next step (only for remember)
                        await tts_queue.put(None)
                        await tts_queue.join()
                        await consumer_task
                        continue 
                        
                    except json.JSONDecodeError:
                        print(f"❌ LLM gave invalid JSON: {json_str}")
                        llm_service.add_to_history("user", "[System Error]: Invalid JSON, correct yourself.")
                        await tts_queue.put(None)
                        await tts_queue.join()
                        await consumer_task
                        continue
                        
                # If JSON was not parsed
                await tts_queue.put(None)
                await tts_queue.join()
                await consumer_task
                break # Exit the Agent loop
                
            else:
                # Normal text response (End)
                tail = chunker.flush()
                if tail:
                    await tts_queue.put(tail)
                    
                await tts_queue.put(None)
                await tts_queue.join()
                await consumer_task
                
                # Flag of the end of the response generation to the client
                await websocket.send_text(json.dumps({"type": "end"}))
                break # Successful completion of the Agent loop
                
    except WebSocketDisconnect:
        print("🔌 WebSocket client disconnected!")
    except Exception as e:
        print(f"❌ Error in WS: {e}")

def main():
    print("🚀 Starting J.A.R.V.I.S server on FastAPI...")
    uvicorn.run("jarvis.server.main:app", host="0.0.0.0", port=8001, reload=True)

if __name__ == "__main__":
    main()
