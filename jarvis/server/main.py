import json
import base64
import asyncio
import io
import time
import numpy as np
import uvicorn
import httpx
from enum import Enum
from typing import Dict, Any, Optional
from fastapi import FastAPI, UploadFile, File, Form, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse

app = FastAPI(title="J.A.R.V.I.S. Core Server", version="2.0.0")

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
connected_clients: set[WebSocket] = set()

# Load services
from jarvis.server.llm import LLMService, VLLM_URL
from jarvis.server.stt import transcribe_audio_bytes, _get_model
from jarvis.server.tts import TTSModule, TextChunker
from jarvis.server.memory import memory_service

llm_service = LLMService()
tts_module = TTSModule()

@app.get("/health")
async def health_check():
    return {
        "status": "online",
        "modules": {
            "stt": state.stt,
            "llm": state.llm,
            "tts": state.tts,
            "orchestrator": state.orchestrator
        }
    }

# Warm-up
@app.on_event("startup")
async def startup_event():
    print("🔥 Starting warm-up of STT, LLM and Embeddings...")
    try:
        # 1. STT (Whisper)
        _get_model()  
        state.stt = ModuleStatus.OK
        print("✅ STT ready!")
        
        # 2. Embeddings
        memory_service._lazy_load_model()  
        state.orchestrator = ModuleStatus.OK
        print("✅ Embeddings ready!")

        # 3. LLM (vLLM / llama.cpp)
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                # Try to ping the LLM server
                resp = await client.get(f"{VLLM_URL}/v1/models")
                if resp.status_code == 200:
                    state.llm = ModuleStatus.OK
                    print("✅ LLM ready!")
                else:
                    state.llm = ModuleStatus.ERROR
        except Exception as e:
            print(f"⚠️ LLM ping error: {e}. Marking as OK anyway (lazy-load).")
            state.llm = ModuleStatus.OK
        
        # 4. TTS: wait for Fish Speech to be reachable, then do one test request
        async def _tts_warmup():
            from jarvis.server.tts import API_URL
            print(f"📡 TTS Target URL: {API_URL}")
            try:
                await tts_module.init_model()
            except Exception as e:
                print(f"⚠️ TTS init error: {e}")
                state.tts = ModuleStatus.ERROR
                return

            # Fish Speech is reachable. One test request to confirm audio works.
            success = await tts_module.warm_up()
            if success:
                state.tts = ModuleStatus.OK
                print("✅ TTS ready! Broadcasting greeting...")
                await _broadcast_tts("Готов к работе, сэр.")
            else:
                # Server is alive but test failed — mark OK anyway,
                # first real request may be slow but won't block startup
                state.tts = ModuleStatus.OK
                print("⚠️ [TTS] Warm-up test failed, but server is up. Marking as OK.")

        asyncio.create_task(_tts_warmup())
        
    except Exception as e:
        print(f"⚠️ Warm-up error: {e}")

async def _broadcast_tts(text: str):
    """Synthesize text and push PCM audio to all connected WebSocket clients."""
    if not connected_clients:
        print(f"⚠️ [Broadcast] No clients connected, skipping: '{text}'")
        return
    
    pcm_chunks = []
    try:
        async for chunk in tts_module.async_generate_stream_pcm(text):
            if chunk:
                pcm_chunks.append(chunk)
    except Exception as e:
        print(f"❌ [Broadcast] TTS synthesis failed: {e}")
        return
    
    dead = set()
    for ws in list(connected_clients):
        try:
            for chunk in pcm_chunks:
                await ws.send_bytes(chunk)
            await ws.send_text(json.dumps({"type": "end"}))
        except Exception:
            dead.add(ws)
    
    connected_clients.difference_update(dead)
    print(f"✅ [Broadcast] Sent '{text}' to {len(connected_clients)} client(s)")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    try:
        await websocket.accept()
        connected_clients.add(websocket)
        print("🔌 WebSocket connected (Streaming Mode)!")
    except Exception as e:
        print(f"⚠️ Handshake failed: {e}")
        return
    
    audio_buffer = bytearray()
    current_agent_task = None
    metadata = {}
    stable_text = ""
    last_stt_time = time.time()
    
    # Queue for messages directed at the agent loop (e.g., tool results)
    agent_msg_queue = asyncio.Queue()
    ws_lock = asyncio.Lock()
    last_sent_text = ""
    
    async def safe_send_bytes(data):
        async with ws_lock:
            if websocket.client_state.value != 3: # DISCONNECTED
                await websocket.send_bytes(data)

    async def safe_send_text(data):
        async with ws_lock:
            if websocket.client_state.value != 3: # DISCONNECTED
                await websocket.send_text(data)

    async def run_and_track_agent(text):
        nonlocal current_agent_task, last_sent_text
        if text == last_sent_text:
            return
        
        if current_agent_task and not current_agent_task.done():
            current_agent_task.cancel()
            try: await current_agent_task
            except asyncio.CancelledError: pass
            
        last_sent_text = text
        current_agent_task = asyncio.create_task(run_agent_loop(websocket, text, metadata, agent_msg_queue, safe_send_bytes, safe_send_text))

    audio_received_count = 0
    print(f"DEBUG: Starting receive loop for {websocket.client}")
    try:
        while True:
            try:
                raw_msg = await websocket.receive()
            except RuntimeError:
                print(f"🔌 Connection closed normally for {websocket.client}")
                break
            except Exception as e:
                print(f"❌ Receive error for {websocket.client}: {e}")
                break
            
            if raw_msg["type"] == "websocket.disconnect":
                print(f"🔌 Disconnected message for {websocket.client}")
                break

            if "bytes" in raw_msg and raw_msg["bytes"] is not None:
                audio_data = raw_msg["bytes"]
                audio_buffer.extend(audio_data)
                
                audio_received_count += 1
                if audio_received_count % 50 == 0:
                    print(f"📥 [Audio Flow]: {websocket.client} - Received {len(audio_data)} bytes (total: {len(audio_buffer)})")
                
                # Sliding Window STT logic
                if len(audio_buffer) >= 32000 and (time.time() - last_stt_time) > 0.6:
                    audio_chunk = bytes(audio_buffer) 
                    if len(audio_chunk) % 2 != 0:
                        audio_chunk = audio_chunk[:-1]
                        
                    final_audio = np.frombuffer(audio_chunk, dtype=np.int16).astype(np.float32) / 32768.0
                    model = _get_model()
                    
                    try:
                        segments, _ = model.transcribe(
                            final_audio, 
                            language="ru", 
                            beam_size=1,
                            vad_filter=True
                        )
                        segments = list(segments)
                    except Exception as e:
                        print(f"❌ Transcription error: {e}")
                        segments = []

                    buffer_duration = len(audio_chunk) / 32000.0
                    
                    new_stable = ""
                    last_stable_end = 0.0
                    unstable = ""
                    
                    for i, s in enumerate(segments):
                        if i < len(segments) - 1 or s.end < buffer_duration - 0.6:
                            new_stable += " " + s.text
                            last_stable_end = s.end
                        else:
                            unstable += " " + s.text
                            
                    if new_stable.strip():
                        stable_text += " " + new_stable.strip()
                        stable_text = stable_text.strip()
                        
                        bytes_to_cut = int(last_stable_end * 16000) * 2
                        bytes_to_cut = bytes_to_cut - (bytes_to_cut % 2)
                        if bytes_to_cut > 0 and bytes_to_cut <= len(audio_buffer):
                            audio_buffer = audio_buffer[bytes_to_cut:]
                            
                    current_full_text = (stable_text + " " + unstable).strip()
                    if current_full_text and len(current_full_text) > len(last_sent_text) + 2:
                        print(f"🔄 [Streaming STT]: '{current_full_text}'")
                        await run_and_track_agent(current_full_text)
                    elif not current_full_text and len(audio_buffer) > 160000:
                        audio_buffer = audio_buffer[32000:]
                        
                    last_stt_time = time.time()
                
            elif "text" in raw_msg:
                print(f"💬 [Text Msg]: {raw_msg['text'][:100]}...")
                try:
                    data = json.loads(raw_msg["text"])
                    msg_type = data.get("type")
                    
                    if msg_type == "voice_start":
                        metadata = data.get("metadata", {})
                        audio_buffer = bytearray()
                        stable_text = ""
                        last_sent_text = ""
                        last_stt_time = time.time()
                        
                    elif msg_type == "voice_end":
                        if len(audio_buffer) >= 2:
                            if len(audio_buffer) % 2 != 0:
                                audio_buffer = audio_buffer[:-1]
                            final_audio = np.frombuffer(audio_buffer, dtype=np.int16).astype(np.float32) / 32768.0
                            model = _get_model()
                            segments, _ = model.transcribe(final_audio, language="ru", beam_size=1, vad_filter=True)
                            final_tail = " ".join([s.text for s in segments]).strip()
                            if final_tail:
                                stable_text += " " + final_tail
                                stable_text = stable_text.strip()
                            print(f"🗣️ [STT Final]: '{stable_text}'")
                        
                        if stable_text:
                            await run_and_track_agent(stable_text)
                        elif not current_agent_task:
                            await safe_send_text(json.dumps({"type": "end"}))
                            
                        audio_buffer = bytearray()
                        stable_text = ""
                            
                    elif msg_type == "proactive_request":
                        await run_and_track_agent(data.get("prompt", ""))
                        
                    elif msg_type == "tool_result":
                        await agent_msg_queue.put(data)
                except json.JSONDecodeError:
                    print("⚠️ Invalid JSON received")

    except WebSocketDisconnect:
        print("🔌 Disconnected.")
    except Exception as e:
        print(f"❌ Server WS Error: {e}")
    finally:
        connected_clients.discard(websocket)
        if current_agent_task:
            current_agent_task.cancel()


async def run_agent_loop(websocket: WebSocket, text_request: str, metadata: dict, response_queue: asyncio.Queue, send_bytes_func, send_text_func):
    """
    Core ReAct loop for the agent.
    1. LLM (Streaming) -> TTS (Chunks) -> WebSocket (Binary)
    2. Tool Call -> WebSocket (Text) -> Wait for result -> Repeat
    """
    for step in range(3):
        chunker = TextChunker()
        llm_buffer = ""
        is_tool_call = False
        tts_queue = asyncio.Queue(maxsize=3)
        
        async def tts_consumer():
            try:
                while True:
                    try:
                        text_chunk = await tts_queue.get()
                    except asyncio.CancelledError:
                        break
                        
                    if text_chunk is None: 
                        tts_queue.task_done()
                        break
                    
                    print(f"🎙️ [TTS Consumer] Received chunk: '{text_chunk}'")
                    try:
                        # async for handles generator cleanup automatically on exception/cancel
                        # DO NOT manually call gen.aclose() — double-close causes RuntimeError
                        chunk_count = 0
                        async for pcm_chunk in tts_module.async_generate_stream_pcm(text_chunk):
                            if pcm_chunk:
                                chunk_count += 1
                                await send_bytes_func(pcm_chunk)
                        print(f"✅ [TTS Consumer] Finished {chunk_count} PCM chunks: '{text_chunk[:20]}...'")
                    except asyncio.CancelledError:
                        raise
                    except Exception as e: 
                        if "disconnected" not in str(e).lower():
                            print(f"❌ TTS Error: {e}")
                        break
                    finally: 
                        tts_queue.task_done()
            except asyncio.CancelledError:
                pass

        consumer_task = asyncio.create_task(tts_consumer())
        
        try:
            inject_user = (step == 0)
            async for token in llm_service.generate_response_stream(text_request if inject_user else "", metadata, inject_user=inject_user):
                llm_buffer += token
                if "{" in llm_buffer:
                    is_tool_call = True
                    continue
                
                if not is_tool_call:
                    ready_chunks = chunker.add_text_and_get_chunks(token)
                    for c in ready_chunks:
                        await tts_queue.put(c)
        except asyncio.CancelledError:
            consumer_task.cancel()
            raise
        except Exception as e:
            print(f"❌ LLM error: {e}")
        
        tail = chunker.flush()
        if tail and not is_tool_call:
            print(f"DEBUG: Flushing tail text to TTS: '{tail}'")
            await tts_queue.put(tail)
        
        await tts_queue.put(None)
        await consumer_task
        
        if is_tool_call:
            import re
            match = re.search(r'\{[^{}]+\}', llm_buffer, re.DOTALL)
            if match:
                try:
                    tool_data = json.loads(match.group(0))
                    tool_name = tool_data.get("tool")
                    param = tool_data.get("param", "")
                    
                    if tool_name == "remember":
                        res = memory_service.remember(param)
                        llm_service.add_to_history("User", f"[System Tool Result]: {res}")
                        continue
                    else:
                        # Client-side tools
                        await send_text_func(json.dumps({"type": "tool", "tool": tool_name, "param": param}))
                        
                        try:
                            resp = await asyncio.wait_for(response_queue.get(), timeout=15.0)
                            content = resp.get("content", "ОК")
                            llm_service.add_to_history("Assistant", f"[System] Executed {tool_name}. Result: {content}")
                            break
                        except asyncio.TimeoutError:
                            print(f"⚠️ Tool {tool_name} timed out.")
                            break
                except Exception as e:
                    print(f"❌ Tool parse error: {e}")
            break
        else:
            break

    # Send end of turn signal
    await send_text_func(json.dumps({"type": "end"}))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
