import os
import sys
import time
import json
import threading
import io
import queue
import asyncio
import base64
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

SERVER_URL = os.getenv("SERVER_URL")

try:
    import keyboard
    import sounddevice as sd
    import numpy as np
    import requests
    import psutil
    import win32gui
    import win32process
    import win32api
    import websockets
except ImportError as e:
    print(f"❌ Error importing: {e}. Run: pip install keyboard sounddevice numpy requests psutil pywin32 websockets")
    sys.exit(1)

# Hotkey for tests (can be pressed)
HOTKEY = "ctrl+space"

# Audio settings (same as server)
SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_SIZE = 1024 # Buffer size for streaming

class ActivityTracker:
    def __init__(self):
        self.running = True
        self.app_history = {} # App name -> total time (sec)
        self.current_app = "unknown"
        self.last_mouse_pos = (0, 0)
        self.idle_time = 0 # Idle time
        self.total_active_sec = 0 # Total active time per session
        self._thread = threading.Thread(target=self._update_loop, daemon=True)
        self._thread.start()
        
        try:
            import pynvml
            pynvml.nvmlInit()
            self.has_nvml = True
        except:
            self.has_nvml = False

    def get_active_process_name(self):
        try:
            hwnd = win32gui.GetForegroundWindow()
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            process = psutil.Process(pid)
            return process.name()
        except:
            return "unknown"

    def _update_loop(self):
        while self.running:
            app_name = self.get_active_process_name()
            self.current_app = app_name
            
            if app_name not in self.app_history:
                self.app_history[app_name] = 0
            self.app_history[app_name] += 1
            
            try:
                curr_pos = win32api.GetCursorPos()
                if curr_pos != self.last_mouse_pos:
                    self.idle_time = 0
                    self.last_mouse_pos = curr_pos
                    self.total_active_sec += 1
                else:
                    self.idle_time += 1
                    # If user steps away from the computer for 5 minutes, reset the long session counter
                    if self.idle_time > 300:
                        self.total_active_sec = 0
            except:
                pass
                
        # Waking up processes for correct CPU % calculation (requires 2 measurements)
            psutil.cpu_percent()
            time.sleep(1)

    def get_installed_steam_games(self):
        import winreg
        import os
        import glob
        import re
        games = []
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
                steam_path, _ = winreg.QueryValueEx(key, "SteamPath")
            steam_path = os.path.normpath(steam_path)
            steamapps_path = os.path.join(steam_path, "steamapps")
            paths = [steamapps_path]
            lib_vdf = os.path.join(steamapps_path, "libraryfolders.vdf")
            if os.path.exists(lib_vdf):
                with open(lib_vdf, "r", encoding="utf-8") as f:
                    extra = re.findall(r'"path"\s+"([^"]+)"', f.read())
                    for p in extra:
                        p = os.path.join(p.replace("\\\\", "\\"), "steamapps")
                        if p not in paths: paths.append(p)
            for spath in paths:
                if not os.path.exists(spath): continue
                for mf in glob.glob(os.path.join(spath, "appmanifest_*.acf")):
                    try:
                        with open(mf, "r", encoding="utf-8") as f:
                            content = f.read()
                            n = re.search(r'"name"\s+"([^"]+)"', content)
                            aid = re.search(r'"appid"\s+"(\d+)"', content)
                            if n and aid and "Steamworks" not in n.group(1) and "Proton" not in n.group(1):
                                games.append(f"{n.group(1)} (ID: {aid.group(1)})")
                    except: pass
        except: pass
        return games[:30]

    def get_metadata(self):
        # 1. CPU/RAM collection
        cpu_usage = psutil.cpu_percent()
        ram = psutil.virtual_memory().percent
        
        # 2. GPU collection
        gpu_temp = "N/A"
        if self.has_nvml:
            try:
                import pynvml
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                gpu_temp = f"{pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)}°C"
            except:
                pass
                
        # 3. Top 5 processes by memory (memory is easier to get and more stable than CPU jumps)
        procs = []
        for p in psutil.process_iter(['name', 'memory_percent']):
            try: procs.append(p.info)
            except: pass
        procs.sort(key=lambda x: x['memory_percent'] or 0, reverse=True)
        top_procs = [f"{p['name']}" for p in procs[:5]]

        return {
            "app": self.current_app,
            "time_active_ms": self.app_history.get(self.current_app, 0) * 1000,
            "idle_time_sec": self.idle_time,
            "session_sec": self.total_active_sec,
            "pc_stats": f"CPU: {cpu_usage}%, RAM: {ram}%, GPU Temp: {gpu_temp}",
            "top_apps": top_procs,
            "steam_installed": self.get_installed_steam_games()
        }

class JarvisClient:
    def __init__(self):
        self.activity_tracker = ActivityTracker()
        self.is_recording = False
        self.running = True
        self.current_task = None  # Tracks active generation/playback request
        self._warmup_in_progress = False
        self.audio_queue = queue.Queue()
        self.ready_event = threading.Event()
        
        self._tts_ready = False   # Separate flag: TTS specifically ready
        
        # Local proactive scheduler (will be started after warmup)
        self.proactive_thread = None
        
        # Server warm-up
        warmup_thread = threading.Thread(target=self._warmup_server, daemon=True)
        warmup_thread.start()
        
        # Sleep monitor
        sleep_monitor_thread = threading.Thread(target=self._sleep_wake_monitor, daemon=True)
        sleep_monitor_thread.start()
        
        print(f"🤖 [System] J.A.R.V.I.S. is initializing...")
        print(f"🔗 [Server] Target: {SERVER_URL}")
        
    def _warmup_server(self):
        """Warm up the server: poll /health until STT+LLM are ready, then STOP.
        TTS readiness is checked passively on first hotkey press.
        This prevents infinite polling that keeps Modal containers alive.
        """
        if self._warmup_in_progress:
            return
        self._warmup_in_progress = True
        try:
            max_wait = 300   # 5 min is enough to wake up Modal cold start
            interval = 6
            elapsed = 0
            
            while elapsed < max_wait:
                try:
                    r = requests.get(f"{SERVER_URL}/health", timeout=15)
                    if r.status_code == 200:
                        data = r.json()
                        mods = data.get("modules", {})
                        
                        stt_ok  = mods.get("stt")  == "ok"
                        llm_ok  = mods.get("llm")  == "ok"
                        tts_ok  = mods.get("tts")  == "ok"
                        
                        status_str = ", ".join([f"{k.upper()}: {v}" for k, v in mods.items()])
                        print(f"\u23f3 [Warm-up] Status: {status_str}")

                        if stt_ok and llm_ok:
                            self.ready_event.set()
                            if tts_ok:
                                self._tts_ready = True
                                print("✅ [System] All modules ready!")
                            else:
                                self._tts_ready = True  # Don't block on TTS compile
                                print("✅ [System] STT + LLM ready! TTS may still compile on first use.")
                            return  # STOP POLLING — server is alive, no need to keep pinging

                except Exception:
                    if elapsed == 0:
                        print("📡 [System] Waiting for server response (Modal may be starting)...")
                
                time.sleep(interval)
                elapsed += interval
            
            print("⚠️ [System] Warm-up timed out after 5 min. Starting anyway.")
            self.ready_event.set()
            self._tts_ready = True
        finally:
            self._warmup_in_progress = False

    def _sleep_wake_monitor(self):
        """Detects system sleep/resume. Does a single fast health ping on wake,
        does NOT start a full warmup loop to avoid keeping Modal alive forever.
        """
        SLEEP_THRESHOLD = 30
        last_tick = time.time()
        while self.running:
            time.sleep(10)
            now = time.time()
            if (now - last_tick) > SLEEP_THRESHOLD:
                print("💤 [System] Detected sleep/wake. Quick health check...")
                try:
                    r = requests.get(f"{SERVER_URL}/health", timeout=5)
                    if r.status_code == 200:
                        print("✅ [System] Server still alive after wake.")
                    else:
                        print("⚠️ [System] Server returned non-200, will re-warm on next hotkey press.")
                        self.ready_event.clear()
                except Exception:
                    print("⚠️ [System] Server unreachable after wake. Will re-warm on next hotkey press.")
                    self.ready_event.clear()
            last_tick = now
                
    def _proactive_loop(self):
        warned_idle = False
        warned_app = False
        warned_session = False
        
        while self.running:
            time.sleep(10)
            try:
                metadata = self.activity_tracker.get_metadata()
                idle_sec = metadata.get("idle_time_sec", 0)
                app_ms = metadata.get("time_active_ms", 0)
                session_sec = metadata.get("session_sec", 0)
                app_name = metadata.get("app", "Неизвестно")
                
                trigger_prompt = None
                import random
                
                if session_sec > 3600 and not warned_session:
                    warned_session = True
                    trigger_prompt = "Пользователь работает уже 1 час. Завяжи живой диалог."
                elif session_sec < 600:
                    warned_session = False
                
                if idle_sec > 300 and not warned_idle:
                    warned_idle = True
                    trigger_prompt = "Юзер отошел на 5 минут. Пошути об этом."
                elif idle_sec < 10:
                    warned_idle = False
                    
                if trigger_prompt:
                    asyncio.run(self.send_request("proactive_request", trigger_prompt, metadata))
            except:
                pass

    def execute_tool(self, tool_name: str, param: str) -> str:
        try:
            if tool_name == "open_app":
                os.startfile(param)
                return f"Program {param} opened."
            elif tool_name == "type_text":
                keyboard.write(param)
                return f"Text typed."
            elif tool_name == "press_keys":
                keyboard.send(param)
                return f"Keys pressed."
            elif tool_name == "web_search":
                os.startfile(f"https://www.google.com/search?q={param}")
                return "Search opened."
            elif tool_name == "steam_command":
                os.startfile(f"steam://{param}")
                return "Steam command sent."
            return f"Unknown tool: {tool_name}"
        except Exception as e:
            return f"Error: {e}"

    async def send_request(self, req_type: str, data: any, metadata: dict):
        ws_url = SERVER_URL.replace("http://", "ws://").replace("https://", "wss://") + "/ws"
        print(f"\n🔗 [WebSocket] Connecting to {ws_url}...")
        try:
            async with websockets.connect(ws_url, ping_timeout=None) as websocket:
                print("✅ [WebSocket] Connected!")
                if req_type == "voice_request":
                    # Send initial metadata
                    await websocket.send(json.dumps({
                        "type": "voice_start",
                        "metadata": metadata
                    }))
                    print("📤 [WebSocket] Sent 'voice_start' + metadata")
                    
                    print(f"🎤 [Recording] Recording & Streaming audio...")
                    
                    # Audio stream callback
                    def callback(indata, frames, time, status):
                        if self.is_recording:
                            self.audio_queue.put(indata.copy().tobytes())

                    stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, dtype='int16', callback=callback)
                    stream.start()
                    self.is_recording = True
                    
                    # Task to send audio chunks
                    async def audio_sender():
                        chunks_sent = 0
                        while self.is_recording or not self.audio_queue.empty():
                            try:
                                chunk = self.audio_queue.get_nowait()
                                await websocket.send(chunk)
                                chunks_sent += 1
                            except queue.Empty:
                                await asyncio.sleep(0.01)
                        # Send end signal
                        await websocket.send(json.dumps({"type": "voice_end"}))
                        print(f"📤 [WebSocket] Sent 'voice_end' (Audio chunks sent: {chunks_sent})")

                    sender_task = asyncio.create_task(audio_sender())
                    
                    # Wait for hotkey release in a thread-safe way
                    while keyboard.is_pressed(HOTKEY):
                        await asyncio.sleep(0.05)
                    
                    self.is_recording = False
                    stream.stop()
                    stream.close()
                    print("🔇 [Recording] Stopped recording.")
                    await sender_task
                    
                else:
                    # Proactive or Text request
                    print(f"📤 [WebSocket] Sent 'proactive_request'")
                    await websocket.send(json.dumps({
                        "type": "proactive_request",
                        "metadata": metadata,
                        "prompt": data
                    }))

                # Listen for response (audio or tools)
                playback_queue = queue.Queue(maxsize=15) # Buffering 3-5 chunks natively + Python queue leeway
                playback_running = [True]

                def playback_worker():
                    try:
                        with sd.OutputStream(samplerate=44100, channels=1, dtype='int16') as stream:
                            while playback_running[0]:
                                try:
                                    chunk = playback_queue.get(timeout=0.1)
                                    if chunk is None: break
                                    stream.write(chunk)
                                except queue.Empty:
                                    pass
                    except Exception as e:
                        if playback_running[0]: print(f"❌ Audio playback err: {e}")

                pb_thread = threading.Thread(target=playback_worker, daemon=True)
                pb_thread.start()
                
                try:
                    print("👂 [WebSocket] Waiting for server response...")
                    audio_chunks_recv = 0
                    async for message in websocket:
                        if isinstance(message, str):
                            res = json.loads(message)
                            msg_type = res.get("type", "unknown")
                            print(f"📥 [WebSocket] Received text message: {msg_type}")
                            
                            if msg_type == "end":
                                print(f"🏁 [WebSocket] Turn ended. Audio chunks received: {audio_chunks_recv}")
                                playback_queue.put(None)
                                break
                            elif msg_type == "tool":
                                tool_name = res.get("tool")
                                param = res.get("param", "")
                                print(f"⚙️ [Tool] Executing: {tool_name}({param})")
                                tool_result = self.execute_tool(tool_name, param)
                                print(f"📤 [WebSocket] Sending tool result back...")
                                await websocket.send(json.dumps({"type": "tool_result", "content": tool_result}))
                        else:
                            # Binary message = Audio
                            audio_chunks_recv += 1
                            audio_np = np.frombuffer(message, dtype=np.int16)
                            if len(audio_np) > 0:
                                playback_queue.put(audio_np)
                finally:
                    # Clean up and instantly stop playback if cancelled/done
                    playback_running[0] = False
                    # Allow a small amount of time for the thread to cleanly exit
                    pb_thread.join(timeout=0.5)
                    
        except asyncio.CancelledError:
            # Client was interrupted!
            print("🛑 [Client] Request interupted by user.")
        except Exception as e:
            print(f"❌ [WebSocket] Error: {e}")

    def run(self):
        # Wait for server ready
        while not self.ready_event.wait(timeout=1.0):
            if not self.running: return

        print(f"🎙️ [Ready] J.A.R.V.I.S. is online.")
        print(f"👉 Press [{HOTKEY.upper()}] to talk.")

        # Start proactive thread now that server is ready
        self.proactive_thread = threading.Thread(target=self._proactive_loop, daemon=True)
        self.proactive_thread.start()

        from pystray import Icon, Menu, MenuItem
        from PIL import Image, ImageDraw

        def create_image():
            image = Image.new('RGB', (64, 64), color='black')
            dc = ImageDraw.Draw(image)
            dc.rectangle([16, 16, 48, 48], outline="white", width=4)
            dc.text((26, 26), "J", fill="white")
            return image

        def on_quit(icon, item):
            self.running = False
            icon.stop()
            os._exit(0)

        icon = Icon("Jarvis", create_image(), menu=Menu(MenuItem('Quit', on_quit)), title=f"Jarvis ({HOTKEY.upper()})")
        
        def hotkey_loop():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            async def main_loop():
                while self.running:
                    if keyboard.is_pressed(HOTKEY):
                        if not self.is_recording:
                            if not self.ready_event.is_set():
                                # Server not ready: trigger a warmup in background
                                threading.Thread(target=self._warmup_server, daemon=True).start()
                                print("⏳ [System] Server warming up, try again in a moment...")
                                await asyncio.sleep(1)
                                continue
                            
                            # Set recording flag immediately to prevent multiple tasks
                            self.is_recording = True
                            
                            # Interrupt previous if running!
                            if self.current_task and not self.current_task.done():
                                print("🛑 Interrupting previous action...")
                                self.current_task.cancel()
                                try:
                                    await self.current_task
                                except asyncio.CancelledError:
                                    pass
                            
                            metadata = self.activity_tracker.get_metadata()
                            self.current_task = asyncio.create_task(self.send_request("voice_request", None, metadata))
                    await asyncio.sleep(0.05)
            
            loop.run_until_complete(main_loop())

        threading.Thread(target=hotkey_loop, daemon=True).start()
        icon.run()

if __name__ == "__main__":
    client = JarvisClient()
    client.run()
