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
HOTKEY = "alt+space"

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
        
        # Local proactive scheduler
        self.proactive_thread = threading.Thread(target=self._proactive_loop, daemon=True)
        self.proactive_thread.start()
        
        # Server warm-up
        warmup_thread = threading.Thread(target=self._warmup_server, daemon=True)
        warmup_thread.start()
        
        # Sleep monitor
        sleep_monitor_thread = threading.Thread(target=self._sleep_wake_monitor, daemon=True)
        sleep_monitor_thread.start()
        
        print(f"🤖 Jarvis client started. Server: {SERVER_URL}")
        print(f"🎙️ Hold [{HOTKEY}] to record (Streaming mode).")
        
    def _warmup_server(self):
        if self._warmup_in_progress:
            return
        self._warmup_in_progress = True
        try:
            max_wait = 150
            interval = 5
            elapsed = 0
            while elapsed < max_wait:
                try:
                    r = requests.get(f"{SERVER_URL}/health", timeout=10)
                    if r.status_code == 200:
                        data = r.json()
                        stt_ok = data.get("modules", {}).get("stt") == "ok"
                        tts_ok = data.get("modules", {}).get("tts") == "ok"
                        if stt_ok and tts_ok:
                            print(f"✅ Server is ready! ({elapsed} sec)")
                            return
                except Exception:
                    pass
                time.sleep(interval)
                elapsed += interval
        finally:
            self._warmup_in_progress = False

    def _sleep_wake_monitor(self):
        SLEEP_THRESHOLD = 30
        last_tick = time.time()
        while self.running:
            time.sleep(10)
            now = time.time()
            if (now - last_tick) > SLEEP_THRESHOLD:
                threading.Thread(target=self._warmup_server, daemon=True).start()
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
        try:
            async with websockets.connect(ws_url, ping_timeout=None) as websocket:
                if req_type == "voice_request":
                    # Send initial metadata
                    await websocket.send(json.dumps({
                        "type": "voice_start",
                        "metadata": metadata
                    }))
                    
                    print("🎤 Recording & Streaming...")
                    
                    # Audio stream callback
                    def callback(indata, frames, time, status):
                        if self.is_recording:
                            self.audio_queue.put(indata.copy().tobytes())

                    stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, dtype='int16', callback=callback)
                    stream.start()
                    self.is_recording = True
                    
                    # Task to send audio chunks
                    async def audio_sender():
                        while self.is_recording or not self.audio_queue.empty():
                            try:
                                chunk = self.audio_queue.get_nowait()
                                await websocket.send(chunk)
                            except queue.Empty:
                                await asyncio.sleep(0.01)
                        # Send end signal
                        await websocket.send(json.dumps({"type": "voice_end"}))

                    sender_task = asyncio.create_task(audio_sender())
                    
                    # Wait for hotkey release in a thread-safe way
                    while keyboard.is_pressed(HOTKEY):
                        await asyncio.sleep(0.05)
                    
                    self.is_recording = False
                    stream.stop()
                    stream.close()
                    await sender_task
                    
                else:
                    # Proactive or Text request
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
                    async for message in websocket:
                        if isinstance(message, str):
                            res = json.loads(message)
                            if res.get("type") == "end":
                                playback_queue.put(None)
                                break
                            elif res.get("type") == "tool":
                                tool_result = self.execute_tool(res["tool"], res["param"])
                                await websocket.send(json.dumps({"type": "tool_result", "content": tool_result}))
                        else:
                            # Binary message = Audio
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
            print("🛑 Server request interupted by user.")
        except Exception as e:
            print(f"❌ WS Error: {e}")

    def run(self):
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

        icon = Icon("Jarvis", create_image(), menu=Menu(MenuItem('Quit', on_quit)), title="Jarvis (Alt+Space)")
        
        def hotkey_loop():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            async def main_loop():
                while self.running:
                    if keyboard.is_pressed(HOTKEY):
                        if not self.is_recording:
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
