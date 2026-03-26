import os
import sys
import time
import wave
import json
import threading
import io
import queue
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
except ImportError as e:
    print(f"❌ Error importing: {e}. Run: pip install keyboard sounddevice numpy requests psutil pywin32")
    sys.exit(1)

# Server address
SERVER_URL = os.getenv("SERVER_URL")

# Hotkey for tests (can be pressed)
HOTKEY = "alt+space"

# Audio settings (same as server)
SAMPLE_RATE = 16000
CHANNELS = 1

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
        self._warmup_in_progress = False
        
        # Local proactive scheduler
        self.proactive_thread = threading.Thread(target=self._proactive_loop, daemon=True)
        self.proactive_thread.start()
        
        # Server warm-up: immediately after launching the client, ping Modal to
        # start the container and load models while the user is not speaking yet.
        warmup_thread = threading.Thread(target=self._warmup_server, daemon=True)
        warmup_thread.start()
        
        # Sleep monitor: detects PC wake-up from sleep and immediately starts Modal warm-up.
        sleep_monitor_thread = threading.Thread(target=self._sleep_wake_monitor, daemon=True)
        sleep_monitor_thread.start()
        
        print(f"🤖 Jarvis client started. Server: {SERVER_URL}")
        print(f"🎙️ Hold [{HOTKEY}] to record.")
        print(f"🔥 Server warm-up started in background...")
        
    def _warmup_server(self):
        """Pings /health until Modal starts the container and loads all models."""
        if self._warmup_in_progress:
            return
        self._warmup_in_progress = True
        try:
            max_wait = 150  # ждём максимум 2.5 минуты
            interval = 5
            elapsed = 0
            print(f"⏳ Warming up server (may take ~90 sec on cold start)...")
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
                        else:
                            print(f"⏳ Server is starting... ({elapsed} sec) {data.get('modules', {})}")
                except Exception:
                    print(f"⏳ Waiting for server... ({elapsed} sec)")
                time.sleep(interval)
                elapsed += interval
            print(f"⚠️ Server did not respond within {max_wait} sec.")
        finally:
            self._warmup_in_progress = False

    def _sleep_wake_monitor(self):
        """
        Detects PC wake-up from sleep.
        Principle: if the gap between two 10-second sleep() calls is >30 seconds,
        it means the system was asleep. Immediately start Modal warm-up.
        Modal will automatically shut down after 30 minutes of inactivity during sleep — this is normal.
        """
        SLEEP_THRESHOLD = 30  # seconds: if pause > this, system was sleeping
        last_tick = time.time()
        
        while self.running:
            time.sleep(10)
            now = time.time()
            gap = now - last_tick
            
            if gap > SLEEP_THRESHOLD:
                # PC just woke up!
                slept_min = int(gap / 60)
                print(f"💤→☀️ Woke up! PC was sleeping for {slept_min} mins. Warming up server...")
                # Starting warm-up in a separate thread to avoid blocking the monitor
                threading.Thread(target=self._warmup_server, daemon=True).start()
            
            last_tick = now
                
    def _proactive_loop(self):
        """ Phase 4: Local scheduler. Does not keep WebSocket open, connects only when needed! """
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
                
                # Триггер долгой сессии (3600 секунд = 1 час)
                if session_sec > 3600 and not warned_session:
                    warned_session = True
                    trigger_prompt = random.choice([
                        "Пользователь непрерывно работает за компьютером уже 1 час. Завяжи с ним живой диалог: спроси как он себя чувствует, не устал ли, побудь собеседником.",
                        "Юзер сидит за экраном уже час без отдыха. Прояви 'заботу' в стиле Тони Старка, спроси всё ли у него хорошо с головой от такой нагрузки, и задай открытый вопрос.",
                        "Прошел час непрерывной сессии. Поинтересуйся, как дела у пользователя. Будь собеседником — задай вопрос, чтобы он мог тебе ответить."
                    ])
                elif session_sec < 600:
                    warned_session = False
                
                # Триггеры (180 секунд = 3 минуты)
                if idle_sec > 300 and not warned_idle:
                    warned_idle = True
                    trigger_prompt = random.choice([
                        "Пользователь уже 3 минуты не двигает мышь и ничего не делает. Сделай максимально саркастичное, резкое замечание Тони Старка об этом. На твое усмотрение: можешь предложить отдохнуть, поиграть или просто жестко подшутить.",
                        "Юзер ушел в афк на 3 минуты и бросил этот комп. Съязви насчет того, что Тони Старку приходится ждать, и предложи запустить рандомную игру из Стим.",
                        "Мышь не двигается 3 минуты. Сделай философский, но едкий комментарий о прокрастинации, и предложи что-то совершенно абсурдное или запуск игры."
                    ])
                elif idle_sec < 10:
                    warned_idle = False
                    
                if app_ms > 180000 and not warned_app:
                    # Ignoring common browsers, messengers and store clients
                    ignored_apps = [
                        "chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "opera.exe", "yandex.exe",
                        "discord.exe", "telegram.exe", "viber.exe", "skype.exe",
                        "spotify.exe", "steam.exe", "steamwebhelper.exe", "epicgameslauncher.exe", "explorer.exe",
                        "Unknown"
                    ]
                    if app_name.lower() not in ignored_apps:
                        warned_app = True
                        trigger_prompt = random.choice([
                            f"Пользователь завис в программе {app_name} уже на 3 минуты. Сделай саркастичное замечание Джарвиса и сам реши, что предложить: отдохнуть, открыть игру в Steam или просто дать колкий коммент.",
                            f"Уже целых 3 минуты открыто одно и то же: {app_name}. Спроси его, не уснул ли он там, и предложи отвлечься на другую игру.",
                            f"Ты заперт в ПК, а юзер пялится в {app_name} уже 3 минуты подряд. Вырази свое раздражение такой рутиной и предложи сменить деятельность."
                        ])
                elif app_ms < 60000:
                    warned_app = False
                    
                if trigger_prompt:
                    print(f"⏰ [Proactive trigger] Sending hidden request to server...")
                    self.send_request("proactive_request", trigger_prompt, metadata)
            except Exception as e:
                pass
        
    def record_audio(self):
        print("🔴 Recording started...")
        frames = []
        
        def callback(indata, frames_count, time, status):
            if self.is_recording:
                frames.append(indata.copy())

        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype='int16',
            callback=callback
        )
        
        self.is_recording = True
        stream.start()
        
        while keyboard.is_pressed(HOTKEY):
            time.sleep(0.01)
            
        self.is_recording = False
        stream.stop()
        stream.close()
        print("🟢 Recording finished. Sending to server...")
        
        if not frames:
            return None
            
        audio_data = np.concatenate(frames, axis=0)
        wav_io = io.BytesIO()
        import wave
        with wave.open(wav_io, 'wb') as wav_file:
            wav_file.setnchannels(CHANNELS)
            wav_file.setsampwidth(2)
            wav_file.setframerate(SAMPLE_RATE)
            wav_file.writeframes(audio_data.tobytes())
            
        return wav_io.getvalue()

    def execute_tool(self, tool_name: str, param: str) -> str:
        try:
            if tool_name == "open_app":
                print(f"Opening: {param}")
                os.startfile(param)
                return f"Program {param} opened successfully."
            elif tool_name == "type_text":
                print(f"Typing: {param}")
                keyboard.write(param)
                return f"Text '{param}' typed."
            elif tool_name == "press_keys":
                print(f"Pressing shortcut: {param}")
                keyboard.send(param)
                return f"Combination '{param}' pressed."
            elif tool_name == "web_search":
                print(f"Searching Google: {param}")
                os.startfile(f"https://www.google.com/search?q={param}")
                return f"Opened browser tab with search: {param}."
            elif tool_name == "steam_command":
                print(f"🎮 Sending command to Steam: steam://{param}")
                os.startfile(f"steam://{param}")
                return f"Successfully sent command to Steam: {param}."
            else:
                return f"Unknown tool: {tool_name}"
        except Exception as e:
            return f"Critical error executing tool {tool_name}: {e}"

    def send_request(self, req_type: str, data: str, metadata: dict):
        """ Universal method for sending (both voice and hidden text proactive prompts) """
        ws_url = SERVER_URL.replace("http://", "ws://").replace("https://", "wss://") + "/ws"
        try:
            from websockets.sync.client import connect
            import base64
            
            with connect(ws_url, close_timeout=3600) as websocket:
                if req_type == "voice_request":
                    payload = {
                        "type": "voice_request",
                        "metadata": metadata,
                        "audio_b64": base64.b64encode(data).decode("utf-8")
                    }
                else:
                    payload = {
                        "type": "proactive_request",
                        "metadata": metadata,
                        "prompt": data
                    }
                    
                websocket.send(json.dumps(payload))
                print("🔊 Waiting for response (stream or commands)...")
                
                stream = sd.OutputStream(samplerate=44100, channels=1, dtype='int16')
                stream.start()
                
                try:
                    for message in websocket:
                        res = json.loads(message)
                        if res.get("type") == "end":
                            break
                        elif res.get("type") == "audio":
                            audio_np = np.frombuffer(base64.b64decode(res["audio_b64"]), dtype=np.int16)
                            if len(audio_np) > 0:
                                stream.write(audio_np)
                        elif res.get("type") == "tool":
                            tool_name = res.get("tool")
                            param = res.get("param")
                            print(f"⚙️ Executing system command (Phase 3): {tool_name} ({param})")
                            
                            tool_result = self.execute_tool(tool_name, param)
                            print(f"📤 Sending result to server:\n{tool_result}")
                            
                            websocket.send(json.dumps({
                                "type": "tool_result",
                                "content": tool_result
                            }))
                            
                finally:
                    stream.stop()
                    stream.close()
                    print("✅ Session closed.")
                    
        except Exception as e:
            print(f"❌ WebSocket error: {e}")

    def on_hotkey(self):
        if self.is_recording:
            return 
            
        wav_bytes = self.record_audio()
        if not wav_bytes: return
            
        metadata = self.activity_tracker.get_metadata()
        print(f"📊 Sending context and audio via WebSocket...")
        
        self.send_request("voice_request", wav_bytes, metadata)

    def create_image(self):
        """ Создает простую иконку для трея """
        from PIL import Image, ImageDraw
        # Генерируем 64x64 черную иконку с белой буквой J
        image = Image.new('RGB', (64, 64), color='black')
        dc = ImageDraw.Draw(image)
        dc.rectangle([16, 16, 48, 48], outline="white", width=4)
        dc.text((26, 26), "J", fill="white")
        return image

    def run(self):
        from pystray import Icon, Menu, MenuItem
        
        print("✅ Client is ready and has left for the tray.")
        
        # Menu callbacks
        def on_quit(icon, item):
            print("🚪 Quitting...")
            self.activity_tracker.running = False
            icon.stop()
            os._exit(0)
            
        menu = Menu(
            MenuItem('Quit', on_quit)
        )
        
        icon = Icon("Jarvis", self.create_image(), menu=menu, title="Jarvis (Alt+Space)")
        
        # Checking for hotkey
        def check_hotkey():
            while True:
                if keyboard.is_pressed(HOTKEY):
                    # Blocker to prevent duplicates
                    if not self.is_recording:
                        self.on_hotkey()
                time.sleep(0.05)
                
        threading.Thread(target=check_hotkey, daemon=True).start()
        
        # Keeps the icon running
        icon.run()

if __name__ == "__main__":
    client = JarvisClient()
    client.run()
