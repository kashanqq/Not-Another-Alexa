import requests

def test_health():
    res = requests.get("http://localhost:8001/health")
    print(f"Health: {res.status_code} - {res.json()}")

def test_text():
    print("\n[LLM TEST] Request: Hello! How are you?")
    res = requests.post(
        "http://localhost:8001/text",
        data={"text": "Hello! How are you?", "metadata": '{"app": "chrome.exe", "time_active_ms": 12000}'},
        stream=True
    )
    print(f"Text Response Code: {res.status_code}")
    print("Response:")
    if res.status_code == 200:
        for chunk in res.iter_content(chunk_size=1024):
            if chunk:
                print(chunk.decode("utf-8"), end="", flush=True)
    print("\n" + "-"*40)

def test_process():
    import wave
    import io
    
    # Generating a valid empty (silence) WAV file in memory for the test
    wav_io = io.BytesIO()
    with wave.open(wav_io, 'wb') as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(b'\x00\x00' * 16000) # 1 sec of silence
        
    wav_data = wav_io.getvalue()
    files = {'audio': ('test.wav', wav_data, 'audio/wav')}
    data = {"metadata": '{"app": "test_app"}'}
    
    res = requests.post("http://localhost:8001/process", files=files, data=data)
    print(f"Process Response: {res.status_code} - Received {len(res.content)} bytes of audio")

if __name__ == "__main__":
    test_health()
    test_text()
    test_process()
