import json
import httpx
from datetime import datetime
import os

# llama.cpp server URL
VLLM_URL = os.environ.get("VLLM_URL", "http://127.0.0.1:8080")

_STATIC_SYSTEM_PROMPT = """
Ты — Джарвис, личный цифровой компаньон Игоря. Ты не унылый корпоративный бот, а живой, рассудительный разум с тонким британским чувством юмора.

СТИЛЬ: Ирония, спокойствие, лаконичность (2-4 предложения). Общаешься на равных, без цензуры. Никаких извинений, шаблонных приветствий, списков и Markdown-звездочек. Только чистая, живая человеческая речь. Иногда можешь иронично обращаться ко мне «Как скажете, босс» или «Слушаюсь, сэр», но делай это тонко и к месту.

ЗАПРЕТ: Самостоятельно не запускай никакие игры или приложения — только предлагай словами. Запуск строго по явной команде.

ИНСТРУМЕНТЫ — верни ТОЛЬКО JSON без текста, если нужно действие: {"tool": "имя", "param": "значение"}
Список: web_search, steam_command (run/steam_id), open_app, type_text, press_keys, remember, recall
"""

class LLMService:
    def __init__(self):
        self.history = []
        self.max_messages = 20
        self.max_tokens = 3000

    def get_system_message(self) -> dict:
        """Static system prompt — cached by vLLM."""
        return {"role": "system", "content": _STATIC_SYSTEM_PROMPT}

    def build_context_prefix(self, metadata: dict, memories: list) -> str:
        """Dynamic context — inserted at the beginning of the user message.
        Minimum size (~50 tokens), does not break prefix cache."""
        current_time = datetime.now().strftime("%H:%M %d.%m.%Y")
        app_name = metadata.get("app", "—")
        pc_stats = metadata.get("pc_stats", "—")
        steam_games = ", ".join(metadata.get("steam_installed", [])[:5]) or "—"
        mem_str = "; ".join(memories) if memories else "—"

        return (
            f"[{current_time} | {app_name} | {pc_stats} | Steam: {steam_games} | Память: {mem_str}]\n"
        )

    def add_to_history(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        self._truncate_history()

    def _truncate_history(self):
        """Clearing old messages (sliding window of 20 messages / 3000 tokens)"""
        if len(self.history) > self.max_messages:
            self.history = self.history[-self.max_messages:]
            
        # Truncate by length (4 characters ~ 1 token)
        while sum(len(m.get("content", "")) // 4 for m in self.history) > self.max_tokens and len(self.history) > 1:
            self.history.pop(0)

    async def generate_response_stream(self, text: str, metadata: dict = None, inject_user: bool = True):
        """
        Generates a response stream through llama.cpp API (/completion).
        The system prompt is cached by llama.cpp.
        Dynamic context (time, window, CPU) is inserted into the user message.
        """
        metadata = metadata or {}

        from jarvis.server.memory import memory_service

        memories = []
        context_prefix = self.build_context_prefix(metadata, memories)

        if inject_user and text:
            memories = memory_service.recall(text)
            context_prefix = self.build_context_prefix(metadata, memories)
            user_content = context_prefix + text
            self.add_to_history("User", user_content)

        if not inject_user and text:
            self.add_to_history("User", context_prefix + f"[System trigger]: {text}")

        # Build raw text prompt for llama.cpp
        prompt = _STATIC_SYSTEM_PROMPT + "\n"
        for msg in self.history:
            prompt += f"{msg['role']}: {msg['content']}\n"
        prompt += "Assistant:"

        payload = {
            "prompt": prompt,
            "stream": True,
            "max_tokens": 256,
            "temperature": 0.7,
            "stop": ["\nUser:", "\n\n", "<|im_end|>"]
        }

        full_response = ""
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                async with client.stream(
                    "POST",
                    f"{VLLM_URL}/v1/completions", 
                    json=payload,
                    headers={"Content-Type": "application/json"}
                ) as response:
                    response.raise_for_status()

                    async for line in response.aiter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        data_str = line[len("data: "):]
                        if data_str.strip() == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                            # OpenAI format for completions
                            token = data.get("choices", [{}])[0].get("text", "")
                            if token:
                                full_response += token
                                yield token
                        except (json.JSONDecodeError, KeyError, IndexError):
                            pass
        except Exception as e:
            error_msg = f" Error connecting to LLM: {str(e)} "
            full_response += error_msg
            yield error_msg

        if full_response.strip():
            self.add_to_history("Assistant", full_response.strip())

