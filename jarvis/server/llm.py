import json
import httpx
from datetime import datetime
import os

# vLLM OpenAI-compatible API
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
        self.history: list[dict] = []
        self.max_messages = 20
        self.max_tokens = 3000
        self._model_name = None  # Resolved on first call

    async def _resolve_model_name(self) -> str:
        """Get the model name from vLLM's /v1/models endpoint."""
        if self._model_name:
            return self._model_name
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.get(f"{VLLM_URL}/v1/models")
                if r.status_code == 200:
                    data = r.json()
                    self._model_name = data["data"][0]["id"]
                    print(f"✅ [LLM] Resolved model name: {self._model_name}")
        except Exception as e:
            print(f"⚠️ [LLM] Could not resolve model name: {e}")
            self._model_name = "default"
        return self._model_name

    def get_system_message(self) -> dict:
        return {"role": "system", "content": _STATIC_SYSTEM_PROMPT}

    def build_context_prefix(self, metadata: dict, memories: list) -> str:
        """Dynamic context — injected into the user message.
        Minimal size (~50 tokens), does not break prefix cache."""
        current_time = datetime.now().strftime("%H:%M %d.%m.%Y")
        app_name = metadata.get("app", "—")
        pc_stats = metadata.get("pc_stats", "—")
        steam_games = ", ".join(metadata.get("steam_installed", [])[:5]) or "—"
        mem_str = "; ".join(memories) if memories else "—"

        return (
            f"[{current_time} | {app_name} | {pc_stats} | Steam: {steam_games} | Память: {mem_str}]\n"
        )

    def add_to_history(self, role: str, content: str):
        # Normalize role names for OpenAI API
        api_role = role.lower()
        if api_role not in ("user", "assistant", "system"):
            api_role = "user"
        self.history.append({"role": api_role, "content": content})
        self._truncate_history()

    def _truncate_history(self):
        """Sliding window: 20 messages / 3000 tokens."""
        if len(self.history) > self.max_messages:
            self.history = self.history[-self.max_messages:]

        # Truncate by length (4 characters ~ 1 token)
        while sum(len(m.get("content", "")) // 4 for m in self.history) > self.max_tokens and len(self.history) > 1:
            self.history.pop(0)

    async def generate_response_stream(self, text: str, metadata: dict = None, inject_user: bool = True):
        """
        Stream response via vLLM's /v1/chat/completions (OpenAI format).
        vLLM handles Gemma 4's chat template natively.
        """
        metadata = metadata or {}
        model_name = await self._resolve_model_name()

        from jarvis.server.memory import memory_service

        memories = []
        context_prefix = self.build_context_prefix(metadata, memories)

        if inject_user and text:
            memories = memory_service.recall(text)
            context_prefix = self.build_context_prefix(metadata, memories)
            user_content = context_prefix + text
            self.add_to_history("user", user_content)

        if not inject_user and text:
            self.add_to_history("user", context_prefix + f"[System trigger]: {text}")

        # Build messages array for chat completions API
        messages = [self.get_system_message()] + list(self.history)

        payload = {
            "model": model_name,
            "messages": messages,
            "stream": True,
            "max_tokens": 256,
            "temperature": 0.7,
        }

        full_response = ""
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                async with client.stream(
                    "POST",
                    f"{VLLM_URL}/v1/chat/completions",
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
                            # Chat completions format: choices[0].delta.content
                            delta = data.get("choices", [{}])[0].get("delta", {})
                            token = delta.get("content", "")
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
            self.add_to_history("assistant", full_response.strip())
