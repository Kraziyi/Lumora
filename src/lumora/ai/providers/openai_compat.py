"""OpenAI-compatible chat completions provider. `pip install lumora[openai]`.

One adapter covers OpenAI itself and every server that speaks the same API with image input:
Google Gemini's OpenAI-compatible endpoint, Ollama, LM Studio, vLLM, llama.cpp server, and
most hosted open-weight model APIs (Qwen-VL, InternVL, Llama vision...).

Examples:
    openai:gpt-5                                   (OPENAI_API_KEY)
    openai-compat:qwen2.5vl@http://localhost:11434/v1          (Ollama, no key)
    openai-compat:gemini-2.5-pro@https://generativelanguage.googleapis.com/v1beta/openai
        with api_key_env=GEMINI_API_KEY
"""

from __future__ import annotations

import base64
import os

from lumora.ai.providers.base import ProviderError, VisionLanguageProvider

LOCAL_HOSTS = ("localhost", "127.0.0.1", "[::1]", "0.0.0.0")


class OpenAICompatibleProvider(VisionLanguageProvider):
    def __init__(self, model: str | None = None, base_url: str | None = None,
                 api_key_env: str | None = None, max_tokens: int = 8000,
                 timeout: float = 180.0, json_mode: bool = True, client=None,
                 kind: str = "openai-compat", **_: object):
        if not model:
            raise ProviderError(f"{kind}: a model name is required, e.g. {kind}:<model>")
        self.model = model
        self.base_url = base_url
        self.api_key_env = api_key_env or ("OPENAI_API_KEY" if base_url is None else None)
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.json_mode = json_mode
        self.name = f"{kind}:{model}" + (f"@{base_url}" if base_url else "")
        self.remote = base_url is None or not any(h in base_url for h in LOCAL_HOSTS)
        self._client = client

    def _get_client(self):
        if self._client is None:
            try:
                import openai
            except ImportError as e:
                raise ProviderError(f"{self.name}: install the SDK with "
                                    "`pip install lumora[openai]`") from e
            key = os.environ.get(self.api_key_env) if self.api_key_env else None
            if self.api_key_env and not key:
                raise ProviderError(f"{self.name}: environment variable {self.api_key_env} "
                                    "is not set")
            self._client = openai.OpenAI(api_key=key or "not-needed", base_url=self.base_url,
                                         timeout=self.timeout)
        return self._client

    @staticmethod
    def to_messages(system: str, messages: list[dict]) -> list[dict]:
        out: list[dict] = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "assistant" or not m.get("images"):
                out.append({"role": m["role"], "content": m["text"]})
                continue
            parts: list[dict] = [
                {"type": "image_url", "image_url": {
                    "url": "data:image/jpeg;base64," + base64.standard_b64encode(img).decode()}}
                for img in m["images"]]
            parts.append({"type": "text", "text": m["text"]})
            out.append({"role": "user", "content": parts})
        return out

    def complete(self, system: str, messages: list[dict]) -> str:
        client = self._get_client()
        kwargs = dict(model=self.model, messages=self.to_messages(system, messages),
                      max_completion_tokens=self.max_tokens)
        if self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = client.chat.completions.create(**kwargs)
        except ProviderError:
            raise
        except Exception as e:  # noqa: BLE001 - any SDK/network error means "try the next one"
            raise ProviderError(f"{self.name}: {type(e).__name__}: {e}") from e
        if not resp.choices:
            raise ProviderError(f"{self.name}: no choices in reply")
        choice = resp.choices[0]
        if choice.finish_reason == "length":
            raise ProviderError(f"{self.name}: reply cut off at max tokens")
        text = choice.message.content or ""
        if not text.strip():
            raise ProviderError(f"{self.name}: empty reply")
        return text
