"""Claude (Anthropic API) grading provider. `pip install lumora[claude]`.

Credentials are resolved by the SDK: `ANTHROPIC_API_KEY`, or a profile from
`ant auth login`.
"""

from __future__ import annotations

import base64

from lumora.ai.providers.base import ProviderError, VisionLanguageProvider

DEFAULT_MODEL = "claude-opus-5-5"
# Models that accept server-side refusal fallbacks (`fallbacks: "default"`).
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-fable-5-2", "claude-fable-5-1",
                    "claude-sonnet-5-5"}


class ClaudeProvider(VisionLanguageProvider):
    remote = True

    def __init__(self, model: str | None = None, effort: str = "medium",
                 max_tokens: int = 16000, timeout: float = 120.0, client=None, **_: object):
        self.model = model or DEFAULT_MODEL
        self.name = f"claude:{self.model}"
        self.effort = effort
        self.max_tokens = max_tokens
        self.timeout = timeout
        self._client = client

    def _get_client(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError as e:
                raise ProviderError(
                    "claude: install the SDK with `pip install lumora[claude]`") from e
            self._client = anthropic.Anthropic(timeout=self.timeout)
        return self._client

    @staticmethod
    def to_messages(messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            content: list[dict] = [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                             "data": base64.standard_b64encode(img).decode()}}
                for img in m.get("images", [])]
            content.append({"type": "text", "text": m["text"]})
            out.append({"role": m["role"], "content": content})
        return out

    def complete(self, system: str, messages: list[dict]) -> str:
        client = self._get_client()
        kwargs = dict(model=self.model, max_tokens=self.max_tokens, system=system,
                      messages=self.to_messages(messages),
                      output_config={"effort": self.effort})
        try:
            if self.model in _FALLBACK_MODELS:
                resp = client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
            else:
                resp = client.messages.create(**kwargs)
        except Exception as e:  # noqa: BLE001 - any SDK/network error means "try the next one"
            raise ProviderError(f"{self.name}: {type(e).__name__}: {e}") from e
        if resp.stop_reason == "refusal":
            raise ProviderError(f"{self.name}: request declined")
        if resp.stop_reason == "max_tokens":
            raise ProviderError(f"{self.name}: reply cut off at max_tokens")
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        if not text.strip():
            raise ProviderError(f"{self.name}: empty reply")
        return text
