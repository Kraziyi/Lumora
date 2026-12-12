"""Turn a natural-language request into tool calls.

The LLM sees: the group's current EditParams, available masks, a downscaled preview,
the user's taste notes (.lumora/taste.md) and the tool schemas. It must answer with tool
calls only. Colour/tone requests are routed to `lumora.ai.GradingSession.ask` (the grading
core, docs/ai-core.md); this module is for the wider agent (grouping, merges, exports).
Model access should reuse the `lumora.ai` provider registry - only parameters and a
thumbnail are sent, never originals.
"""

from __future__ import annotations

SYSTEM_PROMPT = """You are Lumora's editing assistant for landscape, astro and timelapse photos.
Change images only through the provided tools. Prefer small, explainable parameter changes.
Respect the user's taste notes. After each change, say in one sentence what you changed and why.
"""


class LLMBackend:
    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> list[dict]:
        raise NotImplementedError
