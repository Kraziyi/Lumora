"""Title, caption and keywords for a photo (issue #134).

The model suggests words from the preview. A suggestion is only a suggestion: it is kept in
the session apart from the confirmed caption and is never written into a file until the user
confirms it (`confirm_caption`). Rule fallback: nothing, because without looking at the photo
there is nothing honest to say.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from lumora.ai.task import AITask, TaskError, register_task
from lumora.core.export import clean_keywords

MAX_KEYWORDS = 25


class CaptionRequest(BaseModel):
    captured: str | None = Field(None, description="When the photo was taken")
    current: dict[str, Any] | None = Field(None, description="Caption the user confirmed")
    prompt: str | None = None
    thumbnails: list[bytes] = Field([], exclude=True, repr=False)


class CaptionAnswer(BaseModel):
    title: str = Field("", max_length=120)
    caption: str = Field("", max_length=1000)
    keywords: list[str] = Field([], max_length=60)
    reason: str = ""


SYSTEM = """You write the title, caption and keywords stored inside a photo file, so that the
photographer and photo sites can find it. Image 0 is the photo.
Describe only what can be seen or what the photographer's note says. Do not name a person, a
place or a species you are not sure of: use the general word (a heron, a mountain lake) and
say in `reason` what to check. Never guess where the photo was taken.
title: a few words. caption: one or two plain sentences. keywords: 5 to 15, single words or
short phrases, subject first, then setting, light, season and mood; no repeats. If a nest, a
den or young animals are visible, include that word: the position is then left out of exports.
Write in the language of the photographer's note, else English.
Answer with one JSON object only:
{"title": str, "caption": str, "keywords": [str], "reason": str}"""


class CaptionTask(AITask[CaptionRequest, CaptionAnswer]):
    name = "caption"
    output = CaptionAnswer

    def system(self) -> str:
        return SYSTEM

    def message(self, req: CaptionRequest) -> tuple[str, list[bytes]]:
        lines = [json.dumps(req.model_dump(mode="json", exclude={"thumbnails", "prompt"}))]
        if req.prompt:
            lines.append(f"Photographer's note: {req.prompt}")
        return "\n".join(lines), list(req.thumbnails)

    def check(self, req: CaptionRequest, out: CaptionAnswer) -> None:
        if len(clean_keywords(out.keywords)) > MAX_KEYWORDS:
            raise TaskError(f"at most {MAX_KEYWORDS} keywords")

    def fallback(self, req: CaptionRequest) -> CaptionAnswer:
        return CaptionAnswer(reason="rule: words need someone who looks at the photo")

    def dump(self, req: CaptionRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.thumbnails)

    def load(self, data: dict[str, Any], images: list[bytes]) -> CaptionRequest:
        return CaptionRequest.model_validate({**data, "thumbnails": images})


CAPTION_TASK = register_task(CaptionTask())


# ---- edit session ---------------------------------------------------------------------------

def _build(session, prompt: str | None) -> CaptionRequest:
    session._ensure_root()
    when = (session.frame().exif or {}).get("captured_at")
    return CaptionRequest(captured=str(when)[:16] if when else None,
                          current=session.state.caption, prompt=prompt,
                          thumbnails=[session.preview().read_bytes()])


def _keep(session, answer: CaptionAnswer, by: str) -> dict[str, Any]:
    words = {"title": answer.title.strip(), "caption": answer.caption.strip(),
             "keywords": clean_keywords(answer.keywords)}
    with session.transaction():
        session.state.caption_suggestion = {**words, "by": by} if any(words.values()) else None
    return {"image": str(session.image), "suggestion": words, "decided_by": by,
            "reason": answer.reason, "written": False,
            "next": "show it to the user; after they agree, call set_caption"}


def prepare_caption(image, prompt: str | None = None) -> Path:
    from lumora.ai import external
    from lumora.ai.session import EditSession

    s = EditSession.open(image)
    return external.prepare(CAPTION_TASK, _build(s, prompt), s.dir_for(s.image) / "requests",
                            context={"image": str(s.image)})


def submit_caption(request_dir, answer, decided_by: str = "external") -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.session import EditSession

    task, _, out, ctx = external.submit(Path(request_dir), answer)
    if task.name != CAPTION_TASK.name:
        raise TaskError(f"{request_dir} is a '{task.name}' request, not a caption request")
    return _keep(EditSession.open(ctx["image"]), out, decided_by)


def auto_caption(image, prompt: str | None = None, provider: str | None = None
                 ) -> dict[str, Any]:
    """A suggestion from a built-in provider chain, or nothing without one."""
    from lumora.ai.session import EditSession
    from lumora.ai.task import run_task

    s = EditSession.open(image)
    req = _build(s, prompt)
    if provider is None:
        return _keep(s, CAPTION_TASK.fallback(req), "rule")
    from lumora.ai.providers import build_chain

    got = run_task(CAPTION_TASK, req, build_chain(provider, folder=s.image.parent,
                                                  task=CAPTION_TASK.name))
    return _keep(s, got.output, got.provider)


def confirm_caption(image, title: str | None = None, caption: str | None = None,
                    keywords: list[str] | None = None, use_suggestion: bool = False,
                    clear: bool = False) -> dict[str, Any]:
    """What the user agreed to; from now on every export of the photo carries it. Fields left
    out keep their confirmed value (or the suggested one with use_suggestion)."""
    from lumora.ai.session import EditSession

    s = EditSession.open(image)
    with s.transaction():
        if clear:
            s.state.caption = s.state.caption_suggestion = None
            return {"image": str(s.image), "caption": None}
        new = {"title": "", "caption": "", "keywords": [], **(s.state.caption or {})}
        if use_suggestion:
            if not s.state.caption_suggestion:
                raise ValueError("there is no suggestion to confirm")
            new.update({k: v for k, v in s.state.caption_suggestion.items() if k in new and v})
        given = {"title": title, "caption": caption, "keywords": keywords}
        new.update({k: v for k, v in given.items() if v is not None})
        new["keywords"] = clean_keywords(new["keywords"])
        s.state.caption = new if any(new.values()) else None
        return {"image": str(s.image), "caption": s.state.caption}
