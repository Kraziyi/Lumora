"""What do the photos of a film roll show, so that their colours can be read?

Numbers alone cannot tell a grey wall under a pink cast from a pink wall. Whoever looks can say
what a thing is, and with that its colour in the photo says something about film and scan.

Rule fallback: names nothing. Lightness, darkest and lightest are still read.
"""

from __future__ import annotations

import json
from typing import Any, get_args

from pydantic import BaseModel, Field

from lumora.ai.task import AITask, TaskError, register_task
from lumora.filmdata.schema import About, Grey, Light, Share, Thing, VersionName

SIDE = 768


class FilmLookRequest(BaseModel):
    photos: int
    names_in_use: list[str] = Field([], description="Names in the film library, as a hint")
    images: list[bytes] = Field([], exclude=True, repr=False)


class SeenThing(BaseModel):
    kind: Grey | Thing
    box: tuple[Share, Share, Share, Share] = Field(description="x0, y0, x1, y1 as shares 0..1")


class SeenPhoto(BaseModel):
    photo: int
    light: Light = "unknown"
    things: list[SeenThing] = Field([], max_length=20)


class FilmLookPlan(BaseModel):
    photos: list[SeenPhoto]
    reason: str = ""
    about: About | None = Field(None, description="What the roll looks like")
    name: VersionName | None = Field(None, description="Scene and light, in words of your own")
    confidence: float | None = Field(None, ge=0, le=1, description="That a photo of this roll "
                                     "looks like these readings say")


SYSTEM = """You look at finished photos of one roll of film. A tool reads their colours; you say
what is in them. Image i is photo i. For every photo give:
- light: one of """ + ", ".join(get_args(Light)) + """ (low-sun: near the horizon).
- things: boxes [x0, y0, x1, y1] in shares of the width and height, each well inside ONE thing
  of one even colour, without edges, shadows across it, or parts burnt out.
  Grey or white in real life: """ + ", ".join(get_args(Grey)) + """. These matter most: their
  colour in the photo is the cast of film and scan. Take one only if the thing really is neutral
  in life: not brick-coloured stone, not a wall that may be cream or pink, not white in the
  light of a coloured wall. Judge by what the thing is, never by the colour you see. Best are
  dark, middle and light ones.
  Coloured in real life: """ + ", ".join(get_args(Thing)) + """. blue-sky: clear, high above
  the horizon.
  Only what you are sure of; a photo without things is a good answer. Give every photo, also
  those that look wrong.
Then describe the roll for people and AIs who choose among rolls of the same film:
- about.summary: what sets it apart (cast, contrast, how strong the colours are). about.scenes:
  what the photos show, without places or names. about.light: the most common first. Cast,
  contrast, colour and grain from the schema's lists; "unknown" where the photos do not show it.
- name: name.scene in 1-3 words, name.light in 1-2, your own plain English, lowercase, joined by
  hyphens, 37 characters in all. names_in_use shows names there are: the same word for the same
  thing. No film, place, person, or name of the roll.
- Never say which film it is.
- confidence: 0-1, with the weak points in `reason`. Few photos, one kind of light, or no sure
  grey lower it.
Answer with one JSON object only: {"photos": [{"photo": int, "light": str, "things": [{"kind":
str, "box": [x0, y0, x1, y1]}]}], "reason": str, "about": {"summary": str, "scenes": str,
"light": str, "cast": str, "contrast": str, "colour": str, "grain": str}, "name": {"scene": str,
"light": str}, "confidence": number}"""


class FilmLookTask(AITask[FilmLookRequest, FilmLookPlan]):
    name = "film_look"
    output = FilmLookPlan

    def system(self) -> str:
        return SYSTEM

    def message(self, req: FilmLookRequest) -> tuple[str, list[bytes]]:
        return json.dumps(req.model_dump(mode="json")), list(req.images)

    def check(self, req: FilmLookRequest, out: FilmLookPlan) -> None:
        if sorted(p.photo for p in out.photos) != list(range(req.photos)):
            raise TaskError(f"photos: give each of 0..{req.photos - 1} once")
        for p in out.photos:
            for t in p.things:
                if t.box[0] >= t.box[2] or t.box[1] >= t.box[3]:
                    raise TaskError(f"photo {p.photo}: box {t.box} is not x0 < x1, y0 < y1")

    def fallback(self, req: FilmLookRequest) -> FilmLookPlan:
        return FilmLookPlan(photos=[SeenPhoto(photo=i) for i in range(req.photos)],
                            reason="rule: nobody has looked, so no thing and no light is named")

    def confidence(self, req: FilmLookRequest, out: FilmLookPlan) -> float:
        """Without a grey thing the cast is only read from the darkest parts."""
        return 0.2

    def dump(self, req: FilmLookRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.images)

    def load(self, data: dict[str, Any], images: list[bytes]) -> FilmLookRequest:
        return FilmLookRequest.model_validate({**data, "images": images})


FILM_LOOK_TASK = register_task(FilmLookTask())
