import json
from functools import lru_cache
from pathlib import Path

from app.models import ReferenceMelody


@lru_cache
def get_reference_melodies() -> tuple[ReferenceMelody, ...]:
    path = Path(__file__).parent / "data" / "reference_melodies.json"
    return tuple(ReferenceMelody.model_validate(item) for item in json.loads(path.read_text()))


def get_reference_melody(reference_id: str) -> ReferenceMelody | None:
    return next((melody for melody in get_reference_melodies() if melody.id == reference_id), None)
